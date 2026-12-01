"""Train and diagnose a query-conditioned autoencoder on the global environmental plan."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .autoencoder import (TARGET_VERSION, AutoencoderDataset, EnvironmentalAutoencoder, QueryConditionedDecoder,
                          ReconstructionCollator, ReconstructionLoss, ReconstructionMetrics, ReconstructionSampler,
                          decoder_query)
from .gather import MultiResolutionGatherer
from .model import ENCODER_FORMAT, build_encoder, weights_fingerprint
from .sampling import GlobalQueryPlan
from .sources import build_data_sources
from .specs import QUERY_VERSION, DriverRegistry
from .training import (QueryBatchSampler, TrainingLog, _manifest, _query_row, _save_checkpoint, check_run_directory,
                       directory_lock, freeze_training_plan, load_config, query_loader, restore_rng, rng_state,
                       seed_everything, source_cache_options, to_device)
from .validation import LatentMetrics, weather_perturbations


FORMAT = "environmental-autoencoder-v1"
CONFIG_PATH = Path(__file__).parent / "configs" / "environmental_autoencoder.yaml"


def setup(config):
    environment = load_config(config["environment_config"])
    registry = DriverRegistry.from_dict(environment["registry"])
    plan = GlobalQueryPlan(registry, environment["sampling"], environment["global_sampling"],
                           environment["dataset"]["target_source"], environment["global_validation"])
    if plan.history != 90:
        raise ValueError("The reconstruction strata require 90 days of history")
    train = config["training"]
    validation = config["validation"]
    if train.get("batch_sizes"):
        plan.sizes = {float(width): int(size) for width, size in train["batch_sizes"].items()}
    if any(plan.sizes.get(width, 0) < 1 for width in plan.supports):
        raise ValueError("Every global spatial support requires a positive Training batch size")
    fixed, validation_hash = plan.freeze_validation(config["validation_manifest"],
                                                     batch_sizes=validation.get("batch_sizes"), scope="full")
    if sum(map(len, fixed)) != plan.validation_summary["queries"]:
        raise ValueError("Autoencoder validation must preserve the global JEPA query members")
    return environment, registry, plan, fixed, validation_hash


def make_gatherer(registry, sampling, options):
    settings = source_cache_options(sampling, options)
    return MultiResolutionGatherer(registry, build_data_sources(registry, settings), settings)


def _stratified_queries(batches, count, seed):
    strata = defaultdict(list)
    for batch in batches:
        for query in batch:
            strata[(query.delta_lat, (query.end_time - query.start_time).days)].append(query)
    rng = np.random.default_rng(seed)
    for key, pool in sorted(strata.items()):
        yield key, [pool[i] for i in sorted(rng.choice(len(pool), min(count, len(pool)), replace=False))]


def _normalization(registry, gatherer, sampler, batches, count):
    pool = list(_stratified_queries(batches, count, sampler.seed))
    rows = defaultdict(list)
    for _, queries in pool:
        for offset in range(0, len(queries), 16):
            for context in gatherer.gather_sequences(queries[offset:offset + 16]):
                target = sampler.sample(context)
                for driver in np.unique(target["driver"]):
                    mask = (target["driver"] == driver) & (target["stratum"] >= 0)
                    rows[driver].append(target["value"][mask])
    statistics = {}
    for i, driver in enumerate(registry.drivers.values()):
        data = np.concatenate(rows[i]).astype(np.float64) if rows[i] else np.empty(0)
        if driver.categories is None and not len(data):
            raise ValueError(f"No Training normalization targets for {driver.name}")
        mean, std = (0.0, 1.0) if driver.categories else (float(data.mean()), float(data.std()) or 1.0)
        statistics[driver.name] = {"mean": mean, "std": std, "count": len(data), "units": driver.units}
    query_hash = sha256(json.dumps([_query_row(q) for _, queries in pool for q in queries]).encode()).hexdigest()
    return {"statistics": statistics, "query_sha256": query_hash, "queries": sum(len(rows) for _, rows in pool)}


def _loader(batches, registry, sampling, sampler, options, device, seed, epoch, offset=0):
    gatherer = make_gatherer(registry, sampling, options)
    dataset = AutoencoderDataset(gatherer, sampler, epoch=epoch)
    schedule = QueryBatchSampler(batches)
    schedule.cursor = offset
    return gatherer, query_loader(dataset, schedule, options, device, seed, collator=ReconstructionCollator(registry))


def _autocast(device, precision):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16")


@torch.inference_mode()
def evaluate(model, control, criterion, loader, device, precision, *, expected, progress=None):
    model.eval()
    control.eval()
    metrics = {name: ReconstructionMetrics(criterion, detailed=True)
               for name in ("normal_z", "zero_z", "shuffled_z", "metadata_only")}
    embeddings = LatentMetrics(())
    seen = 0
    bank, native_targets = [], []

    def copy_cpu(value):
        if isinstance(value, dict):
            return {key: copy_cpu(item) for key, item in value.items()}
        return value.clone()

    for index, batch in enumerate(loader, 1):
        context = batch["context"]
        widths = context["query"][0, 2:4].tolist()
        support = f"{widths[0]:g}x{widths[1]:g}deg"
        # Own these buffers so reader shared-memory handles can be released.
        native_targets.append((copy_cpu(batch["targets"]), support, len(context["query"])))
        batch = to_device(batch, device, non_blocking=loader.pin_memory)
        targets = batch["targets"]
        request = decoder_query(targets)
        with _autocast(device, precision):
            z, prediction = model(batch["context"], request)
            zero = torch.zeros_like(z)
            outputs = {"normal_z": prediction, "zero_z": model.decoder(zero, **request),
                       "metadata_only": control(zero, **request)}
        for name, output in outputs.items():
            metrics[name].update(output, targets, support)
        bank.append(z.float().cpu())
        embeddings.update_embeddings(bank[-1])
        seen += len(z)
        if progress:
            progress(index)
    if seen != expected or seen < 2:
        raise ValueError(f"Expected {expected} validation queries including at least two for the latent control, saw {seen}")
    order = np.random.default_rng(41424).permutation(seen)
    derangement = np.empty_like(order)
    derangement[order] = np.roll(order, 1)
    shuffled = torch.cat(bank)[derangement]
    offset = 0
    for targets, support, batch_size in native_targets:
        targets = to_device(targets, device)
        z = shuffled[offset:offset + batch_size].to(device)
        with _autocast(device, precision):
            prediction = model.decoder(z, **decoder_query(targets))
        metrics["shuffled_z"].update(prediction, targets, support)
        offset += batch_size
    latent = embeddings.report()["context"]
    latent["first_pc_variance_fraction"] = latent["top_variance_fractions"][0]
    return {"samples": seen, **{name: stat.report() for name, stat in metrics.items()}, "latents": latent,
            "shuffle_method": "seeded single-cycle derangement across all validation queries",
            "shuffle_seed": 41424}


def _export(checkpoint, path, sample, registry, model, artifact):
    weights = {name.removeprefix("encoder."): value for name, value in checkpoint["model"].items()
               if name.startswith("encoder.")}
    _save_checkpoint(path, {"format_version": ENCODER_FORMAT, "registry": registry.to_dict(),
                            "model_config": model.encoder.to_config(), "sampling": sample, "state_dict": weights,
                            "provenance": {"kind": FORMAT, "scope": checkpoint["identity"]["scope"],
                                           "artifact": artifact, "query_version": QUERY_VERSION,
                                           "epoch": checkpoint["epoch"], "optimizer_step": checkpoint["steps"],
                                           "weights_sha256": weights_fingerprint(weights),
                                           "selection": checkpoint["selected_best"], "environment": checkpoint["identity"]}})


def run(config, *, resume=False, stop_after_steps=None):
    environment, registry, plan, validation, validation_hash = setup(config)
    options = config["training"]
    scope = config["scope"]
    if scope not in ("formal", "smoke"):
        raise ValueError("Autoencoder scope must be formal or smoke")
    seed = int(options["training_seed"])
    destination = Path(config["output_dir"]) / f"seed-{seed}"
    device = torch.device(options["device"])
    precision = options["mixed_precision"]
    if precision not in {"fp32", "bf16"}:
        raise ValueError("Autoencoder precision must be fp32 or bf16")
    torch.set_num_threads(options.get("cpu_threads", 2))
    seed_everything(seed)
    sampler = ReconstructionSampler(registry, **config["targets"])
    sampling = environment["sampling"]
    initial, _, _ = plan.epoch(0)
    if scope == "smoke":
        n = config["smoke_queries_per_stratum"]
        initial = [batch for _, batch in _stratified_queries(initial, n, seed)]
        validation = [batch for _, batch in _stratified_queries(validation, n, seed + 1)]
    validation_size = sum(map(len, validation))
    run_path = destination / "last.pt"
    training_config = {key: value for key, value in options.items() if key != "max_epochs"}
    identity = {"format": FORMAT, "scope": scope, "query_version": QUERY_VERSION, "targets_version": TARGET_VERSION,
                "plan_sha256": plan.fingerprint, "validation_sha256": validation_hash,
                "validation_queries": validation_size, "targets": config["targets"], "weights": config["loss_weights"],
                "sampled_queries": config.get("smoke_queries_per_stratum"), "model": environment["model"],
                "decoder_hidden_dim": config["decoder_hidden_dim"], "training": training_config,
                "validation": config["validation"], "normalization_queries_per_stratum": config["normalization_queries_per_stratum"],
                "weather_year": config["weather_year"], "registry": registry.to_dict(), "sampling": sampling}
    # JSON normalizes YAML numeric mapping keys the same way on every resume.
    identity = json.loads(json.dumps(identity, sort_keys=True))
    with directory_lock(destination, ".train.lock"):
        check_run_directory(destination, run_path if resume else None)
        previous = torch.load(run_path, map_location="cpu", weights_only=True) if resume else None
        if previous is not None and previous["identity"] != identity:
            raise ValueError("Autoencoder model, input, or run identity changed")
        freeze_training_plan(destination, plan)
        if scope == "smoke":
            for name, batches in (("train", initial), ("validation", validation)):
                _manifest(destination / f"smoke_{name}.json", {"queries": [[_query_row(q) for q in batch] for batch in batches]})
        scale_path = destination / "environment_normalization.json"
        if scale_path.exists():
            saved = json.loads(scale_path.read_text())
            if saved["identity"] != identity:
                raise ValueError("Environmental normalization has a different Training provenance")
            normalization = saved["fit"]
        else:
            with closing(make_gatherer(registry, sampling, options)) as gatherer:
                normalization = _normalization(registry, gatherer, sampler, initial, config["normalization_queries_per_stratum"])
            _manifest(scale_path, {"identity": identity, "fit": normalization})
        if previous is not None and previous["normalization"] != normalization:
            raise ValueError("Environmental normalization changed since the saved checkpoint")

        model = EnvironmentalAutoencoder(build_encoder(registry, environment["model"]), config["decoder_hidden_dim"]).to(device)
        control = QueryConditionedDecoder(registry, model.encoder.latent_dim, config["decoder_hidden_dim"]).to(device)
        criterion = ReconstructionLoss(registry, normalization["statistics"], config["loss_weights"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"])
        control_optimizer = torch.optim.AdamW(control.parameters(), lr=options["learning_rate"])
        steps, complete, cursor, selected, stale = 0, 0, 0, None, 0
        batch_plan = None
        stats, control_stats = ReconstructionMetrics(criterion), ReconstructionMetrics(criterion)
        samples, train_seconds = 0, 0.0
        if previous:
            model.load_state_dict(previous["model"])
            control.load_state_dict(previous["metadata_only_decoder"])
            optimizer.load_state_dict(previous["optimizer"])
            control_optimizer.load_state_dict(previous["control_optimizer"])
            restore_rng(previous["rng"], device)
            steps, complete, cursor = (previous[key] for key in ("steps", "epoch", "cursor"))
            selected, stale = previous["selected_best"], previous["stale"]
            batch_plan = previous["batch_plan_sha256"]
            for target, (sums, counts) in zip((stats, control_stats), previous["training_stats"]):
                target.data, target.counts = sums, counts
            samples, train_seconds = previous["training_samples"], previous["training_seconds"]
        epochs = options["max_epochs"]
        patience = options["early_stopping_patience"]
        log = TrainingLog(destination)
        log.summary(f"Autoencoder {scope} seed={seed} device={device} precision={precision} validation={validation_size:,}")
        log.record({"event": "configuration", "identity": identity, "max_epochs": epochs,
                    "normalization": normalization, "global_coverage": plan.validation_summary})

        def checkpoint():
            return {"identity": identity, "normalization": normalization, "epoch": complete, "cursor": cursor,
                    "batch_plan_sha256": batch_plan,
                    "steps": steps, "selected_best": selected, "stale": stale, "model": model.state_dict(),
                    "metadata_only_decoder": control.state_dict(), "optimizer": optimizer.state_dict(),
                    "control_optimizer": control_optimizer.state_dict(), "rng": rng_state(device),
                    "training_stats": [(item.data, item.counts) for item in (stats, control_stats)],
                    "training_samples": samples, "training_seconds": train_seconds}

        for epoch in range(complete + 1, epochs + 1):
            if patience and stale >= patience:
                break
            batches = initial if scope == "smoke" else plan.epoch(epoch - 1)[0]
            order = [[_query_row(query) for query in batch] for batch in batches]
            order_hash = sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest()
            if cursor and batch_plan != order_hash:
                raise ValueError("Autoencoder Training batch order changed during the resumed epoch")
            batch_plan = order_hash
            if not 0 <= cursor <= len(batches):
                raise ValueError("Autoencoder resume cursor exceeds the saved epoch plan")
            sample_epoch = epoch if scope == "formal" else 0
            gatherer, loader = _loader(batches, registry, sampling, sampler, options, device, seed + epoch, sample_epoch, cursor)
            model.train()
            control.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            with closing(gatherer):
                for batch in loader:
                    batch = to_device(batch, device, non_blocking=loader.pin_memory)
                    context, targets = batch["context"], batch["targets"]
                    request = decoder_query(targets)
                    optimizer.zero_grad(set_to_none=True)
                    control_optimizer.zero_grad(set_to_none=True)
                    with _autocast(device, precision):
                        z, prediction = model(context, request)
                        control_prediction = control(torch.zeros_like(z), **request)
                    loss = criterion(prediction, targets)
                    control_loss = criterion(control_prediction, targets)
                    (loss + control_loss).backward()
                    for network, opt in ((model, optimizer), (control, control_optimizer)):
                        torch.nn.utils.clip_grad_norm_(network.parameters(), options.get("gradient_clip", 1.0),
                                                       error_if_nonfinite=True)
                        opt.step()
                    stats.update(prediction, targets)
                    control_stats.update(control_prediction, targets)
                    steps += 1
                    cursor += 1
                    samples += len(z)
                    log.progress("training", epoch, epochs, cursor, len(batches))
                    interval = options["checkpoint_interval"]
                    stop = stop_after_steps is not None and steps >= stop_after_steps
                    if stop or (interval and steps % interval == 0):
                        train_seconds += perf_counter() - started
                        _save_checkpoint(run_path, checkpoint())
                        started = perf_counter()
                    if stop:
                        log.summary(f"Saved {run_path} at optimizer step {steps}")
                        return
            train_seconds += perf_counter() - started
            if samples != sum(map(len, batches)):
                raise ValueError("An autoencoder Training epoch did not cover its full member plan")
            started = perf_counter()
            gatherer, loader = _loader(validation, registry, sampling, sampler, config["validation"], device, seed, 0)
            with closing(gatherer):
                metrics = evaluate(model, control, criterion, loader, device, precision, expected=validation_size,
                                   progress=lambda i: log.progress("validation", epoch, epochs, i, len(validation)))
                metrics["weather_perturbations"] = weather_perturbations(model.encoder, gatherer, device, year=config["weather_year"])
            val_seconds = perf_counter() - started
            score = metrics["normal_z"]["loss"]
            is_best = selected is None or score < selected["validation_loss"]
            stale = 0 if is_best else stale + 1
            if is_best:
                selected = {"epoch": epoch, "validation_loss": score, "weights_sha256": weights_fingerprint(model.encoder.state_dict())}
            log.record({"event": "epoch", "epoch": epoch, "train": stats.report(), "train_metadata_only": control_stats.report(),
                        "training_samples": samples, "validation": metrics, "best": selected,
                        "batch_plan_sha256": batch_plan,
                        "training_seconds": train_seconds, "validation_seconds": val_seconds, "optimizer_steps": steps,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None})
            log.summary(f"Epoch {epoch}/{epochs} train={stats.report()['loss']:.6f} val={score:.6f} "
                        f"best_epoch={selected['epoch']} train={train_seconds:.1f}s val={val_seconds:.1f}s")
            complete, cursor, samples, train_seconds = epoch, 0, 0, 0.0
            batch_plan = None
            stats, control_stats = ReconstructionMetrics(criterion), ReconstructionMetrics(criterion)
            payload = checkpoint()
            name = f"epoch_{epoch:03}"
            for artifact in (name, "last", *(("best",) if is_best else ())):
                _save_checkpoint(destination / f"{artifact}.pt", payload)
                _export(payload, destination / f"encoder_{artifact}.pt", sampling, registry, model, artifact)
        return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--resume", action="store_true", help="Resume the seed-specific last.pt")
    parser.add_argument("--epochs", type=int, help="Set the total epoch budget")
    parser.add_argument("--device", help="Override the configured device")
    parser.add_argument("--stop-after-steps", type=int, help="Pause at a committed optimizer step")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["max_epochs"] = args.epochs
    if args.device:
        config["training"]["device"] = args.device
    if config["training"]["max_epochs"] < 1 or (args.stop_after_steps is not None and args.stop_after_steps < 1):
        parser.error("Epochs and stop-after-steps must be positive")
    run(config, resume=args.resume, stop_after_steps=args.stop_after_steps)


if __name__ == "__main__":
    main()
