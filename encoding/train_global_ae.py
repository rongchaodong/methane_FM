"""Train, resume, export, and plot the 5 km environmental autoencoders."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from .global_ae import (INPUT_KEYS, INPUT_VERSION, MODEL_NAMES, RECON_SIZE, VARIABLES,
                        GlobalAutoencoder, error_totals, loss_weights, point_counts, query_loss)
from .global_ae_contrastive import STAT_COUNT, ContrastiveObjective, contrastive_config, contrastive_summary
from .global_ae_data import (CoveragePlan, Inventory, QUERY_NAMES, add_data_arguments, annual_loader,
                             check_splits, configured, fixed_validation, open_environment, prepare_path, read_prepared)
from .model import weights_fingerprint
from .training import (_save_checkpoint, TrainingLog, check_run_directory, directory_lock,
                       restore_rng, rng_state, seed_everything)


CHECKPOINT_VERSION = 1
ARCHITECTURE_KEYS = ("embedding_dim", "categorical_embedding_dim", "gru_hidden_dim", "gru_layers")


def training_device(config):
    device = torch.device(config["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check device visibility or select --device cpu --precision fp32")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
        if config["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("The CUDA device does not support BF16")
    if config["precision"] not in ("bf16", "fp32") or config["physics_precision"] != "fp32":
        raise ValueError("Use bf16 or fp32 precision and fp32 physics")
    return device


def init_model(name, config, prepared, device):
    seed_everything(config["seed"])
    model = GlobalAutoencoder(name, config, prepared).to(device)
    if config["optimizer"].lower() != "adamw":
        raise ValueError("The global autoencoder optimizer is AdamW")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"], fused=device.type == "cuda")
    return model, optimizer


class PassMetrics:
    def __init__(self, model, device, latent_size, state=None, *, contrastive=None):
        self.names = QUERY_NAMES if model.temporal else ("point",)
        self.variables = VARIABLES if model.physics else VARIABLES[:RECON_SIZE]
        self.contrastive = contrastive
        self._contrastive_events = []
        shape = (len(self.names), len(self.variables))
        latent_shape = (len(self.names), latent_size)
        self.state = (dict(sums=torch.zeros(shape, dtype=torch.float64, device=device),
                           counts=torch.zeros(shape, dtype=torch.int64, device=device),
                           latent_sum=torch.zeros(latent_shape, dtype=torch.float64, device=device),
                           gram=torch.zeros((*latent_shape, latent_size), dtype=torch.float64, device=device),
                           vectors=0) if state is None else {
                               key: val.to(device) if isinstance(val, torch.Tensor) else val for key, val in state.items()})
        if contrastive and state is None:
            self.state.update(contrastive_sums=torch.zeros((len(contrastive), len(self.names), STAT_COUNT),
                                                          dtype=torch.float64, device=device),
                              contrastive_batches=0, contrastive_seconds=0., contrastive_peak_bytes=None)

    @torch.no_grad()
    def update(self, sums, counts, z):
        self.state["sums"].add_(sums)
        self.state["counts"].add_(counts)
        by_query = z.detach().float().transpose(0, 1) if z.ndim == 3 else z.detach().float()[None]
        self.state["vectors"] += z.size(0)
        self.state["latent_sum"].add_(by_query.sum(dim=1))
        self.state["gram"].add_(by_query.transpose(1, 2).bmm(by_query))

    def contrastive_loss(self, objective, z, pairs, soil_ids):
        if z.is_cuda:
            stream = torch.cuda.current_stream(z.device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            allocated = torch.cuda.memory_allocated(z.device)
            torch.cuda.reset_peak_memory_stats(z.device)
            start.record(stream)
        else:
            started = perf_counter()

        loss, stats = objective(z, pairs, soil_ids)
        if z.is_cuda:
            end.record(stream)
            self._contrastive_events.append((start, end))
            extra = torch.cuda.max_memory_allocated(z.device) - allocated
            self.state["contrastive_peak_bytes"] = max(extra, self.state["contrastive_peak_bytes"] or 0)
            if len(self._contrastive_events) >= 64:
                self.collect_contrastive_time()
        else:
            self.state["contrastive_seconds"] += perf_counter() - started
        self.state["contrastive_batches"] += 1
        self.state["contrastive_sums"].add_(stats)
        return loss

    def collect_contrastive_time(self):
        completed = 0
        for start, end in self._contrastive_events:
            if not end.query():
                break
            self.state["contrastive_seconds"] += start.elapsed_time(end) / 1000
            completed += 1
        del self._contrastive_events[:completed]

    def _report_contrastive(self, report):
        totals = self.state["contrastive_sums"].cpu()
        self.collect_contrastive_time()
        queries = report["queries"]
        vectors = self.state["vectors"]
        for phase in (report, *queries.values()):
            phase["original_loss"] = phase["total_loss"]
            phase["contrastive"] = {}
        for (name, spec), branch in zip(self.contrastive.items(), totals):
            query_losses = []
            for query, values in zip(queries.values(), branch):
                result = contrastive_summary(values, vectors)
                query["contrastive"][name] = result
                query["total_loss"] += spec["weight"] * result["loss"]
                if result["valid_anchors"]:
                    query_losses.append(result["loss"])
            result = contrastive_summary(branch.sum(dim=0), vectors * len(queries))
            result["loss"] = sum(query_losses) / max(len(query_losses), 1)
            report["contrastive"][name] = result
            report["total_loss"] += spec["weight"] * result["loss"]
        seconds, batches = (self.state[f"contrastive_{key}"] for key in ("seconds", "batches"))
        report["contrastive_performance"] = {
            "batches": batches, "forward_seconds": seconds, "forward_ms_per_batch": seconds * 1000 / max(batches, 1),
            "forward_peak_extra_allocated_bytes": self.state["contrastive_peak_bytes"],
        }

    def report(self):
        sums, counts = (self.state[name].cpu() for name in ("sums", "counts"))
        errors = sums / counts.clamp_min(1)
        recon, physics, weights = loss_weights(counts)
        recon_loss = (recon * errors[:, :RECON_SIZE]).sum(1)
        physics_loss = (physics * errors[:, RECON_SIZE:]).sum(1)
        total_loss = (weights * errors).sum(1)
        vectors = self.state["vectors"]
        mean = self.state["latent_sum"].cpu().numpy() / max(vectors, 1)
        covariance = self.state["gram"].cpu().numpy() / max(vectors, 1) - mean[..., None] * mean[:, None, :]
        spectra = np.linalg.eigvalsh(covariance)[:, ::-1].clip(min=0)
        queries = {}
        for i, name in enumerate(self.names):
            spectrum = spectra[i]
            fractions = spectrum[spectrum > 0] / spectrum.sum() if spectrum.sum() else np.array([])
            effective_rank = float(np.exp(-np.sum(fractions * np.log(fractions)))) if len(fractions) else 0.
            queries[name] = {"total_loss": float(total_loss[i]), "reconstruction_loss": float(recon_loss[i]),
                             "physics_loss": float(physics_loss[i]) if counts[i, RECON_SIZE:].any() else None,
                             "variables": {var: {"loss": float(error) if count else None, "valid_elements": int(count)}
                                           for var, error, count in zip(self.variables, errors[i], counts[i])},
                             "latent": {"vectors": vectors, "effective_rank": effective_rank,
                                        "covariance_spectrum": spectrum.tolist()}}
        active = counts > 0
        populated = active.any(dim=1)
        recon_populated = active[:, :RECON_SIZE].any(dim=1)
        physics_populated = active[:, RECON_SIZE:].any(dim=1)
        variable_loss = (errors * active).sum(dim=0) / active.sum(dim=0).clamp_min(1)
        report = {"total_loss": float(total_loss[populated].mean()) if populated.any() else 0.,
                  "reconstruction_loss": float(recon_loss[recon_populated].mean()) if recon_populated.any() else 0.,
                  "physics_loss": float(physics_loss[physics_populated].mean()) if physics_populated.any() else None,
                  "variables": {var: {"loss": float(error) if count else None, "valid_elements": int(count)}
                                for var, error, count in zip(self.variables, variable_loss, counts.sum(dim=0))},
                  "queries": queries}
        if self.contrastive:
            self._report_contrastive(report)
        return report


def device_batch(raw, device):
    return {key: raw[key].to(device, non_blocking=device.type == "cuda") for key in INPUT_KEYS if key in raw}


def _point_update(model, batch, metrics, micro_batch, amp, training):
    weights = None
    if training:
        counts = point_counts(batch)
        weights = loss_weights(counts)[-1] / counts.clamp_min(1)
    locations, days = batch["time_valid"].nonzero(as_tuple=True)
    for first in range(0, len(locations), micro_batch):
        rows, offsets = locations[first:first + micro_batch], days[first:first + micro_batch]
        point = {key: (value[rows] if key.startswith("static_") else value[rows, offsets])
                 for key, value in batch.items() if key not in ("time_valid", "query_starts")}
        with amp:
            z, prediction = model(point)
            sums, counts = error_totals(prediction, point)
            loss = (sums * weights).sum() if training else None
        if training:
            loss.backward()
        metrics.update(sums[None], counts[None], z)


def process_batch(model, raw, metrics, config, device, *, optimizer=None, transferred=False, contrastive=None):
    """One annual loader batch is one optimizer update, including Point micro-batches."""
    training = optimizer is not None
    if training:
        optimizer.zero_grad(set_to_none=True)
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config["precision"] == "bf16")
    batch = model.encoder.inputs.normalize(raw if transferred else device_batch(raw, device))
    if model.temporal:
        with amp:
            z, pairs = model(batch)
            totals = [error_totals(predicted, target) for predicted, target in pairs]
            sums, counts = (torch.stack(parts) for parts in zip(*totals))
            loss = query_loss(sums, counts) if training else None
        if contrastive is not None:
            extra = metrics.contrastive_loss(contrastive, z, pairs, raw["soil_id"])
            if training:
                loss = loss + extra
        if training:
            loss.backward()
        metrics.update(sums, counts, z)
    else:
        _point_update(model, batch, metrics, config["point_micro_batch"], amp, training)
    if training:
        optimizer.step()


def exported_encoder_weights(payload):
    return {name.removeprefix("encoder."): value for name, value in payload["model"].items()
            if name.startswith("encoder.") and not name.startswith("encoder.inputs.physics_")}


def encoder_source_provenance(payload, checkpoint, weights_hash, checkpoint_hash):
    config, state = payload["config"], payload.get("state", {})
    return {"encoder_type": payload["name"], "contrastive": contrastive_config(config.get("contrastive")),
            "source_checkpoint": str(Path(checkpoint).resolve()), "source_checkpoint_sha256": checkpoint_hash,
            "weights_sha256": weights_hash, "source_epoch": state.get("epoch"), "best_epoch": state.get("best_epoch"),
            "batch_size": config.get("batch_size"), "validation_batch_size": config.get("validation_batch_size"),
            "precision": config.get("precision"), "physics_precision": config.get("physics_precision")}


def export_encoder(checkpoint, path):
    with Path(checkpoint).open("rb") as stream:
        payload = torch.load(stream, map_location="cpu", weights_only=True)
        stream.seek(0)
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported global autoencoder checkpoint")
    weights = exported_encoder_weights(payload)
    artifact = {"format": INPUT_VERSION, "temporal": payload["name"].startswith("temporal"), "weights": weights,
                "architecture": {key: payload["config"][key] for key in ARCHITECTURE_KEYS},
                "statistics": payload["normalization"]["statistics"], "data_identity": payload["data_identity"],
                "input_definition": payload["input_definition"], "training_mode": payload["config"]["training_mode"],
                "train_years": payload["config"]["train_years"],
                "provenance": encoder_source_provenance(payload, checkpoint, weights_fingerprint(weights), checkpoint_hash)}
    path = Path(path)
    if path.resolve() == Path(checkpoint).resolve():
        raise ValueError("Choose a distinct path for the frozen encoder")
    path.parent.mkdir(parents=True, exist_ok=True)
    _save_checkpoint(path, artifact)


def _write_history(destination, history):
    if not history:
        return
    path = destination / "metrics.jsonl"
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False, mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            for row in history:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _history_plots(run_dir, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, key, label in zip(axes, ("total_loss", "reconstruction_loss", "physics_loss"),
                                ("Total", "Reconstruction", "Physics")):
        for phase in ("training", "validation"):
            values = [(row["epoch"], row[phase][key]) for row in rows if phase in row and row[phase][key] is not None]
            if values:
                x, y = zip(*values)
                axis.plot(x, y, marker="o", label=phase.capitalize())
        axis.set(xlabel="Epoch", ylabel="Loss", title=label)
        if axis.lines:
            axis.legend()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _epoch_budget(config, total):
    samples = config["samples_per_epoch"]
    epochs = config["max_epochs"]
    if samples < 1 or not (type(epochs) is int and epochs > 0 or epochs == "auto" and config["training_mode"] == "full_data"):
        raise ValueError("Use a positive training budget, or auto epochs in full-data mode")
    complete = math.ceil(total / samples)
    return complete if epochs == "auto" else min(complete, epochs)


def train(name, config, *, run_name=None, resume=False, stop_after_steps=None):
    config = {**config, "contrastive": contrastive_config(config.get("contrastive"))}
    enabled = {branch: spec for branch, spec in config["contrastive"].items() if spec["enabled"]}
    if enabled and name != "temporal_physics":
        raise ValueError("Contrastive learning requires temporal_physics")
    default_name = f"{name}_{'_'.join(enabled)}_cl" if enabled else name
    experiment = default_name if run_name is None else run_name
    if Path(experiment).name != experiment or experiment in ("", ".", "..", "prepared"):
        raise ValueError("Use a single experiment directory name")
    destination = Path(config["output_root"]) / config["training_mode"] / experiment
    last = destination / "last.pt"
    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = [signal.signal(number, request_stop) for number in signals]
    try:
        with directory_lock(destination, ".train.lock"), open_environment(config) as environment:
            check_run_directory(destination, last if resume else None)
            return _train(name, config, environment, destination, last if resume else None, stop_after_steps,
                          lambda: stopped, enabled)
    finally:
        for number, handler in zip(signals, previous):
            signal.signal(number, handler)


def _train(name, config, environment, destination, resume, stop_after_steps, stopped, enabled):
    bounds = check_splits(config, environment)
    positive = ("batch_size", "point_micro_batch", "samples_per_epoch", "prefetch_factor", "block_shuffle_size")
    if any(config[key] < 1 for key in positive) or config["checkpoint_every_steps"] < 0:
        raise ValueError("Batch and sampling sizes must be positive. Checkpoint interval may be zero")
    research = config["training_mode"] == "research"
    patience = config["early_stopping_patience"] if research else None
    if research and (patience < 1 or config["min_delta"] < 0):
        raise ValueError("Research early stopping requires positive patience and nonnegative min_delta")
    prepared = read_prepared(config, environment)
    inventory = Inventory(environment, prepared["daily_bits"].numpy().view(np.uint64))
    plan = CoveragePlan(inventory, bounds, config["seed"])
    epochs = _epoch_budget(config, plan.total)
    if epochs < 1:
        raise ValueError("The training population is empty")
    validation, validation_details = fixed_validation(config, inventory)
    normalization_sha = hashlib.sha256((prepare_path(config) / "normalization.pt").read_bytes()).hexdigest()
    normalization = {key: value for key, value in prepared.items() if key != "daily_bits"}
    metadata = dict(version=CHECKPOINT_VERSION, name=name, config=config, data_identity=prepared["data_identity"],
                    normalization=normalization, normalization_sha256=normalization_sha, validation=validation_details,
                    input_definition={"features": environment.features, "units": environment.units,
                                      "continuous_fill": 0, "categorical_missing_index": 0,
                                      "time_valid": "right padding only", "query_offsets": "zero-based, end exclusive",
                                      "annual_visibility": environment._open().annual_visibility})
    device = training_device(config)
    model, optimizer = init_model(name, config, prepared, device)
    log = TrainingLog(destination)
    state = {"epoch": 0, "epoch_offset": 0, "committed": 0, "optimizer_steps": 0, "year_counts": [0] * plan.width,
             "epoch_location_days": 0,
             "best_loss": None, "best_epoch": None, "stale_epochs": 0, "history": [], "metrics": None,
             "training_seconds": 0., "finished": False}
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if any(saved[key] != metadata[key] for key in ("version", "name", "data_identity", "normalization_sha256", "validation")):
            raise ValueError("Checkpoint model, input, normalization or validation identity has changed")
        if config["contrastive"] != contrastive_config(saved["config"].get("contrastive")):
            raise ValueError("Resume requires the same contrastive settings")
        performance_keys = {"device", "workers", "prefetch_factor", "chunk_cache_mib", "checkpoint_every_steps",
                            "contrastive"}
        if any(config.get(key) != saved["config"].get(key) for key in set(config) | set(saved["config"]) if key not in performance_keys):
            raise ValueError("Resume requires the same model, optimizer, sampler and stopping settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"], device)
        state = saved["state"]
        _write_history(destination, state["history"])
    contrastive = ContrastiveObjective(enabled, environment) if enabled else None

    def save(name="last.pt"):
        _save_checkpoint(destination / name, {**metadata, "state": state, "model": model.state_dict(),
                                              "optimizer": optimizer.state_dict(), "rng": rng_state(device)})

    if resume and state["best_epoch"] == state["epoch"] and state["epoch_offset"] == 0:
        # The last checkpoint is committed before its corresponding best copy.
        save("best.pt")
    log.summary(f"{name} on {device} in {config['training_mode']} mode. "
                f"{plan.total:,} eligible training sequences, {epochs} epochs, "
                f"{len(validation) if validation is not None else 0:,} fixed validation sequences, "
                f"{state['committed']:,} committed training sequences")
    samples_per_epoch = config["samples_per_epoch"]
    days_in_year = np.diff(environment._year_edges)
    validation_days = (int(np.bincount(validation % inventory.width, minlength=len(days_in_year)) @ days_in_year)
                       if validation is not None else 0)
    checkpoint_interval = config["checkpoint_every_steps"]
    while state["epoch"] < epochs and not state["finished"]:
        epoch = state["epoch"] + 1
        start = (epoch - 1) * samples_per_epoch
        epoch_length = min(samples_per_epoch, plan.total - start)
        epoch_offset = state["epoch_offset"]
        steps_at_start = state["history"][-1]["optimizer_steps_total"] if state["history"] else 0
        metrics = PassMetrics(model, device, config["embedding_dim"], state["metrics"], contrastive=enabled)
        model.train()
        if epoch_offset < epoch_length:
            started = perf_counter()
            members = plan.epoch_members(start, epoch_length, epoch - 1, config["block_shuffle_size"])
            members = members[epoch_offset:]
            loader = annual_loader(environment, members, config, physics=model.physics, queries=model.temporal,
                                   pin_memory=device.type == "cuda")
            iterator = iter(loader)
            for batch in iterator:
                begin = state["epoch_offset"] - epoch_offset
                size = len(batch["soil_id"])
                process_batch(model, batch, metrics, config, device, optimizer=optimizer, contrastive=contrastive)
                years = members[begin:begin + size] % inventory.width - bounds[0]
                counts = np.bincount(years, minlength=plan.width)
                state["year_counts"] = (np.asarray(state["year_counts"]) + counts).tolist()
                state["epoch_location_days"] += int(counts @ days_in_year[bounds[0]:bounds[1]])
                state["epoch_offset"] += size
                state["committed"] += size
                state["optimizer_steps"] += 1
                state["metrics"] = metrics.state
                log.progress("training", epoch, epochs, math.ceil(state["epoch_offset"] / config["batch_size"]),
                             math.ceil(epoch_length / config["batch_size"]))
                pause = stopped() or stop_after_steps is not None and state["optimizer_steps"] >= stop_after_steps
                if pause or checkpoint_interval and state["optimizer_steps"] % checkpoint_interval == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        metrics.collect_contrastive_time()
                    state["training_seconds"] += perf_counter() - started
                    save()
                    log.summary(f"Checkpoint at epoch {epoch}/{epochs}, step {state['optimizer_steps']:,}, "
                                f"{state['committed']:,} committed sequences")
                    started = perf_counter()
                if pause:
                    return destination
            del iterator, loader
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                metrics.collect_contrastive_time()
            state["training_seconds"] += perf_counter() - started
            save()
        if stopped():
            return destination

        training = metrics.report()
        del metrics
        elapsed = state["training_seconds"]
        training.update(sequences=epoch_length, location_days=state["epoch_location_days"], seconds=elapsed,
                        sequences_per_s=epoch_length / max(elapsed, 1e-9),
                        location_days_per_s=state["epoch_location_days"] / max(elapsed, 1e-9))
        row = {"epoch": epoch, "training": training, "optimizer_steps": state["optimizer_steps"] - steps_at_start,
               "optimizer_steps_total": state["optimizer_steps"], "unique_location_years": state["committed"],
               "duplicate_members": 0, "member_coverage": state["committed"] / plan.total,
               "spatial_coverage": min(state["committed"], len(plan.rows)) / len(plan.rows),
               "time_coverage": sum(count > 0 for count in state["year_counts"]) / sum(count > 0 for count in plan.by_year),
               "year_coverage": {str(environment.years[bounds[0] + i]): {"visited": count, "eligible": eligible}
                                 for i, (count, eligible) in enumerate(zip(state["year_counts"], plan.by_year))}}
        improved = False
        if validation is not None:
            model.eval()
            metrics = PassMetrics(model, device, config["embedding_dim"], contrastive=enabled)
            started = perf_counter()
            loader = annual_loader(environment, validation, config, physics=model.physics, queries=model.temporal,
                                   pin_memory=device.type == "cuda", batch_size=config.get("validation_batch_size"))
            with torch.no_grad():
                for index, batch in enumerate(loader, 1):
                    if stopped():
                        return destination
                    process_batch(model, batch, metrics, config, device, contrastive=contrastive)
                    log.progress("validation", epoch, epochs, index, len(loader))
            del loader
            val = metrics.report()
            elapsed = perf_counter() - started
            val.update(sequences=len(validation), location_days=validation_days, seconds=elapsed,
                       sequences_per_s=len(validation) / elapsed, location_days_per_s=validation_days / elapsed)
            row["validation"] = val
            score = val["total_loss" if model.physics else "reconstruction_loss"]
            improved = state["best_loss"] is None or score < state["best_loss"] - config["min_delta"]
            if improved:
                state.update(best_loss=score, best_epoch=epoch, stale_epochs=0)
            else:
                state["stale_epochs"] += 1
        row["seconds"] = training["seconds"] + row.get("validation", {}).get("seconds", 0.)
        state["history"].append(row)
        early = research and state["stale_epochs"] >= patience
        state.update(epoch=epoch, epoch_offset=0, epoch_location_days=0, metrics=None, training_seconds=0.,
                     finished=epoch == epochs or early)
        save()
        if improved:
            save("best.pt")
        _write_history(destination, state["history"])
        val_summary = f", validation loss {row['validation']['total_loss']:.6f}" if "validation" in row else ""
        log.summary(f"Epoch {epoch}/{epochs}, {epoch_length:,} sequences, training loss {training['total_loss']:.6f}"
                    f"{val_summary}, {row['seconds']:.1f}s")

    if state["finished"]:
        export_encoder(destination / "last.pt", destination / "encoder_last.pt")
        if research:
            export_encoder(destination / "best.pt", destination / "encoder_best.pt")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Run or resume environmental-only training")
    add_data_arguments(training)
    training.add_argument("--model", required=True, choices=MODEL_NAMES)
    training.add_argument("--run-name")
    training.add_argument("--device")
    training.add_argument("--precision", choices=("bf16", "fp32"))
    training.add_argument("--contrastive", choices=("off", "global", "global-local"),
                          help="Override contrastive branch switches for the temporal physics model")
    training.add_argument("--epochs", dest="max_epochs", type=int)
    training.add_argument("--samples-per-epoch", type=int)
    training.add_argument("--point-micro-batch", type=int)
    training.add_argument("--validation-batch-size", type=int)
    training.add_argument("--checkpoint-every-steps", type=int)
    training.add_argument("--resume", action="store_true", help="Restore the last committed checkpoint of this run")
    training.add_argument("--stop-after-steps", type=int, help="Pause after this cumulative optimizer step")
    exports = commands.add_parser("export", help="Export a frozen point or temporal encoder")
    exports.add_argument("--checkpoint", required=True)
    exports.add_argument("--output", required=True)
    plots = commands.add_parser("plot", help="Render loss curves from completed epochs")
    plots.add_argument("--run-dir", required=True)
    plots.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "export":
        export_encoder(args.checkpoint, args.output)
    elif args.command == "plot":
        _history_plots(args.run_dir, args.output)
    else:
        config = configured(args)
        keys = ("device", "precision", "max_epochs", "samples_per_epoch", "point_micro_batch",
                "validation_batch_size", "checkpoint_every_steps")
        config.update({key: getattr(args, key) for key in keys if getattr(args, key) is not None})
        if args.contrastive is not None:
            options = contrastive_config(config.get("contrastive"))
            options["global"]["enabled"] = args.contrastive != "off"
            options["local"]["enabled"] = args.contrastive == "global-local"
            config["contrastive"] = options
        train(args.model, config, run_name=args.run_name, resume=args.resume, stop_after_steps=args.stop_after_steps)


if __name__ == "__main__":
    main()
