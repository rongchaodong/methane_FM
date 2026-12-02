"""Measure bounded real-data CPU, I/O, and CUDA costs before full temporal runs."""

import argparse
from contextlib import closing, contextmanager
from copy import deepcopy
from ctypes import CDLL, Structure, byref, c_uint, c_void_p
from functools import lru_cache
from itertools import islice
import json
import os
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import torch

from encoding.autoencoder import (EnvironmentalAutoencoder, QueryConditionedDecoder, ReconstructionCollator,
                                   ReconstructionLoss, ReconstructionSampler, decoder_query)
from encoding.model import build_encoder
from encoding.train_environmental_autoencoder import _loader, _stratified_queries, evaluate, make_gatherer, setup
from encoding.training import load_config, seed_everything, to_device
from moe.cache import _write_json
from moe.data import ADAPTERS

from .features import EXPERIMENTS
from .manifests import partitions
from .raw_ablation import RAW_ABLATIONS
from .train import CONFIG_PATH, NativeBenchmarkPanel, RegressionMetrics, RegressionRun, _memory, make_loader, panel_samples


def _rss_bytes():
    pid = os.getpid()
    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    total = 0
    for handle in [pid, *children]:
        try:
            with Path(f"/proc/{handle}/status").open() as file:
                for line in file:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) * 1024
                        break
        except (FileNotFoundError, ProcessLookupError):
            pass
    return total


class Utilization(Structure):
    _fields_ = [("gpu", c_uint), ("memory", c_uint)]


@lru_cache
def _gpu_monitor(device):
    if device.type != "cuda":
        return None
    try:
        nvml = CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    handle = c_void_p()
    index = torch.cuda._get_nvml_device_index(device)
    if nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByIndex_v2(c_uint(index), byref(handle)):
        return None

    def usage():
        result = Utilization()
        if nvml.nvmlDeviceGetUtilizationRates(handle, byref(result)) == 0:
            return result.gpu
        return None

    return usage


@contextmanager
def measure(device):
    stop = Event()
    readings, rss = [], []
    gpu = _gpu_monitor(device)

    def poll():
        while not stop.is_set():
            rss.append(_rss_bytes())
            if gpu and (value := gpu()) is not None:
                readings.append(value)
            stop.wait(.25)

    thread = Thread(target=poll, daemon=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    thread.start()
    record = {}
    try:
        yield record
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record.update(seconds=perf_counter() - started, **_memory(device))
        rss.append(_rss_bytes())
        stop.set()
        thread.join()
        record.update(peak_rss_sum_bytes=max(rss), utilization_samples=len(readings),
                      gpu_utilization_mean=float(np.mean(readings)) if readings else None,
                      gpu_utilization_peak=max(readings) if readings else None)


def _stream(run, loader, optimizer=None, limit=None, *, score=True):
    metrics = RegressionMetrics(run.device, run.stats) if score else None
    count = batches = 0
    sizes, gpu_intervals = [], []
    run.model.train(optimizer is not None)
    with measure(run.device) as timing, torch.set_grad_enabled(optimizer is not None):
        for batch in islice(loader, limit):
            batch = to_device(batch, run.device, non_blocking=loader.pin_memory)
            if run.device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
            run.step(batch, metrics, optimizer)
            if run.device.type == "cuda":
                end.record()
                gpu_intervals.append((start, end))
            samples = len(batch["target"])
            count += samples
            batches += 1
            sizes.append(samples)
    compute = sum(a.elapsed_time(b) for a, b in gpu_intervals) / 1000 if gpu_intervals else None
    return {**timing, "samples": count, "batches": batches, "max_physical_batch": max(sizes, default=0),
            "optimizer_updates": batches if optimizer is not None else 0,
            "samples_per_second": count / timing["seconds"],
            "gpu_compute_seconds": compute, "gpu_compute_samples_per_second": count / compute if compute else None,
            **({"normalized_mse": metrics.report()["loss"]} if metrics is not None else {})}


def _optimizer(run):
    return torch.optim.AdamW(run.model.parameters(), lr=run.options["learning_rate"],
                             weight_decay=run.options.get("weight_decay", .01))


def _cached_preloaded(run, parts, size, steps):
    segment = parts[0][0]
    members = segment if isinstance(segment, list) else segment.cache_batch(list(range(len(segment))))
    with closing(run.collator()) as collator:
        batch = to_device(collator(members), run.device)
    if hasattr(segment, "close"):
        segment.close()
    indices = torch.arange(size, device=run.device) % len(batch["target"])
    repeated = {key: value[indices] for key, value in batch.items()}
    optimizer = _optimizer(run)
    metrics = RegressionMetrics(run.device, run.stats)
    run.model.train()
    run.step(repeated, None, optimizer)
    with measure(run.device) as record:
        for _ in range(steps):
            run.step(repeated, metrics, optimizer)
    return {**record, "batches": steps, "max_physical_batch": size, "distinct_real_rows": len(batch["target"]),
            "optimizer_updates": steps, "samples_per_second": size * steps / record["seconds"],
            "normalized_mse": metrics.report()["loss"]}


def _scenarios(batch_sizes, workers, reference_size):
    return [(size, workers[0]) for size in batch_sizes] + [(reference_size, worker) for worker in workers[1:]]


def _case(args, base, experiment, product, output):
    config = deepcopy(base)
    if experiment in RAW_ABLATIONS:
        config.update(scope="formal", output_dir=str(output / "runs"))
        config.pop("smoke_rows_per_role", None)
    else:
        config.update(scope="smoke", output_dir=str(output / "runs"), cache_dir=str(output / "features"),
                      random_encoder_dir=str(output / "random"), smoke_rows_per_role=args.rows)
    if args.autoencoder_export:
        config["autoencoder_export"] = str(args.autoencoder_export)
    if torch.device(args.device).type == "cpu":
        config["training"].update(mixed_precision="fp32", pin_memory=False)
    config["cache"]["cache_export"]["num_workers"] = args.cache_workers
    config["frozen"]["features"] = "cached"
    run = RegressionRun(config, experiment, product, device=args.device)
    formal = dict(zip(("train", "validation", "testing"), partitions(config["manifest_dir"], run.manifest, product)))
    source_stats = run.manifest["products"][product]["training_normalization"]
    run.stats = source_stats
    initial = {name: value.clone() for name, value in run.model.state_dict().items()}
    result = {"experiment": experiment, "product": product, "panel_counts": run.counts, "precision": run.precision,
              "device": str(run.device), "learning_rate": run.options["learning_rate"],
              "formal_counts": {role: sum(map(len, part[0])) for role, part in formal.items()},
              "manifest_sha256": run.manifest["content_sha256"], "parameters": run.parameters,
              "feature_cache": None, "training": []}
    if run.raw_cache is not None:
        result["feature_cache"] = {"existing_raw_cache_path": str(run.raw_cache.path),
                                   "identity_sha256": run.raw_cache.identity,
                                   "storage_precision": run.cache_config["cache_dtype"]}
    elif experiment != "end_to_end":
        fresh = not (Path(run.cache_config["cache_path"]) / "metadata.json").exists()
        with measure(run.device) as cache_time:
            generated = run.cache(("train", "validation", "testing"))
        keys = sum(shard["keys"] for shard in generated["shards"].values())
        written = sum(part["encoded"] for part in generated["splits"].values())
        files = sum(path.stat().st_size for path in Path(generated["cache_path"]).glob("*.sqlite3"))
        unique = sum(len({row["query"] for row in part[0][0]}) if isinstance(part[0][0], list) else len(part[0][0])
                     for part in formal.values())
        result["feature_cache"] = {**cache_time, "fresh_build": fresh, "export": run.cache_config["cache_export"],
                                   "storage_precision": run.cache_config["cache_dtype"],
                                   "encoded_or_previously_complete": written,
                                   "keys": keys, "bytes": files,
                                   "scanned_labels": sum(run.counts.values()), "scanned_labels_per_second": sum(run.counts.values()) / cache_time["seconds"],
                                   "estimated_full_bytes": round(files / max(keys, 1) * unique),
                                   "estimated_full_seconds": (cache_time["seconds"] * sum(result["formal_counts"].values())
                                                              / sum(run.counts.values())) if fresh else None}
    for role, part in formal.items():
        segment = part[0][0]
        if hasattr(segment, "shard_lengths"):
            panel = NativeBenchmarkPanel(segment, min(args.rows, run.counts[role]))
            run.parts[role] = ([panel], run.parts[role][1])
        elif experiment in RAW_ABLATIONS:
            run.parts[role] = ([panel_samples(segment, args.rows)], run.parts[role][1])
    result["panel_counts"] = {role: sum(map(len, part[0])) for role, part in run.parts.items()}
    batches = args.encoder_batches if experiment == "end_to_end" else args.frozen_batches
    reference = args.reference_encoder if experiment == "end_to_end" else args.reference_frozen
    limited = set()
    for size, workers in _scenarios(batches, args.workers, reference):
        if workers in limited:
            continue
        seed_everything(run.seed)
        run.model.load_state_dict(initial)
        run.model.zero_grad(set_to_none=True)
        optimizer = _optimizer(run)
        if run.device.type == "cuda":
            torch.cuda.empty_cache()
        result_row = {"batch_size": size, "num_workers": workers}
        options = {**run.options, "persistent_workers": True}
        try:
            with closing(run.collator()) as collator:
                loader = make_loader(run.parts["train"], collator, size, workers, run.seed, shuffle=True, options=options)
                first = _stream(run, loader, optimizer, args.train_steps)
                repeated = _stream(run, loader, optimizer, args.train_steps) if args.warm else None
                loader.dataset.close()
                del loader
            with closing(run.collator()) as collator:
                val_loader = run.loader("validation", collator, size=min(run.options["validation_batch_size"], args.validation_rows or run.counts["validation"]),
                                        workers=workers)
                validation = _stream(run, val_loader, limit=args.validation_steps)
                val_loader.dataset.close()
            result_row.update(first_pass=first, warm_readers=repeated, validation=validation)
            if args.preloaded_steps and experiment != "end_to_end" and workers == args.workers[0]:
                run.model.load_state_dict(initial)
                result_row["preloaded"] = _cached_preloaded(run, run.parts["train"], size, args.preloaded_steps)
            formal_segment = formal["train"][0][0]
            lengths = getattr(formal_segment, "shard_lengths", [len(formal_segment)])
            result_row["full_epoch_optimizer_updates"] = sum((n + size - 1) // size for n in lengths)
            result_row["full_epoch_seconds_estimate"] = result["formal_counts"]["train"] / first["samples_per_second"]
            print(f"{experiment} {product} batch={size} workers={workers} "
                  f"{first['samples_per_second']:.1f} samples/s ({first['samples']} labels)", flush=True)
        except torch.OutOfMemoryError:
            result_row.update(status="cuda_out_of_memory", **_memory(run.device))
            limited.add(workers)
            print(f"{experiment} {product} batch={size} workers={workers} exceeded CUDA memory", flush=True)
        result["training"].append(result_row)
        if workers in limited:
            torch.cuda.empty_cache()
        _write_json(output / f"{experiment}-{product}.json", result)
    result["evaluation"] = {}
    for role in ("validation", "testing"):
        result["evaluation"][role] = rows = []
        eval_sizes = args.eval_encoder_batches if experiment == "end_to_end" else args.eval_frozen_batches
        for size in eval_sizes:
            with closing(run.collator()) as collator:
                loader = run.loader(role, collator, size=size, workers=args.workers[0])
                try:
                    timing = _stream(run, loader, limit=args.eval_steps, score=False)
                except torch.OutOfMemoryError:
                    rows.append({"batch_size": size, "status": "cuda_out_of_memory", **_memory(run.device)})
                    break
                finally:
                    loader.dataset.close()
                rows.append({"batch_size": size, "full_split_seconds_estimate": result["formal_counts"][role] / timing["samples_per_second"],
                             **timing})
    _write_json(output / f"{experiment}-{product}.json", result)
    return result


def _autoencoder(args, config, output):
    device = torch.device(args.device)
    torch.set_num_threads(config["training"].get("cpu_threads", 2))
    seed_everything(config["training"]["training_seed"])
    environment, registry, plan, validation_batches, validation_hash = setup(config)
    normal = {d.name: {"mean": d.mean, "std": d.std} for d in registry.drivers.values()}
    criterion = ReconstructionLoss(registry, normal, config["loss_weights"]).to(device)
    context_groups = []
    collator = ReconstructionCollator(registry)
    with measure(device) as source, closing(make_gatherer(registry, environment["sampling"], config["training"])) as gatherer:
        for _, queries in _stratified_queries(plan.epoch(0)[0], args.queries_per_stratum, config["targets"]["seed"]):
            contexts = gatherer.gather_sequences(queries)
            context_groups.append((contexts, collator.environment.collate_contexts(contexts)))
    n = sum(len(contexts) for contexts, _ in context_groups)
    results = {"device": str(device), "samples": n, "first_native_reader_seconds": source["seconds"], "budgets": [],
               "fixed_validation_sha256": validation_hash}
    for static, dynamic, change in ((2, 1, 1), (4, 2, 1), (8, 4, 2)):
        seed_everything(config["training"]["training_seed"])
        sampler = ReconstructionSampler(registry, static_per_variable=static, dynamic_per_band=dynamic,
                                        change_pairs_per_band=change, seed=config["targets"]["seed"])
        model = EnvironmentalAutoencoder(build_encoder(registry, environment["model"]), config["decoder_hidden_dim"]).to(device)
        control = QueryConditionedDecoder(registry, hidden_dim=config["decoder_hidden_dim"]).to(device)
        optimizer = torch.optim.AdamW([*model.parameters(), *control.parameters()], lr=config["training"]["learning_rate"])
        count_targets, count_pairs = 0, 0
        def update(contexts, context_inputs, epoch):
            targets = collator.collate_targets([sampler.sample(context, epoch) for context in contexts])
            counts = len(targets["value"]), len(targets["pairs"])
            targets = to_device(targets, device)
            context = to_device(context_inputs, device)
            request = decoder_query(targets)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config["training"]["mixed_precision"] == "bf16"):
                z, prediction = model(context, request)
                metadata = control(torch.zeros_like(z), **request)
            (criterion(prediction, targets) + criterion(metadata, targets)).backward()
            optimizer.step()
            return counts

        update(*context_groups[0], 0)
        with measure(device) as timing:
            for epoch in range(1, args.repeats + 1):
                for contexts, context_inputs in context_groups:
                    targets, pairs = update(contexts, context_inputs, epoch)
                    count_targets += targets
                    count_pairs += pairs
        rate = n * args.repeats / timing["seconds"]
        results["budgets"].append({"static_per_variable": static, "dynamic_per_band": dynamic, "change_pairs_per_band": change,
                                   "decoder_rows": count_targets, "change_pairs": count_pairs, "passes": args.repeats,
                                   "retained_native_context_samples_per_second": rate, **timing})
        print(f"AE targets {static}/{dynamic}/{change}: {count_targets} rows, {rate:.1f} queries/s", flush=True)
    _write_json(output / "autoencoder-targets.json", results)
    if args.reader_workers:
        _autoencoder_readers(args, config, output, environment, registry, plan, validation_batches, criterion, device)


def _autoencoder_readers(args, config, output, environment, registry, plan, validation, criterion, device):
    def representative(batches):
        groups = {}
        for batch in batches:
            query = batch[0]
            key = query.delta_lat, (query.end_time - query.start_time).days
            groups.setdefault(key, []).append(batch)
        return [group[len(group) // 2] for group in groups.values()]

    train_panel = representative(plan.epoch(0)[0])
    validation_panel = representative(validation)
    n_train, n_val = sum(map(len, train_panel)), sum(map(len, validation_panel))
    epochs = config["training"]["max_epochs"]
    full_train = [sum(map(len, plan.epoch(epoch)[0])) for epoch in range(epochs)]
    full_val = sum(map(len, validation))
    sampler = ReconstructionSampler(registry, **config["targets"])
    precision = config["training"]["mixed_precision"]
    seed = config["training"]["training_seed"]
    results = []
    for workers in args.reader_workers:
        seed_everything(seed)
        model = EnvironmentalAutoencoder(build_encoder(registry, environment["model"]), config["decoder_hidden_dim"]).to(device)
        control = QueryConditionedDecoder(registry, hidden_dim=config["decoder_hidden_dim"]).to(device)
        optimizer = torch.optim.AdamW([*model.parameters(), *control.parameters()], lr=config["training"]["learning_rate"])
        settings = {**config["training"], "num_workers": workers}
        gatherer, loader = _loader(train_panel, registry, environment["sampling"], sampler, settings, device, seed, 1)
        with closing(gatherer), measure(device) as training:
            for batch in loader:
                batch = to_device(batch, device, non_blocking=loader.pin_memory)
                request = decoder_query(batch["targets"])
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                    z, prediction = model(batch["context"], request)
                    metadata = control(torch.zeros_like(z), **request)
                (criterion(prediction, batch["targets"]) + criterion(metadata, batch["targets"])).backward()
                for module in (model, control):
                    torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        settings = {**config["validation"], "num_workers": workers}
        gatherer, loader = _loader(validation_panel, registry, environment["sampling"], sampler, settings, device, seed, 0)
        with closing(gatherer), measure(device) as validation_timing:
            evaluate(model, control, criterion, loader, device, precision, expected=n_val)
        train_rate, val_rate = n_train / training["seconds"], n_val / validation_timing["seconds"]
        results.append({"workers": workers, "training_count": n_train, "validation_count": n_val,
                        "training_samples_per_second": train_rate, "validation_samples_per_second": val_rate,
                        "training": training, "validation": validation_timing,
                        "estimated_train_hours": sum(full_train) / train_rate / 3600,
                        "estimated_validation_hours": epochs * full_val / val_rate / 3600})
        _write_json(output / "autoencoder-global-readers.json",
                    {"full_training_counts": full_train, "full_validation_count": full_val, "measurements": results})
        print(f"AE native workers={workers} train={train_rate:.1f} validation={val_rate:.1f} queries/s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    sub = parser.add_subparsers(dest="mode", required=True)
    baselines = sub.add_parser("temporal")
    baselines.add_argument("--products", choices=tuple(ADAPTERS), nargs="+", default=list(ADAPTERS))
    baselines.add_argument("--experiments", choices=EXPERIMENTS + RAW_ABLATIONS, nargs="+", default=list(EXPERIMENTS))
    baselines.add_argument("--autoencoder-export", type=Path)
    baselines.add_argument("--rows", type=int, default=4096)
    baselines.add_argument("--frozen-batches", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    baselines.add_argument("--encoder-batches", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    baselines.add_argument("--reference-frozen", type=int, default=1024)
    baselines.add_argument("--reference-encoder", type=int, default=32)
    baselines.add_argument("--eval-frozen-batches", type=int, nargs="+", default=[2048, 4096])
    baselines.add_argument("--eval-encoder-batches", type=int, nargs="+", default=[64])
    baselines.add_argument("--workers", type=int, nargs="+", default=[0, 4, 8])
    baselines.add_argument("--cache-workers", type=int, default=4)
    baselines.add_argument("--train-steps", type=int)
    baselines.add_argument("--validation-rows", type=int)
    baselines.add_argument("--validation-steps", type=int, default=1)
    baselines.add_argument("--eval-steps", type=int)
    baselines.add_argument("--preloaded-steps", type=int, default=20)
    baselines.add_argument("--warm", action=argparse.BooleanOptionalAction, default=True)
    ae = sub.add_parser("autoencoder")
    ae.add_argument("--queries-per-stratum", type=int, default=8)
    ae.add_argument("--repeats", type=int, default=3)
    ae.add_argument("--reader-workers", type=int, nargs="+", help="Also time actual stratified global batches")
    args = parser.parse_args(argv)
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this benchmark process")
    output = args.output / ("benchmark-smoke" if args.mode == "temporal" else "autoencoder-benchmark")
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "autoencoder":
        from encoding.train_environmental_autoencoder import CONFIG_PATH as AE_CONFIG
        _autoencoder(args, load_config(args.config or AE_CONFIG), output)
        return
    base = load_config(args.config or CONFIG_PATH)
    for product in args.products:
        for experiment in args.experiments:
            _case(args, base, experiment, product, output)


if __name__ == "__main__":
    main()
