"""Benchmark complete AE training and validation batches on the Task 1 NetCDF file."""

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from threading import Thread
from time import perf_counter

import numpy as np
import torch

from preprocessing.environment_benchmark import _process_usage, evict_client_pages, nfs_read_bytes
from preprocessing.global_environment import atomic_json
from .global_ae import MODEL_NAMES
from .global_ae_data import (CoveragePlan, Inventory, VALIDATION_MODES, add_data_arguments, annual_loader,
                             check_splits, configured, fixed_validation, open_environment, read_prepared)
from .training import load_config
from .train_global_ae import PassMetrics, device_batch, init_model, process_batch, training_device


class GPUUtilization:
    def __init__(self, device):
        self.device = device
        self.samples = []
        self.process = None

    def __enter__(self):
        if self.device.type == "cuda" and shutil.which("nvidia-smi"):
            gpu = torch.cuda.get_device_properties(self.device)
            identifier = (f"{gpu.pci_domain_id:08x}:{gpu.pci_bus_id:02x}:{gpu.pci_device_id:02x}.0"
                          if hasattr(gpu, "pci_bus_id") else str(self.device.index))
            self.process = subprocess.Popen(["nvidia-smi", "-i", identifier, "--query-gpu=utilization.gpu",
                                             "--format=csv,noheader,nounits", "--loop-ms=200"],
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            self.reader = Thread(target=self._read, daemon=True)
            self.reader.start()
        return self

    def _read(self):
        for line in self.process.stdout:
            if line.strip().isdigit():
                self.samples.append((perf_counter(), int(line)))

    def __exit__(self, *_):
        if self.process is not None:
            self.process.terminate()
            self.process.wait()
            self.reader.join()

    def between(self, begin, end):
        values = [value for timestamp, value in self.samples if begin <= timestamp <= end]
        return {"gpu_utilization_mean_pct": float(np.mean(values)) if values else None,
                "gpu_utilization_max_pct": max(values) if values else None, "gpu_utilization_samples": len(values)}


def benchmark_panel(members, size, windows, seed):
    """Keep file-local batches from evenly separated windows in the actual plan."""
    if len(members) <= size * windows:
        return members
    edges = np.linspace(0, len(members) // size, windows + 1, dtype=np.int64)
    starts = np.random.default_rng(seed).integers(edges[:-1], edges[1:]) * size
    return np.concatenate([members[start:start + size] for start in starts])


def _measure(loader, environment, model, optimizer, options, device, telemetry, *, evict):
    cuda = device.type == "cuda"
    if evict:
        evict_client_pages(environment.path)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    pids = [os.getpid()]
    if loader.num_workers and loader._iterator is not None:
        pids.extend(worker.pid for worker in loader._iterator._workers)
    before_cpu, rss = _process_usage(pids)
    read_before = nfs_read_bytes(environment.path.resolve())
    metrics = PassMetrics(model, device, options["embedding_dim"])
    samples = location_days = batches = read_bytes = read_calls = 0
    first_batch = None
    data_wait = host_transfer = host_compute = 0.
    timings = []
    started = perf_counter()
    last = started
    iterator = iter(loader)
    if loader.num_workers and len(pids) == 1:
        pids.extend(worker.pid for worker in iterator._workers)
    with torch.set_grad_enabled(optimizer is not None):
        for batch in iterator:
            arrived = perf_counter()
            if first_batch is None:
                first_batch = arrived - started
            data_wait += arrived - last
            size = len(batch["soil_id"])
            samples += size
            location_days += int(np.count_nonzero(batch["time_valid"].numpy()))
            batches += 1
            read_bytes += int(batch["read_bytes"])
            read_calls += int(batch["read_calls"])
            if cuda:
                transfer, compute, done = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                transfer.record()
            before = perf_counter()
            raw = device_batch(batch, device)
            host_transfer += perf_counter() - before
            if cuda:
                compute.record()
            before = perf_counter()
            process_batch(model, raw, metrics, options, device, optimizer=optimizer, transferred=True)
            host_compute += perf_counter() - before
            if cuda:
                done.record()
                timings.append((transfer, compute, done))
            rss = max(rss, _process_usage(pids)[1])
            last = perf_counter()
    if cuda:
        torch.cuda.synchronize(device)
    ended = perf_counter()
    report = metrics.report()
    if not math.isfinite(report["total_loss"]):
        raise FloatingPointError("Nonfinite loss in the benchmark")
    elapsed = ended - started
    after_cpu, after_rss = _process_usage(pids)
    _, pss = _process_usage(pids, pss=True)
    read_after = nfs_read_bytes(environment.path.resolve())
    nfs = None if read_before is None or read_after is None else max(read_after - read_before, 0)
    return {"seconds": elapsed, "sequences": samples, "location_days": location_days, "loader_batches": batches,
            "optimizer_steps": batches if optimizer is not None else 0, "sequences_per_s": samples / elapsed,
            "location_days_per_s": location_days / elapsed, "first_batch_seconds": first_batch,
            "data_wait_seconds": data_wait, "host_transfer_seconds": host_transfer, "host_compute_seconds": host_compute,
            "gpu_transfer_seconds": sum(a.elapsed_time(b) for a, b, _ in timings) / 1000 if cuda else None,
            "gpu_compute_seconds": sum(b.elapsed_time(c) for _, b, c in timings) / 1000 if cuda else None,
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None,
            "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None,
            "rss_mib_peak_sum": max(rss, after_rss) / 1024, "pss_mib_end_sum": pss / 1024,
            "cpu_percent_of_one_core": (after_cpu - before_cpu) / elapsed * 100,
            "payload_mb_per_s": read_bytes / elapsed / 1e6, "netcdf_read_calls": read_calls,
            "nfs_read_mb_per_s": nfs / elapsed / 1e6 if nfs is not None else None, "nfs_read_bytes": nfs,
            "total_loss": report["total_loss"], **telemetry.between(started, ended)}


def trial(name, members, config, prepared, environment, device, telemetry, *, training, drop_cache):
    phase = "training" if training else "validation"
    batch_size = config["batch_size"]
    result = {"model": name, "phase": phase, "mode": config["training_mode"],
              "loader_batch_size": batch_size, "workers": config["workers"],
              "point_micro_batch": config["point_micro_batch"] if name.startswith("point") else None,
              "effective_optimizer_sequences": batch_size if training else None}
    if cuda := device.type == "cuda":
        torch.cuda.empty_cache()
    model, optimizer = init_model(name, config, prepared, device)
    model.train(training)
    loader = annual_loader(environment, members, config, physics=model.physics, queries=model.temporal,
                           profile=True, pin_memory=cuda, persistent=True)
    try:
        for phase_cache in ("first", "warm"):
            measured = _measure(loader, environment, model, optimizer if training else None, config, device, telemetry,
                                evict=phase_cache == "first" and drop_cache)
            step_counts = measured["optimizer_steps"]
            measured["mean_effective_optimizer_days"] = measured["location_days"] / step_counts if step_counts else None
            measured["mean_effective_optimizer_sequences"] = measured["sequences"] / step_counts if step_counts else None
            result[phase_cache] = measured
    except torch.cuda.OutOfMemoryError as error:
        result["oom"] = str(error).splitlines()[0]
    finally:
        del loader, optimizer, model
        environment.close()
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return result


def recommend(rows, models, memory):
    candidates = defaultdict(dict)
    for row in rows:
        if "oom" not in row and "first" in row and (memory is None or row["first"]["gpu_peak_reserved_mib"] < memory * .9):
            candidates[(row["loader_batch_size"], row["point_micro_batch"])][row["model"]] = row["first"]["sequences_per_s"]
    common = {pair: rates for pair, rates in candidates.items() if all(model in rates for model in models)}
    if not common:
        raise RuntimeError(f"No common benchmark configuration completed for {models}")
    best_individual = {model: max(rates[model] for rates in common.values()) for model in models}
    score = {pair: min(rates[model] / best_individual[model] for model in models) for pair, rates in common.items()}
    best = max(score.values())
    near_best = [pair for pair, rate in score.items() if rate >= .90 * best]
    within_target = [pair for pair in near_best if pair[0] >= 1024]
    return min(within_target or near_best, key=lambda pair: (pair[0], -score[pair]))


def _log_trial(row, label):
    info = f"{label} {row['model']} batch {row['loader_batch_size']} micro {row['point_micro_batch']}"
    if "oom" in row:
        print(f"{info} CUDA out of memory", flush=True)
        return
    first, warm = row["first"], row["warm"]
    print(f"{info} {first['sequences_per_s']:,.0f}/{warm['sequences_per_s']:,.0f} sequences/s "
          f"first/warm, {first['seconds']:.2f}/{warm['seconds']:.2f}s", flush=True)


def benchmark(config, full_config, args):
    device = training_device(config)
    memory = torch.cuda.get_device_properties(device).total_memory / 2**20 if device.type == "cuda" else None
    report = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
              "torch": str(torch.__version__), "precision": config["precision"], "device_memory_mib": memory,
              "window_sequences": args.window_sequences, "windows": args.windows, "workers": config["workers"],
              "prefetch_factor": config["prefetch_factor"], "shuffle_block_size": config["block_shuffle_size"],
              "client_eviction_requested": not args.keep_client_cache, "training": [], "validation": [],
              "full_data": [], "selected": {}, "estimates": {}}

    def record(group, row, label):
        report[group].append(row)
        _log_trial(row, label)
        if args.output:
            atomic_json(Path(args.output), report)

    with GPUUtilization(device) as telemetry, open_environment(config) as environment:
        prepared = read_prepared(config, environment)
        inventory = Inventory(environment, prepared["daily_bits"].numpy().view(np.uint64))
        plan = CoveragePlan(inventory, check_splits(config, environment), config["seed"])
        epoch_size = min(plan.total, config["samples_per_epoch"])
        members = benchmark_panel(plan.epoch_members(0, epoch_size, 0, config["block_shuffle_size"]),
                                  args.window_sequences, args.windows, config["seed"])
        report.update(data_identity=prepared["data_identity"], research_members=plan.total)
        for name in MODEL_NAMES:
            for batch in args.batch_sizes:
                variant = {**config, "batch_size": batch}
                row = trial(name, members, variant, prepared, environment, device, telemetry, training=True,
                            drop_cache=not args.keep_client_cache)
                record("training", row, "Research training")

        point = MODEL_NAMES[:2]
        point_batch, base_micro = recommend(report["training"], point, memory)
        for name in point:
            for micro in args.point_micro_batches:
                if micro == base_micro:
                    continue
                variant = {**config, "batch_size": point_batch, "point_micro_batch": micro}
                row = trial(name, members, variant, prepared, environment, device, telemetry, training=True,
                            drop_cache=not args.keep_client_cache)
                record("training", row, "Point micro-batch")

        for models in (point, MODEL_NAMES[2:]):
            batch, micro = recommend(report["training"], models, memory)
            for name in models:
                report["selected"][name] = {"batch_size": batch, "point_micro_batch": micro or config["point_micro_batch"]}
        for mode in VALIDATION_MODES:
            validation, manifest = fixed_validation({**config, "validation": {"mode": mode}}, inventory)
            validation_panel = benchmark_panel(validation, args.window_sequences, args.windows, config["seed"])
            for name in MODEL_NAMES:
                variant = {**config, **report["selected"][name]}
                row = trial(name, validation_panel, variant, prepared, environment, device, telemetry, training=False,
                            drop_cache=not args.keep_client_cache)
                row["manifest"] = manifest
                record("validation", row, mode)

    with GPUUtilization(device) as telemetry, open_environment(full_config) as environment:
        prepared = read_prepared(full_config, environment)
        inventory = Inventory(environment, prepared["daily_bits"].numpy().view(np.uint64))
        plan = CoveragePlan(inventory, check_splits(full_config, environment), full_config["seed"])
        epoch_size = min(plan.total, full_config["samples_per_epoch"])
        members = benchmark_panel(plan.epoch_members(0, epoch_size, 0, full_config["block_shuffle_size"]),
                                  args.window_sequences, args.windows, full_config["seed"])
        report["full_members"] = plan.total
        for name in MODEL_NAMES:
            variant = {**full_config, **report["selected"][name]}
            row = trial(name, members, variant, prepared, environment, device, telemetry, training=True,
                        drop_cache=not args.keep_client_cache)
            record("full_data", row, "Full-data training")

    for name, settings in report["selected"].items():
        selected = next(row for row in report["training"] if row["model"] == name
                        and row["loader_batch_size"] == settings["batch_size"]
                        and (row["point_micro_batch"] is None or row["point_micro_batch"] == settings["point_micro_batch"]))
        full = next(row for row in report["full_data"] if row["model"] == name)
        phases = {}
        for cache in ("first", "warm"):
            train_s = config["samples_per_epoch"] / selected[cache]["sequences_per_s"]
            modes = {}
            for val in report["validation"]:
                if val["model"] == name:
                    manifest = val["manifest"]
                    seconds = manifest["count"] / val[cache]["sequences_per_s"]
                    modes[manifest["mode"]] = {"seconds": seconds, "fraction_of_training_epoch": seconds / train_s}
            phases[cache] = {"training_epoch_seconds": train_s, "validation": modes,
                             "research_hours_with_soil_validation": {str(epochs): epochs * (
                                 train_s + modes["soil_coverage"]["seconds"]) / 3600 for epochs in (10, 20, 50, 100)},
                             "full_data_hours": plan.total / full[cache]["sequences_per_s"] / 3600}
        report["estimates"][name] = {**phases, "optimizer_steps_per_training_epoch": math.ceil(
            config["samples_per_epoch"] / settings["batch_size"])}
    if args.output:
        atomic_json(Path(args.output), report)
    print(json.dumps({"selected": report["selected"], "estimates": report["estimates"]}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--full-config", default="encoding/configs/global_ae_full_data.yaml")
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[128, 512, 1024, 2048, 4096])
    parser.add_argument("--point-micro-batches", type=int, nargs="+", default=[32768, 65536, 131072])
    parser.add_argument("--window-sequences", type=int, default=4096)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--keep-client-cache", action="store_true")
    parser.add_argument("--output", help="Optional full machine-readable benchmark report")
    args = parser.parse_args()
    if min(args.window_sequences, args.windows, *args.batch_sizes, *args.point_micro_batches) < 1:
        raise ValueError("Benchmark window, batch and micro-batch sizes must be positive")
    config = configured(args)
    full = load_config(args.full_config)
    keys = ("input", "output_root", "workers", "device", "precision")
    for opts in (config, full):
        opts.update({key: getattr(args, key) for key in keys if getattr(args, key) is not None})
    if config["training_mode"] != "research" or full["training_mode"] != "full_data":
        raise ValueError("Benchmark requires separate research and full-data configs")
    benchmark(config, full, args)


if __name__ == "__main__":
    main()
