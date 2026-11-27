"""Measure JEPA, dynamic ablations, and the sharded cache on local environmental data."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path
import resource
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import netCDF4
import numpy as np
import torch

from .dataset import EnvironmentalCollator, EnvironmentalJEPADataset
from .gather import GatheredContext
from .jepa import EnvironmentalJEPA
from .model import load_encoder
from .specs import QuerySpec
from .training import load_config, to_device


def _native_samples(product, start, end, count):
    from moe.data import GridProduct, product_inputs

    details = product_inputs({}, [product])[product]
    grid = GridProduct(product, Path(details["path"]), details["options"],
                       (datetime.fromisoformat(start), datetime.fromisoformat(end)))
    row = int(np.abs(grid.lat - 40.5).argmin())
    col = int(np.abs(grid.lon + 93.5).argmin())
    cell = row * len(grid.lon) + col
    with ExitStack() as stack:
        files, rows = {}, []
        for index, (_, year, _) in enumerate(grid.dates):
            if year not in files:
                files[year] = stack.enter_context(netCDF4.Dataset(grid.files[year]))
            sample = grid.sample(index, cell, files[year][grid.options["variable"]])
            if sample is not None and sample["quality_mask"]:
                rows.append(sample)
            if len(rows) == count:
                return rows
    raise ValueError(f"Could not find {count} valid {product} rows at the benchmark location")


class Measurement:
    def __init__(self, device):
        self.device = device
        self.times = Counter()
        self.monitor = None

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            if shutil.which("nvidia-smi"):
                uuid = getattr(torch.cuda.get_device_properties(self.device), "uuid", None)
                index = str(uuid) if uuid is not None else str(torch.cuda.current_device())
                if uuid is not None and not index.startswith(("GPU-", "MIG-")):
                    index = f"GPU-{index}"
                self.monitor = subprocess.Popen(
                    ["nvidia-smi", "-i", str(index), "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "200"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.start = perf_counter()
        return self

    def time(self, stage, function, *args):
        start = perf_counter()
        result = function(*args)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.times[stage] += perf_counter() - start
        return result

    def __exit__(self, *error):
        self.elapsed = perf_counter() - self.start
        self.utilization = []
        if self.monitor is not None:
            self.monitor.terminate()
            stdout, _ = self.monitor.communicate()
            self.utilization = [float(value) for value in stdout.split() if value.isdecimal()]

    def report(self):
        result = {"wall_seconds": self.elapsed, "stage_seconds": dict(self.times),
                  "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
        if self.device.type == "cuda":
            values = self.utilization
            result.update(cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(self.device) / 2**20,
                          cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(self.device) / 2**20,
                          device_utilization_samples=len(values),
                          device_mean_utilization_pct=float(np.mean(values)) if values else None,
                          device_peak_utilization_pct=max(values) if values else None)
        return result


@torch.inference_mode()
def benchmark_cache(frozen, baseline, samples, device, batch_size, mode):
    from moe.cache import EmbeddingCache

    collator = EnvironmentalCollator(frozen.registry)
    counts, latents = Counter(), []
    with closing(frozen.make_gatherer()) as gatherer, TemporaryDirectory(prefix="methane-cache-bench-") as directory:
        measure = Measurement(device)
        with measure:
            for first in range(0, len(samples), batch_size):
                queries = [item["query"] for item in samples[first:first + batch_size]]
                gather = gatherer.gather_sequences if mode == "reuse" else lambda batch: [gatherer.gather_sequence(q) for q in batch]
                contexts = measure.time("native_read", gather, queries)
                if mode == "baseline":
                    contexts = [GatheredContext(item.query, item.blocks) for item in contexts]
                raw = measure.time("collate", collator.collate_contexts, contexts)
                inputs = measure.time("transfer", to_device, raw, device)
                counts["native_rows"] += (len(raw["values"]) if "day_query" in raw else int(raw["token_mask"].sum()))
                if mode == "baseline":
                    result = measure.time("cross_attention", baseline, inputs)
                else:
                    counts["daily_spatial_encodings"] += len(raw["day_query"])
                    counts["gru_steps"] += sum(raw["lengths"])
                    counts["tokens_attended"] += int(raw["day_tokens"].ge(0).sum())
                    daily = measure.time("cross_attention", frozen.encoder.encode_daily, inputs)
                    states = measure.time("gru", frozen.encoder.encode_history, inputs, daily)
                    result = measure.time("readout", frozen.encoder.readout, inputs, states)
                    latents.append(measure.time("transfer", result.cpu))
            if mode != "baseline":
                config = {"cache_path": directory, "cache_dtype": "float16", "gather_mode": "history_and_query_window"}
                with closing(EmbeddingCache(config, frozen.provenance, create=True)) as cache:
                    values = torch.cat(latents)
                    measure.time("write", cache.write, dict(zip(cache.keys(samples), values)))
                    counts["sqlite_bytes"] = sum(item.stat().st_size for item in Path(directory).glob("*.sqlite3"))
                    restored = torch.stack(cache.read(samples))
                    torch.testing.assert_close(restored, values.half().float(), atol=0, rtol=0)
        return {**measure.report(), **counts, "dimensions": result.shape[-1], "embeddings": len(samples),
                "embeddings_per_second": len(samples) / measure.elapsed}, (torch.cat(latents) if latents else None)


@torch.inference_mode()
def diagnose_dynamics(model, frozen, device, *, year=2020, target_source="era5_daily"):
    sites = [(40.25, -93.75), (49.75, 11.25), (-3.25, -60.25), (-1.25, 36.75)]
    dates = [datetime(year, month, 1) for month in (2, 5, 8, 11)]
    queries = [QuerySpec(lat, lon, day, day + timedelta(days=duration))
               for duration in (1, 30) for lat, lon in sites for day in dates]
    with closing(frozen.make_gatherer() if hasattr(frozen, "make_gatherer") else frozen) as gatherer:
        dataset = EnvironmentalJEPADataset(gatherer, queries, target_source=target_source)
        collator = EnvironmentalCollator(gatherer.registry)
        samples = dataset.__getitems__(list(range(len(queries))))
        if any(sample is None for sample in samples):
            return {"status": "Incomplete real weather for the fixed diagnostic probe",
                    "valid_queries": sum(sample is not None for sample in samples), "planned_queries": len(samples)}
        batch = to_device(collator(samples), device)
        context = batch["context"]
        full = model(batch)
        target = full["targets"].float()
        width = len(sites) * len(dates)
        z = full["context_embedding"][:width].float().reshape(len(sites), len(dates), -1)
        scores = {}
        for name, keep in (("full", torch.ones_like(context["static_mask"])), ("static_only", context["static_mask"]),
                           ("calendar_only", torch.zeros_like(context["static_mask"]))):
            restricted = {**context, "variable_mask": context["variable_mask"] & keep[:, None]}
            future = batch["targets"]["query"]
            if name == "calendar_only":
                future = future.clone()
                future[:, :2] = 0
                for key in ("query", "day_query"):
                    restricted[key] = context[key].clone()
                    restricted[key][:, :2] = 0
            encoded = model.online_encoder(restricted)
            prediction = model.predictor(encoded.repeat(2, 1), future).reshape(2, len(queries), -1)
            errors = (prediction.transpose(0, 1).float() - target).square()
            losses = errors.mean(dim=(0, 2))
            scores[name] = {"target_1day_mse": losses[0].item(), "target_30day_mse": losses[1].item(),
                            "rms_distance_from_full": (encoded - full["context_embedding"]).float().square().mean().sqrt().item(),
                            "mse_by_context_duration": {"1day": errors[:width].mean(dim=(0, 2)).tolist(),
                                                        "30day": errors[width:].mean(dim=(0, 2)).tolist()}}

        site, day = sites[0], datetime(year, 7, 1)
        base, reference = [to_device(collator.collate_contexts([gatherer.gather_sequence(
            QuerySpec(*site, date, date + timedelta(days=1)))]), device) for date in (day, day.replace(year=year - 1))]
        base_mask, other_mask = base["dynamic_tokens"], reference["dynamic_tokens"]
        original = model.online_encoder(base)
        current = base["metadata"][:, 4] == base["query"][0, 4]
        other_current = reference["metadata"][:, 4] == reference["query"][0, 4]
        previous = base_mask & ~current
        changed = {}
        controls = ["reordered_history"]
        if torch.equal(base["daily_dynamic_mask"], reference["daily_dynamic_mask"]):
            controls += ["different_current_weather", "different_history"]
        for name in controls:
            values = base["values"].clone()
            if name == "different_current_weather":
                values[base_mask & current] = reference["values"][other_mask & other_current]
            elif name == "different_history":
                values[previous] = reference["values"][other_mask & ~other_current]
            else:
                values[previous] = values[previous].flip(0)
            changed[name] = (model.online_encoder({**base, "values": values}) - original).float().square().mean().sqrt().item()
        return {"sites": sites, "dates": [date.date().isoformat() for date in dates], "ablation": scores,
                "same_site_cross_date_rms": (z[:, :-1] - z[:, 1:]).square().mean().sqrt().item(),
                "mean_within_site_temporal_variance": z.var(dim=1, unbiased=False).mean().item(),
                "mean_between_site_variance_of_temporal_means": z.mean(dim=1).var(dim=0, unbiased=False).mean().item(),
                "controlled_rms_deltas": changed}


def benchmark_updates(frozen, baseline, config, device, repetitions):
    batch_sizes = {float(width): size for width, size in config["global_sampling"]["batch_sizes"].items()}
    with closing(frozen.make_gatherer()) as gatherer:
        collate = EnvironmentalCollator(frozen.registry)
        dataset = EnvironmentalJEPADataset(gatherer, (), target_source="era5_daily")
        results = {}
        for support, batch_size in sorted(batch_sizes.items()):
            for duration in (1, 30):
                date = datetime(2020, 7, 15)
                queries = [QuerySpec(40.3 + i * .07, -93.8 + i * .08, date, date + timedelta(days=duration), support, support)
                           for i in range(batch_size)]
                samples = dataset.__getitems__(queries)
                for mode, encoder in (("recurrent", frozen.encoder), ("baseline", baseline)):
                    if mode == "recurrent":
                        raw = collate(samples)
                    else:
                        raw = collate([{"context": GatheredContext(sample["context"].query, sample["context"].blocks),
                                        "targets": [GatheredContext(item.query, item.blocks) for item in sample["targets"]]}
                                       for sample in samples if sample])
                    batch = to_device(raw, device)
                    model = EnvironmentalJEPA(deepcopy(encoder).requires_grad_(True), variance_weight=.1).to(device).train()
                    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-4)

                    def update():
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            result = model(batch)
                        result["loss"].backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                        optimizer.step()
                        model.update_target()
                        return result["target_losses"].detach().tolist()

                    update()
                    with Measurement(device) as measure:
                        for _ in range(repetitions):
                            losses = measure.time("forward_backward_optim_ema", update)
                    size = len(raw["context"]["query"])
                    stats = {**measure.report(), "batch_size": size, "sequences_per_second": size * repetitions / measure.elapsed,
                             "target_mse": losses}
                    if mode == "recurrent":
                        stats.update(context_daily=[len(raw["context"]["day_query"]), frozen.encoder.hidden_dim],
                                     context_max_tokens=raw["context"]["day_tokens"].shape[1],
                                     context_length=raw["context"]["lengths"][0])
                    results[f"{support:g}deg/{duration}day/{mode}"] = stats
        return results


def main(argv=None):
    from moe.encoder import load_environmental_encoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/environmental_jepa.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Recurrent JEPA training checkpoint with predictor and EMA")
    parser.add_argument("--baseline", type=Path, default=Path("encoding/model_save/soil_5km_trial_4/encoder.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--queries", type=int, default=24, help="Number of native labels per cache case")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-batches", type=int, default=0, help="Timed optimizer updates per regime after a warmup")
    args = parser.parse_args(argv)
    if not 1 <= args.queries <= 36 or args.batch_size < 1 or args.train_batches < 0:
        parser.error("Use 1–36 queries, a positive batch size, and nonnegative train-batches")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device(args.device)
    baseline = load_encoder(args.baseline, device)
    frozen = load_environmental_encoder({"checkpoint": args.checkpoint, "expected_best_epoch": None}).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = EnvironmentalJEPA(frozen.encoder, **checkpoint["config"].get("jepa", {})).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    tem = _native_samples("tem_emission", "2018-07-01", "2018-09-01", args.queries)
    memo = _native_samples("memo_uptake", "2007-01-01", "2010-01-01", args.queries)
    point = [{**sample, "query": QuerySpec(sample["query"].lat, sample["query"].lon,
                                           sample["query"].start_time, sample["query"].end_time)} for sample in tem]
    for mode in ("baseline", "independent"):
        benchmark_cache(frozen, baseline, point[:2], device, args.batch_size, mode)
    report = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU", "cache": {}}
    for case, samples in (("point_daily", point), ("TEM_half_degree_daily", tem), ("MeMo_one_degree_monthly", memo)):
        timings = {}
        for mode in ("baseline", "independent", "reuse"):
            timings[mode], values = benchmark_cache(frozen, baseline, samples, device, args.batch_size, mode)
            if mode == "independent":
                independent = values
            elif mode == "reuse":
                tolerance = 3e-5 if device.type == "cuda" else 3e-6
                torch.testing.assert_close(independent, values, atol=tolerance, rtol=1e-5)
                timings[mode]["max_abs_difference_from_independent"] = (independent - values).abs().max().item()
        report["cache"][case] = timings
    report["dynamic_diagnostics"] = diagnose_dynamics(model, frozen, device)
    if args.train_batches:
        report["optimizer_updates"] = benchmark_updates(frozen, baseline, load_config(args.config), device, args.train_batches)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
