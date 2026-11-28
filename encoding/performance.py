"""Run bounded real-data performance sweeps for JEPA and frozen cache export."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import netCDF4
import numpy as np
import torch

from .benchmark import Measurement
from .dataset import EnvironmentalCollator, EnvironmentalJEPADataset
from .gather import MultiResolutionGatherer
from .jepa import EnvironmentalJEPA
from .model import build_encoder
from .sampling import GlobalQueryPlan, _interval_count
from .sources import build_data_sources
from .specs import DriverRegistry, QuerySpec
from .training import QueryBatchSampler, load_config, query_loader, seed_everything, source_cache_options, to_device
from .validation import ValidationMetrics


# Task 5B caps are the reference for the requested scaling factors.
BASE_BATCHES = {0.: 16, .05: 16, .25: 12, .5: 8, 1.: 4}
CACHE_BATCHES = (8, 32, 64, 128, 256, 512, 1024)


def _rss(pid):
    values = {}
    with Path(f"/proc/{pid}/status").open() as stream:
        for line in stream:
            if line.startswith(("VmRSS:", "RssAnon:", "VmHWM:")):
                name, size, _ = line.split()
                values[name.rstrip(":")] = int(size) / 1024
    return values


def _loader_memory(iterator):
    members = [_rss(worker.pid) for worker in getattr(iterator, "_workers", ()) if worker.is_alive()]
    main = _rss("self")
    return {"main_rss_mib": main.get("VmRSS", 0), "worker_rss_sum_mib": sum(row.get("VmRSS", 0) for row in members),
            "worker_anon_rss_sum_mib": sum(row.get("RssAnon", 0) for row in members)}


def _panel(groups, sizes):
    panels = {}
    for group in groups:
        q = group[0]
        key = q.delta_lat, (q.end_time - q.start_time).days
        if q.delta_lat not in sizes:
            continue
        selected = panels.setdefault(key, [])
        selected.extend(group[:max(0, sizes[q.delta_lat] - len(selected))])
    return dict(sorted(panels.items()))


def _batches(panels, factor):
    return [queries[first:first + BASE_BATCHES[width] * factor]
            for (width, _), queries in panels.items() for first in range(0, len(queries), BASE_BATCHES[width] * factor)]


class JEPASweep:
    def __init__(self, config, checkpoint, device):
        self.config, self.device = config, device
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.registry = DriverRegistry.from_dict(config["registry"])
        self.source = config["dataset"]["target_source"]
        self.model = EnvironmentalJEPA(build_encoder(self.registry, config["model"]), **config["jepa"]).to(device)
        self.parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.initial = saved["model"]
        self.sampling = config.get("sampling", {})

    def dataset(self, options):
        sampling = source_cache_options(self.sampling, options)
        gatherer = MultiResolutionGatherer(self.registry, build_data_sources(self.registry, sampling), sampling)
        return EnvironmentalJEPADataset(gatherer, (), target_source=self.source)

    def reset(self, training):
        seed_everything(42)
        self.model.load_state_dict(self.initial)
        self.model.train(training)
        return torch.optim.AdamW(self.parameters, lr=self.config["training"]["learning_rate"]) if training else None

    def update(self, batch, optimizer):
        if optimizer:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None), torch.autocast(self.device.type, dtype=torch.bfloat16):
            output = self.model(batch)
        if optimizer:
            output["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            self.model.update_target()
        else:
            norm = None
        return output, norm

    def scan(self, loader, optimizer, *, resident=False, repetitions=1):
        model, device = self.model, self.device
        moments = None if optimizer else ValidationMetrics(model, ("target_1day_loss", "target_30day_loss"))
        counts, memory = Counter(), Counter()
        step_times, losses = [], []
        with Measurement(device) as measure:
            for _ in range(repetitions):
                before = perf_counter()
                iterator = iter(loader)
                while True:
                    try:
                        raw = next(iterator)
                    except StopIteration:
                        break
                    measure.times["data_wait"] += perf_counter() - before
                    if raw is None:
                        before = perf_counter()
                        continue
                    for name, value in _loader_memory(iterator).items():
                        memory[name] = max(memory[name], value)
                    data = raw if resident else measure.time(
                        "transfer", lambda: to_device(raw, device, non_blocking=loader.pin_memory))
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    if optimizer is None:
                        with torch.inference_mode():
                            output, norm = self.update(data, optimizer)
                    else:
                        output, norm = self.update(data, optimizer)
                    end.record()
                    end.synchronize()
                    step_times.append(start.elapsed_time(end) / 1000)
                    losses.append(output["loss"].item())
                    if moments is not None:
                        moments.update(raw["context"]["query"].cpu(), output)
                    counts["sequences"] += len(data["context"]["lengths"])
                    counts["daily_encodings"] += len(data["context"]["day_query"]) + len(data["targets"]["day_query"])
                    counts["max_context_spatial_tokens"] = max(counts["max_context_spatial_tokens"],
                                                               data["context"]["day_tokens"].shape[1])
                    before = perf_counter()
        report = measure.report()
        gpu_seconds = sum(step_times)
        return {**report, **memory, **counts, "gpu_seconds": gpu_seconds, "steps": len(step_times),
                "mean_step_seconds": gpu_seconds / len(step_times), "loss_min": min(losses), "loss_max": max(losses),
                "loss_finite": all(torch.isfinite(torch.tensor(losses)).tolist()), "gradient_finite": True if optimizer else None,
                "sequences_per_second": counts["sequences"] / report["wall_seconds"],
                "daily_encodings_per_second": counts["daily_encodings"] / report["wall_seconds"],
                "gpu_sequences_per_second": counts["sequences"] / gpu_seconds,
                "gpu_daily_encodings_per_second": counts["daily_encodings"] / gpu_seconds,
                **({"metrics": moments.report()} if moments else {})}


def benchmark_jepa(config, args):
    device = torch.device("cuda")
    sweep = JEPASweep(config, args.checkpoint, device)
    plan = GlobalQueryPlan(sweep.registry, config["sampling"], config["global_sampling"], sweep.source,
                           config.get("global_validation"))
    role = "validation" if args.suite.startswith("validation") else "train"
    groups = plan._groups(0, role)[0]
    emit = lambda record: print(json.dumps(record), flush=True)
    workers = args.sweep_workers
    loader_opts = {"num_workers": workers, "prefetch_factor": 2, "pin_memory": True, "persistent_workers": True}
    if args.suite == "training":
        sizes = {width: base * max(args.factors) * args.panel_multiple for width, base in BASE_BATCHES.items()}
        panels = _panel(groups, sizes)
        dataset = sweep.dataset(loader_opts)
        with closing(dataset.gatherer):
            collator = EnvironmentalCollator(sweep.registry)
            for regime, queries in panels.items():
                width, duration = regime
                # Keep the native read cache hot within this pass. Use the same queries for all factors.
                for factor in args.factors:
                    batches = _batches({regime: queries}, factor)
                    base = {"suite": "training", "support": width, "context": duration, "factor": factor,
                            "batch_size": BASE_BATCHES[width] * factor, "planned_sequences": len(queries)}
                    try:
                        prepared = [collator(dataset.__getitems__(batch)) for batch in batches]
                        resident = [to_device(raw, device) for raw in prepared if raw is not None]
                        optimizer = sweep.reset(True)
                        sweep.update(resident[0], optimizer)
                        emit({**base, "mode": "resident", **sweep.scan(resident, optimizer, resident=True,
                                                                       repetitions=args.resident_repeats)})
                        del resident, prepared, optimizer
                        torch.cuda.empty_cache()
                        fresh = sweep.dataset(loader_opts)
                        with closing(fresh.gatherer):
                            loader = query_loader(fresh, QueryBatchSampler(batches), loader_opts, device, 42)
                            emit({**base, "mode": "e2e", "workers": workers, **sweep.scan(loader, sweep.reset(True))})
                            del loader
                    except torch.cuda.OutOfMemoryError:
                        emit({**base, "status": "CUDA out of memory"})
                        torch.cuda.empty_cache()
        return

    training = role == "train"
    factor_max = max(args.factors)
    panel_factor = args.worker_factor * args.panel_multiple if "workers" in args.suite else factor_max * args.panel_multiple
    panels = _panel(groups, {width: base * panel_factor for width, base in BASE_BATCHES.items()})
    factors = [args.worker_factor] if "workers" in args.suite else args.factors
    for factor in factors:
        batches = _batches(panels, factor)
        settings = ([(n, 2, True, args.persistent_workers) for n in args.workers] if "workers" in args.suite
                    else [(workers, 2, True, args.persistent_workers)])
        if args.loader_tuning:
            settings += [(4, 1, True, True), (4, 2, False, True), (4, 1, True, False)]
        for n, prefetch, pin, persistent in settings:
            options = {**loader_opts, "num_workers": n, "prefetch_factor": prefetch, "pin_memory": pin,
                       "persistent_workers": persistent}
            dataset = sweep.dataset(options)
            with closing(dataset.gatherer):
                loader = query_loader(dataset, QueryBatchSampler(batches), options, device, 42)
                optimizer = sweep.reset(training)
                repeat = "repeat_reader_cold" if n and not persistent else "warm"
                for mode in ("first", repeat):
                    result = sweep.scan(loader, optimizer)
                    if "metrics" in result and not args.validation_strata:
                        result["metrics"] = {key: value for key, value in result["metrics"].items() if key != "strata"}
                    emit({"suite": args.suite, "mode": mode, "factor": factor, "workers": n, "prefetch": prefetch,
                          "pin_memory": pin, "persistent_workers": bool(n and persistent),
                          "planned_sequences": sum(map(len, batches)), **result})
                del loader


def _simulation_queries(product, minimum, *, center=(40.5, -93.5), years=None):
    from moe.data import GridProduct, product_inputs

    bounds = {"tem_emission": (2018, 2019), "tem_uptake": (2007, 2015), "memo_uptake": (2004, 2010)}
    lower, upper = (datetime(year, 1, 1) for year in (years or bounds[product]))
    details = product_inputs({}, [product])[product]
    grid = GridProduct(product, Path(details["path"]), details["options"], (lower, upper))
    preference = (grid.lat[:, None] - center[0]) ** 2 + (grid.lon[None, :] - center[1]) ** 2
    rows = []
    with ExitStack() as resources:
        files = {year: resources.enter_context(netCDF4.Dataset(grid.files[year]))
                 for year in {row[1] for row in grid.dates}}
        for cell in preference.ravel().argsort()[:256]:
            samples = [grid.sample(index, cell, files[year][grid.options["variable"]])
                       for index, (_, year, _) in enumerate(grid.dates)]
            for index, sample in enumerate(samples):
                if not sample or not sample["quality_mask"]:
                    continue
                date, _, native = grid.dates[index]
                if product == "tem_uptake":
                    step = (16 * 1024**2) // (len(grid.lat) * len(grid.lon) * grid.element_bytes)
                    order = (native[0], native[1] // max(1, step), int(cell), date)
                elif product == "memo_uptake":
                    step = (16 * 1024**2) // (len(grid.lat) * len(grid.lon) * grid.element_bytes)
                    order = (native[0] // max(1, step), int(cell), date)
                else:
                    order = (int(cell), date)
                rows.append((order, {"query": sample["query"], "product": product}))
            if len(rows) >= minimum:
                break
    if len(rows) < minimum:
        raise ValueError(f"Too few valid contiguous real queries for {product}")
    return [row for _, row in sorted(rows, key=lambda item: item[0])]


def _observation_queries(product, minimum, *, daily_sites=4):
    from moe.splits import DEFAULT_SPLIT_DIR

    data = json.loads((Path(DEFAULT_SPLIT_DIR) / "initial_observation.json").read_text())
    source = data["products"][product]["splits"]
    sites, seen = defaultdict(list), set()
    for partition in source.values():
        for row in partition["members"]:
            q = QuerySpec(*row["query"])
            if q not in seen:
                sites[q.lat, q.lon].append(q)
                seen.add(q)
    lat, lon = max(sites, key=lambda site: len(sites[site]))
    order = sorted(sites, key=lambda site: (site[0] - lat) ** 2 + (site[1] - lon) ** 2)
    rows = []
    limit = (minimum + daily_sites - 1) // daily_sites if product == "fluxnet" else minimum
    for site in order:
        rows.extend({"query": q, "product": product} for q in sorted(sites[site], key=lambda q: q.start_time)[:limit])
        if len(rows) >= minimum:
            break
    return rows[:minimum]


def _time_order(rows):
    def sort_key(row):
        q = row["query"]
        return q.start_time.year, q.lat, q.lon, q.delta_lat, q.delta_lon, q.start_time
    return sorted(rows, key=sort_key)


def _location_year(rows):
    groups = defaultdict(list)
    for row in rows:
        q = row["query"]
        groups[q.lat, q.lon, q.start_time.year].append(row)
    for group in groups.values():
        group.sort(key=lambda row: row["query"].start_time)
        year = group[0]["query"].start_time.year
        start, end = datetime(year, 1, 1), datetime(year + 1, 1, 1)
        if len(group) == (end - start).days and group[0]["query"].start_time == start:
            return group
    raise ValueError("No complete location-year available")


def _read_counts(reads):
    windows = defaultdict(list)
    requested = 0
    for driver, start, length, lats, lons in reads:
        requested += length * len(lats) * len(lons)
        for lat in lats:
            for lon in lons:
                windows[driver, lat, lon].append((start, start + length))
    unique = sum(_interval_count(intervals) for intervals in windows.values())
    return {"netcdf_hyperslabs": len(reads), "netcdf_driver_pixel_days": requested,
            "repeated_netcdf_driver_pixel_days": requested - unique}


def _unique_spatial_days(rows, frozen):
    starts = defaultdict(list)
    from datetime import timedelta
    from .specs import as_datetime

    history = timedelta(days=frozen.sampling["history_days"])
    cutoff = as_datetime(frozen.sampling["daily_start"])
    for item in rows:
        q = item["query"]
        starts[q.lat, q.lon, q.delta_lat, q.delta_lon].append(
            (max(q.start_time - history, cutoff).toordinal(), q.end_time.toordinal()))
    return sum(_interval_count(windows) for windows in starts.values())


def _plain_cache_config(precision="fp32"):
    return {"gather_mode": "history_and_query_window", "cache_dtype": "float16",
            "cache_export": {"precision": precision}}


def _cache_scan(frozen, device, rows, size, block, workers, directory, precision="fp32", chunk_cache=12):
    from moe.cache import CachePreparation, EmbeddingCache, cache_block_loader, encode_cache_block

    reads, counts, memory = [], Counter(), Counter()
    cache_config = _plain_cache_config(precision)
    cache_config["cache_export"]["source_cache"] = {"netcdf_chunk_cache_mib": chunk_cache}
    with TemporaryDirectory(prefix="perf-sqlite-", dir=directory) as scratch:
        cache_config["cache_path"] = scratch
        with closing(EmbeddingCache(cache_config, frozen.provenance, create=True)) as cache, \
                closing(CachePreparation(cache_config, frozen, profile=True)) as prepare:
            options = {"num_workers": workers, "prefetch_factor": 1}
            written, latents = {}, {}
            with Measurement(device) as measure:
                def requests():
                    for first in range(0, len(rows), block):
                        part = rows[first:first + block]
                        keys = cache.keys(part)
                        found = measure.time("lookup", cache.lookup, keys)
                        yield len(part), [], {key: row for key, row in zip(keys, part) if key not in found and key not in written}

                loader = cache_block_loader(prepare, requests(), options, device)
                before = perf_counter()
                iterator = iter(loader)
                for payload in iterator:
                    measure.times["data_wait"] += perf_counter() - before
                    measure.times["native_read_cpu"] += payload["native_read_seconds"]
                    measure.times["collate_cpu"] += payload["collate_seconds"]
                    for name, value in _loader_memory(iterator).items():
                        memory[name] = max(memory[name], value)
                    reads.extend(payload["native_reads"])
                    inputs = payload["inputs"]
                    for key in payload["absent"]:
                        written[key] = None
                    if inputs is not None:
                        counts["actual_spatial_days"] += len(inputs["day_query"])
                        counts["gru_steps"] += sum(inputs["lengths"])
                        encoded = encode_cache_block(frozen, inputs, device, size, precision,
                                                     timer=measure.time, non_blocking=loader.pin_memory)
                        counts["embeddings"] += len(encoded)
                        written.update(zip(payload["keys"], encoded))
                        latents.update(zip(payload["keys"], encoded))
                    if len(written) >= 4096:
                        measure.time("write", cache.write, written)
                        written.clear()
                    before = perf_counter()
                measure.time("write", cache.write, written)
            stored = cache.read(rows)
            for key, value in zip(cache.keys(rows), stored):
                if key in latents:
                    torch.testing.assert_close(value, latents[key].half().float(), atol=0, rtol=0)
                else:
                    assert value is None
            ordered = {key: value for key, value in zip(cache.keys(rows), stored)}
        counts["sqlite_bytes"] = sum(path.stat().st_size for path in Path(scratch).glob("*.sqlite3"))
    report = measure.report()
    return {**report, **memory, **counts, **_read_counts(reads),
            "queries": len(rows), "unique_spatial_days": _unique_spatial_days(rows, frozen),
            "embeddings_per_second": counts["embeddings"] / report["wall_seconds"]}, latents, ordered


def _error(reference, test):
    reference = reference if isinstance(reference, torch.Tensor) else torch.stack(reference)
    test = test if isinstance(test, torch.Tensor) else torch.stack(test)
    difference = (test - reference).abs()
    return {"embeddings": len(reference), "max_abs": difference.max().item(), "mae": difference.mean().item(),
            "rmse": difference.square().mean().sqrt().item(), "p95_abs": difference.flatten().quantile(.95).item()}


def benchmark_cache_export(args):
    from moe.cache import CachePreparation, EmbeddingCache, encode_cache_block
    from moe.encoder import load_environmental_encoder

    device = torch.device("cuda")
    frozen = load_environmental_encoder({"checkpoint": args.checkpoint, "expected_best_epoch": None}).to(device).eval()
    directory = Path(args.cache_test_dir)
    directory.mkdir(parents=True, exist_ok=True)
    defaults = {"tem_emission": 512, "tem_uptake": 256, "memo_uptake": 128, "fluxnet": 512, "chamber": 256}
    tuning = load_config(args.cache_tuning)["data"]["cache_export"] if args.cache_tuning else None
    emit = lambda record: print(json.dumps(record), flush=True)
    for product in args.products:
        if product in {"fluxnet", "chamber"}:
            rows = _observation_queries(product, args.cache_samples, daily_sites=args.observation_sites)
        else:
            rows = _simulation_queries(product, args.cache_samples)
        ordered = _time_order(rows)
        if len(rows) < args.cache_samples:
            raise ValueError(f"Too few eligible benchmark queries for {product}")
        with closing(CachePreparation(_plain_cache_config(), frozen)) as preparation:
            warmup = preparation[1, dict(zip(EmbeddingCache.keys(rows[:1]), rows[:1]))]["inputs"]
            if warmup is not None:
                encode_cache_block(frozen, warmup, device, 1)
        chosen = defaults[product]
        modes = [("current", rows, 8, 8, 0, 12), ("larger_batch", rows, chosen, chosen, 0, 12),
                 ("prefetch", rows, chosen, chosen, args.sweep_workers, 12),
                 ("time_block", ordered, chosen, max(1024, chosen), args.sweep_workers, 12),
                 ("time_block_32mib", ordered, chosen, max(1024, chosen), args.sweep_workers, 32)]
        if tuning:
            size = tuning["batch_sizes"].get(product, tuning["batch_size"])
            block = tuning.get("block_rows_by_product", {}).get(product, tuning["block_rows"])
            modes.append(("tuned", ordered, size, block, tuning["num_workers"],
                          tuning["source_cache"]["netcdf_chunk_cache_mib"]))
        for mode, members, size, block, workers, chunk_cache in modes:
            result, values, stored = _cache_scan(frozen, device, members, size, block, workers, directory, chunk_cache=chunk_cache)
            emit({"suite": "cache", "product": product, "mode": mode, "batch_size": size, "block": block,
                  "workers": workers, "netcdf_chunk_cache_mib": chunk_cache, **result})
            if mode == ("tuned" if tuning else "time_block"):
                fp32, fp16 = values, stored
        counts = Counter(row["query"].start_time.year for row in ordered)
        emit({"suite": "cache", "product": product, "mode": "population", "years": dict(counts),
              "locations": len({(row["query"].lat, row["query"].lon) for row in ordered}), "queries": len(ordered)})

        config = _plain_cache_config()
        with closing(CachePreparation(config, frozen)) as preparation:
            probe = _location_year(rows) if product == "tem_emission" else [
                ordered[index] for index in np.linspace(0, len(ordered) - 1, args.precision_samples, dtype=int)]
            ref, comparison, storage = [], [], []
            for row in probe:
                key = EmbeddingCache.keys([row])[0]
                raw = preparation[1, {key: row}]["inputs"]
                if raw is not None and key in fp32:
                    ref.append(encode_cache_block(frozen, raw, device, 1)[0])
                    comparison.append(fp32[key])
                    storage.append(fp16[key])
            torch.testing.assert_close(torch.stack(comparison), torch.stack(ref), atol=5e-4, rtol=1e-4)
            batch = ordered[:max(CACHE_BATCHES)]
            keys = EmbeddingCache.keys(batch)
            payload = preparation[len(batch), dict(zip(keys, batch))]
            resident = to_device(payload["inputs"], device)
            encode_cache_block(frozen, resident, device, 8)
            for size in CACHE_BATCHES:
                with Measurement(device) as measure:
                    values = encode_cache_block(frozen, resident, device, size, timer=measure.time)
                report = measure.report()
                stages = report["stage_seconds"]
                emit({"suite": "cache", "product": product, "mode": "resident", "batch_size": size, **report,
                      "embeddings": len(values), "embeddings_per_second": len(values) / report["wall_seconds"],
                      "temporal_embeddings_per_second": len(values) / (stages["gru"] + stages["readout"])})
            bf16 = encode_cache_block(frozen, resident, device, chosen, "bf16")
            fp32_values = encode_cache_block(frozen, resident, device, chosen)
            emit({"suite": "cache", "product": product, "mode": "accuracy", "fp32_reuse_vs_single": _error(ref, comparison),
                  "fp16_storage": _error(comparison, storage), "bf16_compute": _error(fp32_values, bf16),
                  "bf16_compute_and_fp16_storage": _error(fp32_values, bf16.half().float())})
            del resident
        if product == "tem_emission":
            year = _location_year(rows)
            for label, block in (("location_year_baseline", 8), ("location_year_reuse", len(year))):
                result, _, _ = _cache_scan(frozen, device, year, 8 if block == 8 else 64, block, 0, directory)
                emit({"suite": "cache", "product": product, "mode": label, "block": block, **result})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("training", "training-workers", "validation", "validation-workers", "cache"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/environmental_jepa.yaml")
    parser.add_argument("--factors", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--workers", nargs="+", type=int, default=[0, 2, 4, 8, 16])
    parser.add_argument("--sweep-workers", type=int, default=0)
    parser.add_argument("--worker-factor", type=int, default=4)
    parser.add_argument("--panel-multiple", type=int, default=1)
    parser.add_argument("--resident-repeats", type=int, default=4)
    parser.add_argument("--loader-tuning", action="store_true")
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validation-strata", action="store_true")
    parser.add_argument("--cache-test-dir", default="moe/runs", help="Filesystem for temporary SQLite shards")
    parser.add_argument("--cache-tuning", type=Path, help="MoE YAML with the additional cache runtime configuration to measure")
    parser.add_argument("--cache-samples", type=int, default=1024)
    parser.add_argument("--observation-sites", type=int, default=4, help="Minimum locations for the FLUXNET panel")
    parser.add_argument("--precision-samples", type=int, default=32)
    parser.add_argument("--products", nargs="+", choices=("tem_emission", "tem_uptake", "memo_uptake", "fluxnet", "chamber"),
                        default=["tem_emission", "tem_uptake", "memo_uptake", "fluxnet", "chamber"])
    args = parser.parse_args(argv)
    if args.observation_sites < 1:
        parser.error("--observation-sites must be positive")
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        parser.error("The performance sweep requires CUDA")
    if args.suite == "cache":
        benchmark_cache_export(args)
    else:
        benchmark_jepa(load_config(args.config), args)


if __name__ == "__main__":
    main()
