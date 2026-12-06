"""Measure the shared NetCDF layouts on a reproducible native-data panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gc
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import tempfile
import time

import netCDF4
import numpy as np

from encoding.environment import Environment, SOIL_METADATA
from .global_environment import (Inputs, atomic_json, extracted_year, fsync_file, pack_valid,
                                 read_config, schema, spatial_plan)


LAYOUTS = ((16, 32, 5), (32, 128, 5), (32, 366, 5), (1, 366, 5), (4, 366, 5), (16, 366, 5))
PANEL_YEARS = (1999, 2000, 2001)


def panel(arrays, rng, era_limit):
    total = len(arrays["era5_native_id"])
    span = 64
    starts = (rng.choice(total // span, min(era_limit // span, total // span), replace=False) * span)
    era = np.sort((starts[:, None] + np.arange(span)).ravel())
    rows = np.flatnonzero(np.isin(arrays["era5_index"], era))
    coarse = np.unique(arrays["coarse_index"][rows])
    out = {}
    for name, values in arrays.items():
        if name in SOIL_METADATA or name.startswith("soil_continuous"):
            out[name] = values[rows]
        elif name.startswith("era5_"):
            out[name] = values[era]
        else:
            out[name] = values[coarse]
    out["era5_index"] = np.searchsorted(era, out["era5_index"]).astype(np.int32)
    out["coarse_index"] = np.searchsorted(coarse, out["coarse_index"]).astype(np.int32)
    return out


def nfs_read_bytes(path):
    """Client-to-server data bytes on the containing mount, including concurrent readers."""
    best = None
    mount = None
    for line in Path("/proc/self/mountstats").read_text().splitlines():
        if line.startswith("device "):
            parts = line.split()
            mount = Path(parts[4]) if len(parts) > 7 and parts[7].startswith("nfs") else None
        elif mount is not None and path.is_relative_to(mount) and line.lstrip().startswith("bytes:"):
            if best is None or len(mount.parts) > best[0]:
                best = len(mount.parts), int(line.split()[5])
    return None if best is None else best[1]


def evict_client_pages(path):
    with path.open("rb") as stream:
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _process_usage(pids, *, pss=False):
    cpu, ram = 0., 0
    for pid in pids:
        root = Path(f"/proc/{pid}")
        try:
            fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
            cpu += (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
            file, key = ("smaps_rollup", "Pss:") if pss else ("status", "VmRSS:")
            ram += next(int(line.split()[1]) for line in (root / file).read_text().splitlines() if line.startswith(key))
        except (FileNotFoundError, ProcessLookupError, PermissionError, StopIteration):
            continue
    return cpu, ram


def measure(loader, environment, *, drop_client_cache):
    results = {}
    for run in ("first", "warm"):
        if run == "first" and drop_client_cache:
            evict_client_pages(environment.path)
        pids = [os.getpid()]
        iteration_start_cpu = _process_usage(pids)[0]
        if run == "warm" and loader.num_workers:
            pids.extend(worker.pid for worker in loader._iterator._workers)
            iteration_start_cpu = _process_usage(pids)[0]
        read_before = nfs_read_bytes(environment.path)
        started = time.perf_counter()
        iterator = iter(loader)
        if run == "first" and loader.num_workers:
            pids.extend(worker.pid for worker in iterator._workers)
        first_batch, samples, location_days, bytes_read, calls, peak = None, 0, 0, 0, 0, 0
        for i, batch in enumerate(iterator):
            if first_batch is None:
                first_batch = time.perf_counter() - started
            samples += len(batch["soil_id"])
            location_days += batch["time_valid"].numel()
            bytes_read += batch["read_bytes"]
            calls += batch["read_calls"]
            if i % 16 == 0:
                peak = max(peak, _process_usage(pids)[1])
        elapsed = time.perf_counter() - started
        read_after = nfs_read_bytes(environment.path)
        end_cpu, rss = _process_usage(pids)
        _, pss = _process_usage(pids, pss=True)
        nfs = None if read_after is None or read_before is None else max(0, read_after - read_before)
        results[run] = {"seconds": elapsed, "first_batch_seconds": first_batch, "samples": samples,
                        "samples_per_s": samples / elapsed, "location_days_per_s": location_days / elapsed,
                        "dynamic_payload_MB_per_s": bytes_read / elapsed / 1e6, "dynamic_payload_bytes": bytes_read,
                        "nfs_read_MB_per_s": None if nfs is None else nfs / elapsed / 1e6,
                        "nfs_read_bytes": nfs, "cpu_percent_of_one_core": (end_cpu - iteration_start_cpu) / elapsed * 100,
                        "rss_mib_peak_sum": max(peak, rss) / 1024, "pss_mib_end_sum": pss / 1024, "read_calls": calls}
    return results


def cases(env, seed, point_count, sequence_count):
    rng = np.random.default_rng(seed)
    ids = env.soil_ids
    soil = rng.choice(ids, point_count, replace=True)
    days = rng.integers(0, len(env.time), point_count)
    locations = rng.choice(ids, sequence_count, replace=True)
    leap_start = int(env._day_ids("2000-01-01"))
    fixed_start = rng.integers(0, len(env.time) - 365 + 1, sequence_count)
    # Identical location/day membership for direct and whole-year point reads.
    n_groups = max(1, point_count // 8)
    year_ids = rng.choice(ids, n_groups, replace=True)
    day_offsets = rng.integers(0, 366, (n_groups, 8))
    from_year = (np.repeat(year_ids, 8), leap_start + day_offsets.ravel())
    return {"point": (soil, days), "calendar": (locations, leap_start, leap_start + 366),
            "fixed365": (locations, fixed_start, fixed_start + 365), "year_points": from_year}


def trial(env, spec, work, batch, workers, order, config, seed, annual_read=False):
    from encoding.environment_loader import PointDataset, TemporalDataset, environment_loader

    dataset = (PointDataset(env, *spec, annual_read=annual_read, profile=True) if len(spec) == 2
               else TemporalDataset(env, *spec, profile=True))
    loader = environment_loader(dataset, workers=workers, batch_size=batch, order=order,
                                prefetch_factor=config["prefetch_factor"], block_shuffle_size=config["block_shuffle_size"],
                                seed=seed, persistent_workers=bool(workers))
    try:
        return {"case": work, "batch_size": batch, "workers": workers, "order": order, "annual_read": annual_read,
                **measure(loader, env, drop_client_cache=True)}
    finally:
        del loader
        env.close()


def _score(layouts):
    group = (("point_random", "point_block", "point_batch"),
             ("calendar_single", "calendar_batch", "fixed365_batch"))
    scores = []
    for layout in layouts:
        results = {row["case"]: row for row in layout["reads"]}
        logs = [sum(math.log(results[case][phase]["samples_per_s"]) for case in tasks for phase in ("first", "warm"))
                / (2 * len(tasks)) for tasks in group]
        scores.append((math.exp(sum(logs) / len(logs)), math.exp(logs[0]), math.exp(logs[1])))
    for row, (score, point, temporal) in zip(layouts, scores):
        row.update(read_score=score, point_score=point, temporal_score=temporal)
    return max(layouts, key=lambda row: row["read_score"])


def benchmark(config, destination, *, seed, era_cells, points, sequences, run_sweep):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    options = config["loader"]
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = {"host": platform.node(), "seed": seed, "panel_years": PANEL_YEARS, "loader_config": options,
               "method": {"first": "new HDF5 handles; POSIX_FADV_DONTNEED requested on Linux client",
                          "warm": "second identical workload with retained worker and client caches",
                          "nfs_bytes": "Linux mountstats server read data bytes; shared mount traffic can contribute",
                          "dynamic_payload": "uncompressed dynamic and packed-mask slab bytes returned to the application",
                          "rss_and_pss": "sum across parent and workers; RSS double-counts shared pages, PSS apportions them",
                          "selection": "equal-weight geometric mean of point and temporal read scores (first and warm)",
                          "point_from_year": "same seeded location-days as direct reads, expanded to the calendar year before sampling in memory"}}
    with Inputs(config, years=PANEL_YEARS, inventory=False) as inputs:
        inputs.check_axes()
        arrays, info = spatial_plan(inputs, coverage=False)
        arrays = panel(arrays, rng, era_cells)
        print(f"Benchmark panel: {len(arrays['soil_id']):,} soil pixels, {len(arrays['era5_lat']):,} ERA5 cells", flush=True)
        extraction = {}
        with ProcessPoolExecutor(max_workers=min(5, config["build"]["extract_workers"]), mp_context=mp.get_context("spawn")) as pool:
            years = []
            for year in PANEL_YEARS:
                t = time.perf_counter()
                with extracted_year(inputs, arrays["era5_native_id"], year, pool) as raw:
                    years.append(raw.copy())
                extraction[str(year)] = time.perf_counter() - t
                print(f"Extracted native benchmark year {year} in {extraction[str(year)]:.1f}s", flush=True)
        data = np.ascontiguousarray(np.concatenate(years, axis=-1).transpose(1, 2, 0))
        del years
        mask = pack_valid(data)
        results.update(extraction_seconds=extraction, soil_cells=len(arrays["soil_id"]),
                       era5_cells=len(arrays["era5_lat"]), days=int(data.shape[1]), point_count=points,
                       sequence_count=sequences, layouts=[])
        with tempfile.TemporaryDirectory(prefix=".environment-benchmark-", dir=destination.parent) as temp:
            root = Path(temp)
            for shape in LAYOUTS:
                for level in (0, 1):
                    path = root / f"{shape[0]}x{shape[1]}-z{level}.nc"
                    t = time.perf_counter()
                    with netCDF4.Dataset(path, "w", format="NETCDF4") as file:
                        schema(file, arrays, info, inputs, PANEL_YEARS, shape, level)
                        file["dynamic"][:] = data
                        file["dynamic_valid"][:] = mask
                    fsync_file(path)
                    write_seconds = time.perf_counter() - t
                    record = {"shape": shape, "compression_level": level, "bytes": path.stat().st_size,
                              "write_seconds": write_seconds, "write_payload_MB_per_s": (data.nbytes + mask.nbytes) / write_seconds / 1e6,
                              "write_file_MB_per_s": path.stat().st_size / write_seconds / 1e6, "reads": []}
                    with Environment(path, cache_static=True, chunk_cache_mib=options["chunk_cache_mib"]) as env:
                        dataset_cases = cases(env, seed, points, sequences)
                        for member, work, batch, order in (
                            ("point", "point_random", 1, "random"), ("point", "point_block", 1, "block"),
                            ("point", "point_batch", 128, "block"), ("calendar", "calendar_single", 1, "given"),
                            ("calendar", "calendar_batch", 64, "block"), ("fixed365", "fixed365_batch", 64, "block"),
                        ):
                            record["reads"].append(trial(env, dataset_cases[member], work, batch, 0, order, options, seed))
                    results["layouts"].append(record)
                    print(f"Measured {shape} zlib={level}: {record['bytes'] / 1e6:.1f} MB, write {write_seconds:.2f}s", flush=True)
                    atomic_json(destination, results)
            selected = _score(results["layouts"])
            shape, level = selected["shape"], selected["compression_level"]
            results["selected"] = {"shape": shape, "compression_level": level, "read_score": selected["read_score"]}
            del arrays, data, mask
            print(f"Selected {shape} zlib={level} (read score {selected['read_score']:.1f})", flush=True)
            if run_sweep:
                with Environment(root / f"{shape[0]}x{shape[1]}-z{level}.nc", cache_static=True,
                                 chunk_cache_mib=options["chunk_cache_mib"]) as env:
                    results["worker_sweep"] = []
                    for work in ("point", "calendar", "fixed365"):
                        for batch in (32, 128):
                            for workers in (0, 2, 4, 8):
                                record = trial(env, dataset_cases[work], work, batch, workers, "block", options, seed)
                                results["worker_sweep"].append(record)
                                print(f"{work} batch={batch} workers={workers}: {record['warm']['samples_per_s']:.1f}/s warm", flush=True)
                    results["point_year_comparison"] = [
                        trial(env, dataset_cases["year_points"], "year_points", batch, workers, "block", options, seed, from_year)
                        for workers in (0, 4) for batch in (32, 128) for from_year in (False, True)]
            results["benchmark_seconds"] = time.perf_counter() - started
            atomic_json(destination, results)
    gc.collect()
    return results


def benchmark_existing(config, destination, *, seed, points, sequences):
    """Confirm the selected layout with the actual 47-year file and resident static sidecars."""
    import json
    import torch

    torch.set_num_threads(1)
    output = Path(config["output"]).resolve()
    report = json.loads(destination.read_text())
    manifest = json.loads(output.with_suffix(".manifest.json").read_text())
    selection = report["selected"]
    layout = next(row for row in report["layouts"] if row["shape"] == selection["shape"]
                  and row["compression_level"] == selection["compression_level"])
    extraction = float(np.median(list(report["extraction_seconds"].values()))) * len(manifest["years"])
    write = manifest["file_bytes"] / (layout["write_file_MB_per_s"] * 1e6)
    report["build_estimate"] = {"panel_extraction_extrapolation_seconds": extraction,
                                "panel_write_extrapolation_seconds": write, "total_estimated_seconds": extraction + write,
                                "actual_preprocessing_seconds": manifest["preprocessing_seconds"],
                                "method": "median source-year extraction time times year count, plus final bytes / panel write bandwidth; excludes separate audit"}
    options = config["loader"]
    probe = []
    started = time.perf_counter()
    with Environment(output, cache_static=True, chunk_cache_mib=options["chunk_cache_mib"]) as env:
        open_static_seconds = time.perf_counter() - started
        inputs = cases(env, seed, points, sequences)
        resident = sum(v.nbytes for v in env._static.values()) + env.soil_ids.nbytes
        for work in ("point", "calendar", "fixed365", "year_points"):
            settings = [(options["workers"], False), (options["workers"], True)] if work == "year_points" else [(0, False), (options["workers"], False)]
            for workers, annual_read in settings:
                row = trial(env, inputs[work], work, options["batch_size"], workers, "block", options, seed, annual_read)
                probe.append(row)
                print(f"Full file {work} workers={workers} annual_read={annual_read}: "
                      f"{row['first']['samples_per_s']:.1f}/s first, {row['warm']['samples_per_s']:.1f}/s warm", flush=True)
    report["full_file_probe"] = {"dataset_bytes": output.stat().st_size, "static_cache_bytes": resident,
                                 "open_static_seconds": open_static_seconds,
                                 "runtime_config": options, "seed": seed, "reads": probe}
    report["sequence_read_time_estimates"] = []
    for row in probe:
        if row["case"] in ("calendar", "fixed365") and row["workers"] == options["workers"]:
            records = {str(n): {phase + "_seconds": n / row[phase]["samples_per_s"] for phase in ("first", "warm")}
                       for n in (1_000_000, 10_000_000, 50_000_000)}
            report["sequence_read_time_estimates"].append({"window": row["case"], "workers": row["workers"],
                                                          "batch_size": row["batch_size"], "samples": records})
    report["sequence_estimate_scope"] = "Linear reader-only extrapolation at this workload's locality and cache conditions."
    atomic_json(destination, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="encoding/configs/global_environment_5km.yaml")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--era-cells", type=int, default=8192)
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--sequences", type=int, default=768)
    parser.add_argument("--matrix-only", action="store_true")
    parser.add_argument("--existing", action="store_true", help="Add production-file reads and time estimates to the panel report")
    options = parser.parse_args()
    config = read_config(options.config)
    path = Path(config["output"])
    report = options.report or path.with_suffix(".benchmark.json")
    if options.era_cells < 64 or min(options.points, options.sequences) < 1:
        parser.error("Require at least 64 ERA5 cells and positive workload sizes")
    if options.existing:
        benchmark_existing(config, report.resolve(), seed=options.seed, points=options.points, sequences=options.sequences)
    else:
        benchmark(config, report, seed=options.seed, era_cells=options.era_cells,
                  points=options.points, sequences=options.sequences, run_sweep=not options.matrix_only)


if __name__ == "__main__":
    main()
