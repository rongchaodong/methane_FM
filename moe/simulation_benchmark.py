"""Audit real Simulation coverage and benchmark the online training path."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
import csv
import json
import multiprocessing
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile
from statistics import mean
import subprocess
from threading import Event, Thread
from time import perf_counter

import netCDF4
import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader

from baseline.features import environment_config
from encoding.environment import Environment
from encoding.global_ae_data import dataset_identity
from encoding.global_ae_pool import SoilGrid
from encoding.sources import _axis_indices
from encoding.training import load_config

from .simulation import (FIT_SPLITS, SIMULATION_DIRECTORY, SimulationEpochSampler, SimulationMembers, _report_csv, open_grid,
                         prepare_simulation, require_rectangular_coverage)
from .simulation_coverage import (EXAMPLES, SOIL, audit_site, distribution, geographic_group, geography,
                                  native_registration, plot_coverage, publish_covered_simulation, selection_examples,
                                  summarize_candidate)


def coverage(config, output, workers, geography_dir=None):
    from .global_features import rectangle_index_identity

    data, feature = config["data"], config["feature"]
    ref, manifest = prepare_simulation(data)
    registry, _, _ = environment_config(feature["environment_config"])
    with Environment(feature["environment_nc"]) as environment:
        identity = dataset_identity(environment)
        soil = SoilGrid(environment)
        calendar = [str(environment.dates[0]), str(environment.dates[-1] + 1)]
        soil_observed = environment._take("soil_continuous_valid", slice(None)).astype(bool).any(1)
    masks = np.zeros((soil.raster.height, soil.raster.width), np.uint8)
    soil_files = {}
    for index, name in enumerate(SOIL):
        with rasterio.open(registry.drivers[name].path) as raster:
            if (raster.shape, raster.transform, raster.crs) != (masks.shape, soil.raster.transform, soil.raster.crs):
                raise ValueError(f"Native SoilGrids geometry differs from the indexed NC: {raster.name}")
            values = raster.read(1, masked=True)
            masks |= (~np.ma.getmaskarray(values) & np.isfinite(values.data)).astype(np.uint8) << index
            soil_files[name] = {"path": str(Path(raster.name).resolve()), "nodata": raster.nodata}
    del values
    joint_ids = np.flatnonzero(masks.ravel() == 63)
    soil_ids = {"joint_soil_pixels": len(joint_ids), "nc_soil_ids": len(soil.ids),
                "missing_from_nc": len(np.setdiff1d(joint_ids, soil.ids, assume_unique=True)),
                "extra_in_nc": len(np.setdiff1d(soil.ids, joint_ids, assume_unique=True)),
                "nc_with_valid_projection_and_era5": int(soil.mapped.sum()),
                "mapped_nc_pixels_with_observed_soil": int((soil.mapped & soil_observed).sum())}
    land, lakes, geography_identity = geography(geography_dir)
    audit_site.inputs = (soil, masks.ravel(), land, lakes)
    records, grids, all_bounds = {}, {}, set()
    for product, row in manifest["products"].items():
        grid = open_grid(product, manifest["settings"]["inputs"][product])
        grids[product] = grid
        n = len(grid.lat) * len(grid.lon)
        for split, part in row["splits"].items():
            dataset = SimulationMembers(grid, Path(ref["path"]).parent / part["file"], part)
            labels, positive = np.zeros(n, np.int64), np.zeros(n, np.int64)
            for left in range(0, len(dataset), 1_000_000):
                rows = dataset.rows[left:left + 1_000_000]
                labels += np.bincount(rows["cell"], minlength=n)
                if product == "tem_emission":
                    positive += np.bincount(rows["cell"][rows["label"] > 0], minlength=n)
            positions = np.flatnonzero(labels)
            bounds = [(float(grid.lat[cell // len(grid.lon)]), float(grid.lon[cell % len(grid.lon)]),
                       *grid.support) for cell in positions]
            records[product, split] = (dataset, labels, positive, positions, bounds)
            all_bounds.update(bounds)
    coordinates = native_registration(grids, registry)
    print(f"Native registration mask checks: {coordinates['native_mask_comparison']}", flush=True)
    all_bounds = sorted(all_bounds | set(EXAMPLES.values()))
    print(f"Auditing {len(all_bounds):,} distinct native rectangles with {workers} readers", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        spatial = dict(zip(all_bounds, pool.map(audit_site, all_bounds, chunksize=128)))
    mapped_ids = [spatial[bounds].pop("mapped_ids") for bounds in all_bounds]
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "rectangle-index.npz", coordinates=np.asarray(all_bounds),
                        offsets=np.r_[0, np.cumsum([len(ids) for ids in mapped_ids])],
                        ids=np.concatenate(mapped_ids), identity=json.dumps(rectangle_index_identity(identity), sort_keys=True))
    full_bounds = set().union(*(set(row[-1]) for row in records.values()))
    report = {"manifest": ref, "environment": identity, "environment_calendar_start_stop": calendar,
              "coordinates": coordinates, "native_soil_files": soil_files, "soil_inventory": soil_ids,
              "native_soil_raster": {"shape": list(masks.shape), "affine": list(soil.raster.transform)[:6],
                                     "crs": soil.raster.crs.to_string()},
              "geography": geography_identity, "unit": manifest["products"]["tem_emission"]["output_unit"],
              "wetland_evidence": "Positive TEM emission label, which can overlap non-wetland surface classes.",
              "spatial_method": "Production analytic IGH row intersection versus densified WGS84 boundaries "
                                "projected by GDAL and independently rasterized onto the native grid.",
              "geometry_comparison": {
                  "unique_labeled_rectangles": len(full_bounds),
                  "coverage_disagreements": sum(spatial[b]["reason"] == "projection_or_mapping_disagreement"
                                               for b in full_bounds),
                  "different_raw_pixel_sets": sum(spatial[b]["raster_pixel_difference_count"] > 0 for b in full_bounds),
                  "different_mapped_pixel_sets": sum(spatial[b]["mapped_pixel_difference_count"] > 0 for b in full_bounds),
                  "adjudicated_raw_pixel_set_disagreements": sum(
                      spatial[b]["adjudicated_raster_pixel_difference_count"] > 0 for b in full_bounds),
                  "adjudicated_mapped_pixel_set_disagreements": sum(
                      spatial[b]["adjudicated_mapped_pixel_difference_count"] > 0 for b in full_bounds)},
              "products": {}}
    eligible, candidate_records = {}, {}
    footprint, location_rows = {}, []
    for (product, split), (dataset, labels, positive, positions, bounds) in records.items():
        loc_stats, sample_stats = Counter(), Counter()
        examples = {}
        mapped_mask = np.zeros(len(labels), bool)
        geography_stats = Counter()
        for cell, location in zip(positions, bounds):
            site = spatial[location]
            reason, soil_vars, n_mapped = (site[key] for key in ("reason", "native_variables", "mapped_pixels"))
            mapped_mask[cell] = bool(n_mapped)
            footprint.setdefault(product, {})[location] = bool(n_mapped)
            soil_class = "all_soil_missing" if soil_vars == 0 else "partial_soil" if soil_vars < 6 else "all_soil_present"
            for key in ("total", "mapped" if n_mapped else "unmapped", soil_class):
                loc_stats[key] += 1
                sample_stats[key] += int(labels[cell])
            if not n_mapped:
                grid = dataset.grid
                yi, xi = divmod(cell, len(grid.lon))
                lat, lon, dy, dx = location
                for key in (*geographic_group(site), *(("abs_lat_at_least_60",) if abs(lat) >= 60 else ())):
                    geography_stats[key] += 1
                loc_stats[reason] += 1
                sample_stats[reason] += int(labels[cell])
                values = {"product": product, "split": split, "native_cell": int(cell), "lat": lat, "lon": lon,
                          "raw_lat": float(grid.raw_lat[yi]), "raw_lon": float(grid.raw_lon[xi]),
                          "south": lat - dy/2, "north": lat + dy/2, "west": lon - dx/2, "east": lon + dx/2,
                          "labels": int(labels[cell]), "positive_labels": int(positive[cell]), **site}
                location_rows.append(values)
                group = examples.setdefault(reason, [])
                if len(group) < 5:
                    group.append(values)
            if positive[cell]:
                sample_stats["positive_daily_emission"] += int(positive[cell])
                loc_stats["positive_daily_emission"] += 1
                if not n_mapped:
                    sample_stats["unmapped_positive_daily_emission"] += int(positive[cell])
                    loc_stats["unmapped_positive_daily_emission"] += 1
        original = manifest["products"][product]["splits"][split]
        row = {"locations": dict(loc_stats), "samples": dict(sample_stats), "unmapped_geography": dict(geography_stats),
               "unmapped_location_fraction": loc_stats["unmapped"] / loc_stats["total"],
               "unmapped_sample_fraction": sample_stats["unmapped"] / sample_stats["total"], "examples": examples,
               "selection_effect": distribution(dataset, mapped_mask, positions, product, split, original)}
        report["products"].setdefault(product, {})[split] = row
        key = f"{product}_{split}"
        eligible[key] = mapped_mask
        candidate_records[key] = dataset.rows[~mapped_mask[dataset.rows["cell"]]]
        print(f"{product}/{split}: {sample_stats['mapped']:,}/{len(dataset):,} mapped samples; "
              f"{loc_stats['mapped']:,}/{len(positions):,} mapped locations", flush=True)
    report["independent_examples"] = selection_examples(records, spatial)
    report["original"] = {key: manifest[key] for key in ("label_normalization", "ratios", "intersections")}
    options = config["training"]["common"] | config["training"]["pretrain"]
    report["candidate_if_excluded"] = summarize_candidate(report["products"], options["batch_size"],
                                                          options["samples_per_epoch"])
    (output / "coverage.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _report_csv(output / "coverage.csv", report)
    np.savez(output / "coverage-locations.npz", **eligible)
    np.savez_compressed(output / "audit-unmapped-labels.npz", **candidate_records)
    if location_rows:
        with (output / "audit-unmapped-locations.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=location_rows[0])
            writer.writeheader()
            writer.writerows(location_rows)
    if land is not None:
        plot_coverage(output, footprint, land, lakes)
    return report


def _mapped_ranks(dataset, mapped, count, rng):
    needed = min(len(dataset), max(count + 100, count * 2))
    candidates = rng.choice(len(dataset), size=needed, replace=False, shuffle=True)
    selected = candidates[mapped[dataset.rows["cell"][candidates]]][:count]
    if len(selected) != count:
        raise ValueError("The coverage audit has too few mapped members for this diagnostic panel")
    return selected


class TimedLabels:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitems__(self, indices):
        start = perf_counter()
        samples = [self.dataset[index] for index in indices]
        samples[0]["label_read_seconds"] = perf_counter() - start
        return samples


class CudaProfile:
    def __init__(self):
        self.batches = []

    def start(self, batch, wait):
        self.batches.append(({**batch["profile"], "loader_wait_seconds": wait}, {}))
        self.mark("start")

    def mark(self, name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.batches[-1][1][name] = event

    def results(self):
        torch.cuda.synchronize()
        rows = []
        for cpu, marks in self.batches:
            gpu = {}
            for left, right, name in (("start", "transfer", "transfer"), ("transfer", "encoder", "encoder"),
                                      ("encoder", "moe_forward", "moe_forward"),
                                      ("moe_forward", "loss", "loss"), ("loss", "optimizer", "backward_optimizer")):
                if right in marks:
                    gpu[f"{name}_seconds"] = marks[left].elapsed_time(marks[right]) / 1000
            rows.append({**cpu, **gpu})
        return rows


class ResourceProfile:
    def __init__(self):
        self.stop = Event()
        self.rows = []
        self.thread = Thread(target=self.measure, daemon=True)

    def measure(self):
        while not self.stop.is_set():
            output = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                              "--format=csv,noheader,nounits"], text=True)
            utilization, memory = map(int, output.splitlines()[0].split(","))
            pss = 0
            pids = [Path("/proc/self"), *(Path(f"/proc/{p.pid}") for p in multiprocessing.active_children())]
            for proc in pids:
                try:
                    for line in (proc / "smaps_rollup").read_text().splitlines():
                        if line.startswith("Pss:"):
                            pss += int(line.split()[1])
                            break
                except (FileNotFoundError, ProcessLookupError):
                    continue
            self.rows.append((utilization, memory, pss / 1024))
            self.stop.wait(.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def summary(self):
        if not self.rows:
            return {}
        rates, vram, memory = map(np.asarray, zip(*self.rows))
        return {"gpu_utilization_percent": float(rates.mean()), "gpu_utilization_max_percent": int(rates.max()),
                "gpu_utilization_observations": len(rates), "device_peak_mib": int(vram.max()),
                "cpu_pss_peak_mib": float(memory.max())}


def _case(dataset, panels, collator, model, provider, criterion, options, workers, *, training=True):
    from encoding.training import to_device
    from .training import _optimizer, run_epoch

    device = next(model.parameters()).device
    loader = DataLoader(TimedLabels(dataset), batch_sampler=panels, collate_fn=collator,
                        num_workers=workers, pin_memory=True,
                        **({"prefetch_factor": options.get("prefetch_factor", 1)} if workers else {}))
    optimizer = _optimizer(model, criterion, options) if training else None
    cuda = CudaProfile()
    resources = ResourceProfile()
    torch.cuda.reset_peak_memory_stats()
    nfs_before = _nfs_reads()
    started = perf_counter()
    split_batches = options.get("split_feature_batches", False)

    def optimizer_batches(source):
        before = perf_counter()
        for raw in source:
            cuda.start(raw, perf_counter() - before)
            inputs = to_device(raw.pop("environment"), device, non_blocking=True)
            cuda.mark("transfer")
            vectors = provider(inputs)
            cuda.mark("encoder")
            del inputs
            raw.pop("profile")
            for first in range(0, len(vectors), options["batch_size"]):
                selected = slice(first, first + options["batch_size"])
                yield {key: value[selected] for key, value in raw.items()} | {"latent": vectors[selected]}
            before = perf_counter()

    try:
        # Fork CPU readers before starting the resource sampler thread.
        iterator = iter(loader)
        with resources:
            sequence = optimizer_batches(iterator) if split_batches else iterator
            metrics = run_epoch(model, provider, criterion, sequence, device, torch.bfloat16,
                                optimizer=optimizer, options=options, strict_batches=True,
                                profile=None if split_batches else cuda)
            batches = cuda.results()
        seconds = perf_counter() - started
        nfs = {mount: {key: value - nfs_before.get(mount, {}).get(key, 0) for key, value in stats.items()}
               for mount, stats in _nfs_reads().items()}
        return {"status": "ok", "batches": batches, "metrics": metrics, "elapsed_seconds": seconds,
                "samples_per_second": metrics["samples"] / seconds,
                "gpu_allocated_peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
                "gpu_reserved_peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
                "nfs_mount_reads": nfs, **resources.summary()}
    except torch.cuda.OutOfMemoryError as error:
        return {"status": "cuda_oom", "error": str(error)}
    except RuntimeError as error:
        if "DataLoader worker" not in str(error):
            raise
        return {"status": "reader_failed", "error": str(error), **resources.summary()}
    finally:
        del iterator
        torch.cuda.empty_cache()


def _nfs_reads():
    result = {}
    for group in Path("/proc/self/mountstats").read_text().split("device ")[1:]:
        header, *fields = group.splitlines()
        if " with fstype nfs" not in header:
            continue
        mount = header.split(" mounted on ")[1].split(" with fstype ")[0]
        if not mount.startswith("/common"):
            continue
        for line in fields:
            key, _, values = line.strip().partition(":")
            if key == "bytes":
                result.setdefault(mount, {})["server_read_bytes"] = int(values.split()[4])
            if key == "READ":
                numbers = list(map(int, values.split()))
                result.setdefault(mount, {}).update(read_rpcs=numbers[0], read_rpc_execution_ms=numbers[7])
    return result


def performance_panel(snapshot, masks, products, role, batch_size, batches, *, locality=True, sampler_batch_size=None):
    from .data import MoEDatasetAdapter

    ref, manifest = snapshot
    root = Path(ref["path"]).parent
    rng = np.random.default_rng(42)
    available = {name: manifest["products"][name]["splits"][role]["valid_labels"] for name in products}
    # Keep the panel globally drawn. Local ordering is confined to the same
    # bounded block size as training and the measured batches span the calendar.
    sampler_batch_size = sampler_batch_size or batch_size
    total = max(batch_size * batches, sampler_batch_size * SimulationEpochSampler.locality_batches)
    segments = []
    for name, count in available.items():
        grid = open_grid(name, manifest["settings"]["inputs"][name])
        descriptor = manifest["products"][name]["splits"][role]
        dataset = SimulationMembers(grid, root / descriptor["file"], descriptor)
        mask = masks[f"{name}_{role}"]
        counts = np.bincount(dataset.rows["cell"], minlength=len(mask))
        chosen = min(int(counts[mask].sum()), max(1, round(total * count / sum(available.values()))))
        panel = _mapped_ranks(dataset, mask, chosen, rng)
        segments.append(SimulationMembers(grid, dataset.path, descriptor, indices=panel))
        dataset.close()
    combined = MoEDatasetAdapter(segments, {})
    if len(combined) < batch_size * batches:
        raise ValueError(f"The selected real panel cannot supply {batches} full batches of {batch_size}")
    sampler = SimulationEpochSampler(combined, sampler_batch_size)
    sampler.set_epoch(0)
    order = sampler.order
    whole = order[:len(order) // batch_size * batch_size].reshape(-1, batch_size)
    years = np.array([combined[int(i)]["query"].start_time.year for i in whole[:, batch_size // 2]])
    selected = whole[years.argsort(kind="stable")[np.linspace(0, len(whole) - 1, batches, dtype=int)]]
    if not locality:
        selected = rng.permutation(selected.ravel()).reshape(selected.shape)
    records = {}
    for segment, left, right in zip(segments, [0, *combined.ends[:-1]], combined.ends):
        pick = selected[(selected >= left) & (selected < right)] - left
        rows = segment.members_at(pick)
        records[segment.grid.product] = {"samples": len(rows), "locations": int(len(np.unique(rows["cell"]))),
                                         "years": np.unique(segment.grid.period_years[rows["period"]]).tolist()}
    return combined, selected.tolist(), records


def profile_features(config, output, coverage_dir, workers, batch_size, batches, products, *,
                     modes, optimize=False, prefetch=1, role="train", pixel_batch_size=None, locality=True,
                     optimizer_batch_size=None, native_raw=False):
    from .global_features import load_feature_provider
    from .model import ContinualMethaneMoE
    from .training import _make_criterion

    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device("cuda", torch.cuda.current_device())
    active = prepare_simulation(config["data"])
    ref, manifest = active
    if json.loads((coverage_dir / "coverage.json").read_text())["manifest"] != ref:
        raise ValueError("Benchmark coverage audit has a different Simulation manifest")
    with np.load(coverage_dir / "coverage-locations.npz", allow_pickle=False) as saved:
        dataset, panels, records = performance_panel(active, saved, products, role, batch_size, batches, locality=locality,
                                                     sampler_batch_size=optimizer_batch_size)
    feature = dict(config["feature"])
    if native_raw:
        feature.pop("preaggregated_environment", None)
    rectangle_index = coverage_dir / "rectangle-index.npz"
    if optimize and rectangle_index.is_file():
        feature = feature | {"rectangle_index": str(rectangle_index)}
    if pixel_batch_size:
        feature = feature | {"pixel_batch_size": pixel_batch_size}
    provider = load_feature_provider(feature).to(device)
    options = config["training"]["common"] | config["training"]["pretrain"] | {
        "batch_size": optimizer_batch_size or batch_size, "sample_equal_loss": True, "prefetch_factor": prefetch,
        "split_feature_batches": bool(optimizer_batch_size and optimizer_batch_size != batch_size),
    }
    report = {"manifest": ref, "device": torch.cuda.get_device_name(), "optimized": optimize,
              "preaggregated_environment": feature.get("preaggregated_environment"),
              "workers": workers, "prefetch_factor": prefetch, "batch_size": batch_size,
              "optimizer_batch_size": options["batch_size"], "feature_sha256": provider.provenance["feature_sha256"],
              "pixel_batch_size": provider.source.pixel_batch_size, "locality": locality, "panel": records, "cases": []}
    output.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        configurations = [(batch_size, panels, options)]
        if options["split_feature_batches"]:
            small = options["batch_size"]
            split = [panel[start:start + small] for panel in panels for start in range(0, len(panel), small)]
            configurations.insert(0, (small, split, options | {"split_feature_batches": False}))
        for fetch, order, case_options in configurations:
            torch.manual_seed(42)
            model = ContinualMethaneMoE(latent_dim={"raw": 103, "ae": 32, "both": 135}[mode], **config["moe"],
                                       label_normalization=manifest["label_normalization"]).to(device)
            criterion = _make_criterion(case_options, model, device)
            print(f"{'/'.join(products)} {role} | {mode} | optimized={optimize} | batch {fetch} | "
                  f"{workers} workers, prefetch {prefetch} | {records}", flush=True)
            with closing(provider.make_collator(profile=True, mode=mode, optimize=optimize)) as collator:
                result = _case(dataset, order, collator, model, provider, criterion, case_options, workers,
                               training=role == "train")
            report["cases"].append({"mode": mode, "product": "+".join(products), "role": role, "batch_size": fetch,
                                    "optimizer_batch_size": options["batch_size"], **result})
            write_benchmark(output, report)
            print(f"{mode}: {result.get('samples_per_second', 0):.2f} samples/s ({result['status']})", flush=True)
    dataset.close()
    return report


def _numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def write_benchmark(output, report):
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False, default=_numpy_scalar) + "\n")
    columns = ("product", "role", "mode", "batch_size", "status", "locations", "years", "samples_per_second",
               "label_read_seconds", "environment_read_seconds", "nc_prepare_seconds", "raw_read_seconds",
               "raw_extract_seconds", "loader_wait_seconds", "transfer_seconds", "encoder_seconds",
               "moe_forward_seconds", "loss_seconds", "backward_optimizer_seconds", "gpu_allocated_peak_mib",
               "gpu_reserved_peak_mib", "cpu_pss_peak_mib", "gpu_utilization_percent")
    with (output / "benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for case in report["cases"]:
            row = {}
            for name in columns:
                if name in case:
                    row[name] = case[name]
                else:
                    values = [batch[name] for batch in case.get("batches", ()) if name in batch]
                    if values:
                        row[name] = mean(values)
            writer.writerow(row)


def benchmark(config, output, coverage_dir, workers, batch_sizes, batches, products, *, locality=True):
    from .data import MoEDatasetAdapter
    from .global_features import load_feature_provider
    from .model import ContinualMethaneMoE
    from .training import _make_criterion

    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device("cuda", torch.cuda.current_device())
    ref, manifest = prepare_simulation(config["data"])
    with np.load(coverage_dir / "coverage-locations.npz", allow_pickle=False) as archive:
        masks = dict(archive)
    coverage_report = json.loads((coverage_dir / "coverage.json").read_text())
    if coverage_report["manifest"] != ref:
        raise ValueError("Benchmark coverage audit has a different Simulation manifest")
    provider = load_feature_provider(config["feature"]).to(device)
    collator = provider.make_collator(profile=True)
    model = ContinualMethaneMoE(latent_dim=135, **config["moe"],
                               label_normalization=manifest["label_normalization"]).to(device)
    options = config["training"]["common"] | config["training"]["pretrain"] | {"sample_equal_loss": True}
    criterion = _make_criterion(options, model, device)
    report = {"manifest": ref, "device": torch.cuda.get_device_name(),
              "weights_sha256": provider.provenance["weights_sha256"],
              "feature_sha256": provider.provenance["feature_sha256"],
              "sampling": "Uniform real manifest ranks conditioned on mapped rectangles.",
              "ordering": "Locality-aware within sampled blocks" if locality else "Unsorted global random ranks",
            "benchmark_batch_selection": "Evenly spaced batch median years for panels of three or more batches",
              "workers": workers, "pin_memory": True, "prefetch_factor": 1, "pixel_batch_size": provider.source.pixel_batch_size,
              "batches_per_case": batches, "cases": []}
    output.mkdir(parents=True, exist_ok=True)
    for product in products:
        for role in FIT_SPLITS:
            descriptor = manifest["products"][product]["splits"][role]
            grid = open_grid(product, manifest["settings"]["inputs"][product])
            dataset = SimulationMembers(grid, Path(ref["path"]).parent / descriptor["file"], descriptor)
            rng = np.random.default_rng(42)
            sizes = batch_sizes if role == "train" else [2048]
            mask = masks[f"{product}_{role}"]
            available = coverage_report["products"][product][role]["samples"]["mapped"]
            for size in sizes:
                count = min(available, size * (SimulationEpochSampler.locality_batches if locality else batches))
                if count < size * batches:
                    raise ValueError(f"Too few mapped {product}/{role} members for {batches} batches of {size}")
                panel = _mapped_ranks(dataset, mask, count, rng)
                if locality:
                    selected = SimulationMembers(grid, dataset.path, descriptor, indices=panel)
                    sampler = SimulationEpochSampler(MoEDatasetAdapter([selected], {}), size)
                    sampler.set_epoch(0)
                    ordered = panel[sampler.order]
                    if batches >= 3:
                        whole = ordered[:len(ordered) // size * size].reshape(-1, size)
                        years = grid.period_years[dataset.rows["period"][whole[:, size // 2]]]
                        anchors = np.linspace(0, len(whole) - 1, batches, dtype=np.int64)
                        ordered = whole[years.argsort(kind="stable")[anchors]].ravel()
                else:
                    ordered = panel
                batch_rows = ordered[:size * batches].reshape(batches, size).tolist()
                rows = dataset.rows[ordered[:size * batches]]
                print(f"Benchmark {product}/{role} batch {size} with {workers} readers", flush=True)
                result = _case(dataset, batch_rows, collator, model, provider, criterion,
                               options | {"batch_size": size}, workers, training=role == "train")
                report["cases"].append({"product": product, "role": role, "batch_size": size,
                                        "locations": int(len(np.unique(rows["cell"]))),
                                        "years": np.unique(grid.period_years[rows["period"]]).tolist(), **result})
                write_benchmark(output, report)
                print(f"{product}/{role} batch {size}: {result.get('samples_per_second', 0):.2f} samples/s "
                      f"({result['status']})", flush=True)
            dataset.close()
    collator.close()
    return report


def _equal_state(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal_state(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_equal_state(a, b) for a, b in zip(left, right))
    return left == right


def smoke(config, output, coverage_dir):
    from baseline.manifests import load_manifest, partitions
    from baseline.raw_ablation import open_raw_cache
    from encoding.global_ae import load_frozen_encoder
    from encoding.global_ae_downstream import _embedding_checksum
    from encoding.global_ae_pool import FrozenQueryEncoder
    from encoding.training import seed_everything, to_device
    from .checkpoint import load_checkpoint, restore_model
    from .data import cache_query_key
    from .global_features import load_feature_provider
    from .model import ContinualMethaneMoE
    from .training import _make_criterion, run_epoch, run_training

    torch.set_num_threads(2)
    ref, manifest = prepare_simulation(config["data"])
    if json.loads((coverage_dir / "coverage.json").read_text())["manifest"] != ref:
        raise ValueError("Smoke coverage audit has a different Simulation manifest")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    ranks, records = {}, {}
    missing_sample = None
    sizes = {"train": (69, 25, 2), "validation": (22, 11, 3)}
    products = ("tem_emission", "tem_uptake", "memo_uptake")
    with np.load(coverage_dir / "coverage-locations.npz", allow_pickle=False) as masks:
        for role, quotas in sizes.items():
            ranks[role], records[role] = {}, {}
            for product, count in zip(products, quotas):
                descriptor = manifest["products"][product]["splits"][role]
                grid = open_grid(product, manifest["settings"]["inputs"][product])
                dataset = SimulationMembers(grid, Path(ref["path"]).parent / descriptor["file"], descriptor)
                ranks[role][product] = _mapped_ranks(dataset, masks[f"{product}_{role}"], count, rng)
                records[role][product] = [dataset[int(rank)] for rank in ranks[role][product]]
                if role == "validation" and product == "tem_emission":
                    absent = np.flatnonzero(~masks[f"{product}_{role}"][dataset.rows["cell"]])
                    if len(absent):
                        missing_sample = dataset[int(absent[0])]
                dataset.close()
    settings = deepcopy(config)
    pretrain = settings["training"]["pretrain"]
    pretrain.update(batch_size=24, num_workers=2, checkpoint_interval_steps=1, log_interval_steps=1,
                    growth={**pretrain["growth"], "warmup_steps": 1})
    continuous = output / "continuous"
    interrupted = output / "resume"
    run_training(settings, "pretrain", output_dir=continuous, simulation_panel=ranks)
    run_training(settings, "pretrain", output_dir=interrupted, simulation_panel=ranks, stop_after_steps=1)
    copyfile(interrupted / "last.pt", interrupted / "first_step.pt")
    partial = load_checkpoint(interrupted / "last.pt")
    resume_settings = deepcopy(settings)
    resume_settings["feature"].pop("rectangle_index", None)
    run_training(resume_settings, "pretrain", resume=interrupted / "last.pt", output_dir=interrupted,
                 simulation_panel=ranks)
    final = load_checkpoint(continuous / "last.pt")
    resumed = load_checkpoint(interrupted / "last.pt")
    assert partial["progress"]["simulation_sampling"]["cumulative_unique_samples"] == 24
    assert _equal_state(final["model"], resumed["model"]) and _equal_state(final["optimizer"], resumed["optimizer"])
    assert final["progress"]["simulation_sampling"] == resumed["progress"]["simulation_sampling"]

    device = torch.device("cuda", torch.cuda.current_device())
    seed_everything(42)
    provider = load_feature_provider(config["feature"]).to(device)
    baseline = ContinualMethaneMoE(latent_dim=135, **config["moe"],
                                  label_normalization=manifest["label_normalization"]).to(device)
    assert _equal_state(provider.state_dict(), {k: v.to(device) for k, v in final["encoder"].items()})
    assert all(not parameter.requires_grad for parameter in provider.parameters()) and not provider.training
    model = restore_model(final).to(device)
    modules = {name: any(not torch.equal(a, b) for a, b in zip(getattr(baseline, name).parameters(),
                                                              getattr(model, name).parameters()))
               for name in ("shared", "router", "experts") if getattr(model, name) is not None}
    assert all(modules.values()) and model.signatures.weight.dtype == torch.float64
    assert float(model.signatures.weight.sum()) > 0
    criterion = _make_criterion(final["effective_config"]["training"], model, device)
    frozen_model = deepcopy(model.state_dict())
    validation = [sample for rows in records["validation"].values() for sample in rows]

    baseline_config = load_config("baseline/configs/temporal.yaml")
    observation, raw_cache_values, embedding_cache_values, point_coverage = [], [], [], {}
    feature = config["feature"]
    downstream = Path(feature["checkpoint"]).parent / "downstream" / "results.json"
    downstream_results = json.loads(downstream.read_text())
    assert downstream_results["encoder_sha256"] == provider.provenance["checkpoint_sha256"]
    with closing(provider.make_collator(profile=True)) as collator:
        with Environment(feature["environment_nc"]) as env:
            from encoding.global_ae_fallback import NativePointFallback

            fallback = NativePointFallback(env, provider.registry, provider.sampling,
                                           feature["point_fallback_dir"], dataset_identity(env), persist=False)
            with closing(fallback):
                pool = FrozenQueryEncoder(env, load_frozen_encoder(feature["checkpoint"], device), fallback=fallback)
                for product in ("fluxnet", "chamber"):
                    archived = load_manifest(baseline_config["manifest_dir"], product)
                    parts = partitions(Path(baseline_config["manifest_dir"]), archived, product, roles=("testing",))
                    rows = parts[0][0][0]
                    provenance = downstream_results["embedding_caches"][product]
                    cached = torch.load(provenance["path"], map_location="cpu", weights_only=True)
                    assert _embedding_checksum(cached) == provenance["content_sha256"]
                    cache_index = {key: index for index, key in enumerate(cached["query_keys"])}
                    chosen = {}
                    for index in rng.permutation(len(rows)):
                        sample = rows[int(index)]
                        slot = cache_index[cache_query_key(sample["query"])]
                        soil = int(cached["soil_variables"][slot])
                        group = "nc" if not cached["fallback"][slot] else (
                            "fallback_no_soil" if soil == 0 else "fallback_partial_soil" if soil < 6 else "fallback_full_soil")
                        if group not in chosen:
                            chosen[group] = sample, slot
                        if len(chosen) == 4:
                            break
                    samples, slots = zip(*chosen.values())
                    observation.extend(samples)
                    embedding_cache_values.extend(cached["vectors"][list(slots)])
                    point_coverage[product] = {kind: int(cached["soil_variables"][slot]) for kind, (_, slot) in chosen.items()}
                    with closing(open_raw_cache(baseline_config, archived, product, provider.registry, provider.sampling)) as cache:
                        raw_cache_values.extend(cache.read(samples))
                point_batch = collator(observation)
                point_vectors = provider(to_device(point_batch["environment"], device))
                assert torch.isfinite(point_vectors).all()
                cache_raw = torch.stack(raw_cache_values).float()
                raw_cache_delta = float((point_vectors[:, :103].cpu() - cache_raw).abs().max())
                point_delta = float((torch.stack(embedding_cache_values) - point_vectors[:, 103:].cpu()).abs().max())
                torch.testing.assert_close(point_vectors[:, :103].cpu().half().float(), cache_raw, atol=.002, rtol=.001)
                assert point_delta < .002

                # Include overlapping queries in the same pixel-year so the
                # independent reference also checks the GRU reuse branch.
                grid = open_grid("tem_emission", manifest["settings"]["inputs"]["tem_emission"])
                desc = manifest["products"]["tem_emission"]["splits"]["train"]
                daily = SimulationMembers(grid, Path(ref["path"]).parent / desc["file"], desc)
                rank = ranks["train"]["tem_emission"][0]
                cell = daily.rows[rank]["cell"]
                start = np.searchsorted(daily.rows["cell"], cell)
                nearby = [daily[i] for i in range(max(start, rank - 1), rank + 2) if daily.rows[i]["cell"] == cell]
                rectangle = [*nearby, *(sample for product in products for sample in records["train"][product][:3])]
                daily.close()
                weather = collator.weather
                source = weather._open(weather.drivers[0].path.format(year=1979))
                for product in products:
                    for sample in records["train"][product]:
                        q = sample["query"]
                        y = _axis_indices(source["lat"], source["lat_bounds"], q.lat, q.delta_lat,
                                          weather.spec.resolution[0], "intersects")
                        x = _axis_indices(source["lon"], source["lon_bounds"], q.lon, q.delta_lon,
                                          weather.spec.resolution[1], "intersects", longitude=True)
                        if np.any(weather.compact[y[:, None] * weather.shape[1] + x] < 0):
                            rectangle.append(sample)
                            break
                rect_batch = collator(rectangle)
                rect_vectors = provider(to_device(rect_batch["environment"], device))
                # Compare both read plans on the same open NetCDF handle.
                rectangle_index = collator.rectangles
                aggregate = collator.aggregate
                collator.rectangles, collator.optimize, collator.aggregate = {}, False, None
                try:
                    legacy = collator(rectangle)
                finally:
                    collator.rectangles, collator.optimize, collator.aggregate = rectangle_index, True, aggregate
                legacy_vectors = provider(to_device(legacy["environment"], device))
                before_after_diff = (rect_vectors - legacy_vectors).abs().amax(0)
                assert float(before_after_diff[:103].max()) <= 5e-6
                assert float(before_after_diff[103:].max()) <= 5e-5
                independent = pool.encode(rect_batch["query"])
                rect_delta = float(np.abs(independent["vectors"] - rect_vectors[:, 103:].cpu().numpy()).max())
                with closing(provider.make_gatherer()) as original:
                    raw_reference = provider.source.raw.extract(original.gather_sequences(rect_batch["query"]))
                raw_delta = float((raw_reference - rect_vectors[:, :103].cpu()).abs().max())
                assert independent["valid"].all() and torch.isfinite(rect_vectors).all()
                assert rect_delta < .002 and raw_delta <= 5e-6
                assert rect_batch["profile"]["unique_pixel_years"] < rect_batch["profile"]["pixel_query_years"]
                if aggregate is None:
                    assert rect_batch["profile"]["raw_era5_source_fallback_pairs"] > 0
                else:
                    assert rect_batch["profile"]["raw_preaggregated_queries"] == len(rectangle)
                    assert not rect_batch["profile"].get("native_weather_read_calls")
                for product in products:
                    grid = open_grid(product, manifest["settings"]["inputs"][product])
                    periods = {row[0]: index for index, row in enumerate(grid.dates)}
                    for sample in (row for row in rectangle if row["product"] == product):
                        q = sample["query"]
                        time = periods[q.start_time]
                        y = np.flatnonzero(grid.lat == q.lat)[0]
                        x = np.flatnonzero(grid.lon == q.lon)[0]
                        with netCDF4.Dataset(grid.files[grid.dates[time][1]]) as native:
                            original = grid.sample(time, y * len(grid.lon) + x, native[grid.options["variable"]])
                        assert original["quality_mask"] and original["query"] == q and original["target"] == sample["target"]

        if missing_sample is not None:
            try:
                collator([missing_sample])
            except ValueError as error:
                if "No mapped 5 km pixels" not in str(error):
                    raise
            else:
                raise AssertionError("A labeled rectangle without 5 km coverage reached the model")

        evaluated = run_epoch(model, provider, criterion, [collator(validation)], device, torch.bfloat16,
                              strict_batches=True)
        assert _equal_state(frozen_model, model.state_dict()) and evaluated["samples"] == len(validation)
    report = {"scope": "Mapped diagnostic panels from the published Simulation manifest", "manifest": ref,
              "train": sizes["train"], "validation": sizes["validation"], "products": products,
              "point_coverage": point_coverage, "point_raw_cache_max_abs": raw_cache_delta,
              "point_embedding_max_abs": point_delta, "rectangle_rows": len(rectangle),
              "rectangle_raw_max_abs": raw_delta, "rectangle_embedding_max_abs": rect_delta,
              "optimized_vs_baseline_raw_max_abs": float(before_after_diff[:103].max()),
              "optimized_vs_baseline_embedding_max_abs": float(before_after_diff[103:].max()),
              "reuse": rect_batch["profile"], "shape": list(rect_vectors.shape), "dtype": str(rect_vectors.dtype),
              "native_labels_checked": len(rectangle), "unmapped_rectangle_rejected": missing_sample is not None,
              "feature_range": [float(rect_vectors.min()), float(rect_vectors.max())],
              "frozen_encoder_unchanged": True, "updated": modules, "validation_state_unchanged": True,
              "resume_model_optimizer_and_order_equal": True, "validated_optimizer_steps": final["progress"]["optimizer_steps"],
              "epoch": final["progress"]["history"][-1]}
    (output / "correctness.json").write_text(json.dumps(report, indent=2, allow_nan=False, default=_numpy_scalar) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "epoch"}, indent=2,
                     default=_numpy_scalar), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["coverage", "benchmark", "smoke", "profile", "publish"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--coverage-dir", type=Path)
    parser.add_argument("--geography-dir", type=Path, help="Directory with Natural Earth 1:50m land and lakes GeoJSON.")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[512, 1024, 2048, 4096])
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--products", nargs="+", default=["tem_emission", "tem_uptake", "memo_uptake"])
    parser.add_argument("--locality", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--modes", nargs="+", choices=("raw", "ae", "both"), default=["raw", "ae", "both"])
    parser.add_argument("--optimize", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--native-raw", action="store_true", help="Profile the original RawDrivers source reads.")
    parser.add_argument("--prefetch", type=int, default=1)
    parser.add_argument("--pixel-batch-size", type=int)
    parser.add_argument("--optimizer-batch-size", type=int, help="Split a diagnostic feature batch into optimizer steps.")
    parser.add_argument("--role", choices=FIT_SPLITS, default="train")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command != "coverage" and args.output_dir is None:
        parser.error(f"{args.command} requires --output-dir")
    if args.command == "coverage":
        manifest_dir = Path(config["data"].get("simulation_manifest_dir", SIMULATION_DIRECTORY))
        if args.output_dir is None and config["data"].get("simulation_require_nc_coverage"):
            ref, _ = prepare_simulation(config["data"])
            _, report = require_rectangular_coverage(ref, config["feature"]["environment_nc"])
            print(json.dumps(report, indent=2))
        else:
            coverage(config, args.output_dir or manifest_dir / "coverage", args.workers, args.geography_dir)
    elif args.command == "publish":
        if args.coverage_dir is None:
            parser.error("Publish requires --coverage-dir and a config pointing at the original Simulation manifest")
        ref, _ = publish_covered_simulation(config, args.coverage_dir, args.output_dir)
        print(json.dumps(ref, indent=2))
    elif args.command == "benchmark":
        if args.coverage_dir is None:
            parser.error("Benchmark requires --coverage-dir")
        benchmark(config, args.output_dir, args.coverage_dir, args.workers, args.batch_sizes,
                  args.batches, args.products, locality=args.locality)
    elif args.command == "profile":
        if args.coverage_dir is None or len(args.batch_sizes) != 1:
            parser.error("Profile requires --coverage-dir and one --batch-sizes value")
        if args.optimizer_batch_size and args.batch_sizes[0] % args.optimizer_batch_size:
            parser.error("--optimizer-batch-size must divide --batch-sizes")
        if args.optimizer_batch_size and args.modes != ["both"]:
            parser.error("--optimizer-batch-size requires --modes both")
        profile_features(config, args.output_dir, args.coverage_dir, args.workers, args.batch_sizes[0],
                         args.batches, args.products, modes=args.modes, optimize=args.optimize,
                         prefetch=args.prefetch, role=args.role, pixel_batch_size=args.pixel_batch_size,
                         locality=args.locality, optimizer_batch_size=args.optimizer_batch_size,
                         native_raw=args.native_raw)
    else:
        if args.coverage_dir is None:
            parser.error("Smoke requires --coverage-dir")
        rectangle_index = args.coverage_dir / "rectangle-index.npz"
        if rectangle_index.is_file():
            config["feature"]["rectangle_index"] = str(rectangle_index)
        smoke(config, args.output_dir, args.coverage_dir)


if __name__ == "__main__":
    main()
