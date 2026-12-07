"""Training populations, fixed validation, and normalization for the global 5 km AEs."""

import argparse
import hashlib
import json
import os
from math import gcd
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from .environment import DYNAMIC_BITS, Environment, physics_for_environment
from .environment_loader import EnvironmentBatches, TemporalDataset, environment_loader
from .training import _save_checkpoint, directory_lock, load_config


RESEARCH_CONFIG = "encoding/configs/global_ae_research.yaml"
VALIDATION_MODES = ("soil_coverage", "era5_coverage", "full")
QUERY_NAMES = ("1_day", "7_days", "30_days", "annual")
QUERY_DAYS = (1, 7, 30)
DATA_VERSION = 1
MEMBER_DEFINITION = ("Projected 5 km pixel with an ERA5 mapping and at least one valid static, "
                     "daily or visible annual driver in its calendar year")
BYTE_COUNTS = np.array([bin(value).count("1") for value in range(256)], np.uint8)


def open_environment(config):
    return Environment(config["input"], cache_static=True, chunk_cache_mib=config["chunk_cache_mib"])


def dataset_identity(environment):
    path = environment.path.resolve()
    stat = path.stat()
    file = environment._open()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "schema": file.schema_version, "build": getattr(file, "build_identity", None),
            "spatial": getattr(file, "spatial_sha256", None)}


def year_bounds(environment, years):
    if len(years) != 2 or years[0] > years[1]:
        raise ValueError("Year limits must be an ordered inclusive pair")
    first, last = np.searchsorted(environment.years, years)
    if last >= len(environment.years) or list(environment.years[[first, last]]) != list(years):
        raise ValueError(f"Years {years} are outside the environment calendar")
    return int(first), int(last) + 1


def check_splits(config, environment):
    train = year_bounds(environment, config["train_years"])
    if config["training_mode"] == "research":
        validation = year_bounds(environment, config["validation_years"])
        if train[1] > validation[0] or config["validation"]["mode"] not in VALIDATION_MODES:
            raise ValueError("Research mode requires a later, disjoint validation range and a fixed validation mode")
    elif (config["training_mode"] != "full_data" or config["validation"] is not False
          or config["early_stopping"] is not False or train != (0, len(environment.years))):
        raise ValueError("Full-data mode requires the complete calendar with validation and early stopping disabled")
    return train


def mix64(values):
    values = np.asarray(values, dtype=np.uint64)
    values = (values ^ (values >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> 27)) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> 31)


def query_starts(soil_ids, years, lengths, seed):
    key = (np.asarray(soil_ids, np.uint64) << 24) ^ (np.asarray(years, np.uint64) << 8) ^ np.uint64(seed)
    result = np.zeros((len(key), len(QUERY_NAMES)), np.int16)
    for column, days in enumerate(QUERY_DAYS):
        result[:, column] = (mix64(key ^ np.uint64(column + 1)) % (lengths - days + 1).astype(np.uint64))
    return result


class Inventory:
    def __init__(self, environment, daily_bits):
        self.environment = environment
        self.width = len(environment.years)
        if self.width > 64 or len(environment.soil_ids) * self.width > 2**32:
            raise ValueError("The environment exceeds the packed calendar index capacity")
        self.eras = environment._take("era5_index", slice(None))
        self.mapped = (self.eras >= 0) & environment._take("projection_valid", slice(None)).astype(bool)
        self.rows = np.flatnonzero(self.mapped).astype(np.int32)
        coarse = environment._take("coarse_index", self.rows)
        has_coarse = (environment._take("coarse_continuous_valid", slice(None)).any(axis=1)
                      | environment._take("static_categorical_valid", slice(None)).any(axis=1))
        has_static = (environment._take("soil_continuous_valid", self.rows).any(axis=1)
                      | np.r_[has_coarse, False][coarse])
        visible = environment._annual_valid[environment._annual_row].any(axis=1)
        has_annual = np.logical_or.reduceat(visible, environment._year_edges[:-1])
        annual_bits = sum(1 << year for year in np.flatnonzero(has_annual).tolist())
        bits = daily_bits[self.eras[self.rows]] | np.where(has_static, np.uint64((1 << self.width) - 1),
                                                          np.uint64(annual_bits))
        self.year_bits = np.zeros(len(self.eras), np.uint64)
        self.year_bits[self.rows] = bits

    def encode(self, rows, years):
        return np.asarray(rows, np.uint32) * self.width + np.asarray(years, np.uint32)

    def interval_bits(self, rows, first, stop):
        return (self.year_bits[rows] >> first) & np.uint64((1 << (stop - first)) - 1)


class CoveragePlan:
    """A sequence of spatial passes, spending each pixel's legal years without replacement."""

    def __init__(self, inventory, bounds, seed):
        self.inventory = inventory
        self.first, stop = bounds
        self.width, self.seed = stop - self.first, seed
        bits = inventory.interval_bits(inventory.rows, self.first, stop)
        keep = bits != 0
        self.rows, self.bits = inventory.rows[keep], bits[keep]
        self.counts = BYTE_COUNTS[self.bits.view(np.uint8).reshape(-1, 8)].sum(axis=1, dtype=np.uint8)
        self.by_year = [int(np.count_nonzero(self.bits & np.uint64(1 << year))) for year in range(self.width)]
        histogram = np.bincount(self.counts, minlength=self.width + 1)
        self.edges = np.r_[0, np.cumsum(histogram[:0:-1].cumsum()[::-1])]
        self.total = int(self.edges[-1])
        self.strides = np.array([i for i in range(1, self.width + 1) if gcd(i, self.width) == 1])
        self._cycle, self._order = None, None

    def _members(self, cycle, start, size):
        if cycle != self._cycle:
            self._order = np.flatnonzero(self.counts > cycle).astype(np.int32)
            np.random.default_rng([self.seed, cycle]).shuffle(self._order)
            self._cycle = cycle
        order = self._order[start:start + size]
        rows = self.rows[order]
        keys = mix64(self.inventory.environment.soil_ids[rows].astype(np.uint64) ^ np.uint64(self.seed << 32))
        offset = (keys % self.width).astype(np.int64)
        stride = self.strides[(keys >> 32) % len(self.strides)]
        years = (offset + stride * cycle) % self.width
        partial = self.counts[order] != self.width
        if partial.any():
            bits = self.bits[order[partial]]
            offset, stride = offset[partial], stride[partial]
            rank, selected = np.zeros(len(bits), np.uint8), np.zeros(len(bits), np.int64)
            for slot in range(self.width):
                options = (offset + stride * slot) % self.width
                legal = ((bits >> options.astype(np.uint64)) & 1) != 0
                pick = legal & (rank == cycle)
                selected[pick] = options[pick]
                rank += legal
            years[partial] = selected
        return self.inventory.encode(rows, years + self.first)

    def segments(self, start, count):
        if not 0 <= start <= start + count <= self.total:
            raise ValueError("Requested members are outside the sampling plan")
        end = start + count
        while start < end:
            cycle = int(self.edges.searchsorted(start, side="right") - 1)
            size = min(end, self.edges[cycle + 1]) - start
            yield cycle, self._members(cycle, start - self.edges[cycle], size)
            start += size

    def epoch_members(self, start, count, epoch, block_size):
        parts = []
        for cycle, members in self.segments(start, count):
            dataset = AnnualDataset(self.inventory.environment, members, self.seed)
            sampler = EnvironmentBatches(dataset, 1, block_size, seed=self.seed)
            sampler.set_epoch(epoch * self.width + cycle)
            parts.append(members[sampler.member_order()])
        return np.concatenate(parts)


class AnnualDataset(TemporalDataset):
    def __init__(self, environment, members, seed, *, physics=False, queries=False, profile=False):
        self.years = (members % len(environment.years)).astype(np.int16)
        super().__init__(environment, environment.soil_ids[members // len(environment.years)],
                         environment._year_edges[self.years], environment._year_edges[self.years + 1], profile=profile)
        self.physics, self.queries, self.seed = physics, queries, seed

    def __getitem__(self, index):
        raw = super().__getitem__(index)
        if self.physics:
            raw["physics"], raw["physics_valid"], _ = physics_for_environment(raw, dtype=np.float32)
        # Training and validation pass arrays of indices, including single-member batches.
        if self.queries:
            raw["query_starts"] = query_starts(np.atleast_1d(self.soil_ids[index]),
                                               self.environment.years[np.atleast_1d(self.years[index])],
                                               np.atleast_1d(self.ends[index] - self.starts[index]), self.seed)
            if np.ndim(index) == 0:
                raw["query_starts"] = raw["query_starts"][0]
        return {key: value for key, value in raw.items()
                if key in {"soil_id", "time_valid", "physics", "physics_valid", "query_starts", "read_bytes", "read_calls"}
                or key.startswith(("static_", "dynamic", "annual"))}


def annual_loader(environment, members, config, *, physics=False, queries=False, profile=False, order="given",
                  persistent=False, pin_memory=False, batch_size=None):
    dataset = AnnualDataset(environment, members, config["seed"], physics=physics, queries=queries, profile=profile)
    return environment_loader(dataset, batch_size=batch_size or config["batch_size"], workers=config["workers"],
                              prefetch_factor=config["prefetch_factor"], block_shuffle_size=config["block_shuffle_size"],
                              seed=config["seed"], order=order, persistent_workers=persistent and config["workers"] > 0,
                              pin_memory=pin_memory, generator=torch.Generator().manual_seed(config["seed"]))


def validation_members(inventory, bounds, mode, seed, count=None):
    first, stop = bounds
    width = stop - first
    rng = np.random.default_rng([seed, first, stop])
    rows = inventory.rows[inventory.interval_bits(inventory.rows, first, stop) != 0]
    if mode == "era5_coverage":
        shuffled = rng.permutation(rows)
        _, positions = np.unique(inventory.eras[shuffled], return_index=True)
        rows = shuffled[positions]
    rows = rows[np.argsort(inventory.eras[rows], kind="stable")]
    bits = inventory.interval_bits(rows, first, stop)
    if mode == "full":
        members = np.concatenate([inventory.encode(rows[(bits & np.uint64(1 << i)) != 0], first + i)
                                  for i in range(width)])
    else:
        wanted = rng.permutation(len(rows)) % width
        chosen = wanted.copy()
        bad = ((bits >> chosen.astype(np.uint64)) & 1) == 0
        for offset in range(1, width):
            if not bad.any():
                break
            alternative = (wanted[bad] + offset) % width
            chosen[bad] = alternative
            bad[bad] = ((bits[bad] >> alternative.astype(np.uint64)) & 1) == 0
        order = np.argsort(chosen, kind="stable")
        members = inventory.encode(rows[order], chosen[order] + first)
    if count is not None:
        if count < 1:
            raise ValueError("Validation sample count must be positive")
        if count < len(members):
            # Members are ordered by year and native spatial cell. Each interval contributes once.
            edges = np.linspace(0, len(members), count + 1, dtype=np.int64)
            members = members[rng.integers(edges[:-1], edges[1:])]
    if not len(members):
        raise ValueError("The validation manifest has no eligible members")
    return members


def accumulate_moments(values, valid, weights=None):
    masked = values if valid is None else np.where(valid, values, 0)
    if weights is None:
        matrix = masked.reshape(-1, masked.shape[-1])
        count = np.full(matrix.shape[-1], len(matrix)) if valid is None else valid.reshape(matrix.shape).sum(axis=0)
        return np.stack((count, matrix.sum(axis=0, dtype=np.float64),
                         np.einsum("nd,nd->d", matrix, matrix, dtype=np.float64)))
    matrix = masked[:, None, :] if masked.ndim == 2 else masked
    count = (np.full(matrix.shape[-1], weights.sum() * matrix.shape[1]) if valid is None
             else weights @ valid.reshape(matrix.shape).sum(axis=1))
    return np.stack((count, weights @ matrix.sum(axis=1, dtype=np.float64),
                     weights @ np.einsum("ntd,ntd->nd", matrix, matrix, dtype=np.float64)))


def normalization(moments):
    count, sums, squares = moments
    mean = sums / np.maximum(count, 1)
    std = np.sqrt(np.maximum(squares / np.maximum(count, 1) - mean**2, 0))
    return {"count": count.astype(np.int64).tolist(), "mean": mean.tolist(), "std": np.where(std > 0, std, 1).tolist()}


def native_statistics(environment, identity, bounds):
    first, stop = bounds
    file = environment._open()
    n_era = len(file.dimensions["era5_cell"])
    manifest_file = environment.path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_file.read_text()) if manifest_file.is_file() else {}
    verified = (identity["build"] is not None and manifest.get("build_identity") == identity["build"]
                and manifest.get("file_bytes") == identity["size"] and manifest.get("era5_cells") == n_era)
    verified = verified and manifest["definition"]["spatial_sha256"] == identity["spatial"]
    all_valid = verified and all(manifest["drivers"][name]["native"]["valid"] == n_era * len(environment.time)
                                 for name in environment.features["dynamic"])
    daily_bits = np.zeros(n_era, np.uint64)
    if all_valid:
        daily_bits[:] = (1 << len(environment.years)) - 1
    else:
        for rows, days, _, flags in environment.native_blocks(0, len(environment.time), values=False):
            year = int(environment._year_edges.searchsorted(days.start, side="right") - 1)
            while environment._year_edges[year] < days.stop:
                begin = max(environment._year_edges[year], days.start) - days.start
                end = min(environment._year_edges[year + 1], days.stop) - days.start
                daily_bits[rows] |= flags[:, begin:end].any(axis=1).astype(np.uint64) << year
                year += 1
    inventory = Inventory(environment, daily_bits)
    if not len(inventory.rows):
        raise ValueError("No base pixels have valid spatial mapping")
    eras = inventory.eras[inventory.rows]
    if (verified and (first, stop) == (0, len(environment.years))
            and len(eras) == np.count_nonzero(inventory.eras >= 0)):
        records = [manifest["drivers"][name]["soil_weighted"] for name in environment.features["dynamic"]]
        dynamic = {"count": [r["valid"] for r in records], "mean": [r["mean"] or 0. for r in records],
                   "std": [r["std"] or 1. for r in records]}
        source = "Task 1 audited soil-weighted population moments for the entire matching calendar"
    else:
        left, right = environment._year_edges[[first, stop]]
        weights = np.bincount(eras, minlength=n_era)
        totals = np.zeros((3, len(DYNAMIC_BITS)))
        started = perf_counter()
        last_report = 0
        for rows, days, values, flags in environment.native_blocks(left, right, validity=not all_valid):
            valid = None if flags is None else (flags[..., None] & DYNAMIC_BITS) != 0
            totals += accumulate_moments(values, valid, weights[rows])
            if rows.stop == n_era and (days.stop - last_report >= 3650 or days.stop == right):
                print(f"Environmental moments through {environment.dates[days.stop - 1]} "
                      f"({perf_counter() - started:.1f}s)", flush=True)
                last_report = days.stop
        dynamic = normalization(totals)
        source = "Exact native stream within the training calendar, weighted by mapped 5 km pixels"

    # An observed static driver makes its own pixel-year eligible. An observed annual
    # driver similarly makes all mapped pixels eligible on its visible dates.
    days = environment._year_edges[stop] - environment._year_edges[first]
    rows = inventory.rows
    coarse = environment._take("coarse_index", rows)
    soil = environment._take("soil_continuous", rows)
    soil_valid = environment._take("soil_continuous_valid", rows).astype(bool)
    coarse_weights = np.bincount(coarse[coarse >= 0], minlength=len(file.dimensions["coarse_cell"]))
    elev = environment._take("coarse_continuous", slice(None))
    elev_valid = environment._take("coarse_continuous_valid", slice(None)).astype(bool)
    static = np.column_stack((accumulate_moments(soil, soil_valid), accumulate_moments(elev, elev_valid, coarse_weights)))
    annual_rows = environment._annual_row[environment._year_edges[first]:environment._year_edges[stop]]
    annual = accumulate_moments(environment._annual[annual_rows], environment._annual_valid[annual_rows])
    raw_categories = environment._take("static_categorical", slice(None))
    category_valid = environment._take("static_categorical_valid", slice(None)).astype(bool)
    vocabularies = [np.unique(column[valid & (coarse_weights > 0)]).tolist()
                    for column, valid in zip(raw_categories.T, category_valid.T)]
    return inventory, daily_bits, {"static_continuous": normalization(static * days), "dynamic": dynamic,
                                   "annual": normalization(annual * len(rows)), "categories": vocabularies}, source


def prepare_path(config):
    first, last = config["train_years"]
    return (Path(config["output_root"]) / config["training_mode"] / "prepared"
            / f"v{DATA_VERSION}-{first}-{last}-seed{config['seed']}-physics{config['physics_samples']}")


def read_prepared(config, environment):
    path = prepare_path(config) / "normalization.pt"
    prepared = torch.load(path, map_location="cpu", weights_only=True)
    if prepared["data_identity"] != dataset_identity(environment):
        raise ValueError(f"Prepared normalization data identity changed: {path}")
    return prepared


def prepare_normalization(config, environment):
    bounds = check_splits(config, environment)
    directory = prepare_path(config)
    path = directory / "normalization.pt"
    with directory_lock(directory, ".prepare.lock"):
        if path.exists():
            return read_prepared(config, environment)
        identity = dataset_identity(environment)
        inventory, daily_bits, statistics, source = native_statistics(environment, identity, bounds)
        physics_plan = CoveragePlan(inventory, bounds, config["seed"] + 593)
        count = min(physics_plan.total, config["physics_samples"])
        if count < 1:
            raise ValueError("Physics normalization requires at least one eligible training sequence")
        members = np.concatenate([codes for _, codes in physics_plan.segments(0, count)])
        totals = np.zeros((3, 5))
        print(f"Estimating physics normalization from {len(members):,} fixed training sequences", flush=True)
        loader = annual_loader(environment, members, config, physics=True, order="block")
        location_days = 0
        for batch in loader:
            totals += accumulate_moments(batch["physics"].numpy(), batch["physics_valid"].numpy())
            location_days += int(np.count_nonzero(batch["time_valid"].numpy()))
        prepared = {"version": DATA_VERSION, "data_identity": identity, "training_mode": config["training_mode"],
                    "train_years": list(config["train_years"]), "statistics": statistics, "environment_source": source,
                    "physics": normalization(totals),
                    "physics_source": {"method": "Fixed spatial coverage plan over legal training years",
                                       "seed": physics_plan.seed, "sequences": count, "location_days": location_days,
                                       "members_sha256": hashlib.sha256(memoryview(members)).hexdigest()},
                    "daily_bits": torch.from_numpy(daily_bits.view(np.int64)),
                    "membership": MEMBER_DEFINITION, "members": physics_plan.total}
        _save_checkpoint(path, prepared)
        return prepared


def fixed_validation(config, inventory, *, create=False):
    if config["training_mode"] == "full_data":
        return None, None
    spec = config["validation"]
    mode, count = spec["mode"], spec.get("count")
    bounds = year_bounds(inventory.environment, config["validation_years"])
    first, stop = config["validation_years"]
    path = prepare_path(config) / f"validation-{first}-{stop}-{mode}-{count or 'all'}.npy"
    if create:
        with directory_lock(path.parent, f".{path.stem}.lock"):
            if not path.exists():
                members = validation_members(inventory, bounds, mode, config["seed"], count)
                with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
                    stage = Path(stream.name)
                    try:
                        np.save(stream, members, allow_pickle=False)
                        stream.flush()
                        os.fsync(stream.fileno())
                        os.replace(stage, path)
                    finally:
                        stage.unlink(missing_ok=True)
    members = np.load(path, mmap_mode="r", allow_pickle=False)
    details = {"path": str(path), "count": len(members), "mode": mode, "years": list(config["validation_years"]),
               "sha256": hashlib.sha256(memoryview(members)).hexdigest(), "query_seed": config["seed"]}
    return members, details


def configured(args):
    config = load_config(args.config)
    config.update({key: getattr(args, key) for key in ("input", "output_root", "workers", "batch_size")
                   if getattr(args, key, None) is not None})
    validation = getattr(args, "validation_mode", None), getattr(args, "validation_count", None)
    if any(value is not None for value in validation):
        if config["training_mode"] != "research":
            raise ValueError("Validation options require research mode")
        for name, value in zip(("mode", "count"), validation):
            if value is not None:
                config["validation"][name] = value
    return config


def add_data_arguments(parser):
    parser.add_argument("--config", default=RESEARCH_CONFIG)
    parser.add_argument("--input")
    parser.add_argument("--output-root")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int, help="Annual sequences per loader batch")
    parser.add_argument("--validation-mode", choices=VALIDATION_MODES)
    parser.add_argument("--validation-count", type=int, help="Fixed stratified validation member count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--inspect", action="store_true", help="Show the dataset, without preparing normalization")
    parser.add_argument("--all-validation", action="store_true", help="Prepare all three full-sized research manifests")
    args = parser.parse_args()
    config = configured(args)
    if args.all_validation and config["training_mode"] != "research":
        raise ValueError("Full-data mode has no validation manifests")
    with open_environment(config) as environment:
        check_splits(config, environment)
        file = environment._open()
        details = {"data": dataset_identity(environment), "chunk_shape": environment.chunk_shape,
                   "compression": file["dynamic"].filters(), "dates": [str(environment.dates[i]) for i in (0, -1)],
                   "soil_cells": len(environment.soil_ids), "era5_cells": len(file.dimensions["era5_cell"]),
                   "mapped_soil_cells": int(np.count_nonzero(environment._take("era5_index", slice(None)) >= 0)),
                   "features": environment.features, "units": environment.units, "membership": MEMBER_DEFINITION}
        print(json.dumps(details, indent=2), flush=True)
        if not args.inspect:
            prepared = prepare_normalization(config, environment)
            print(f"Normalization ready at {prepare_path(config)} for {prepared['members']:,} training members", flush=True)
            inventory = Inventory(environment, prepared["daily_bits"].numpy().view(np.uint64))
            configs = ([{**config, "validation": {"mode": mode}} for mode in VALIDATION_MODES]
                       if args.all_validation else [config])
            for options in configs:
                manifest, report = fixed_validation(options, inventory, create=True)
                if report:
                    report["counts_by_year_index"] = np.bincount(manifest % inventory.width).tolist()
                    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
