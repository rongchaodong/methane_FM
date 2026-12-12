"""Freeze native Simulation members and traverse them without replacement."""

from bisect import bisect_right
from calendar import monthrange
from collections import Counter, OrderedDict, defaultdict
from contextlib import ExitStack
import csv
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import sys

from netCDF4 import Dataset as NetCDF
import numpy as np
from torch.utils.data import Dataset, Sampler

from encoding.training import directory_lock

from .data import (ADAPTERS, DATA_QUERY_VERSION, FLUX_UNIT, GRID_PRODUCTS, GridProduct, _date_range,
                   label_factor, product_inputs)


FIT_SPLITS = ("train", "validation")
_BIT_COUNTS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


def block_ids(lat, lon, width):
    ny, nx = int(np.ceil(180 / width)), int(np.ceil(360 / width))
    row = np.minimum(np.floor((np.asarray(lat) + 90) / width).astype(int), ny - 1)
    col = np.minimum(np.floor((np.asarray(lon) + 180) / width).astype(int), nx - 1)
    return row * nx + col


def open_grid(product, inputs):
    return GridProduct(product, Path(inputs["path"]), dict(inputs["options"]), _date_range(inputs["date_range"]))


def grid_input_stats(grid):
    raw = {"invalid_calendar_periods": grid.invalid_calendar_periods,
           "native_periods_in_range": len(grid.dates), "native_grid_cells": len(grid.lat) * len(grid.lon),
           "grid_geometry": {"raw_lat_edges": [float(grid.raw_lat[0]), float(grid.raw_lat[-1])],
                             "raw_lon_edges": [float(grid.raw_lon[0]), float(grid.raw_lon[-1])],
                             "lat_centers": grid.lat[grid.physical_lat][[0, -1]].tolist(),
                             "native_polar_padding_rows": np.flatnonzero(~grid.physical_lat).tolist(),
                             "lon_centers": [float(grid.lon[0]), float(grid.lon[-1])],
                             "spatial_support": list(grid.support)}}
    if grid.product == "tem_uptake":
        raw.update(applied_sign=1, sign_rule="native_signed_soil_sink_flux")
    return raw


def _raw_masks(grid, values):
    missing = ~np.isfinite(values)
    for marker in grid.options.get("missing_values", ()):
        missing |= values == marker
    positive = (values > 0) & ~missing
    negative = (values < 0) & ~missing
    zero = (values == 0) & ~missing
    if grid.product in ("tem_emission", "memo_uptake"):
        filtered = negative
    elif grid.options.get("nonpositive_uptake", False):
        filtered = positive if grid.options["sign"] > 0 else negative
    else:
        filtered = False
    valid = ~(missing | filtered)
    return {"positive": positive, "negative": negative, "zero": zero, "missing": missing}, valid


def verify_bitmap(path, metadata, shards=None):
    if path.stat().st_size != metadata["bytes"]:
        raise ValueError(f"Simulation bitmap size changed: {path}")
    digest = sha256()
    with path.open("rb") as stream:
        if shards is None:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        else:
            spans = sorted((item["offset"], item["labels"]) for item in shards)
            for (offset, count), (end, _) in zip(spans, [*spans[1:], (metadata["bytes"], 0)]):
                if offset != stream.tell() or end <= offset:
                    raise ValueError(f"Invalid simulation bitmap shard offsets: {path}")
                block = stream.read(end - offset)
                if _BIT_COUNTS[np.frombuffer(block, dtype=np.uint8)].sum() != count:
                    raise ValueError(f"Simulation bitmap member count changed: {path} at byte {offset}")
                digest.update(block)
    if digest.hexdigest() != metadata["sha256"]:
        raise ValueError(f"Simulation bitmap content changed: {path}")


class SimulationSplit(Dataset):
    """Map rank within a split to one native tile, with a bounded per-worker cache."""

    def __init__(self, grid, bitmap, shards):
        self.grid, self.bitmap, self.shards = grid, bitmap, shards
        self.shard_lengths = [shard["labels"] for shard in shards]
        self.ends = np.cumsum(self.shard_lengths, dtype=np.int64).tolist()
        self.pid = None
        self.files = OrderedDict()
        self.cache = None
        self.location_order = None

        self.index_stream = None

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def _load(self, index):
        pid = os.getpid()
        if self.pid != pid:
            self.close()
            self.index_stream = self.bitmap.open("rb")
            self.pid = pid
        if self.cache is not None and self.cache[0] == index:
            return self.cache[1:]
        shard = self.shards[index]
        tile = shard["tile"]
        year = tile[0]
        if year not in self.files:
            self.files[year] = NetCDF(self.grid.files[year])
            if len(self.files) > 2:
                self.files.popitem(last=False)[1].close()
        self.files.move_to_end(year)
        periods, cell_offset, cells = self.grid.tile_layout(tile)
        periods = periods[periods >= 0]
        shape = (len(periods), cells)
        self.index_stream.seek(shard["offset"])
        data = self.index_stream.read((shape[0] * shape[1] + 7) // 8)
        offsets = np.flatnonzero(np.unpackbits(np.frombuffer(data, dtype=np.uint8),
                                               count=shape[0] * shape[1], bitorder="little"))
        if len(offsets) != shard["labels"]:
            raise ValueError("Simulation bitmap has an unexpected valid label count.")
        labels = self.grid.read_tile(self.files[year][self.grid.options["variable"]], tile)
        self.cache = (index, periods, cell_offset, cells, offsets, labels.ravel())
        self.location_order = None
        return self.cache[1:]

    def __getitem__(self, index):
        shard = bisect_right(self.ends, index)
        rank = index - (self.ends[shard - 1] if shard else 0)
        return self._sample_at(self._load(shard), rank)

    def cache_batch(self, indices):
        """Traverse one native shard by location, then time, for frozen encoding."""
        shard = bisect_right(self.ends, indices[0])
        start = self.ends[shard - 1] if shard else 0
        tile = self._load(shard)
        if self.location_order is None:
            self.location_order = np.argsort(tile[3] % tile[2], kind="stable")
        return [self._sample_at(tile, self.location_order[index - start]) for index in indices]

    def cache_blocks(self, block_rows, skip):
        """Enumerate the frozen bitmap with location and calendar time adjacent."""
        with self.bitmap.open("rb") as stream:
            if self.grid.options["period"] == "day":
                groups = (([shard], shard["labels"]) for shard in self.shards)
            else:
                # Monthly native slabs can be month-major across several years.
                # Assemble the validity rows for one calendar year before export.
                by_year = defaultdict(list)
                for shard in self.shards:
                    periods, offset, cells = self.grid.tile_layout(shard["tile"])
                    for row, period in enumerate(periods[periods >= 0]):
                        year = int(self.grid.period_years[period])
                        by_year[year].append((int(period), offset, cells, shard["offset"], row))
                groups = ((by_year[year], None) for year in sorted(by_year))
            scanned = 0
            for group, count in groups:
                if count is not None and skip >= (blocks := (count + block_rows - 1) // block_rows):
                    skip -= blocks
                    scanned += count
                    continue
                if count is not None:
                    shard = group[0]
                    periods, offset, cells = self.grid.tile_layout(shard["tile"])
                    periods = periods[periods >= 0]
                    mask = self._bitmap_span(stream, shard["offset"], 0, len(periods) * cells)
                    mask = mask.reshape(len(periods), cells)
                    if int(mask.sum()) != count:
                        raise ValueError("Simulation cache traversal found an unexpected daily label count")
                else:
                    group.sort(key=lambda item: self.grid.dates[item[0]][0])
                    periods = np.asarray([entry[0] for entry in group])
                    _, offset, cells, _, _ = group[0]
                    if any(entry[1:3] != (offset, cells) for entry in group):
                        raise ValueError("Monthly cache shards must share the native spatial grid")
                    mask = np.stack([self._bitmap_span(stream, byte, row * width, width)
                                     for _, _, width, byte, row in group])
                indices = np.flatnonzero(mask.T)
                scanned += len(indices)
                for start in range(0, len(indices), block_rows):
                    if skip:
                        skip -= 1
                        continue
                    cells_at, dates_at = divmod(indices[start:start + block_rows], len(periods))
                    yield [{"query": self.grid.query(periods[date], offset + cell), "product": self.grid.product}
                           for cell, date in zip(cells_at, dates_at)]
            if scanned != len(self):
                raise ValueError("Simulation cache traversal does not match the frozen split label count")

    @staticmethod
    def _bitmap_span(stream, offset, start, length):
        byte, bit = divmod(start, 8)
        stream.seek(offset + byte)
        packed = stream.read((bit + length + 7) // 8)
        if len(packed) * 8 < bit + length:
            raise ValueError("Simulation bitmap ended inside a native row")
        return np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[bit:bit + length]

    def _sample_at(self, tile, rank):
        periods, cell_offset, cells, offsets, labels = tile
        offset = int(offsets[rank])
        row, cell = divmod(offset, cells)
        sample = self.grid.sample_value(periods[row], cell_offset + cell, labels[offset])
        if not sample["quality_mask"]:
            raise ValueError("Indexed simulation label is now invalid. Check the frozen source files.")
        return sample

    def close(self):
        for file in self.files.values():
            file.close()
        self.files.clear()
        if self.index_stream is not None:
            self.index_stream.close()
        self.index_stream = self.cache = self.pid = None
        self.location_order = None


SIMULATION_VERSION = "simulation-location-time-v1"
SIMULATION_DIRECTORY = "moe/runs/simulation-location-time-v1"
SAMPLING_SEED = 42
SAMPLES_PER_EPOCH = 2_000_000
SIMULATION_YEARS = {
    "tem_emission": ((1979, 2010), (2011, 2018)),
    "tem_uptake": ((1979, 2012), (2013, 2020)),
    "memo_uptake": ((1990, 2005), (2006, 2009)),
}
MEMBER_DTYPE = np.dtype([("cell", "<u4"), ("period", "<u2"), ("label", "<f8")])


def _census(counts, values, signs, valid):
    counts["raw"] += values.size
    counts["valid"] += int(valid.sum())
    for name, mask in signs.items():
        counts[name] += int(mask.sum())


def _write_members(stream, cells, periods, labels, factors):
    rows = np.empty(len(cells), MEMBER_DTYPE)
    rows["cell"], rows["period"] = cells, periods
    rows["label"] = np.asarray(labels, dtype=np.float64) * factors[periods]
    rows.tofile(stream)


def _daily_members(grid, streams, role_periods, factors, census, available):
    # Read contiguous native latitude strips and see the complete calendar at
    # each location before choosing its independent sample without replacement.
    lookup = list(grid.time_lookup.items())
    width = len(grid.lon)
    rngs = [np.random.default_rng(np.random.SeedSequence([SAMPLING_SEED, part])) for part in (0, 1)]
    with ExitStack() as stack:
        variables = {year: stack.enter_context(NetCDF(grid.files[year]))[grid.options["variable"]]
                     for year, _ in lookup}
        for first in range(0, len(grid.lat), 5):
            stop = min(first + 5, len(grid.lat))
            cells = (stop - first) * width
            labels = np.empty((len(grid.dates), cells), np.float64)
            for year, native in lookup:
                periods = native.ravel()
                variable = variables[year]
                values = np.ma.asarray(variable[first:stop], dtype=variable.dtype).filled(np.nan).reshape(cells, -1).T
                padding = periods < 0
                labels[periods[~padding]] = values[~padding]
                if padding.any():
                    excluded = values[padding]
                    signs, valid = _raw_masks(grid, excluded)
                    _census(census["calendar_padding"], excluded, signs, valid)
            for role, periods, rng in zip(FIT_SPLITS, role_periods, rngs):
                values = labels[periods]
                signs, valid = _raw_masks(grid, values)
                _census(census[role], values, signs, valid)
                counts = valid.sum(axis=0)
                available[role][first * width:stop * width] = counts
                pairs, selected = [], []
                for cell in np.flatnonzero(counts):
                    dates = periods[np.flatnonzero(valid[:, cell])]
                    count = (max(1, (len(dates) + 5) // 10) if role == "train" else min(2, len(dates)))
                    dates = np.sort(rng.choice(dates, size=count, replace=False))
                    pairs.append(np.full(count, cell, dtype=np.int32))
                    selected.append(dates)
                if pairs:
                    local = np.concatenate(pairs)
                    dates = np.concatenate(selected)
                    _write_members(streams[role], local + first * width, dates, labels[dates, local], factors)
            if first % 60 == 0:
                print(f"{grid.product} scanned {stop}/{len(grid.lat)} latitude rows", file=sys.stderr, flush=True)


def _monthly_members(grid, streams, role_periods, factors, census, available):
    cells = len(grid.lat) * len(grid.lon)
    padding = np.repeat(~grid.physical_lat, len(grid.lon))
    rng = np.random.default_rng(np.random.SeedSequence([SAMPLING_SEED, GRID_PRODUCTS.index(grid.product), 1]))
    # Assign one random priority to each validation cell/month. The minimum
    # among its valid months is a uniform sample, independent at each cell.
    priority = np.full(cells, np.inf)
    selected_period = np.full(cells, -1, np.int32)
    selected_label = np.empty(cells, np.float64)
    roles = np.full(len(grid.dates), "outside_split", dtype="U16")
    for role, periods in zip(FIT_SPLITS, role_periods):
        roles[periods] = role
    with NetCDF(grid.files[None]) as file:
        variable = file[grid.options["variable"]]
        for tile in grid.tiles(32 * 1024**2):
            periods, _, _ = grid.tile_layout(tile)
            values = grid.read_tile(variable, tile)
            signs, valid = _raw_masks(grid, values)
            if not signs["missing"][:, padding].all():
                raise ValueError("TEM monthly polar padding contains a valid label")
            for mask, role in ((roles[periods] == name, name) for name in ("train", "validation", "outside_split")):
                if mask.any():
                    _census(census[role], values[mask], {key: part[mask] for key, part in signs.items()}, valid[mask])
            for period, values_at, valid_at in zip(periods, values, valid):
                role = roles[period]
                if role == "outside_split":
                    continue
                available[role] += valid_at
                positions = np.flatnonzero(valid_at)
                if role == "train":
                    _write_members(streams[role], positions, np.full(len(positions), period),
                                   values_at[positions], factors)
                else:
                    scores = rng.random(len(positions))
                    take = scores < priority[positions]
                    chosen = positions[take]
                    priority[chosen] = scores[take]
                    selected_period[chosen], selected_label[chosen] = period, values_at[chosen]
    positions = np.flatnonzero(selected_period >= 0)
    _write_members(streams["validation"], positions, selected_period[positions], selected_label[positions], factors)


def _member_summary(path, grid, role, periods, available):
    size = path.stat().st_size
    count, remainder = divmod(size, MEMBER_DTYPE.itemsize)
    if not count or remainder:
        raise ValueError(f"Invalid or empty Simulation members: {path}")
    rows = np.memmap(path, dtype=MEMBER_DTYPE, mode="r", shape=(count,))
    n_cells = len(available)
    locations = np.zeros(n_cells, dtype=np.int64)
    years = np.zeros(int(grid.period_years.max()) + 1, np.int64)
    allowed = np.zeros(len(grid.dates), bool)
    allowed[periods] = True
    # Native tuples are unique exactly when these integer keys are unique.
    keys = np.empty(count, np.int64)
    total = squares = 0.
    digest = sha256()
    for first in range(0, count, 1_000_000):
        part = rows[first:first + 1_000_000]
        cell, period, label = (part[name] for name in MEMBER_DTYPE.names)
        if not allowed[period].all() or not np.isfinite(label).all():
            raise ValueError(f"Invalid member date or label: {path}")
        keys[first:first + len(part)] = cell.astype(np.int64) * len(grid.dates) + period
        locations += np.bincount(cell, minlength=n_cells)
        years += np.bincount(grid.period_years[period], minlength=len(years))
        total += label.sum(dtype=np.float64)
        squares += np.square(label).sum(dtype=np.float64)
        digest.update(part.tobytes())
    keys.sort()
    duplicates = int(np.count_nonzero(keys[1:] == keys[:-1]))
    if role == "validation":
        expected = np.minimum(available, 2 if grid.product == "tem_emission" else 1)
    elif grid.product == "tem_emission":
        expected = np.where(available, np.maximum(1, (available + 5) // 10), 0)
    else:
        expected = available
    if duplicates or not np.array_equal(locations, expected):
        raise ValueError(f"Invalid member uniqueness, location coverage, or per-location quota: {path}")
    mean = total / count
    native = int(available.sum())
    occupied = int(np.count_nonzero(locations))
    return {
        "file": path.name, "sha256": digest.hexdigest(), "bytes": size, "valid_labels": count,
        "available_valid_labels": native, "valid_locations": int(np.count_nonzero(available)),
        "locations": occupied, "coverage_of_valid_locations": occupied / np.count_nonzero(available),
        "coverage_of_physical_grid": occupied / (grid.physical_lat.sum() * len(grid.lon)),
        "sampled_fraction": count / native, "duplicate_labels": duplicates,
        "by_year": {str(int(year)): int(years[year]) for year in np.unique(grid.period_years[periods])},
        "distribution": {"mean": mean, "std": math.sqrt(max(0, squares / count - mean**2)),
                         "sum": total, "sum_sq": squares},
    }


def _build_members(product, inputs, directory):
    print(f"Preparing {product} from {inputs['path']}", file=sys.stderr, flush=True)
    grid = open_grid(product, inputs)
    if (tuple(grid.support) != ADAPTERS[product]["spatial_support"]
            or len(np.unique(grid.lat[grid.physical_lat])) != int(grid.physical_lat.sum())
            or len(np.unique(grid.lon)) != len(grid.lon)
            or len({date for date, _, _ in grid.dates}) != len(grid.dates)):
        raise ValueError(f"{product}: expected unique native coordinates, unique periods, and fixed spatial support")
    role_periods = [np.flatnonzero((grid.period_years >= first) & (grid.period_years <= last))
                    for first, last in SIMULATION_YEARS[product]]
    if any(not np.array_equal(np.unique(grid.period_years[periods]), np.arange(first, last + 1))
           for periods, (first, last) in zip(role_periods, SIMULATION_YEARS[product])):
        raise ValueError(f"{product}: incomplete native calendar for the fixed Simulation split")
    factors = np.array([label_factor(grid.options, 1 if grid.options["period"] == "day"
                                    else monthrange(start.year, start.month)[1]) for start, _, _ in grid.dates])
    available = {role: np.zeros(len(grid.lat) * len(grid.lon), np.int32) for role in FIT_SPLITS}
    census = defaultdict(Counter)
    paths = {role: directory / f"{product}-{role}.members" for role in FIT_SPLITS}
    with ExitStack() as stack:
        streams = {role: stack.enter_context(path.open("wb")) for role, path in paths.items()}
        build = _daily_members if product == "tem_emission" else _monthly_members
        build(grid, streams, role_periods, factors, census, available)
    splits = {role: _member_summary(paths[role], grid, role, periods, available[role])
              for role, periods in zip(FIT_SPLITS, role_periods)}
    raw_counts = {key: sum(row[key] for row in census.values())
                  for key in ("raw", "valid", "positive", "negative", "zero", "missing")}
    raw_counts["valid_outside_splits_or_padding"] = raw_counts["valid"] - sum(census[role]["valid"] for role in FIT_SPLITS)
    raw_counts["valid"] = sum(row["valid"] for key, row in census.items() if key != "calendar_padding")
    with NetCDF(next(iter(grid.files.values()))) as file:
        variable = file[grid.options["variable"]]
        units = getattr(variable, "units", getattr(variable, "unit", None))
        shape = dict(zip(variable.dimensions, variable.shape))
    first, last = min(grid.dates)[0], max(grid.dates)[0]
    rules = {
        "tem_emission": "Exclude missing and negative values and invalid Gregorian days. Keep zero.",
        "tem_uptake": "Exclude missing values and nonphysical polar padding. Keep native signs and zero.",
        "memo_uptake": "Exclude missing and negative native uptake amounts. Keep zero, divide by Gregorian month days and negate.",
    }
    return {
        "source": grid.options["source"], "task": grid.options["target_type"], "dimensions_per_file": shape,
        "files": [row["path"] for row in inputs["files"]], "resolution_degrees": list(grid.support),
        "source_calendar": [first.isoformat(), last.isoformat()], "source_unit_attribute": units,
        "adapter_input_unit": grid.options["input_unit"], "output_unit": FLUX_UNIT,
        "filter": rules[product], "raw_counts": raw_counts, "census_by_scope": dict(census),
        "calendar_padding_periods": grid.invalid_calendar_periods, "native_geometry": grid_input_stats(grid),
        "years": dict(zip(FIT_SPLITS, map(list, SIMULATION_YEARS[product]))), "splits": splits,
    }


def simulation_epoch_budget(count, batch_size, samples_per_epoch=SAMPLES_PER_EPOCH):
    return [{"epoch": epoch + 1, "samples": min(count - first, samples_per_epoch),
             "optimizer_steps": math.ceil(min(count - first, samples_per_epoch) / batch_size)}
            for epoch, first in enumerate(range(0, count, samples_per_epoch))]


def simulation_audit(manifest, batch_size, samples_per_epoch=SAMPLES_PER_EPOCH):
    report = {key: manifest[key] for key in ("settings", "products", "label_normalization", "ratios", "intersections")}
    if "coverage_filter" in manifest:
        report["coverage_filter"] = manifest["coverage_filter"]
    count = report["ratios"]["train"]["total"]
    plan = simulation_epoch_budget(count, batch_size, samples_per_epoch)
    return {**report, "training_pool": count, "samples_per_epoch": samples_per_epoch, "batch_size": batch_size,
            "max_epochs": len(plan), "epochs": plan, "optimizer_steps": sum(row["optimizer_steps"] for row in plan)}


def _report_csv(filename, report):
    def scalars(value, path=()):
        if isinstance(value, dict):
            for key, part in value.items():
                yield from scalars(part, (*path, str(key)))
        elif isinstance(value, (tuple, list)):
            for index, part in enumerate(value):
                yield from scalars(part, (*path, str(index)))
        else:
            yield ".".join(path), value

    with filename.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "value"))
        writer.writerows(scalars(report))


def fit_statistics(products):
    normalization = {}
    for task in ("emission", "uptake"):
        rows = [row["splits"]["train"] for row in products.values() if row["task"] == task]
        count = sum(row["valid_labels"] for row in rows)
        mean = sum(row["distribution"]["sum"] for row in rows) / count
        variance = sum(row["distribution"]["sum_sq"] for row in rows) / count - mean**2
        normalization[task] = {"mean": mean, "std": math.sqrt(max(variance, 0)) or 1., "count": count}
    ratios = {}
    for role in FIT_SPLITS:
        counts = {name: row["splits"][role]["valid_labels"] for name, row in products.items()}
        total = sum(counts.values())
        tasks = {task: sum(value for name, value in counts.items() if products[name]["task"] == task)
                 for task in normalization}
        ratios[role] = {"total": total, "product_counts": counts, "task_counts": tasks,
                        "product_fractions": {name: value / total for name, value in counts.items()},
                        "task_fractions": {name: value / total for name, value in tasks.items()}}
    return normalization, ratios


def prepare_simulation(config, *, expected=None, batch_size=2048, publish_report=False):
    path = (Path(expected["path"]) if expected else
            Path(config.get("simulation_manifest_dir", SIMULATION_DIRECTORY)) / "simulation.json")
    inputs = json.loads(json.dumps(product_inputs(config | {"simulation_date_range": ["1900-01-01", "2100-01-01"]},
                                                GRID_PRODUCTS)))
    settings = {"id": SIMULATION_VERSION, "kind": "simulation", "simulation_mode": SIMULATION_VERSION,
                "algorithm": SIMULATION_VERSION, "data_query_version": DATA_QUERY_VERSION, "split_seed": SAMPLING_SEED,
                "daily_training_fraction": 0.1, "rounding": "nearest date, minimum one, ties rounded up",
                "validation_dates_per_location": dict(zip(GRID_PRODUCTS, (2, 1, 1))), "inputs": inputs}
    requires_coverage = config.get("simulation_require_nc_coverage", False)
    if not path.exists() and (not publish_report or requires_coverage):
        if requires_coverage:
            raise FileNotFoundError(f"Publish the approved NC-covered Simulation manifest first: {path}")
        raise FileNotFoundError(f"Prepare the fixed Simulation manifest first: {path}")
    if publish_report:
        with directory_lock(path.parent, ".manifest.lock"):
            if not path.exists():
                products = {name: _build_members(name, entry, path.parent) for name, entry in inputs.items()}
                if inputs != json.loads(json.dumps(product_inputs(
                        config | {"simulation_date_range": ["1900-01-01", "2100-01-01"]}, GRID_PRODUCTS))):
                    raise ValueError("Simulation source identity changed during manifest generation")
                normalization, ratios = fit_statistics(products)
                # Daily, monthly TEM, and monthly MeMo differ by temporal
                # duration or spatial width. Within each product the years are disjoint.
                intersections = {"train/validation": {"raw_labels": 0, "exact_queries": 0},
                                 "duplicates_within_products": 0}
                manifest = {"version": SIMULATION_VERSION, "settings": settings, "products": products,
                            "label_normalization": normalization, "ratios": ratios, "intersections": intersections}
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n")
                temporary.replace(path)
            ref, manifest = read_simulation(path, expected)
            if manifest["settings"] != settings:
                raise ValueError(f"Simulation files or label definitions changed since preparation: {path}")
            if requires_coverage and "coverage_filter" not in manifest:
                raise ValueError(f"Expected the approved NC-covered Simulation manifest: {path}")
            report = {"manifest": ref, **simulation_audit(manifest, batch_size)}
            for name, write in (("statistics.json", lambda part: part.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n")),
                                ("statistics.csv", lambda part: _report_csv(part, report))):
                target = path.parent / name
                temporary = target.with_suffix(".tmp")
                write(temporary)
                temporary.replace(target)
    ref, manifest = read_simulation(path, expected)
    if manifest["settings"] != settings:
        raise ValueError(f"Simulation files or label definitions changed since preparation: {path}")
    if requires_coverage and "coverage_filter" not in manifest:
        raise ValueError(f"Expected the approved NC-covered Simulation manifest: {path}")
    return ref, manifest


def read_simulation(path, expected=None, *, check_members=True):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("version") != SIMULATION_VERSION:
        raise ValueError(f"Incompatible Simulation manifest: {path}")
    ref = {"id": SIMULATION_VERSION, "path": str(path.resolve()), "sha256": sha256(raw).hexdigest()}
    if expected and expected != ref:
        raise ValueError(f"Simulation manifest identity changed: {path}")
    if check_members:
        for product in manifest["products"].values():
            for split in product["splits"].values():
                if (path.parent / split["file"]).stat().st_size != split["bytes"]:
                    raise ValueError(f"Simulation member file size changed: {split['file']}")
    return ref, manifest


def verify_simulation_members(snapshot, *, roles=FIT_SPLITS):
    ref, manifest = snapshot
    directory = Path(ref["path"]).parent
    for product in manifest["products"].values():
        for role in roles:
            item = product["splits"][role]
            with (directory / item["file"]).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Simulation member content changed: {item['file']}")


def require_rectangular_coverage(ref, environment_nc):
    path = Path(ref["path"]).parent / "coverage" / "coverage.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run the Simulation rectangular coverage audit before training: {path}")
    coverage = json.loads(path.read_text())
    environment = Path(environment_nc).resolve()
    identity = coverage["environment"]
    stat = environment.stat()
    if (coverage["manifest"] != ref or str(environment) != identity["path"]
            or stat.st_mtime_ns != identity["mtime_ns"] or stat.st_size != identity["size"]):
        raise ValueError(f"Simulation coverage audit has a different manifest or environment: {path}")
    missing = {role: sum(row[role]["samples"]["total"] - row[role]["samples"]["mapped"]
                         for row in coverage["products"].values()) for role in FIT_SPLITS}
    if any(missing.values()):
        raise ValueError(f"Unmapped legally labeled Simulation rectangles: {missing}. Coverage report: {path}")
    return path.parent, coverage


class SimulationMembers(Dataset):
    def __init__(self, grid, path, descriptor, indices=None):
        self.grid, self.path, self.descriptor = grid, path, descriptor
        self.indices = indices
        self._rows = None

    @property
    def shard_lengths(self):
        return [len(self)]

    @property
    def rows(self):
        if self._rows is None:
            self._rows = np.memmap(self.path, dtype=MEMBER_DTYPE, mode="r", shape=(self.descriptor["valid_labels"],))
        return self._rows

    def __len__(self):
        return self.descriptor["valid_labels"] if self.indices is None else len(self.indices)

    def members_at(self, index):
        return self.rows[index if self.indices is None else self.indices[index]]

    def __getitem__(self, index):
        row = self.members_at(index)
        query = self.grid.query(row["period"], row["cell"])
        return {"query": query, "product": self.grid.product, "source": self.grid.options["source"],
                "target_type": self.grid.options["target_type"], "target": float(row["label"]),
                "quality_mask": True, "sample_weight": 1., "site_id": f"grid:{query.lat:g}:{query.lon:g}",
                "spatial_support": self.grid.support, "temporal_support": (query.start_time, query.end_time)}

    def close(self):
        self._rows = None


class SimulationEpochSampler(Sampler):
    """Partition one global permutation by epoch and reorder only bounded blocks within it."""

    version = "simulation-global-permutation-v1"
    locality_batches = 64

    def __init__(self, dataset, batch_size, *, samples_per_epoch=SAMPLES_PER_EPOCH, training=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.samples_per_epoch = samples_per_epoch if training else len(dataset)
        self.epochs = math.ceil(len(dataset) / self.samples_per_epoch)
        self.training = training
        self.permutation = self.order = self.epoch = None
        self.offset = 0
        self.provenance = {"version": self.version, "sampling_seed": SAMPLING_SEED, "rng": "NumPy PCG64",
                           "numpy_version": np.__version__, "locality_batches": self.locality_batches,
                           "samples_per_epoch": self.samples_per_epoch, "batch_size": self.batch_size}

    def _prepare_order(self, epoch):
        if self.permutation is None:
            self.permutation = np.arange(len(self.dataset), dtype=np.uint32)
            if self.training:
                np.random.default_rng(SAMPLING_SEED).shuffle(self.permutation)
        members = self.permutation[epoch * self.samples_per_epoch:(epoch + 1) * self.samples_per_epoch]
        self.order, self.epoch = self.order_members(members, epoch), epoch
        self.sequence_sha256 = sha256(self.order.astype("<u4", copy=False).tobytes()).hexdigest()

    def order_members(self, members, epoch):
        """Group nearby members within bounded blocks without touching sampler state."""
        rng = np.random.default_rng(np.random.SeedSequence([SAMPLING_SEED, epoch, 1]))
        order = members.copy()
        block_size = self.batch_size * self.locality_batches
        for start in range(0, len(order), block_size):
            span = order[start:start + block_size]
            keys = np.empty(len(span), np.int64)
            for segment, low, high in zip(self.dataset.segments, [0, *self.dataset.ends[:-1]], self.dataset.ends):
                positions = np.flatnonzero((span >= low) & (span < high))
                rows = segment.members_at(span[positions] - low)
                grid = segment.grid
                y, x = np.divmod(rows["cell"], len(grid.lon))
                lat = ((grid.lat[y] + 90) * 4).astype(np.int64)
                lon = ((grid.lon[x] + 180) * 4).astype(np.int64)
                year = grid.period_years[rows["period"]] - 1900
                # Neighboring rectangles in a year share ERA5 and projected
                # 5 km pixel-years. Shuffle the complete batches within each block.
                keys[positions] = (((year.astype(np.int64) * 90 + lat // 8) * 180 + lon // 8)
                                   * 64 + lat % 8 * 8 + lon % 8)
            span[:] = span[np.argsort(keys, kind="stable")]
            full = len(span) // self.batch_size * self.batch_size
            batches = span[:full].reshape(-1, self.batch_size)
            span[:full] = batches[rng.permutation(len(batches))].reshape(-1)
        return order

    @property
    def total_batches(self):
        return math.ceil(len(self.order) / self.batch_size)

    def set_epoch(self, epoch, completed_batches=0):
        if not 0 <= epoch < self.epochs:
            raise ValueError("Simulation epoch is outside the frozen Training Pool")
        if epoch != self.epoch:
            self._prepare_order(epoch)
        if not 0 <= completed_batches <= self.total_batches:
            raise ValueError("Simulation checkpoint batch cursor is outside the epoch")
        self.offset = completed_batches

    def progress(self, completed_batches):
        visited = min(completed_batches * self.batch_size, len(self.order))
        return {"epoch": self.epoch + 1, "epoch_plan_samples": len(self.order),
                "epoch_order_sha256": self.sequence_sha256, "completed_batches": completed_batches,
                "cumulative_unique_samples": self.epoch * self.samples_per_epoch + visited,
                "pool_coverage": (self.epoch * self.samples_per_epoch + visited) / len(self.dataset)}

    def __len__(self):
        return self.total_batches - self.offset

    def __iter__(self):
        for start in range(self.offset * self.batch_size, len(self.order), self.batch_size):
            yield self.order[start:start + self.batch_size].tolist()
