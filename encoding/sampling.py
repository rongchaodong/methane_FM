"""Reproducible land-stratified JEPA query and batch planning."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import netCDF4
import numpy as np

from .dataset import FUTURE_DAYS
from .sources import AnnualGlobalDataSource, build_data_sources, driver_inventory
from .specs import QUERY_VERSION, QuerySpec, as_datetime, normalize_longitude


PLAN_VERSION = 3
VALIDATION_VERSION = 3
VALIDATION_MANIFEST = "validation_queries_v3.json"
SHUFFLE_BLOCK_BATCHES = 8
SUBDIVISIONS = 4
GRID_WIDTH = 360 * SUBDIVISIONS


def _coordinates(ids, offsets):
    rows, cols = np.divmod(ids, GRID_WIDTH)
    return np.column_stack(((rows + offsets[0]) / SUBDIVISIONS - 90,
                            (cols + offsets[1]) / SUBDIVISIONS - 180))


def _subcell_ids(points):
    rows = np.minimum(((points[:, 0] + 90) * SUBDIVISIONS).astype(int), 180 * SUBDIVISIONS - 1)
    cols = ((normalize_longitude(points[:, 1]) + 180) * SUBDIVISIONS).astype(int) % GRID_WIDTH
    return rows * GRID_WIDTH + cols


def _axis_cells(bounds, points, longitude=False):
    order = np.argsort(bounds[:, 0])
    lower, upper = bounds[order].T
    if longitude:
        points = lower[0] + (points - lower[0]) % 360
    index = np.searchsorted(lower, points, side="right") - 1
    valid = (index >= 0) & ((points < upper[index]) | ((index == len(order) - 1) & (points == upper[index])))
    return order[index], valid


def _native_plane(source, driver, date=None):
    path = driver.path.format(year=date.year) if date else driver.path
    entry = source._open(path)
    dataset = entry["dataset"]
    variable = dataset[driver.variable or driver.name]
    dimensions = [dataset[name].dimensions[0] for name in source.spec.coordinates[:2]]
    selectors = [slice(None)] * variable.ndim
    if date is not None:
        time = dataset[source.spec.coordinates[2]].dimensions[0]
        selectors[variable.dimensions.index(time)] = entry["time_lookup"][date]
    values = np.ma.asarray(variable[tuple(selectors)], dtype=np.float32).filled(np.nan)
    if [dim for dim in variable.dimensions if dim in dimensions] != dimensions:
        values = values.T
    valid = np.isfinite(values)
    if driver.categories is not None:
        valid &= (values >= 0) & (values < driver.categories) & (values == np.floor(values))
    return valid


class NativeLandValidity:
    """Check candidate centers on the original terrestrial, soil and ERA5 grids."""

    def __init__(self, sources, options, daily_source, reference_dates):
        land = sources[options["land_source"]]
        land_driver = next(driver for driver in land.drivers if driver.name == options["land_driver"])
        land_mask = _native_plane(land, land_driver)
        dynamic_mask = np.logical_and.reduce([_native_plane(daily_source, driver, date)
                                              for date in reference_dates for driver in daily_source.drivers])
        self.grids = [(land._grid, land_mask), (daily_source._grid, dynamic_mask)]
        soil = sources[options["soil_source"]]
        native = soil._open(soil.drivers[0].path)
        self.affine = native.transform
        self.crs = native.crs
        self.transform = soil.transform
        self.soil_mask = soil._open(soil.drivers[0].path).read_masks(1).astype(bool)
        for driver in soil.drivers[1:]:
            self.soil_mask &= soil._open(driver.path).read_masks(1) != 0

    def __call__(self, points):
        result = np.ones(len(points), dtype=bool)
        for (_, _, lat_edges, lon_edges), mask in self.grids:
            rows, lat_valid = _axis_cells(lat_edges, points[:, 0])
            cols, lon_valid = _axis_cells(lon_edges, points[:, 1], longitude=True)
            result &= lat_valid & lon_valid & mask[rows, cols]
        for indices in np.array_split(np.flatnonzero(result), 1 + int(result.sum()) // 65536):
            if not len(indices):
                continue
            lat, lon = points[indices].T
            x, y = self.transform("EPSG:4326", self.crs, lon.tolist(), lat.tolist())
            cols = np.floor((np.asarray(x) - self.affine.c) / self.affine.a).astype(int)
            rows = np.floor((np.asarray(y) - self.affine.f) / self.affine.e).astype(int)
            height, width = self.soil_mask.shape
            inside = (0 <= rows) & (rows < height) & (0 <= cols) & (cols < width)
            result[indices[~inside]] = False
            result[indices[inside]] = self.soil_mask[rows[inside], cols[inside]]
        return result


def _available_days(sources, inventory):
    drivers = []
    annual = []
    for source in sources.values():
        if source.spec.frequency == "daily":
            drivers.extend({date.toordinal() for file in inventory[driver.name]
                            for date in source._open(file["path"])["time_lookup"]}
                           for driver in source.drivers)
        elif isinstance(source, AnnualGlobalDataSource):
            years = [year for year in source.available_years if all(np.isfinite(table[year]) for table in source.tables)]
            if not years:
                raise ValueError(f"{source.spec.name}: no usable completed annual observations")
            annual.append(datetime(years[0] + 1, 1, 1).toordinal())
    days = set.intersection(*drivers)
    return np.asarray(sorted(day for day in days if day >= max(annual, default=0)), dtype=int)


def _pools(days, lower, upper, history, duration):
    starts = np.arange(lower + history, upper - duration - max(FUTURE_DAYS) + 1)
    first = np.searchsorted(days, starts - history)
    last = np.searchsorted(days, starts + duration + max(FUTURE_DAYS))
    valid = starts[last - first == history + duration + max(FUTURE_DAYS)]
    groups = {}
    for day in valid:
        date = datetime.fromordinal(int(day))
        groups.setdefault((date.year, date.month), []).append(date)
    if not groups:
        raise ValueError("The selected time partition has no complete JEPA windows")
    return list(groups.values())


def query_region(lat, lon):
    return f"{int(min(lat + 90, 179.999) // 30) * 30 - 90:+d}/{int((lon + 180) // 60) * 60 - 180:+d}"


def query_season(month):
    return ("DJF", "MAM", "JJA", "SON")[(month % 12) // 3]


def homogeneous_batches(groups, sizes, *, coalesce):
    pending = {}
    for group in groups:
        if not group:
            continue
        query = group[0]
        size = sizes[query.delta_lat]
        if not coalesce:
            yield from (group[start:start + size] for start in range(0, len(group), size))
            continue
        key = (query.delta_lat, query.delta_lon, query.end_time - query.start_time)
        items = pending.setdefault(key, [])
        items.extend(group)
        while len(items) >= size:
            yield items[:size]
            del items[:size]
    yield from (items for items in pending.values() if items)


def publish_manifest(path, payload):
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass
            finally:
                temporary.unlink(missing_ok=True)
    return path.read_text(encoding="utf-8")


def _aligned_points(validity, axes, subcells):
    lat, lon = axes
    yy, xx = np.meshgrid(lat, normalize_longitude(lon), indexing="ij")
    points = np.column_stack((yy.ravel(), xx.ravel()))
    ids = _subcell_ids(points)
    index = np.searchsorted(subcells, ids).clip(max=len(subcells) - 1)
    possible = subcells[index] == ids
    kept, indices = points[possible], index[possible]
    valid = validity(kept)
    result = np.full((len(subcells), 2), np.nan)
    result[indices[valid]] = kept[valid]
    return result


class GlobalQueryPlan:
    def __init__(self, registry, sampling, options, target_source, validation=None):
        self.options = options
        self.validation = validation or {}
        self.seed = int(options.get("seed", 42))
        self.validation_seed = int(self.validation.get("seed", 100045))
        self.validation_history = int(self.validation.get("sampling_history_days", 90))
        self.reference_histories = tuple(sorted(set(self.validation.get("reference_history_days", [30, 90, 180, 365]))))
        if not self.reference_histories or min(self.reference_histories) < 1 or self.validation_history < 1:
            raise ValueError("Validation reference and sampling histories must be positive")
        self.history = int(sampling.get("history_days", 90))
        self.supports = tuple(map(float, options.get("spatial_supports", [0, .05, .25, .5, 1])))
        self.durations = (1, 30)
        self.quota = int(options.get("subcells_per_round", 4))
        self.views = int(options.get("queries_per_location", 1))
        self.locality = int(options.get("locality_degrees", 10))
        self.local_centers = int(options.get("locality_centers", 32))
        self.aligned_fraction = float(options.get("aligned_fraction", .15))
        if (not 1 <= self.quota <= 16 or min(self.views, self.locality, self.local_centers) < 1
                or not 0 <= self.aligned_fraction <= 1
                or not self.supports or any(not 0 <= width <= 1 for width in self.supports)):
            raise ValueError("Invalid global stratified sampling settings")
        self.sizes = {float(width): int(size) for width, size in options["batch_sizes"].items()}
        if any(self.sizes.get(width, 0) < 1 for width in self.supports):
            raise ValueError("Each global spatial support requires a positive batch size")
        inventory = driver_inventory(registry)
        sources = build_data_sources(registry, sampling)
        try:
            days = _available_days(sources, inventory)
            if not len(days):
                raise ValueError("No common environmental days in the configured drivers")
            configured_start = as_datetime(options.get("start_time", "1979-01-01")).toordinal()
            cutoff = as_datetime(sampling["daily_start"]).toordinal() if sampling.get("daily_start") else configured_start
            lower = max(configured_start, cutoff, int(days[0]))
            upper = min(as_datetime(options["end_time"]).toordinal() if options.get("end_time") else int(days[-1]) + 1,
                        int(days[-1]) + 1)
            boundary = as_datetime(options["validation_start"]).toordinal()
            if not lower < boundary < upper:
                raise ValueError("Global validation_start must fall within common environmental coverage")
            reference = [as_datetime(date) for date in options["validity_dates"]]
            if not reference or any(not lower <= date.toordinal() < boundary for date in reference):
                raise ValueError("Spatial validity probes must use dates in the JEPA training partition")
            daily = sources[target_source]
            self.validity = NativeLandValidity(sources, options, daily, reference)
            self.daily_grid = daily._grid

            remaining = np.arange(180 * SUBDIVISIONS * GRID_WIDTH)
            discovered, witnesses = [], []
            for offset in [(0.5, 0.5), *product((0.2, 0.8), repeat=2)]:
                points = _coordinates(remaining, offset)
                valid = self.validity(points)
                discovered.append(remaining[valid])
                witnesses.append(points[valid])
                remaining = remaining[~valid]
            self.subcells = np.concatenate(discovered)
            if not len(self.subcells):
                raise ValueError("The terrestrial sampling mask contains no eligible cells")
            order = self.subcells.argsort()
            self.subcells = self.subcells[order]
            self.witnesses = np.concatenate(witnesses)[order]
            self.aligned = {"ERA5": _aligned_points(self.validity, daily._grid[:2], self.subcells)}
            for name, grid in options.get("aligned_grids", {}).items():
                with netCDF4.Dataset(grid["path"]) as dataset:
                    axes = [np.asarray(dataset[axis][:]) + shift
                            for axis, shift in zip(grid["coordinates"], grid.get("offset", [0, 0]))]
                self.aligned[name] = _aligned_points(self.validity, axes, self.subcells)
        finally:
            for source in sources.values():
                source.close()

        self.bounds = {"train": (lower, boundary), "validation": (boundary, upper)}
        self.days = days
        self.pools = {role: {duration: _pools(days, *bounds,
                                              self.history if role == "train" else self.validation_history, duration)
                             for duration in self.durations}
                      for role, bounds in self.bounds.items()}
        rows, cols = np.divmod(self.subcells, GRID_WIDTH)
        cell_ids = (rows // SUBDIVISIONS) * 360 + cols // SUBDIVISIONS
        self.children = {}
        for index, cell in enumerate(cell_ids):
            self.children.setdefault(int(cell), []).append(index)
        self.tiles = (rows // (SUBDIVISIONS * self.locality)) * 360 + cols // (SUBDIVISIONS * self.locality)
        geography = ("land_source", "land_driver", "soil_source", "validity_dates", "aligned_grids")
        self.validation_provenance = {
            "dataset": registry.to_dict(), "inputs": inventory, "target_source": target_source,
            "query_version": QUERY_VERSION,
            "land_selection": {key: options.get(key) for key in geography},
            "daily_start": sampling.get("daily_start"), "spatial_selection": sampling.get("spatial_selection", "intersects"),
            "bounds": {role: [datetime.fromordinal(day).date().isoformat() for day in limits]
                       for role, limits in self.bounds.items()},
            "seed": self.validation_seed, "sampling_history_days": self.validation_history,
            "reference_history_days": self.reference_histories, "future_days": FUTURE_DAYS,
            "spatial_supports": self.supports, "context_days": self.durations, "subcells_per_coarse_cell": self.quota,
            "coarse_grid_degrees": 1, "subcell_degrees": 1 / SUBDIVISIONS, "aligned_fraction": self.aligned_fraction,
            "locality_degrees": self.locality, "locality_centers": self.local_centers,
        }
        digest = hashlib.sha256()
        for array in (days, self.subcells, self.witnesses, *self.aligned.values()):
            digest.update(array.tobytes())
        self.validation_provenance["native_coverage_sha256"] = digest.hexdigest()
        training = {key: value for key, value in options.items() if key not in {"validation_groups", "downstream_split_dir"}}
        provenance = [PLAN_VERSION, QUERY_VERSION, self.validation_provenance["native_coverage_sha256"], registry.to_dict(), inventory,
                      sampling, training]
        self.fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()

    def select_children(self, epoch, seed):
        selected = []
        for cell, children in self.children.items():
            rounds = (len(children) + self.quota - 1) // self.quota
            cycle, round_number = divmod(epoch, rounds)
            order = np.random.default_rng([seed, cell, cycle]).permutation(children)
            first = round_number * self.quota
            selected.extend(order[first:first + self.quota])
        return np.asarray(selected)

    def _positions(self, children, rng):
        lower = _coordinates(self.subcells[children], (0, 0))
        witness = self.witnesses[children]
        points = witness.copy()
        remaining = np.arange(len(children))
        for attempt in range(10):
            if not len(remaining):
                break
            if attempt < 5:
                draws = lower[remaining] + rng.random((len(remaining), 2)) / SUBDIVISIONS
            else:
                draws = witness[remaining] + (rng.random((len(remaining), 2)) - .5) / (2 ** attempt)
            inside = ((draws >= lower[remaining]) & (draws < lower[remaining] + 1 / SUBDIVISIONS)).all(axis=1)
            solved = inside & self.validity(draws)
            points[remaining[solved]] = draws[solved]
            remaining = remaining[~solved]
        kinds = np.full(len(children), "random", dtype=object)
        kinds[remaining] = "validity_probe_fallback"
        # Use the requested global quota when valid aligned centers are available.
        quota = round(self.aligned_fraction * len(children))
        candidates = rng.permutation(len(children))
        used = np.zeros(len(children), dtype=bool)
        for grid_index, name in enumerate(rng.permutation(list(self.aligned))):
            take = quota // len(self.aligned) + int(grid_index < quota % len(self.aligned))
            axis = self.aligned[name][children]
            indices = candidates[np.isfinite(axis[candidates, 0]) & ~used[candidates]][:take]
            points[indices], kinds[indices], used[indices] = axis[indices], name, True
        return points, kinds

    def _groups(self, epoch, role):
        role_seed = self.seed if role == "train" else self.validation_seed
        rng = np.random.default_rng([role_seed, epoch])
        children = self.select_children(epoch, role_seed)
        order = np.lexsort((rng.random(len(children)), self.tiles[children]))
        children = children[order]
        splits = np.r_[0, np.flatnonzero(np.diff(self.tiles[children])) + 1, len(children)]
        chunks = [children[first:min(first + self.local_centers, stop)]
                  for start, stop in zip(splits[:-1], splits[1:]) for first in range(start, stop, self.local_centers)]
        selected = np.concatenate(chunks)
        positions, kinds = self._positions(selected, rng)
        choices = list(product(self.supports, self.durations))
        settings = rng.permutation(len(choices))
        permutations = {duration: rng.permutation(len(self.pools[role][duration])) for duration in self.durations}
        pool_index = dict.fromkeys(self.durations, 0)
        groups, offset = [], 0
        views = self.views if role == "train" else 1
        for i, chunk in enumerate(chunks):
            width, duration = choices[settings[i % len(settings)]]
            permutation = permutations[duration]
            pool = self.pools[role][duration][permutation[pool_index[duration] % len(permutation)]]
            pool_index[duration] += 1
            first = rng.integers(max(1, len(pool) - views + 1))
            dates = pool[first:first + views]
            points = positions[offset:offset + len(chunk)]
            offset += len(chunk)
            queries = [QuerySpec(float(lat), float(lon), date, date + timedelta(days=duration), width, width)
                       for lat, lon in points for date in dates]
            groups.append(queries)
        return groups, selected, kinds

    def epoch(self, epoch, role="train", *, shuffle=True):
        groups, selected, kinds = self._groups(epoch, role)
        batches = list(homogeneous_batches(groups, self.sizes, coalesce=self.options.get("coalesce_batches", False)))
        if shuffle and role == "train":
            # Shuffle after coalescing to preserve every batch and several adjacent reads.
            starts = list(range(0, len(batches), SHUFFLE_BLOCK_BATCHES))
            np.random.default_rng([self.seed, epoch, PLAN_VERSION]).shuffle(starts)
            batches = [batch for start in starts for batch in batches[start:start + SHUFFLE_BLOCK_BATCHES]]
        return batches, selected, dict(Counter(kinds.tolist()))

    def freeze_validation(self, destination, *, batch_sizes=None, scope=None):
        groups, selected, kinds = self._groups(0, "validation")
        lower, upper = self.bounds["validation"]
        first = self.days[np.searchsorted(self.days, lower):np.searchsorted(self.days, upper)]
        boundaries = np.r_[0, np.flatnonzero(np.diff(first) != 1) + 1]
        starts = np.repeat(first[boundaries], np.diff(np.r_[boundaries, len(first)]))
        rows, limits, coverage = [], [], defaultdict(Counter)
        offset = 0
        for group in groups:
            block, histories = [], []
            for query in group:
                date = query.start_time
                day = date.toordinal()
                limit = day - int(starts[np.searchsorted(first, day)])
                child = int(self.subcells[selected[offset]])
                kind = str(kinds[offset])
                offset += 1
                block.append([query.lat, query.lon, query.delta_lat, query.delta_lon, date.date().isoformat(),
                              query.end_time.date().isoformat(), limit, child, kind])
                histories.append(limit)
                keys = (("year", date.year), ("month", date.month), ("season", query_season(date.month)),
                        ("region", query_region(query.lat, query.lon)), ("alignment", kind),
                        ("support_context", f"{query.delta_lat:g}deg/{(query.end_time - date).days}day"))
                for key, value in keys:
                    coverage[key][value] += 1
            rows.append(block)
            limits.append(histories)
        flat_limits = np.concatenate(limits)
        y, x = np.divmod(self.subcells[selected], GRID_WIDTH)
        covered = set((y // SUBDIVISIONS * 360 + x // SUBDIVISIONS).tolist())
        missing = sorted(self.children.keys() - covered)
        latest = max(q.end_time for group in groups for q in group) + timedelta(days=max(FUTURE_DAYS))
        earliest = min(q.start_time for group in groups for q in group) - timedelta(days=self.validation_history)
        if earliest.toordinal() < lower or latest.toordinal() > upper or self.bounds["train"][1] > lower:
            raise ValueError("Global validation environmental windows overlap a different time partition")
        self.validation_summary = {
            "queries": len(selected), "eligible_coarse_cells": len(self.children), "covered_coarse_cells": len(covered),
            "uncovered_coarse_cells": missing, "uncovered_reason": "No selected valid subcell" if missing else None,
            "coarse_cells_below_quota": sum(len(children) < self.quota for children in self.children.values()),
            "covered_subcells": len(set(selected.tolist())), "eligible_subcells": len(self.subcells),
            "available_by_history_days": {str(days): int((flat_limits >= days).sum()) for days in self.reference_histories},
            "common_queries": int((flat_limits >= max(self.reference_histories)).sum()),
            "dynamic_window_bounds": [earliest.date().isoformat(), latest.date().isoformat()],
            "dynamic_partition_overlap_days": 0, **{key: dict(value) for key, value in coverage.items()},
        }
        payload = json.dumps({
            "version": VALIDATION_VERSION, "provenance": self.validation_provenance, "coverage": self.validation_summary,
            "fields": ["lat", "lon", "delta_lat", "delta_lon", "start_time", "end_time", "available_history_days",
                       "subcell_id", "alignment"],
            "groups": rows,
        },
                             sort_keys=True, separators=(",", ":")) + "\n"
        stored = publish_manifest(destination, payload)
        if stored != payload:
            if json.loads(stored).get("version") != VALIDATION_VERSION:
                raise ValueError(f"Legacy global validation manifest at {destination}; use a v{VALIDATION_VERSION} manifest")
            raise ValueError(f"Validation manifest differs at {destination}; select a new run directory")
        scope = scope or self.validation.get("scope", "full")
        limit = max(self.reference_histories) if scope == "common" else self.history
        if scope == "full" and np.any(flat_limits < limit):
            raise ValueError("The full manifest lacks complete histories for this run; select validation scope 'common'")
        if scope not in {"full", "common"} or self.history > limit:
            raise ValueError("Invalid validation scope or history beyond the common reference histories")
        if scope == "common":
            groups = [[q for q, available in zip(group, history) if available >= limit]
                      for group, history in zip(groups, limits)]
        self.validation_groups = groups
        sizes = {float(width): int(size) for width, size in (batch_sizes or self.sizes).items()}
        if any(sizes.get(width, 0) < 1 for width in self.supports):
            raise ValueError("Validation requires a positive batch size for each spatial support")
        batches = list(homogeneous_batches(groups, sizes, coalesce=True))
        if not batches:
            raise ValueError("The selected validation scope has no eligible queries")
        return batches, hashlib.sha256(payload.encode()).hexdigest()


def _interval_count(intervals):
    covered, last = 0, 0
    for first, end in sorted(intervals):
        covered += max(0, end - max(first, last))
        last = max(last, end)
    return covered


class DownstreamCoverage:
    """Track planned ERA5 cell/day overlap for the fixed observation testing members."""

    def __init__(self, plan):
        self.lower, self.upper = plan.bounds["train"]
        self.history = plan.history
        self.lat_bounds, self.lon_bounds = plan.daily_grid[2:]
        self.members, self.probes, self.by_cell = {}, {}, {}
        self.simulation_years = {}
        if not plan.options.get("downstream_split_dir"):
            return
        directory = Path(plan.options["downstream_split_dir"])
        observations = directory / "initial_observation.json"
        if observations.is_file():
            snapshot = json.loads(observations.read_text())
            for name, entry in snapshot["products"].items():
                records = entry["splits"]["testing"]["members"]
                queries = [QuerySpec(*row["query"]) for row in records]
                self.members[name] = []
                if not queries:
                    continue
                locations = np.asarray([(q.lat, q.lon) for q in queries])
                rows, lat_valid = _axis_cells(self.lat_bounds, locations[:, 0])
                cols, lon_valid = _axis_cells(self.lon_bounds, locations[:, 1], longitude=True)
                for row, col, valid, query in zip(rows, cols, lat_valid & lon_valid, queries):
                    key = (int(row), int(col)) if valid else None
                    self.members[name].append((key, query.start_time.toordinal(), query.end_time.toordinal()))
                    if key is None or key in self.probes:
                        continue
                    self.probes[key] = np.zeros(self.upper - self.lower, dtype=bool)
                    lat = self.lat_bounds[row].mean()
                    lon = (self.lon_bounds[col].mean() + 180) % 360 - 180
                    y, x = min(int(lat + 90), 179), int(lon + 180)
                    for i in range(max(0, y - 1), min(180, y + 2)):
                        for j in range(x - 1, x + 2):
                            self.by_cell.setdefault(i * 360 + j % 360, []).append(key)
        simulation = directory / "simulation.json"
        if simulation.is_file():
            snapshot = json.loads(simulation.read_text())
            self.simulation_years = {name: sorted(int(year) for year, row in entry["input_stats"]["by_year"].items()
                                                 if row["validation"])
                                     for name, entry in snapshot["products"].items()}

    def record(self, query, start, stop):
        cell = min(int(query.lat + 90), 179) * 360 + int(query.lon + 180)
        candidates = self.by_cell.get(cell, ())
        if not candidates:
            return
        if query.is_point:
            row, _ = _axis_cells(self.lat_bounds, np.asarray([query.lat]))
            col, _ = _axis_cells(self.lon_bounds, np.asarray([query.lon]), longitude=True)
            key = (int(row[0]), int(col[0]))
            if key in self.probes:
                self.probes[key][start - self.lower:stop - self.lower] = True
            return
        south, north = query.latitude_bounds
        half = query.delta_lon / 2
        for row, col in candidates:
            bottom, top = self.lat_bounds[row]
            west, east = self.lon_bounds[col]
            shift = 360 * round((query.lon - (west + east) / 2) / 360)
            if bottom < north and top > south and west + shift < query.lon + half and east + shift > query.lon - half:
                self.probes[row, col][start - self.lower:stop - self.lower] = True

    def summary(self, environment_days):
        observation = {}
        for name, members in self.members.items():
            count = 0
            for key, start, stop in members:
                first, last = max(start, self.lower), min(stop, self.upper)
                if key is not None and first < last and self.probes[key][first - self.lower:last - self.lower].any():
                    count += 1
            observation[name] = {"testing_members": len(members), "members_with_planned_era5_cell_day_overlap": count}
        years = {datetime.fromordinal(int(day) + self.lower).year for day in np.flatnonzero(environment_days)}
        return {"observation_testing": observation,
                "simulation_validation_years_with_planned_environment_dates":
                    {name: sorted(years.intersection(held_out)) for name, held_out in self.simulation_years.items()}}


def summarize_plan(plan, epochs, validation_batches):
    """Count planned sequences, attention work, updates, and cumulative coverage."""
    if epochs < 1:
        raise ValueError("Plan epochs must be positive")
    lower, upper = plan.bounds["train"]
    child_seen = np.zeros(len(plan.subcells), dtype=bool)
    dates_seen = np.zeros(upper - lower, dtype=bool)
    downstream = DownstreamCoverage(plan)
    epoch_rows = []
    cumulative = Counter()
    coverage = {key: Counter() for key in ("year", "month", "season", "day_of_month", "support_context", "region", "alignment")}
    for epoch in range(epochs):
        batches, children, alignment = plan.epoch(epoch)
        child_seen[children] = True
        dates = np.zeros(upper - lower + 1, dtype=np.int64)
        counts = Counter(optimizer_steps=len(batches), encoder_forwards=2 * len(batches))
        for batch in batches:
            context, targets = {}, {}
            counts["sequences"] += len(batch)
            duration = (batch[0].end_time - batch[0].start_time).days
            counts["gru_steps"] += len(batch) * (plan.history + duration + sum(FUTURE_DAYS))
            coverage["support_context"][f"{batch[0].delta_lat:g}deg/{duration}day"] += len(batch)
            for query in batch:
                date = query.start_time
                coverage["year"][date.year] += 1
                coverage["month"][date.month] += 1
                coverage["season"][("DJF", "MAM", "JJA", "SON")[(date.month % 12) // 3]] += 1
                coverage["day_of_month"][date.day] += 1
                coverage["region"][f"{int((query.lat + 90) // 30) * 30 - 90:+d}/{int((query.lon + 180) // 60) * 60 - 180:+d}"] += 1
                first, end = date.toordinal() - plan.history, query.end_time.toordinal()
                stop = end + max(FUTURE_DAYS)
                dates[first - lower] += 1
                dates[stop - lower] -= 1
                key = (query.lat, query.lon)
                context.setdefault(key, []).append((first, end))
                targets.setdefault(key, []).append((end, stop))
                downstream.record(query, first, stop)
            counts["daily_spatial_encodings"] += sum(_interval_count(windows) for group in (context, targets)
                                                     for windows in group.values())
        covered = dates.cumsum()[:-1] > 0
        dates_seen |= covered
        cumulative.update(counts)
        coverage["alignment"].update(alignment)
        epoch_rows.append({"epoch": epoch + 1, **counts, "unique_environment_dates": int(covered.sum()),
                           "cumulative_environment_dates": int(dates_seen.sum()), "cumulative_subcells": int(child_seen.sum())})
    return {"eligible_coarse_cells": len(plan.children), "eligible_subcells": len(plan.subcells),
            "coarse_cells_by_valid_subcells": dict(sorted(Counter(map(len, plan.children.values())).items())),
            "partitions": {role: [datetime.fromordinal(day).date().isoformat() for day in bounds]
                           for role, bounds in plan.bounds.items()},
            "validation_batches": len(validation_batches), "validation_sequences": sum(map(len, validation_batches)),
            "epoch_work": epoch_rows, "total_work": dict(cumulative),
            "coverage": {key: dict(sorted(value.items())) for key, value in coverage.items()},
            "downstream_unlabeled_coverage": downstream.summary(dates_seen)}
