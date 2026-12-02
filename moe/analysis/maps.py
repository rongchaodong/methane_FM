"""Native-query expert maps with bounded batches and time-streamed NetCDF shards."""

from collections import defaultdict
from contextlib import ExitStack, closing
from datetime import datetime, timedelta
from pathlib import Path

from netCDF4 import Dataset
import numpy as np
import torch

from encoding.specs import EPOCH, MAX_QUERY_WIDTH_DEGREES, QuerySpec, as_datetime

from ..cache import EmbeddingCache, ProductFeatureCache
from ..data import FLUX_UNIT, GRID_PRODUCTS, MoECollator, product_inputs
from ..model import TARGET_TYPES
from ..simulation import open_grid
from .inference import expert_code, expert_color, expert_ids, infer_experts
from .inputs import arrays, batch_features, write_json


EXPERT_FIELDS = ("routing_weights", "residual_normalized", "contribution_physical")
TASK_FIELDS = ("routing_entropy", "normalized_entropy", "base_physical",
               "prediction_physical", "total_contribution_physical")
MEAN_FIELDS = {
    "mean_routing_weight": "routing_weights",
    "mean_signed_contribution": "contribution_physical",
    "mean_routing_entropy": "routing_entropy",
    "mean_normalized_entropy": "normalized_entropy",
    "mean_base_physical": "base_physical",
    "mean_prediction_physical": "prediction_physical",
    "mean_total_contribution_physical": "total_contribution_physical",
}
EXPERT_MEANS = ("mean_routing_weight", "mean_signed_contribution", "mean_absolute_contribution",
                "dominant_expert_frequency")
NETCDF_FLUX_UNIT = "mg m-2 d-1"
MAP_UNIT = {
    "contribution_physical": NETCDF_FLUX_UNIT,
    "mean_signed_contribution": NETCDF_FLUX_UNIT,
    "mean_absolute_contribution": NETCDF_FLUX_UNIT,
    **{name: NETCDF_FLUX_UNIT for name in TASK_FIELDS if name.endswith("_physical")},
    **{name: NETCDF_FLUX_UNIT for name in MEAN_FIELDS if name.endswith("_physical")},
}


def calendar_windows(*, date=None, month=None, start=None, end=None, interval="day"):
    if date:
        start = as_datetime(date)
        end, interval = start + timedelta(days=1), "day"
    elif month:
        start = datetime.strptime(month, "%Y-%m")
        end, interval = _next_month(start), "month"
    else:
        if not start or not end:
            raise ValueError("A time range requires --start and --end")
        start, end = as_datetime(start), as_datetime(end)
    if start >= end or start.time() != datetime.min.time() or end.time() != datetime.min.time():
        raise ValueError("Map windows require increasing UTC midnight bounds")
    if interval not in {"day", "month"}:
        raise ValueError("Map interval must be day or month")
    while start < end:
        stop = min(end, _next_month(start) if interval == "month" else start + timedelta(days=1))
        yield start, stop
        start = stop


def _next_month(date):
    return datetime(date.year + (date.month == 12), date.month % 12 + 1, 1)


def grid_axes(data, resolution, bounds, product=None):
    south, north, west, east = bounds
    if not (-90 <= south < north <= 90 and -180 <= west <= 180 and -180 <= east <= 180 and west != east):
        raise ValueError("Map bounds must be latitude/longitude edges in degrees")
    if product is not None:
        native = open_grid(product, product_inputs(data, [product])[product])
        lat, lon = native.lat[native.physical_lat], native.lon
        support = native.support
    else:
        if not 0 < resolution <= MAX_QUERY_WIDTH_DEGREES or not np.isclose(
            round(180 / resolution) * resolution, 180, rtol=0, atol=1e-8
        ):
            raise ValueError(f"Resolution must divide 180 degrees and be within (0, {MAX_QUERY_WIDTH_DEGREES:g}]")
        lat = (np.arange(round(180 / resolution)) + .5) * resolution - 90
        lon = (np.arange(round(360 / resolution)) + .5) * resolution - 180
        support = (resolution, resolution)
    within_lon = (lon >= west) & (lon < east) if west < east else (lon >= west) | (lon < east)
    lat, lon = np.sort(lat[(lat >= south) & (lat < north)]), np.sort(lon[within_lon])
    if not len(lat) or not len(lon):
        raise ValueError("No spatial centers in the requested bounding box")
    return lat, lon, support


def window_support(context, registry, query):
    """Count complete native current days and require static driver coverage."""
    start, end = ((date - EPOCH).days for date in (query.start_time, query.end_time))
    daily = {name: np.zeros(end - start, dtype=bool) for name, driver in registry.drivers.items()
             if registry.sources[driver.source].frequency == "daily"}
    static = {name for name, driver in registry.drivers.items()
              if registry.sources[driver.source].frequency == "static"}
    for block in context.blocks:
        frequency = registry.sources[block.source].frequency
        if frequency == "static":
            static.difference_update(name for i, name in enumerate(block.driver_names)
                                     if block.variable_mask[:, i].any())
        elif frequency == "daily":
            day = block.metadata[:, 4].astype(np.int64) - start
            inside = (day >= 0) & (day < end - start)
            for i, name in enumerate(block.driver_names):
                daily[name][day[inside & block.variable_mask[:, i]]] = True
    complete_days = int(np.logical_and.reduce(list(daily.values())).sum()) if daily else end - start
    return complete_days, not static


class MapFeatures:
    """Reuse only complete exact-key cache hits and gather on scoped misses."""

    def __init__(self, provider, gatherer, data, device, cache=None, output_cache=None):
        self.provider, self.gatherer, self.device = provider, gatherer, device
        self.cache, self.output_cache = cache, output_cache
        self.mode = data.get("gather_mode", "history")
        self.collator = MoECollator(gatherer=gatherer, gather_mode=self.mode, feature_provider=provider,
                                   simulation_daily_start=data.get("simulation_daily_start", "1979-01-01"))
        self.counts = defaultdict(int)

    def _support_contexts(self, samples):
        if not samples:
            return []
        # The dates were checked against the same source cutoff before reading.
        cutoff = self.collator.simulation_daily_start if samples[0]["product"] in GRID_PRODUCTS else None
        return self.gatherer.gather_sequences([row["query"] for row in samples], history_days=0, daily_start=cutoff)

    def read(self, samples, read_batch_size):
        shape = len(samples)
        days = np.zeros(shape, dtype=np.int16)
        static = np.zeros(shape, dtype=bool)
        output_indices, batches = [], []
        for begin in range(0, shape, read_batch_size):
            chunk = samples[begin:begin + read_batch_size]
            cutoff = self.gatherer.daily_start
            if chunk[0]["product"] in GRID_PRODUCTS:
                cutoff = max(cutoff or datetime.min, self.collator.simulation_daily_start)
            eligible = [i for i, row in enumerate(chunk) if cutoff is None or row["query"].end_time > cutoff]
            loaded, cached = {}, {}
            if self.cache is not None and eligible:
                keys = self.cache.keys([chunk[i] for i in eligible])
                found = self.cache.lookup(keys)
                matches = [i for i, key in zip(eligible, keys) if key in found]
                if matches:
                    cached = dict(zip(matches, self.cache.read([chunk[i] for i in matches])))
                self.counts["cache_hits"] += sum(value is not None for value in cached.values())
                self.counts["cache_absent_features"] += sum(value is None for value in cached.values())
                self.counts["cache_misses"] += len(eligible) - len(matches)
            read_online = [i for i in eligible if i not in cached]
            if self.mode == "history_and_query_window":
                contexts = dict(zip(read_online, self.collator.gather_contexts([chunk[i] for i in read_online])))
                support_contexts = contexts | dict(zip(cached, self._support_contexts([chunk[i] for i in cached])))
            else:
                support_contexts = dict(zip(eligible, self._support_contexts([chunk[i] for i in eligible])))
                contexts = {}
            online_members = []
            for i, context in support_contexts.items():
                if context is None:
                    continue
                query = chunk[i]["query"]
                valid_days, static_ok = window_support(context, self.provider.registry, query)
                days[begin + i], static[begin + i] = valid_days, static_ok
                if valid_days == (query.end_time - query.start_time).days and static_ok:
                    if i in cached:
                        if cached[i] is not None:
                            loaded[i] = cached[i]
                    else:
                        online_members.append(i)
            if online_members:
                if self.mode == "history_and_query_window":
                    online_contexts = [contexts[i] for i in online_members]
                else:
                    contexts = self.collator.gather_contexts([chunk[i] for i in online_members])
                    pairs = [(i, context) for i, context in zip(online_members, contexts) if context is not None]
                    online_members, online_contexts = zip(*pairs) if pairs else ([], [])
                if online_contexts:
                    environment = (self.provider.extract(online_contexts) if getattr(self.provider, "kind", None) == "raw"
                                   else self.collator.environmental_collator.collate_contexts(online_contexts))
                    features = batch_features(self.provider, {"environment": environment}, self.device).float().cpu()
                    if not torch.isfinite(features).all():
                        raise FloatingPointError("Nonfinite online environmental features in map batch")
                    loaded.update(zip(online_members, features))
                    self.counts["online_features"] += len(features)
                    if self.output_cache is not None:
                        keys = self.output_cache.keys([chunk[i] for i in online_members])
                        self.output_cache.write(dict(zip(keys, features)))
            if loaded:
                ordered = sorted(loaded)
                output_indices.extend(begin + i for i in ordered)
                batches.append(torch.stack([loaded[i] for i in ordered]))
        return np.asarray(output_indices, dtype=np.int64), torch.cat(batches) if batches else None, days, static


class TemporalMaps:
    """Accumulate per-location day-weighted statistics over completed query windows."""

    def __init__(self, cells, experts):
        shape = (cells, len(TARGET_TYPES))
        self.days = np.zeros(cells, dtype=np.int32)
        self.totals = {name: np.zeros((*shape, experts) if name in EXPERT_MEANS else shape, dtype=np.float64)
                       for name in (*MEAN_FIELDS, "mean_absolute_contribution", "dominant_expert_frequency")}

    def update(self, location, values, duration):
        self.days[location] += duration
        for target, source in MEAN_FIELDS.items():
            self.totals[target][location] += values[source].astype(np.float64) * duration
        self.totals["mean_absolute_contribution"][location] += np.abs(
            values["contribution_physical"].astype(np.float64)) * duration
        self.totals["dominant_expert_frequency"][location[:, None], np.arange(len(TARGET_TYPES)),
                                                values["dominant_index"]] += duration

    def means(self):
        for name, values in self.totals.items():
            divisor = self.days.reshape((-1,) + (1,) * (values.ndim - 1))
            yield name, np.divide(values, divisor, out=np.full_like(values, np.nan), where=divisor > 0)


def _float_variable(handle, name, dims):
    variable = handle.createVariable(name, "f4", dims, fill_value=np.nan, zlib=True, complevel=2)
    variable.units = MAP_UNIT.get(name, "1")
    if variable.units == NETCDF_FLUX_UNIT:
        variable.chemical_species = "CH4"
    if name in {"routing_entropy", "mean_routing_entropy"}:
        variable.long_name = "Routing entropy in nats" if name == "routing_entropy" else "Mean routing entropy in nats"
    return variable


def write_map_shard(path, model, reader, lat, lon, support, windows, product, batch_size, read_batch_size, precision):
    ids = expert_ids(model)
    codes = np.asarray([expert_code(name) for name in ids], dtype=np.int64)
    if len(set(codes)) != len(ids):
        raise ValueError("Persistent expert codes collided")
    plan = TemporalMaps(len(lat) * len(lon), len(ids))
    with Dataset(path, "w", format="NETCDF4") as handle:
        handle.createDimension("time", None)
        for name, size in (("lat", len(lat)), ("lon", len(lon)), ("task", len(TARGET_TYPES)), ("expert", len(ids)),
                           ("bounds", 2)):
            handle.createDimension(name, size)
        handle.setncatts({
            "Conventions": "CF-1.10", "title": "Methane MoE expert attribution at native query centers",
            "window_policy": "All requested days must have all daily drivers. All static drivers are required. "
                             "A daily driver needs at least one valid native cell per day.",
            "aggregate_policy": "Each evaluated window is weighted by its real number of days.",
            "entropy_interpretation": "Concentration of the routing distribution",
        })
        time = handle.createVariable("time", "f8", ("time",))
        time.setncatts({"units": "days since 1970-01-01 00:00:00", "calendar": "proleptic_gregorian",
                        "bounds": "time_bounds"})
        time_bounds = handle.createVariable("time_bounds", "f8", ("time", "bounds"))
        for axis, coordinate, step, units in (("lat", lat, support[0], "degrees_north"),
                                              ("lon", lon, support[1], "degrees_east")):
            variable = handle.createVariable(axis, "f8", (axis,))
            variable[:] = coordinate
            variable.setncatts({"units": units, "bounds": f"{axis}_bounds"})
            edges = coordinate[:, None] + np.asarray([-step / 2, step / 2])
            handle.createVariable(f"{axis}_bounds", "f8", (axis, "bounds"))[:] = (
                np.clip(edges, -90, 90) if axis == "lat" else edges)
        handle.createVariable("task", str, ("task",))[:] = np.asarray(TARGET_TYPES, dtype=object)
        for name, data in (("expert", ids), ("expert_parent_id", [row["parent_expert_id"] or "" for row in model.expert_records]),
                           ("expert_color", [expert_color(expert) for expert in ids])):
            handle.createVariable(name, str, ("expert",))[:] = np.asarray(data, dtype=object)
        handle.createVariable("expert_code", "i8", ("expert",))[:] = codes

        spatial = ("lat", "lon")
        task_dims, expert_dims = (*spatial, "task"), (*spatial, "task", "expert")
        dtypes = {"available_days": "i2", "valid_static": "u1", "valid": "u1"}
        masks = {name: handle.createVariable(name, dtype, ("time", *spatial), zlib=True)
                 for name, dtype in dtypes.items()}
        masks["available_days"].units = "days"
        dominant = handle.createVariable("dominant_expert_code", "i8", ("time", *task_dims), fill_value=-1, zlib=True)
        dominant.long_name = "Persistent expert code of the greatest routing weight"
        series = {name: _float_variable(handle, name, ("time", *(expert_dims if name in EXPERT_FIELDS else task_dims)))
                  for name in (*EXPERT_FIELDS, *TASK_FIELDS)}
        points = len(lat) * len(lon)
        for tick, (start, end) in enumerate(windows):
            duration = (end - start).days
            bounds = ((start - EPOCH).days, (end - EPOCH).days)
            time[tick], time_bounds[tick, :] = sum(bounds) / 2, bounds
            period = {name: np.full((points, len(TARGET_TYPES), len(ids)) if name in EXPERT_FIELDS else
                                    (points, len(TARGET_TYPES)), np.nan, dtype=np.float32)
                      for name in series}
            active = np.full((points, len(TARGET_TYPES)), -1, dtype=np.int64)
            available, static, valid = (np.zeros(points, dtype=dtype) for dtype in (np.int16, bool, bool))
            for begin in range(0, points, batch_size):
                stop = min(points, begin + batch_size)
                samples = [{"query": QuerySpec(lat[row], lon[col], start, end, *support), "product": product}
                           for row, col in (divmod(i, len(lon)) for i in range(begin, stop))]
                positions, features, days, static_ok = reader.read(samples, read_batch_size)
                available[begin:stop], static[begin:stop] = days, static_ok
                if features is None:
                    continue
                result = infer_experts(model, features, precision=precision, include_signature=False)
                values = arrays(result, *series, "dominant_index")
                location = begin + positions
                for name, destination in period.items():
                    destination[location] = values[name]
                active[location] = codes[values["dominant_index"]]
                valid[location] = True
                plan.update(location, values, duration)
            for name, values in (("available_days", available), ("valid_static", static), ("valid", valid)):
                masks[name][tick, :, :] = values.reshape(len(lat), len(lon))
            dominant[tick] = active.reshape(len(lat), len(lon), len(TARGET_TYPES))
            for name, variable in series.items():
                variable[tick] = period[name].reshape(len(lat), len(lon), *period[name].shape[1:])

        handle.createVariable("analyzed_days", "i4", spatial, zlib=True)[:] = plan.days.reshape(len(lat), len(lon))
        handle["analyzed_days"].units = "days"
        for name, data in plan.means():
            variable = _float_variable(handle, name, expert_dims if name in EXPERT_MEANS else task_dims)
            variable[:] = data.reshape(len(lat), len(lon), *data.shape[1:])
            if name in {"mean_routing_weight", "dominant_expert_frequency"}:
                winner = codes[np.nan_to_num(data, nan=-1).argmax(axis=-1)]
                winner[plan.days == 0] = -1
                label = "mean_weight" if name == "mean_routing_weight" else "frequency"
                handle.createVariable(f"dominant_by_{label}_code", "i8", task_dims, fill_value=-1, zlib=True)[:] = (
                    winner.reshape(len(lat), len(lon), len(TARGET_TYPES)))
    return int(np.count_nonzero(plan.days))


def _open_map_cache(path, data, provider, *, create=False):
    if create:
        path.mkdir(parents=True, exist_ok=False)
        options = {"cache_dtype": "float32", "cache_export": {"precision": "fp32"}}
    else:
        import json

        stored = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        options = {"cache_dtype": stored["storage_dtype"],
                   "cache_export": {"precision": {"float32": "fp32", "bfloat16": "bf16"}[stored["encoding_dtype"]]}}
    return EmbeddingCache({**data, **options, "cache_path": path}, provider.provenance, create=create,
                          producer={"mode": "expert_analysis_map"})


def global_maps(output, model, provider, device, data, windows, metadata, *, resolution, bounds, grid_product,
                batch_size, read_batch_size, rows_per_shard, precision, cache_path=None, cache_product=None,
                write_feature_cache=None, plots=False, contribution_limit=None):
    if provider.registry is None:
        raise ValueError("Geographic analysis requires a Feature Provider with native drivers and an online extractor")
    if cache_product and grid_product and cache_product != grid_product:
        raise ValueError("A product cache must match the native grid product when both are specified")
    if min(batch_size, read_batch_size, rows_per_shard) < 1:
        raise ValueError("Map batch and shard sizes must be positive")
    lat, lon, support = grid_axes(data, resolution, bounds, grid_product)
    paths = []
    with ExitStack() as resources:
        gatherer = resources.enter_context(closing(provider.make_gatherer()))
        cache = None
        if cache_path:
            cache = resources.enter_context(closing(_open_map_cache(Path(cache_path), data, provider)))
        elif cache_product:
            cache_paths = data.get("cache_paths") or {}
            if cache_product not in cache_paths:
                raise ValueError(f"No configured feature cache for {cache_product}; supply --config or --cache-path")
            caches = resources.enter_context(closing(ProductFeatureCache(
                {**data, "cache_paths": {cache_product: cache_paths[cache_product]}}, provider)))
            cache = caches.caches[cache_product]
        output_cache = (resources.enter_context(closing(_open_map_cache(Path(write_feature_cache), data, provider,
                                                                        create=True))) if write_feature_cache else None)
        reader = MapFeatures(provider, gatherer, data, device, cache, output_cache)
        cells = 0
        for row in range(0, len(lat), rows_per_shard):
            path = output / f"lat-{row:05d}.nc"
            cells += write_map_shard(path, model, reader, lat[row:row + rows_per_shard], lon, support, windows,
                                     grid_product or cache_product or "global", batch_size, read_batch_size, precision)
            paths.append(path)
    write_json(output / "maps.json", {
        **metadata, "shards": [path.name for path in paths], "valid_locations": cells,
        "grid_product": grid_product, "query_product": grid_product or cache_product or "global",
        "grid_shape": [len(lat), len(lon)], "query_spatial_width_degrees": support, "bounds": bounds,
        "windows": [{"start": a.isoformat(), "end_exclusive": b.isoformat()} for a, b in windows],
        "requested_cache": str(cache.path) if cache else None, "cache_identity": cache.identity if cache else None,
        "cache_storage_dtype": cache.dtype.name if cache else None, "online_feature_dtype": "float32",
        "written_feature_cache": write_feature_cache, "feature_reads": dict(reader.counts),
        "flux_unit": FLUX_UNIT, "gate": "All static drivers and all current days require valid native support",
        "aggregation": "Mean of window-level results, weighted by evaluated UTC days",
    })
    if plots:
        from .map_plots import plot_maps

        plot_maps(output, paths, lat, lon, support, expert_ids(model), len(windows) == 1, contribution_limit)
