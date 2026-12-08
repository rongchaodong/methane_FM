"""Build one resumable native-grid environmental NetCDF from the existing DriverRegistry."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timedelta
import fcntl
from hashlib import sha256
import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import netCDF4
import numpy as np
import yaml

from encoding.environment import (ANNUAL, CATEGORY_FILL, DYNAMIC, DYNAMIC_BITS, FEATURES, SCHEMA_VERSION,
                                  SOIL_METADATA, STATIC_CATEGORICAL, STATIC_CONTINUOUS, TIME_ORIGIN, TIME_UNITS)
from encoding.projected import _NORTH, _SOUTH, _igh_parallels, pixel_xy
from encoding.sources import build_data_sources, containing_cells, driver_inventory
from encoding.specs import DriverRegistry


YEARS = tuple(range(1979, 2026))
SOIL = STATIC_CONTINUOUS[:-1]
MAPPING = "soil-igh-canonical-center-native-half-open-v1"
MAPPING_FLAGS = "mapped projection_domain_or_noncanonical outside_native_grid"


def read_config(path):
    return yaml.safe_load(Path(path).read_text())


def calendar(years):
    return np.arange(np.datetime64(f"{years[0]}-01-01"), np.datetime64(f"{years[-1] + 1}-01-01"),
                     dtype="datetime64[D]")


def yearly_dates(year):
    first = datetime(year, 1, 1)
    return [first + timedelta(days=i) for i in range((datetime(year + 1, 1, 1) - first).days)]


def layout(config):
    shape = tuple(config["build"]["chunk_shape"])
    level = config["build"]["compression_level"]
    if len(shape) != 3 or min(shape) < 1 or shape[2] != len(DYNAMIC) or not 0 <= level <= 9:
        raise ValueError("Require positive [cells, days, 5] chunks and zlib level 0–9")
    return shape, level


def integers_and_mask(values, count):
    observed = np.isfinite(values)
    finite = values[observed]
    if np.any(finite != np.floor(finite)) or np.any(finite <= CATEGORY_FILL) or np.any(finite > 32767):
        raise ValueError("Source category IDs cannot be represented as int16")
    raw = np.full(values.shape, CATEGORY_FILL, np.int16)
    raw[observed] = finite
    return raw, observed & (raw >= 0) & (raw < count)


def physical_values(variable, key=slice(None), dtype=np.float32):
    """Apply declared NetCDF scaling and preserve source missing values as NaN."""
    variable.set_always_mask(False)
    result = variable[key]
    return np.ma.asarray(result, dtype=dtype).filled(np.nan) if np.ma.isMaskedArray(result) else np.asarray(result, dtype=dtype)


class Inputs:
    def __init__(self, config, *, years=YEARS, inventory=True):
        self.years = tuple(years)
        self.registry = DriverRegistry.from_file(config["registry"])
        self.drivers = self.registry.drivers
        required = {name for features in FEATURES.values() for name in features}
        if set(self.drivers) != required:
            raise ValueError("The build requires exactly the registered 17 environmental drivers")
        self.sources = build_data_sources(self.registry, {"netcdf_chunk_cache_mib": 0})
        self.soil = self.sources[self.drivers["Bd"].source]
        self.era = self.sources[self.drivers["TAIR"].source]
        self.coarse = self.sources[self.drivers["clelev"].source]
        self.global_tables = self.sources[self.drivers["CH4_concentration"].source]
        self.units = {name: spec.units or "unknown" for name, spec in self.drivers.items()}
        self.units.update(dict.fromkeys(STATIC_CATEGORICAL, "1"))
        if inventory:
            self.inventory = self.source_inventory()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for source in self.sources.values():
            source.close()

    def path(self, name, year=None):
        path = self.drivers[name].path
        return path if year is None else path.format(year=year)

    def source_inventory(self):
        inventory = driver_inventory(self.registry, sample_large=True)
        for name in DYNAMIC:
            expected = {str(Path(self.path(name, year)).resolve()) for year in self.years}
            inventory[name] = [entry for entry in inventory[name] if entry["path"] in expected]
            if len(inventory[name]) != len(self.years):
                raise ValueError(f"{name}: gaps in the expected annual ERA5 file inventory")
        return inventory

    def variable(self, name, year=None):
        source = self.era if year is not None else self.coarse
        entry = source._open(self.path(name, year))
        driver = self.drivers[name]
        return entry, entry["dataset"][driver.variable or name]

    def check_axes(self):
        for year in self.years:
            expected_days = yearly_dates(year)
            for name in DYNAMIC:
                entry, var = self.variable(name, year)
                if list(entry["time_lookup"]) != expected_days:
                    raise ValueError(f"{name} {year}: expected ascending daily Gregorian coordinates with no gaps")
                if self.units[name] != var.units:
                    raise ValueError(f"{name} {year}: source unit {var.units!r} differs from the DriverRegistry")
        for name in ("clelev", *STATIC_CATEGORICAL):
            _, var = self.variable(name)
            if name == "clelev" and self.units[name] == "unknown" and getattr(var, "units", ""):
                self.units[name] = var.units
        for name, table in zip((driver.name for driver in self.global_tables.drivers), self.global_tables.tables):
            if not set(self.years).issubset(table):
                raise ValueError(f"{name}: missing expected annual rows")

    def annual(self, years):
        tables = {driver.name: table for driver, table in zip(self.global_tables.drivers, self.global_tables.tables)}
        return np.asarray([[tables[name][year] for name in ANNUAL] for year in years], dtype=np.float32)

    def coarse_planes(self):
        result = {}
        for name in ("clelev", *STATIC_CATEGORICAL):
            entry, var = self.variable(name)
            dims = tuple(entry["dataset"][axis].dimensions[0] for axis in self.coarse.spec.coordinates)
            values = physical_values(var, dtype=np.float64)
            if var.dimensions != dims:
                values = values.T
            result[name] = values
        return result


def native_indexes(grid, lat, lon):
    row, inside_row = containing_cells(grid[2], lat)
    col, inside_col = containing_cells(grid[3], lon, longitude=True)
    return np.where(inside_row & inside_col, row * len(grid[1]) + col, -1).astype(np.int32)


def soil_projection(native):
    """Return row-wise IGH lobe envelopes to avoid GDAL inverse failures over the gaps."""
    if native.crs.to_dict().get("proj") != "igh":
        return ()
    _, y = pixel_xy(native.transform, 0, np.arange(native.height) + .5)
    origin = native.crs.to_dict().get("lon_0", 0)
    envelopes = []
    for region, lobes in ((y >= 0, _NORTH), (y < 0, _SOUTH)):
        for west, meridian, east in lobes:
            _, x0, slope = _igh_parallels(native.crs, origin + meridian, y[region])
            lower, upper = np.full(len(y), np.inf), np.full(len(y), -np.inf)
            lower[region] = x0 + (west - meridian) * slope - .01
            upper[region] = x0 + (east - meridian) * slope + .01
            envelopes.append((lower, upper))
    return envelopes


def inverse_pixels(source, native, rows, cols, envelopes):
    x, y = pixel_xy(native.transform, cols + .5, rows + .5)
    permitted = np.zeros(len(rows), bool) if envelopes else np.ones(len(rows), bool)
    for lower, upper in envelopes:
        permitted |= (x >= lower[rows]) & (x <= upper[rows])
    lon, lat = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    if permitted.any():
        lon[permitted], lat[permitted] = source._inverse(native, x[permitted], y[permitted])
    return x, y, lat, lon


def _compact(native_ids):
    unique, inverse = np.unique(native_ids[native_ids >= 0], return_inverse=True)
    index = np.full(len(native_ids), -1, np.int32)
    index[native_ids >= 0] = inverse
    return unique.astype(np.int32), index


def spatial_plan(inputs, *, coverage=True):
    datasets = [inputs.soil._open(inputs.path(name)) for name in SOIL]
    native = datasets[0]
    valid_count = np.zeros(native.shape, np.uint8)
    soil_valid_counts = {}
    for name, src in zip(SOIL, datasets):
        values = src.read(1, masked=True)
        observed = ~np.ma.getmaskarray(values) & np.isfinite(values.data)
        valid_count += observed
        soil_valid_counts[name] = int(observed.sum())
    soil_ids = np.flatnonzero(valid_count.ravel() == len(SOIL)).astype(np.int32)
    rows, cols = np.divmod(soil_ids, native.width)
    soil = np.column_stack([src.read(1)[rows, cols] for src in datasets]).astype(np.float32)
    envelopes = soil_projection(native)
    x, y, lat, lon = (np.empty(len(rows), dtype=np.float64) for _ in range(4))
    for start in range(0, len(rows), 131072):
        span = slice(start, start + 131072)
        x[span], y[span], lat[span], lon[span] = inverse_pixels(inputs.soil, native, rows[span], cols[span], envelopes)
    if inputs.era._grid is None:
        inputs.variable(DYNAMIC[0], inputs.years[0])
    coarse_planes = inputs.coarse_planes()
    projection = np.isfinite(lat) & np.isfinite(lon)

    era_native, era_index = _compact(native_indexes(inputs.era._grid, lat, lon))
    coarse_native, coarse_index = _compact(native_indexes(inputs.coarse._grid, lat, lon))

    def status(index):
        return np.where(projection, np.where(index >= 0, 0, 2), 1).astype(np.uint8)

    land = coarse_planes["clelev"].ravel()
    matched_land = np.zeros(len(rows), bool)
    matched = coarse_index >= 0
    matched_land[matched] = np.isfinite(land[coarse_native[coarse_index[matched]]])
    summary = {"raster_shape": list(native.shape), "raster_pixels": int(valid_count.size),
               "joint_valid_pixels": len(rows), "excluded_pixels": int(valid_count.size - len(rows)),
               "per_driver_valid_pixels": soil_valid_counts,
               "pixels_by_valid_soil_driver_count": np.bincount(valid_count.ravel(), minlength=7).tolist(),
               "soil_pixels_without_valid_clelev": int((~matched_land).sum()),
               "era5_mapping_status_counts": np.bincount(status(era_index), minlength=3).tolist(),
               "coarse_mapping_status_counts": np.bincount(status(coarse_index), minlength=3).tolist()}
    if coverage:
        summary.update(coverage_summary(inputs, native, valid_count, envelopes, land))
    category, category_valid = zip(*(integers_and_mask(coarse_planes[name].ravel()[coarse_native],
                                                      inputs.drivers[name].categories) for name in STATIC_CATEGORICAL))
    elevation = land[coarse_native, None].astype(np.float32)
    arrays = dict(zip(SOIL_METADATA, (soil_ids, rows, cols, x, y, lat, lon, projection.astype(np.uint8),
                                      era_index, status(era_index), coarse_index, status(coarse_index))))
    arrays.update(soil_continuous=soil, soil_continuous_valid=np.ones(soil.shape, np.uint8),
                  coarse_continuous=elevation, coarse_continuous_valid=np.isfinite(elevation),
                  static_categorical=np.column_stack(category), static_categorical_valid=np.column_stack(category_valid))
    for name, grid, indexes in (("era5", inputs.era._grid, era_native), ("coarse", inputs.coarse._grid, coarse_native)):
        iy, ix = np.divmod(indexes, len(grid[1]))
        arrays.update({f"{name}_native_id": indexes, f"{name}_row": iy, f"{name}_col": ix,
                       f"{name}_lat": grid[0][iy], f"{name}_lon": grid[1][ix]})
    info = {"coverage": summary, "soil_crs_wkt": native.crs.to_wkt(), "soil_crs_authority": native.crs.to_string(),
            "soil_affine": list(native.transform)[:6], "soil_geotransform": list(native.transform.to_gdal()),
            "soil_source_tags": {name: {key: value for key, value in src.tags().items()
                                        if key in ("Code_version", "Outputs_version", "WoSIS_version", "Outputs_abstract")}
                                 for name, src in zip(SOIL, datasets)},
            "era5_shape": [len(axis) for axis in inputs.era._grid[:2]],
            "coarse_shape": [len(axis) for axis in inputs.coarse._grid[:2]],
            "coarse_center_offset": list(inputs.coarse.spec.center_offset)}
    return arrays, info


def coverage_summary(inputs, native, valid_count, envelopes, land):
    """Count geographic exclusions without treating the historical elevation mask as land truth."""
    bins = np.zeros((12, 12, 3), np.int64)
    canon = 0
    lat_min, lat_max = 90., -90.
    columns = np.arange(native.width, dtype=np.int32)
    for first in range(0, native.height, 64):
        last = min(first + 64, native.height)
        rows = np.repeat(np.arange(first, last, dtype=np.int32), native.width)
        cols = np.tile(columns, last - first)
        _, _, lat, lon = inverse_pixels(inputs.soil, native, rows, cols, envelopes)
        geographic = np.isfinite(lat) & np.isfinite(lon)
        canon += int(geographic.sum())
        if not geographic.any():
            continue
        lat, lon = lat[geographic], lon[geographic]
        lat_min, lat_max = min(lat_min, float(lat.min())), max(lat_max, float(lat.max()))
        present = valid_count[first:last].ravel()[geographic] == len(SOIL)
        native_coarse = native_indexes(inputs.coarse._grid, lat, lon)
        historical = (native_coarse >= 0) & np.isfinite(land[native_coarse])
        group = np.minimum(((lat + 90) // 15).astype(int), 11) * 12 + ((lon + 180) // 30).astype(int)
        for col, selection in enumerate((~present, ~present & historical, present)):
            bins[..., col] += np.bincount(group[selection], minlength=144).reshape(12, 12)
    regions = [{"lat": [int(i * 15 - 90), int((i + 1) * 15 - 90)],
                "lon": [int(j * 30 - 180), int((j + 1) * 30 - 180)],
                "excluded_soil": int(bins[i, j, 0]), "excluded_with_valid_clelev": int(bins[i, j, 1]),
                "joint_soil": int(bins[i, j, 2])} for i, j in zip(*np.nonzero(bins.any(axis=-1)))]
    return {"geographic_raster_center_lat_range": [lat_min, lat_max], "noncanonical_raster_centers": int(valid_count.size - canon),
            "geographic_excluded_pixels": int(bins[..., 0].sum()),
            "excluded_pixels_with_valid_clelev": int(bins[..., 1].sum()), "coverage_by_region": regions}


def _extract_feature(path, name, coordinates, native_ids, days, target):
    with netCDF4.Dataset(path) as file:
        var = file[name]
        dims = tuple(file[axis].dimensions[0] for axis in coordinates)
        order = [var.dimensions.index(dim) for dim in dims]
        height, width, _ = [var.shape[d] for d in order]
        if isinstance(days, int):
            day_slice, positions = slice(0, days), None
        else:
            time = file[coordinates[2]]
            actual = netCDF4.num2date(time[:], time.units, calendar=getattr(time, "calendar", "standard"),
                                      only_use_cftime_datetimes=False)
            lookup = {date: index for index, date in enumerate(actual)}
            indexes = np.array([lookup.get(date, -1) for date in days])
            positions = np.flatnonzero(indexes >= 0)
            if not len(positions):
                target.fill(np.nan)
                return
            first, last = indexes[positions].min(), indexes[positions].max()
            day_slice = slice(first, last + 1)
            offsets = indexes[positions] - first
            if len(positions) == len(days) and np.array_equal(offsets, positions):
                positions = None
            else:
                target.fill(np.nan)
        chunks = var.chunking()
        ny, nx = (90, 180) if chunks == "contiguous" else (chunks[order[0]], chunks[order[1]])
        var.set_var_chunk_cache(2 * 1024**2, 1021, .75)
        rows, cols = np.divmod(native_ids, width)
        tile_count = (width + nx - 1) // nx
        tile = (rows // ny) * tile_count + (cols // nx)
        index = tile.argsort(kind="stable")
        groups = np.split(index, np.flatnonzero(np.diff(tile[index])) + 1)
        for ids in groups:
            j, k = divmod(tile[ids[0]], tile_count)
            y, x = j * ny, k * nx
            keys = [slice(y, min(y + ny, height)), slice(x, min(x + nx, width)), day_slice]
            data = physical_values(var, tuple(keys[i] for i in np.argsort(order))).transpose(order)
            selected = data[rows[ids] - y, cols[ids] - x]
            if positions is None:
                target[ids] = selected
            else:
                target[np.ix_(ids, positions)] = selected[:, offsets]


def _extract_shared(args, shm_name, shape, column):
    memory = SharedMemory(name=shm_name)
    try:
        _extract_feature(*args, np.ndarray(shape, dtype=np.float32, buffer=memory.buf)[column])
    finally:
        memory.close()


@contextmanager
def extracted_year(inputs, native_ids, year, pool=None, *, match_dates=False):
    dates = yearly_dates(year)
    n_days = len(dates)
    shape = len(DYNAMIC), len(native_ids), n_days
    args = [(inputs.path(name, year), inputs.drivers[name].variable or name, inputs.era.spec.coordinates, native_ids,
             dates if match_dates else n_days)
            for name in DYNAMIC]
    if pool is None:
        data = np.empty(shape, np.float32)
        for arg, column in zip(args, data):
            _extract_feature(*arg, column)
        yield data
        return
    memory = SharedMemory(create=True, size=int(np.prod(shape)) * 4)
    try:
        tasks = [pool.submit(_extract_shared, arg, memory.name, shape, i) for i, arg in enumerate(args)]
        wait(tasks)
        for task in tasks:
            task.result()
        yield np.ndarray(shape, dtype=np.float32, buffer=memory.buf)
    finally:
        memory.close()
        memory.unlink()


def schema(file, arrays, info, inputs, years, chunk_shape, level):
    dates = calendar(years)
    shape = (min(chunk_shape[0], len(arrays["era5_lat"])), min(chunk_shape[1], len(dates)), len(DYNAMIC))
    for dim, size in (("soil_cell", len(arrays["soil_id"])), ("era5_cell", len(arrays["era5_lat"])),
                      ("coarse_cell", len(arrays["coarse_lat"])), ("time", len(dates)), ("year", len(years)),
                      ("soil_feature", len(SOIL)), ("coarse_continuous_feature", 1)):
        file.createDimension(dim, size)
    for group, names in FEATURES.items():
        dim = f"{group}_feature"
        file.createDimension(dim, len(names))
        file.createVariable(f"{group}_name", str, (dim,))[:] = np.asarray(names, dtype=object)
        file.createVariable(f"{group}_unit", str, (dim,))[:] = np.asarray([inputs.units[name] for name in names], dtype=object)
    file.schema_version = SCHEMA_VERSION
    file.spatial_mapping_version = MAPPING
    file.soil_crs_authority = info["soil_crs_authority"]
    file.soil_affine = info["soil_affine"]
    file.soil_raster_shape = info["coverage"]["raster_shape"]
    file.era5_native_shape = info["era5_shape"]
    file.coarse_native_shape = info["coarse_shape"]
    file.coarse_center_offset = info["coarse_center_offset"]
    file.annual_visibility = "latest completed Gregorian calendar year at the day start"
    file.soil_id_definition = "zero-based native row * raster width + native column"
    file.registry_driver_order = json.dumps(list(inputs.registry.drivers))
    file.registry_normalization = json.dumps({name: [driver.mean, driver.std]
                                              for name, driver in inputs.drivers.items()})
    file.unknown_source_units = "unknown denotes an unlabelled source and registry; values are unchanged"
    crs = file.createVariable("soil_crs", "i4")
    crs.crs_wkt = info["soil_crs_wkt"]
    crs.spatial_ref = info["soil_crs_wkt"]
    crs.GeoTransform = " ".join(map(str, info["soil_geotransform"]))
    crs.assignValue(0)
    properties = {
        "soil_continuous": ("soil_cell", "soil_feature"),
        "coarse_continuous": ("coarse_cell", "coarse_continuous_feature"),
        "static_categorical": ("coarse_cell", "static_categorical_feature"),
    }
    for name, data in arrays.items():
        if name in SOIL_METADATA:
            dims = ("soil_cell",)
        elif name in properties or name.endswith("_valid"):
            dims = properties[name.removesuffix("_valid")]
        else:
            dims = ("era5_cell" if name.startswith("era5_") else "coarse_cell",)
        fill = CATEGORY_FILL if name == "static_categorical" else np.nan if data.dtype.kind == "f" else False
        dtype = "u1" if data.dtype == bool else data.dtype
        var = file.createVariable(name, dtype, dims, fill_value=fill)
        var[:] = data
        if name.endswith("_status"):
            var.flag_values = np.arange(3, dtype=np.uint8)
            var.flag_meanings = MAPPING_FLAGS
        if name.endswith("lat"):
            var.units = "degrees_north"
        if name.endswith("lon"):
            var.units = "degrees_east"
        if name in ("soil_x", "soil_y"):
            var.units = "m"
            var.grid_mapping = "soil_crs"
    time_var = file.createVariable("time", "i4", ("time",), fill_value=False)
    time_var.units, time_var.calendar = TIME_UNITS, "proleptic_gregorian"
    time_var[:] = (dates - TIME_ORIGIN).astype(np.int32)
    file.createVariable("year", "i4", ("year",), fill_value=False)[:] = years
    previous = dates.astype("datetime64[Y]").astype(np.int32) + 1969
    visible = np.searchsorted(years, previous, side="right") - 1
    file.createVariable("visible_annual_index", "i4", ("time",), fill_value=False)[:] = visible
    annual = inputs.annual(years)
    file.createVariable("annual", "f4", ("year", "annual_feature"), fill_value=np.nan)[:] = annual
    file.createVariable("annual_valid", "u1", ("year", "annual_feature"), fill_value=False)[:] = np.isfinite(annual)
    filters = dict(compression="zlib" if level else None, complevel=level, shuffle=bool(level), fletcher32=True)
    file.createVariable("dynamic", "f4", ("era5_cell", "time", "dynamic_feature"), chunksizes=shape,
                        fill_value=np.nan, **filters)
    mask = file.createVariable("dynamic_valid", "u1", ("era5_cell", "time"), chunksizes=shape[:2],
                               fill_value=np.uint8(0), **filters)
    mask.flag_masks = DYNAMIC_BITS
    mask.flag_meanings = " ".join(DYNAMIC)


def pack_valid(data):
    bits = np.zeros(data.shape[:2], np.uint8)
    for col, flag in enumerate(DYNAMIC_BITS):
        bits |= np.isfinite(data[..., col]).astype(np.uint8) * flag
    return bits


def atomic_json(path, payload):
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    fsync_directory(path.parent)


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_file(path):
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


# Thresholds are audit counters only. Source values and validity are unchanged.
ANOMALIES = {
    "Bd": {"outside_physics_range": lambda x: (x <= 0) | (x >= 265)},
    **{name: {"outside_physics_range": lambda x: (x < 0) | (x > 1000)} for name in ("Clay", "Sand", "Silt")},
    "Ph": {"outside_pH_0_to_14": lambda x: (x < 0) | (x > 140)},
    **{name: {"below_zero": lambda x: x < 0} for name in ("SOC", "VAPR", "PREC", "SOLR", *ANNUAL)},
    "TAIR": {"below_absolute_zero": lambda x: x < -273.15},
    "SM": {"below_negative_tolerance": lambda x: x < -.001, "negative_noise": lambda x: (x >= -.001) & (x < 0),
           "above_one": lambda x: x > 1},
}


def moments(values, valid, tests=(), weights=None):
    """Accumulate raw moments for native observations and optionally their soil multiplicities."""
    values, valid = np.asarray(values), np.asarray(valid, dtype=bool)
    matrix = np.where(valid, values, 0).reshape(len(values), -1)
    mask = valid.reshape(matrix.shape)
    counts = mask.sum(axis=1)
    sums = matrix.sum(axis=1, dtype=np.float64)
    squares = np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64)
    low, high = (-np.inf, np.inf) if values.dtype.kind == "f" else (np.iinfo(values.dtype).min, np.iinfo(values.dtype).max)
    minimum = float(np.min(values, where=valid, initial=high)) if valid.any() else None
    maximum = float(np.max(values, where=valid, initial=low)) if valid.any() else None
    hit_counts = {name: (test(matrix) & mask).sum(axis=1) for name, test in dict(tests).items()}

    def collect(multiplier):
        return {"count": int(counts @ multiplier), "sum": float(sums @ multiplier),
                "sumsq": float(squares @ multiplier), "min": minimum, "max": maximum,
                "anomalies": {name: int(n @ multiplier) for name, n in hit_counts.items()}}

    native = collect(np.ones(len(counts), np.int64))
    return {"native": native, "soil_weighted": collect(weights)} if weights is not None else {"native": native}


def merge_moments(total, addition):
    for basis, observed in addition.items():
        if basis not in total:
            total[basis] = observed
            continue
        record = total[basis]
        for key in ("count", "sum", "sumsq"):
            record[key] += observed[key]
        if observed["min"] is not None:
            record["min"] = observed["min"] if record["min"] is None else min(record["min"], observed["min"])
            record["max"] = observed["max"] if record["max"] is None else max(record["max"], observed["max"])
        for name, value in observed["anomalies"].items():
            record["anomalies"][name] += value


def describe(record, total):
    n = record["count"]
    mean = record["sum"] / n if n else None
    std = max(0., record["sumsq"] / n - mean**2)**.5 if n else None
    return {"total": total, "valid": n, "missing_fraction": (total - n) / total, "min": record["min"],
            "max": record["max"], "mean": mean, "std": std, "anomalies": record["anomalies"]}


def driver_summary(inputs, arrays, stats):
    soil_n, era_n, coarse_n = (len(arrays[name]) for name in ("soil_id", "era5_lat", "coarse_lat"))
    coarse_ref = arrays["coarse_index"]
    coarse_weights = np.bincount(coarse_ref[coarse_ref >= 0], minlength=coarse_n)
    total_days = len(calendar(inputs.years))
    results = {}

    def save(name, raw, native_n, weighted_n=None):
        result = {"unit": inputs.units[name], "native": describe(raw["native"], native_n)}
        if weighted_n is not None:
            result["soil_weighted"] = describe(raw["soil_weighted"], weighted_n)
        results[name] = result

    for col, name in enumerate(SOIL):
        samples = arrays["soil_continuous"][:, col]
        save(name, moments(samples, arrays["soil_continuous_valid"][:, col], ANOMALIES.get(name, {})), soil_n)
    save("clelev", moments(arrays["coarse_continuous"][:, 0], arrays["coarse_continuous_valid"][:, 0],
                          weights=coarse_weights), coarse_n, soil_n)
    for col, name in enumerate(STATIC_CATEGORICAL):
        samples = arrays["static_categorical"][:, col]
        observed = samples != CATEGORY_FILL
        valid = arrays["static_categorical_valid"][:, col]
        raw = moments(samples, valid, weights=coarse_weights)
        abnormal = observed & ~valid
        raw["native"]["anomalies"]["outside_registry_category_range"] = int(abnormal.sum())
        raw["soil_weighted"]["anomalies"]["outside_registry_category_range"] = int(abnormal @ coarse_weights)
        save(name, raw, coarse_n, soil_n)
        results[name]["source_category_ids"] = np.unique(samples[observed]).tolist()
    for name in DYNAMIC:
        save(name, stats[name], era_n * total_days, soil_n * total_days)
    values = inputs.annual(inputs.years)
    dates = calendar(inputs.years)
    day_years = dates.astype("datetime64[Y]").astype(np.int32) + 1970
    previous = np.searchsorted(inputs.years, day_years - 1, side="right") - 1
    for col, name in enumerate(ANNUAL):
        valid = np.isfinite(values[:, col])
        tests = ANOMALIES.get(name, {})
        save(name, moments(values[:, col], valid, tests), len(inputs.years))
        visible = (previous >= 0) & valid[previous]
        visible_raw = moments(values[:, col][previous], visible, tests)
        results[name]["as_of_day"] = describe(visible_raw["native"], total_days)
    return results


def sha_arrays(arrays):
    result = sha256()
    for name, value in sorted(arrays.items()):
        result.update(name.encode())
        result.update(value.dtype.str.encode())
        result.update(np.asarray(value.shape, dtype="<i8").tobytes())
        result.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return result.hexdigest()


def identity(record):
    return sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def storage_check(path, required):
    if path.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Put the environmental dataset on common storage outside the home directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    mount = next(p for p in (path.parent, *path.parent.parents) if p.is_mount())
    usage = shutil.disk_usage(path.parent)
    # Probe the same directory and permissions as the file that will be written.
    probe = path.with_name(f".{path.name}.write-check.{os.getpid()}")
    with probe.open("x"):
        pass
    probe.unlink()
    space = {"mount": str(mount), "free_bytes": usage.free, "required_incremental_bytes": required,
             "quota": {"status": "unavailable"}}
    if shutil.which("quota"):
        report = subprocess.run(["quota", "-vw", "-f", str(mount)], capture_output=True, text=True, timeout=30)
        space["quota"]["status"] = "no_limit_reported"
        for line in report.stdout.splitlines():
            fields = line.split()
            if len(fields) >= 4 and fields[1].rstrip("*").isdigit() and fields[2].isdigit() and fields[3].isdigit():
                used, soft, hard = [int(value.rstrip("*")) * 1024 for value in fields[1:4]]
                space["quota"] = {"status": "reported", "used_bytes": used, "soft_bytes": soft, "hard_bytes": hard}
                limits = [limit for limit in (soft, hard) if limit]
                if limits and required > min(limits) - used:
                    raise OSError("Insufficient user quota for the environmental build")
                break
        else:
            if not report.stdout:
                space["quota"]["status"] = "unavailable"
    if usage.free < required:
        raise OSError("Insufficient free space for the environmental build")
    return space


@contextmanager
def writer_lock(path):
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"An environment writer already holds {path}") from error
        yield


def _writer_slab(file, start, data, weights):
    bits = pack_valid(data)
    stop = start + data.shape[1]
    file["dynamic"][:, start:stop] = data
    file["dynamic_valid"][:, start:stop] = bits
    stats = {name: {} for name in DYNAMIC}
    for offset in range(0, len(data), 8192):
        rows = slice(offset, offset + 8192)
        for col, name in enumerate(DYNAMIC):
            observed = (bits[rows] & DYNAMIC_BITS[col]) != 0
            merge_moments(stats[name], moments(data[rows, :, col], observed, ANOMALIES.get(name, {}), weights[rows]))
    return stats, sha_arrays({"dynamic": data, "dynamic_valid": bits})


def _check_partial(path, definition_sha, progress, spans, arrays):
    with netCDF4.Dataset(path) as file:
        file.set_auto_mask(False)
        if file.build_identity != definition_sha or file.schema_version != SCHEMA_VERSION:
            raise ValueError("Cannot resume: partial file does not match the build definition")
        if list(file["dynamic"].chunking()) != progress["definition"]["chunk_shape"]:
            raise ValueError("Cannot resume: the on-disk chunk layout differs from the build definition")
        fixed = {name: file[name][:].astype(array.dtype, copy=False) for name, array in arrays.items()}
        if sha_arrays(fixed) != progress["definition"]["spatial_sha256"]:
            raise ValueError("Cannot resume: the fixed coordinate or static arrays changed")
        del fixed
        if [(row["start"], row["stop"]) for row in progress["slabs"]] != spans[:len(progress["slabs"])]:
            raise ValueError("Cannot resume: the checkpoint contains unordered or missing slab receipts")
        if progress["slabs"]:
            last = progress["slabs"][-1]
            days = slice(last["start"], last["stop"])
            checksum = sha_arrays({name: file[name][:, days] for name in ("dynamic", "dynamic_valid")})
            if checksum != last["sha256"]:
                raise ValueError("Cannot resume: the last committed slab does not match its checksum")


def _slabs(inputs, native_ids, spans, pool):
    """Retain one source year while assembling output-time-chunk-aligned slabs."""
    edges = np.r_[0, np.cumsum([len(yearly_dates(y)) for y in inputs.years])]
    with ExitStack() as stack:
        current, source = -1, None
        for start, stop in spans:
            data = np.empty((len(native_ids), stop - start, len(DYNAMIC)), np.float32)
            extraction = 0.
            cursor = start
            while cursor < stop:
                i = edges.searchsorted(cursor, side="right") - 1
                if i != current:
                    if source is not None:
                        del source
                    stack.close()
                    t = time.perf_counter()
                    source = stack.enter_context(extracted_year(inputs, native_ids, inputs.years[i], pool))
                    extraction += time.perf_counter() - t
                    current = i
                right = min(stop, edges[i + 1])
                data[:, cursor - start:right - start] = source[:, :, cursor - edges[i]:right - edges[i]].transpose(1, 2, 0)
                cursor = right
            yield start, stop, data, extraction


def manifest_payload(inputs, arrays, info, state, file):
    stats = driver_summary(inputs, arrays, state["driver_moments"])
    definition = state["definition"]
    return {"schema_version": SCHEMA_VERSION, "dataset": str(file), "file_bytes": file.stat().st_size,
            "soil_cells": len(arrays["soil_id"]), "era5_cells": len(arrays["era5_lat"]),
            "coarse_cells": len(arrays["coarse_lat"]), "days": len(calendar(inputs.years)), "years": list(inputs.years),
            "first_date": str(calendar(inputs.years)[0]), "last_date": str(calendar(inputs.years)[-1]),
            "drivers": stats, "feature_groups": FEATURES, "driver_registry": inputs.registry.to_dict(),
            "inputs": inputs.inventory, "definition": definition, "build_identity": identity(definition),
            "storage_check": state["storage_check"], "spatial": info, "slabs": state["slabs"],
            "build_sessions": state["build_sessions"], "preprocessing_seconds": state["preprocessing_seconds"],
            "extraction_seconds": sum(slab["extract_seconds"] for slab in state["slabs"]),
            "write_stats_checksum_seconds": sum(slab["write_seconds"] for slab in state["slabs"]),
            "notes": {"anomalies": "Audit thresholds do not change the stored source data or their source validity.",
                      "stats": "Population moments of valid observations. Dynamic soil-weighted statistics include unmapped locations in their denominator.",
                      "units": "unknown indicates an absent source and registry unit; physical values have been retained.",
                      "dynamic_mask": "One uint8 per native cell/day, with one bit per driver in feature order.",
                      "static_storage": "Six soil variables per soil_cell; clelev and three category IDs per referenced coarse_cell."}}


def build(config, *, max_slabs=None, years=YEARS, require_common=True, stop=None):
    started = time.perf_counter()
    target = Path(config["output"]).resolve()
    chunk_shape, level = layout(config)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.partial")
    checkpoint = target.with_suffix(".progress.json")
    manifest = target.with_suffix(".manifest.json")
    if stop is None:
        stop = lambda: False
    with writer_lock(target.with_name(f".{target.name}.lock")), Inputs(config, years=years) as inputs:
        if target.exists() and manifest.exists() and not checkpoint.exists():
            published = json.loads(manifest.read_text())
            existing = published["definition"]
            shape_on_disk = [min(chunk_shape[0], published["era5_cells"]), min(chunk_shape[1], published["days"]), len(DYNAMIC)]
            if (existing["chunk_shape"] != shape_on_disk or existing["compression_level"] != level or
                    existing["years"] != list(years) or existing["source_sha256"] != identity(inputs.inventory)):
                raise FileExistsError(f"The published dataset has a different build definition: {target}")
            print(f"Dataset already published: {target}", flush=True)
            return True
        inputs.check_axes()
        arrays, info = spatial_plan(inputs)
        dates = calendar(years)
        chunk_shape = (min(chunk_shape[0], len(arrays["era5_lat"])), min(chunk_shape[1], len(dates)), chunk_shape[2])
        slab_days = chunk_shape[1] * max(1, round(366 / chunk_shape[1]))
        spans = [(i, min(i + slab_days, len(dates))) for i in range(0, len(dates), slab_days)]
        definition = {"schema_version": SCHEMA_VERSION, "mapping_version": MAPPING, "chunk_shape": list(chunk_shape),
                      "compression_level": level, "features": FEATURES, "units": inputs.units,
                      "years": list(years), "source_sha256": identity(inputs.inventory), "spatial_sha256": sha_arrays(arrays)}
        # The checkpoint is JSON; compare its canonical key instead of tuples to lists after deserialization.
        definition_sha = identity(definition)
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            if identity(state["definition"]) != definition_sha:
                raise ValueError("Cannot resume: inputs, mapping, years or output schema changed")
            if target.exists():
                if len(state["slabs"]) != len(spans):
                    raise ValueError("Published filename exists but the checkpoint is incomplete")
                _check_partial(target, definition_sha, state, spans, arrays)
                atomic_json(manifest, manifest_payload(inputs, arrays, info, state, target))
                checkpoint.unlink()
                fsync_directory(target.parent)
                return True
            _check_partial(partial, definition_sha, state, spans, arrays)
        else:
            if target.exists():
                raise FileExistsError(f"Existing dataset has no manifest or build checkpoint: {target}")
            state = {"definition": definition, "slabs": [], "driver_moments": {name: {} for name in DYNAMIC},
                     "preprocessing_seconds": 0., "build_sessions": 0}

        remaining = len(dates) - (state["slabs"][-1]["stop"] if state["slabs"] else 0)
        padded_cells = ((len(arrays["era5_lat"]) + chunk_shape[0] - 1) // chunk_shape[0]) * chunk_shape[0]
        padded_days = ((remaining + chunk_shape[1] - 1) // chunk_shape[1]) * chunk_shape[1]
        # Allow for full uncompressed chunks, both chunk indexes, and the schema.
        chunk_count = (padded_cells // chunk_shape[0]) * (padded_days // chunk_shape[1])
        estimate = int(padded_cells * padded_days * (len(DYNAMIC) * 4 + 1) * 1.02 + chunk_count * 256
                       + sum(value.nbytes for value in arrays.values()) + 2 * 1024**3)
        if require_common:
            checked = storage_check(target, estimate)
        else:
            checked = {"test": True, "required_incremental_bytes": estimate}
        if state["build_sessions"] == 0:
            state["storage_check"] = checked
        if not checkpoint.exists():
            if partial.exists():
                _check_partial(partial, definition_sha, state, spans, arrays)
            else:
                stage = partial.with_name(f".{partial.name}.schema")
                with netCDF4.Dataset(stage, "w", format="NETCDF4") as file:
                    schema(file, arrays, info, inputs, years, chunk_shape, level)
                    file.build_identity = definition_sha
                    file.spatial_sha256 = definition["spatial_sha256"]
                fsync_file(stage)
                stage.replace(partial)
                fsync_directory(target.parent)
            atomic_json(checkpoint, state)

        state["build_sessions"] += 1
        completed = len(state["slabs"])
        print(f"Storage check {checked}; file {target.name}; "
              f"{len(arrays['soil_id']):,} soil cells, {len(arrays['era5_lat']):,} ERA5 cells, "
              f"{len(dates):,} dates; committed slabs {completed}/{len(spans)}", flush=True)
        take = spans[completed:] if max_slabs is None else spans[completed:completed + max_slabs]
        cells = arrays["era5_index"]
        weights = np.bincount(cells[cells >= 0], minlength=len(arrays["era5_lat"]))
        workers = config["build"]["extract_workers"]
        with ExitStack() as stack:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))) if workers > 1 else None
            blocks = stack.enter_context(closing(_slabs(inputs, arrays["era5_native_id"], take, pool)))
            for first, last, block, extracted in blocks:
                t = time.perf_counter()
                with netCDF4.Dataset(partial, "r+") as file:
                    stats, receipt = _writer_slab(file, first, block, weights)
                fsync_file(partial)
                for name, totals in stats.items():
                    merge_moments(state["driver_moments"][name], totals)
                state["slabs"].append({"start": first, "stop": last, "sha256": receipt, "extract_seconds": extracted,
                                       "write_seconds": time.perf_counter() - t})
                state["preprocessing_seconds"] += time.perf_counter() - started
                started = time.perf_counter()
                atomic_json(checkpoint, state)
                print(f"Committed {len(state['slabs'])}/{len(spans)}: {dates[first]} to {dates[last-1]}, "
                      f"source {extracted:.1f}s, write/stats {state['slabs'][-1]['write_seconds']:.1f}s, "
                      f"{partial.stat().st_size / 1e9:.2f} GB", flush=True)
                if stop():
                    break
        if len(state["slabs"]) != len(spans):
            return False
        if identity(inputs.source_inventory()) != definition["source_sha256"]:
            raise ValueError("Source inventory changed while writing the dataset; the partial file remains unpromoted")
        state["preprocessing_seconds"] += time.perf_counter() - started
        atomic_json(checkpoint, state)
        partial.replace(target)
        fsync_directory(target.parent)
        atomic_json(manifest, manifest_payload(inputs, arrays, info, state, target))
        checkpoint.unlink()
        fsync_directory(target.parent)
        print(f"Published {target} ({target.stat().st_size / 1e9:.2f} GB)", flush=True)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="encoding/configs/global_environment_5km.yaml")
    parser.add_argument("--chunk-shape", nargs=3, type=int)
    parser.add_argument("--compression-level", type=int)
    parser.add_argument("--extract-workers", type=int)
    parser.add_argument("--max-slabs", type=int, help="Pause after committing this many new slabs")
    options = parser.parse_args()
    config = read_config(options.config)
    for name in ("chunk_shape", "compression_level", "extract_workers"):
        if getattr(options, name) is not None:
            config["build"][name] = getattr(options, name)
    if config["build"]["extract_workers"] < 1 or (options.max_slabs is not None and options.max_slabs < 1):
        parser.error("Worker and slab counts must be positive")
    stopped = False

    def pause(*_):
        nonlocal stopped
        stopped = True
        print("Stop requested; finishing the current slab before closing the file", flush=True)

    signal.signal(signal.SIGTERM, pause)
    signal.signal(signal.SIGINT, pause)
    if not build(config, max_slabs=options.max_slabs, stop=lambda: stopped):
        print("Build paused with a durable checkpoint. Run the same configuration to resume.", flush=True)


if __name__ == "__main__":
    main()
