"""Build reusable RawDrivers spatial aggregates on the native 0.5° and 1° grids."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import file_digest
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.lib.format import open_memmap

from encoding.environment import ANNUAL, DYNAMIC, DYNAMIC_BITS, STATIC_CATEGORICAL, STATIC_CONTINUOUS, Environment
from encoding.global_ae_data import dataset_identity
from encoding.global_ae_pool import SoilGrid
from encoding.sources import _axis_indices

from .global_environment import (Inputs, atomic_json, extracted_year, fsync_file, identity, pack_valid,
                                 sha_arrays, writer_lock)


FORMAT = "native-rectangular-environment-v1"
DIRECTORIES = {.5: "environment_05deg_v1", 1.: "environment_1deg_v1"}
ROOT = Path("/common/users/rd1281/methane_data/environment")
FIXED = ("locations", "grid_index", "era5_native_ids", "dates", "static", "static_valid",
         "annual", "annual_valid", "annual_years")


def static_columns(registry):
    columns = []
    for name, driver in registry.drivers.items():
        if registry.sources[driver.source].frequency != "static":
            continue
        if driver.categories is None:
            columns.append(f"{name}.spatial_mean")
        else:
            columns.extend(f"{name}.fraction_category_{i}" for i in range(driver.categories))
    return columns


def grid_coordinates(width):
    return np.arange(-90 + width / 2, 90, width), np.arange(-180 + width / 2, 180, width)


def native_indices(grid, spec, lat, lon, width):
    y, x, y_bounds, x_bounds = grid
    rows = [_axis_indices(y, y_bounds, center, width, spec.resolution[0], "intersects") for center in lat]
    cols = [_axis_indices(x, x_bounds, center, width, spec.resolution[1], "intersects", longitude=True) for center in lon]
    return rows, cols


def _native_tables(inputs, environment, soil):
    nc = environment._open()
    inputs.variable(DYNAMIC[0], int(environment.years[0]))
    sources = tuple(inputs.era._grid)
    compact = np.asarray(nc["era5_native_id"][:])
    y, x = np.divmod(compact, len(sources[1]))
    if (tuple(nc.era5_native_shape) != (len(sources[0]), len(sources[1]))
            or not np.allclose(sources[0][y], nc["era5_lat"][:])
            or not np.allclose(sources[1][x], nc["era5_lon"][:])):
        raise ValueError("Global NC and native ERA5 grid coordinates differ")
    original = inputs.coarse_planes()
    coarse_ids = nc["coarse_native_id"][:]
    coarse = {name: values.ravel().astype(np.float32) for name, values in original.items()}
    for name, rows, flags in (
        ("clelev", nc["coarse_continuous"][:, 0], nc["coarse_continuous_valid"][:, 0]),
        *((name, nc["static_categorical"][:, i], nc["static_categorical_valid"][:, i])
          for i, name in enumerate(STATIC_CATEGORICAL)),
    ):
        values = coarse[name]
        valid = np.isfinite(values)
        categories = inputs.drivers[name].categories
        if categories is not None:
            valid &= (values >= 0) & (values < categories) & (values == np.floor(values))
        indexed = np.where(flags, rows.astype(np.float32), np.nan)
        values[~valid] = np.nan
        if not np.array_equal(values[coarse_ids], indexed, equal_nan=True):
            raise ValueError(f"NC values differ from the native coarse field: {name}")
        values[coarse_ids] = indexed
    planes = {}
    for col, name in enumerate(STATIC_CONTINUOUS[:-1]):
        raster = inputs.soil._open(inputs.path(name))
        if (raster.shape, raster.transform, raster.crs) != (
            (soil.raster.height, soil.raster.width), soil.raster.transform, soil.raster.crs
        ):
            raise ValueError(f"Native raster geometry differs from the NC geometry: {name}")
        values = raster.read(1, masked=True).astype(np.float32).filled(np.nan).ravel()
        values[~np.isfinite(values)] = np.nan
        indexed = np.where(nc["soil_continuous_valid"][:, col], nc["soil_continuous"][:, col], np.nan)
        if not np.array_equal(values[soil.ids], indexed, equal_nan=True):
            raise ValueError(f"NC values differ from the native soil raster: {name}")
        values[soil.ids] = indexed
        planes[name] = values
    annual, annual_valid = nc["annual"][:], nc["annual_valid"][:].astype(bool)
    expected_annual = inputs.annual(environment.years)
    if (not np.array_equal(annual, expected_annual, equal_nan=True)
            or not np.array_equal(annual_valid, np.isfinite(expected_annual))):
        raise ValueError("NC annual values or validity differ from the original tables")
    return sources, tuple(inputs.coarse._grid), compact, planes, coarse, annual, annual_valid


def _location_grid(tile):
    soil, tables, native_grids, categories, requested = _location_grid.context
    south, west = tile
    if not soil.members(south + 2.5, west + 2.5, 5., 5.).size:
        return []
    sites = []
    for width in DIRECTORIES:
        lat, lon, era_y, era_x, coarse_y, coarse_x, era_nx, coarse_nx = native_grids[width]
        ix, iy = round((west + 180) / width), round((south + 90) / width)
        length = round(5 / width)
        for y in range(iy, iy + length):
            for x in range(ix, ix + length):
                if requested is not None and (width, y, x) not in requested:
                    continue
                pixels = soil.rectangle_pixels(lat[y], lon[x], width, width)
                if not soil.matched_pixels(pixels, mapped_only=True).size:
                    continue
                era = (era_y[y][:, None] * era_nx + era_x[x]).ravel()
                coarse = (coarse_y[y][:, None] * coarse_nx + coarse_x[x]).ravel()
                static, flags = [], []
                for name, values in tables.items():
                    subset = values[pixels if name in STATIC_CONTINUOUS[:-1] else coarse]
                    subset = subset[np.isfinite(subset)]
                    valid = bool(len(subset))
                    count = categories[name]
                    if count is None:
                        static.append(subset.mean(dtype=np.float64) if valid else np.nan)
                        flags.append(valid)
                    else:
                        ratios = np.bincount(subset.astype(np.int64), minlength=count) / max(len(subset), 1)
                        static.extend(ratios)
                        flags.extend([valid] * count)
                sites.append((width, y * len(lon) + x, era.astype(np.int32),
                              np.array(static, np.float32), np.array(flags, dtype=bool)))
    return sites


def _spatial(inputs, env, folders, dates, locations, workers):
    soil = SoilGrid(env)
    era, coarse_grid, compact, planes, coarse, annual, valid = _native_tables(inputs, env, soil)
    years = env.years.copy()
    env.close()
    for source in inputs.sources.values():
        source.close()
    native_grids, requested = {}, None
    for width in DIRECTORIES:
        lat, lon = grid_coordinates(width)
        era_y, era_x = native_indices(era, inputs.era.spec, lat, lon, width)
        coarse_y, coarse_x = native_indices(coarse_grid, inputs.coarse.spec, lat, lon, width)
        native_grids[width] = lat, lon, era_y, era_x, coarse_y, coarse_x, len(era[1]), len(coarse_grid[1])
    tiles = [(south, west) for south in range(-90, 90, 5) for west in range(-180, 180, 5)]
    if locations is not None:
        requested, required_tiles = set(), set()
        for lat, lon, width in locations:
            y, x = round((lat + 90) / width - .5), round((lon + 180) / width - .5)
            axes = native_grids[width][:2]
            if (lat, lon) != (axes[0][y], axes[1][x]):
                raise ValueError(f"Pilot location is off the native {width}° grid: {(lat, lon)}")
            requested.add((width, y, x))
            required_tiles.add((int((lat + 90) // 5) * 5 - 90, int((lon + 180) // 5) * 5 - 180))
        tiles = sorted(required_tiles)
    # Native axes and tables are immutable while forked workers build the spatial plan.
    tables = {name: (planes | coarse)[name] for name in inputs.drivers if name in planes or name in coarse}
    categories = {name: inputs.drivers[name].categories for name in tables}
    _location_grid.context = soil, tables, native_grids, categories, requested
    print(f"Checking {len(tiles):,} geographic tiles for positive-area NC coverage", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        rows = [row for group in pool.map(_location_grid, tiles, chunksize=4) for row in group]
    del _location_grid.context
    if locations is not None and len(rows) != len(requested):
        raise ValueError("At least one preview location has no mapped 5 km NC pixel")
    for width, folder in folders.items():
        lat, lon = native_grids[width][:2]
        sites = sorted((row[1:] for row in rows if row[0] == width), key=lambda row: row[0])
        keys = np.asarray([row[0] for row in sites])
        y, x = np.divmod(keys, len(lon))
        index = np.full((len(lat), len(lon)), -1, np.int32)
        index[y, x] = np.arange(len(keys), dtype=np.int32)
        weather = np.full((len(keys), max(len(row[1]) for row in sites)), -1, np.int32)
        for i, row in enumerate(sites):
            weather[i, :len(row[1])] = row[1]
        fixed = {"locations": np.column_stack((lat[y], lon[x])).astype(np.float32),
                 "grid_index": index, "era5_native_ids": weather, "dates": dates, "annual": annual,
                 "annual_valid": valid, "annual_years": years,
                 "static": np.stack([row[2] for row in sites]), "static_valid": np.stack([row[3] for row in sites])}
        folder.mkdir(exist_ok=True)
        for name, value in fixed.items():
            np.save(folder / f"{name}.npy", value, allow_pickle=False)
            fsync_file(folder / f"{name}.npy")
        print(f"{width:g}°: {len(keys):,} mapped positions out of {index.size:,}", flush=True)
    return compact


def spatial_weather_mean(values, rows):
    """Reduce equally over the distinct native ERA5 cells in each rectangle."""
    selected = values[rows]
    selected[rows < 0] = np.nan
    valid = np.isfinite(selected)
    count = valid.sum(axis=1, dtype=np.uint8)
    total = np.sum(selected, axis=1, where=valid, dtype=np.float64)
    return np.divide(total, count, out=np.full(total.shape, np.nan, np.float32), where=count != 0)


def _read_compact(nc, source, selected, span, values):
    for block in np.split(selected, np.flatnonzero(np.diff(source[selected] // 2048)) + 1):
        if not len(block):
            continue
        rows = source[block]
        slab = slice(int(rows[0]), int(rows[-1]) + 1)
        block_values = nc["dynamic"][slab, span]
        bits = nc["dynamic_valid"][slab, span]
        block_values[(bits[..., None] & DYNAMIC_BITS) == 0] = np.nan
        values[block] = block_values[rows - rows[0]]


def _slab_checksum(values, flags):
    return sha_arrays({"dynamic": values, "dynamic_valid": flags})


def _slab_files(folder, number):
    return tuple(folder / ".slabs" / f"{number:03d}-{key}.npy" for key in ("values", "valid"))


def _write_slab(values, rows, folder, number):
    paths = _slab_files(folder, number)
    paths[0].parent.mkdir(exist_ok=True)
    shape = (len(rows), values.shape[1])
    dynamic = open_memmap(paths[0], mode="w+", dtype=np.float32, shape=(*shape, len(DYNAMIC)))
    valid = open_memmap(paths[1], mode="w+", dtype=np.uint8, shape=shape)
    counts = np.zeros(len(DYNAMIC), np.int64)
    for offset in range(0, len(rows), 256):
        target = slice(offset, offset + 256)
        data = spatial_weather_mean(values, rows[target])
        flags = pack_valid(data)
        counts += np.isfinite(data).sum(axis=(0, 1))
        dynamic[target] = data
        valid[target] = flags
    dynamic.flush()
    valid.flush()
    return counts.tolist(), _slab_checksum(dynamic, valid)


def _read_slab(folder, number, receipt):
    arrays = tuple(np.load(path, mmap_mode="r") for path in _slab_files(folder, number))
    if _slab_checksum(*arrays) != receipt["sha256"]:
        raise ValueError(f"Rectangular environment slab {number} differs from its receipt in {folder}")
    return arrays


def _materialize(folder, width, n, start, stop, receipts):
    # The chronological slabs are sequential writes on NFS. Copy location
    # blocks once to make each complete time series contiguous for training.
    slabs = [_read_slab(folder, number, item["grids"][str(width)])
             for number, item in enumerate(receipts)]
    shape = (n, stop - start)
    dynamic = open_memmap(folder / "dynamic.npy", mode="w+", dtype=np.float32, shape=(*shape, len(DYNAMIC)))
    valid = open_memmap(folder / "dynamic_valid.npy", mode="w+", dtype=np.uint8, shape=shape)
    for first in range(0, n, 512):
        rows = slice(first, first + 512)
        values = np.empty_like(dynamic[rows])
        flags = np.empty_like(valid[rows])
        for item, (data, mask) in zip(receipts, slabs):
            begin, end = item["days"]
            span = slice(begin - start, end - start)
            values[:, span], flags[:, span] = data[rows], mask[rows]
        dynamic[rows], valid[rows] = values, flags
    dynamic.flush()
    valid.flush()


def _file_summary(path):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    stat = path.stat()
    return {"bytes": stat.st_size, "disk_bytes": stat.st_blocks * 512, "sha256": digest,
            "mtime_ns": stat.st_mtime_ns}


def read_metadata(folder, *, verify=False):
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    if metadata["format"] != FORMAT or metadata["identity"] != identity(metadata["definition"]):
        raise ValueError(f"Incompatible rectangular environment product: {folder}")
    for filename, record in metadata["files"].items():
        path = folder / filename
        stat = path.stat()
        if (stat.st_size != record["bytes"] or stat.st_mtime_ns != record["mtime_ns"]
                or verify and _file_summary(path)["sha256"] != record["sha256"]):
            raise ValueError(f"Rectangular environment file differs from its manifest: {path}")
    if verify:
        for name in ("dynamic", "static", "annual"):
            values = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if list(values.shape) != metadata[f"{name}_shape"] or values.dtype != np.dtype(np.float32):
                raise ValueError(f"Invalid rectangular {name} array dimensions or dtype: {folder}")
    return metadata


def build(registry, nc_path, output, workers, *, years=None, locations=None, max_slabs=None):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / ".rectangular-environment-progress.json"
    folders = {width: output / name for width, name in DIRECTORIES.items()}
    with writer_lock(output / ".rectangular-environment.lock"), Environment(nc_path) as env:
        calendar_years = list(map(int, env.years))
        first, last = years or (calendar_years[0], calendar_years[-1])
        start, stop = map(int, env._day_ids([f"{first}-01-01", f"{last+1}-01-01"]))
        if not 0 <= start < stop <= len(env.dates):
            raise ValueError("Product calendar must be inside the Global Environment NC")
        dates = env.dates[start:stop]
        nc_identity = dataset_identity(env)
        with Inputs({"registry": str(registry)}, years=calendar_years) as inputs:
            stamp = {"environment": nc_identity, "registry": inputs.registry.to_dict(), "inputs": inputs.inventory,
                     "dates": [str(dates[0]), str(dates[-1])], "preview_locations": locations,
                     "aggregation": "native-positive-area-intersection-equal-valid-weight-v1",
                     "staging_layout": "contiguous-date-slabs",
                     "implementation": {path.name: _file_summary(path)["sha256"] for path in (
                         Path(__file__), Path(__file__).with_name("global_environment.py"),
                         Path(__file__).parents[1] / "encoding" / "projected.py",
                         Path(__file__).parents[1] / "encoding" / "sources.py")}}
            stamp = json.loads(json.dumps(stamp))
            if all((folder / "metadata.json").is_file() for folder in folders.values()):
                reports = [read_metadata(folder, verify=True) for folder in folders.values()]
                if any(report["definition"] != stamp for report in reports):
                    raise ValueError(f"Existing rectangular environments use a different build definition: {output}")
                return reports
            if state_path.exists():
                state = json.loads(state_path.read_text())
                if state["definition"] != stamp:
                    raise ValueError("Cannot resume: the rectangular environment build inputs changed")
            else:
                if any(folder.exists() for folder in folders.values()):
                    raise FileExistsError(f"Refusing to replace an existing product under {output}")
                state = {"definition": stamp, "spatial": {}, "slabs": [], "elapsed_seconds": 0.}
                atomic_json(state_path, state)
            if not state["spatial"]:
                compact = _spatial(inputs, env, folders, dates, locations, workers)
                state["spatial"] = {str(width): {name: _file_summary(folder / f"{name}.npy") for name in FIXED}
                                    for width, folder in folders.items()}
                state["elapsed_seconds"] += perf_counter() - started
                atomic_json(state_path, state)
                started = perf_counter()
            else:
                compact = env._take("era5_native_id", slice(None))
                for width, folder in folders.items():
                    for name, receipt in state["spatial"][str(width)].items():
                        if _file_summary(folder / f"{name}.npy")["sha256"] != receipt["sha256"]:
                            raise ValueError(f"Cannot resume: the fixed rectangular array {folder / name} changed")
            env.close()
            maps = {w: np.load(folder / "era5_native_ids.npy") for w, folder in folders.items()}
            native = np.unique(np.concatenate([m[m >= 0] for m in maps.values()]))
            compact_rows = compact.searchsorted(native)
            found = (compact_rows < len(compact)) & (compact[compact_rows.clip(max=len(compact) - 1)] == native)
            left, right = np.flatnonzero(found), np.flatnonzero(~found)
            remap = {w: np.where(arr >= 0, native.searchsorted(arr), -1) for w, arr in maps.items()}
            print(f"ERA5 compact NC: {len(left):,} native cells. Original annual files: {len(right):,} extra native cells.",
                  flush=True)
            stride = env.block_shape[1]
            edges = np.r_[start, np.arange((start // stride + 1) * stride, stop, stride), stop]
            spans = list(zip(edges[:-1].tolist(), edges[1:].tolist()))
            done = len(state["slabs"])
            if [item["days"] for item in state["slabs"]] != [list(span) for span in spans[:done]]:
                raise ValueError("Cannot resume: invalid sequence of rectangular slab receipts")
            if done:
                last_receipt = state["slabs"][-1]
                for width, folder in folders.items():
                    _read_slab(folder, done - 1, last_receipt["grids"][str(width)])
            with ProcessPoolExecutor(max_workers=min(workers, len(DYNAMIC)), mp_context=get_context("fork")) as reads, \
                    ExitStack() as supplemental:
                year_slot = -1
                for begin, end in spans[done:done+max_slabs if max_slabs else len(spans)]:
                    tick = perf_counter()
                    data = np.empty((len(native), end - begin, len(DYNAMIC)), np.float32)
                    cursor = begin
                    while len(right) and cursor < end:
                        year = env._year_edges.searchsorted(cursor, side="right") - 1
                        jan, dec = env._year_edges[year:year+2]
                        if year_slot != year:
                            if year_slot != -1:
                                del source
                            supplemental.close()
                            source = supplemental.enter_context(extracted_year(
                                inputs, native[right], int(env.years[year]), reads, match_dates=True))
                            year_slot = year
                        stop_year = min(end, dec)
                        data[right, cursor-begin:stop_year-begin] = source[:, :, cursor-jan:stop_year-jan].transpose(1, 2, 0)
                        cursor = stop_year
                    _read_compact(env._open(), compact_rows, left, slice(begin, end), data)
                    read_seconds = perf_counter() - tick
                    stats = {}
                    for width, folder in folders.items():
                        counts, checksum = _write_slab(data, remap[width], folder, len(state["slabs"]))
                        stats[str(width)] = {"valid": counts, "sha256": checksum}
                    seconds = perf_counter() - tick
                    state["elapsed_seconds"] += perf_counter() - started
                    state["slabs"].append({"days": [begin, end], "read_seconds": read_seconds, "elapsed_seconds": seconds,
                                           "native_valid": np.isfinite(data).sum(axis=(0, 1)).tolist(), "grids": stats})
                    atomic_json(state_path, state)
                    started = perf_counter()
                    print(f"Slab {len(state['slabs'])}/{len(spans)} {env.dates[begin]} to {env.dates[end-1]} "
                          f"in {seconds:.1f}s (native reads {read_seconds:.1f}s)", flush=True)
            if len(state["slabs"]) != len(spans):
                return []
            env.close()
            reports = []
            for width, folder in folders.items():
                locations_ = len(maps[width])
                print(f"Writing the contiguous {width:g}° location histories", flush=True)
                _materialize(folder, width, locations_, start, stop, state["slabs"])
                grid = np.load(folder / "grid_index.npy")
                static = np.load(folder / "static_valid.npy")
                valid = np.sum([row["grids"][str(width)]["valid"] for row in state["slabs"]], axis=0).tolist()
                missing_native = (len(native)*len(dates) - np.sum(
                    [row["native_valid"] for row in state["slabs"]], axis=0)).tolist()
                files = {f"{name}.npy": _file_summary(folder / f"{name}.npy")
                         for name in (*FIXED, "dynamic", "dynamic_valid")}
                report = {"format": FORMAT, "identity": identity(stamp), "definition": stamp, "resolution": width,
                          "dynamic_shape": [locations_, len(dates), len(DYNAMIC)], "static_shape": list(static.shape),
                          "annual_shape": [len(calendar_years), len(ANNUAL)], "grid_shape": list(grid.shape),
                          "positions_without_nc_mapping": int((grid < 0).sum()) if locations is None else None,
                          "features": {"dynamic": list(DYNAMIC), "static": static_columns(inputs.registry),
                                       "annual": list(ANNUAL)},
                          "coverage": {"dynamic_observed": dict(zip(DYNAMIC, valid)),
                                       "dynamic_missing": dict(zip(DYNAMIC, [locations_*len(dates)-n for n in valid])),
                                       "static_observed": dict(zip(static_columns(inputs.registry), static.sum(0).tolist())),
                                       "native_era5_cells_from_nc": len(left), "native_era5_complement": len(right),
                                       "native_era5_missing_cell_days": dict(zip(DYNAMIC, missing_native))},
                          "validity": "Dynamic bit i marks observed feature i. Static and annual use a mask per feature.",
                          "files": files, "preprocessing_seconds": state["elapsed_seconds"] + perf_counter() - started}
                atomic_json(folder / "metadata.json", report)
                reports.append(report)
                print(f"Published {folder}: {report['dynamic_shape']}, {sum(f['bytes'] for f in files.values()):,} bytes",
                      flush=True)
            for folder in folders.values():
                for number in range(len(spans)):
                    for path in _slab_files(folder, number):
                        path.unlink()
                (folder / ".slabs").rmdir()
            state_path.unlink()
            return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("encoding/configs/environmental_jepa.yaml"))
    parser.add_argument("--environment-nc", type=Path, default=ROOT / "global_environment_5km_v1.nc")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--years", type=int, nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--locations", type=Path, help="JSON preview locations containing [latitude, longitude, width].")
    parser.add_argument("--max-slabs", type=int, help="Pause after writing this many additional slabs.")
    parser.add_argument("--verify", action="store_true", help="Check every file of both completed environment products.")
    args = parser.parse_args()
    if args.verify:
        for directory in DIRECTORIES.values():
            folder = args.output_root / directory
            report = read_metadata(folder, verify=True)
            print(f"Verified {folder}: {report['dynamic_shape']}", flush=True)
        return
    build(args.registry, args.environment_nc, args.output_root, args.workers,
          years=args.years, locations=json.loads(args.locations.read_text()) if args.locations else None,
          max_slabs=args.max_slabs)


if __name__ == "__main__":
    main()
