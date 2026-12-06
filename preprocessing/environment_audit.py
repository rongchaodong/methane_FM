"""Compare the published dataset with the native sources and exercise its public access API."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

import netCDF4
import numpy as np

from encoding.environment import (ANNUAL, CATEGORY_FILL, DYNAMIC, DYNAMIC_BITS, FEATURES, SOIL_METADATA,
                                  STATIC_CATEGORICAL, Environment, physics_for_environment)
from encoding.projected import _NORTH, _SOUTH, WGS84, pixel_xy
from encoding.sources import _axis_indices
from .global_environment import Inputs, SOIL, atomic_json, calendar, identity, physical_values, read_config, sha_arrays


def _equal(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, err_msg=label)


def _source_sample(job):
    positions, path, var_name, coordinates, rows, cols, days, column = job
    with netCDF4.Dataset(path) as file:
        var = file[var_name]
        dims = [file[name].dimensions[0] for name in coordinates]
        order = [var.dimensions.index(dim) for dim in dims]
        chunk = var.chunking()
        if chunk == "contiguous":
            ny, nx, nt = 1, 1, 1
        else:
            ny, nx, nt = [chunk[i] for i in order]
        tiles = np.column_stack((rows // ny, cols // nx, days // nt))
        keys = np.lexsort(tiles.T)
        groups = np.split(keys, np.flatnonzero(np.any(tiles[keys[1:]] != tiles[keys[:-1]], axis=1)) + 1)
        result = np.empty(len(positions), np.float32)
        for indices in groups:
            requested = rows[indices], cols[indices], days[indices]
            starts = [int(k.min()) for k in requested]
            selectors = [slice(left, int(k.max()) + 1) for k, left in zip(requested, starts)]
            slab = physical_values(var, tuple(selectors[i] for i in np.argsort(order))).transpose(order)
            result[indices] = slab[tuple(k - start for k, start in zip(requested, starts))]
        return positions, column, result


def _check_source_dynamic(inputs, dates, era_native, workers):
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    n_lon = len(inputs.era._grid[1])
    rows, cols = np.divmod(era_native, n_lon)
    jobs = []
    for year in np.unique(years):
        positions = np.flatnonzero((years == year) & (era_native >= 0))
        if not len(positions):
            continue
        day_in_year = (dates[positions] - np.datetime64(f"{year}-01-01")).astype(int)
        for col, name in enumerate(DYNAMIC):
            driver = inputs.drivers[name]
            jobs.append((positions, inputs.path(name, year), driver.variable or name, inputs.era.spec.coordinates,
                         rows[positions], cols[positions], day_in_year, col))
    data = np.full((len(dates), len(DYNAMIC)), np.nan, np.float32)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            for positions, col, values in pool.map(_source_sample, jobs):
                data[positions, col] = values
    else:
        for job in jobs:
            positions, col, values = _source_sample(job)
            data[positions, col] = values
    return data


def _scalar_mapping(source, lat, lon):
    grid = source._grid
    indexes = np.full(len(lat), -1, np.int32)
    for i in np.flatnonzero(np.isfinite(lat) & np.isfinite(lon)):
        r = _axis_indices(grid[0], grid[2], lat[i], 0, source.spec.resolution[0], "intersects")
        c = _axis_indices(grid[1], grid[3], lon[i], 0, source.spec.resolution[1], "intersects", longitude=True)
        if len(r) and len(c):
            indexes[i] = r[0] * len(grid[1]) + c[0]
    return indexes


def _check_metadata(file, manifest, inputs):
    file.set_auto_mask(False)
    arrays = {name: file[name][:] for name in SOIL_METADATA}
    ids = arrays["soil_id"]
    height, width = map(int, file.soil_raster_shape)
    if np.any((arrays["soil_row"] < 0) | (arrays["soil_row"] >= height) |
              (arrays["soil_col"] < 0) | (arrays["soil_col"] >= width)):
        raise ValueError("Soil row or column is outside the original raster")
    _equal(ids, arrays["soil_row"] * width + arrays["soil_col"], "soil_id definition")
    if (np.diff(ids) <= 0).any() or ids.min() < 0 or ids.max() >= np.prod(file.soil_raster_shape):
        raise ValueError("Soil IDs are out of native range or not unique and ascending")
    source = inputs.soil._open(inputs.path("Bd"))
    _equal(np.asarray(file.soil_affine), np.asarray(tuple(source.transform)[:6]), "Soil affine")
    _equal(str(file["soil_crs"].crs_wkt), source.crs.to_wkt(), "Soil CRS")
    coords = pixel_xy(source.transform, arrays["soil_col"] + .5, arrays["soil_row"] + .5)
    _equal(arrays["soil_x"], coords[0], "Projected x coordinates")
    _equal(arrays["soil_y"], coords[1], "Projected y coordinates")
    _equal(arrays["projection_valid"].astype(bool), np.isfinite(arrays["lat"]) & np.isfinite(arrays["lon"]),
           "Projection validity")
    if np.any((np.abs(arrays["lat"]) > 90) | (arrays["lon"] < -180) | (arrays["lon"] >= 180)):
        raise ValueError("Soil longitude or latitude is outside geographic bounds")
    for name, source in (("era5", inputs.era), ("coarse", inputs.coarse)):
        compact = file[f"{name}_native_id"][:]
        rows, cols = file[f"{name}_row"][:], file[f"{name}_col"][:]
        grid = source._grid
        if (np.diff(compact) <= 0).any() or (rows < 0).any() or (rows >= len(grid[0])).any() or (
                (cols < 0).any() or (cols >= len(grid[1])).any()):
            raise ValueError(f"{name} native indices out of range or unordered")
        _equal(compact, rows * len(grid[1]) + cols, f"{name} native row and column")
        _equal(file[f"{name}_lat"][:], grid[0][rows], f"{name} native latitude")
        _equal(file[f"{name}_lon"][:], grid[1][cols], f"{name} native longitude")
        index = arrays[f"{name}_index"]
        if (index < -1).any() or (index >= len(compact)).any():
            raise ValueError(f"{name} compact index out of range")
        _equal(np.unique(index[index >= 0]), np.arange(len(compact)), f"{name} stores only referenced native cells")
        _equal(arrays[f"{name}_mapping_status"], np.where(arrays["projection_valid"], np.where(index >= 0, 0, 2), 1),
               f"{name} mapping status")
    _equal(file["dynamic_valid"].flag_masks, DYNAMIC_BITS, "Dynamic mask bits")
    _equal(file["year"][:], inputs.years, "Annual year axis")
    _equal(file["annual"][:], inputs.annual(inputs.years), "All 47 original annual values")
    _equal(file["annual_valid"][:].astype(bool), np.isfinite(file["annual"][:]), "Annual source validity")
    dates = calendar(inputs.years)
    _equal(file["time"][:].astype("datetime64[D]"), dates, "Complete consecutive Gregorian calendar")
    if file["time"].calendar != "proleptic_gregorian":
        raise ValueError("Unexpected calendar")
    previous = dates.astype("datetime64[Y]").astype(int) + 1969
    _equal(file["visible_annual_index"][:], np.searchsorted(inputs.years, previous, side="right") - 1,
           "Prior completed annual year")
    old = 0
    for check in manifest["slabs"]:
        if check["start"] != old or not check["start"] < check["stop"] or len(check["sha256"]) != 64:
            raise ValueError("A slab receipt is missing, repeated or invalid")
        old = check["stop"]
    if old != len(dates) or file.build_identity != manifest["build_identity"]:
        raise ValueError("Dataset definition or checkpoint axis coverage differs from manifest")
    _equal(file["dynamic"].chunking(), manifest["definition"]["chunk_shape"], "On-disk dynamic chunks")
    if file["dynamic"].filters()["complevel"] != manifest["definition"]["compression_level"]:
        raise ValueError("On-disk compression differs from manifest")
    return arrays


def _edge_rows(arr, coarse_native, coarse_elevation, rng, n=128):
    lon, lat = arr["lon"], arr["lat"]
    finite = arr["projection_valid"].astype(bool)
    elevation = np.isfinite(coarse_elevation)
    lat_prev = np.r_[elevation[:1], elevation[:-1]]
    lat_next = np.r_[elevation[1:], elevation[-1:]]
    edges = elevation & ~(lat_prev & lat_next & np.roll(elevation, 1, axis=1) & np.roll(elevation, -1, axis=1))
    mapped = arr["coarse_index"] >= 0
    coastal = np.zeros(len(lat), bool)
    coastal[mapped] = edges.ravel()[coarse_native[arr["coarse_index"][mapped]]]
    candidates = {"east_dateline": lon >= 179.75, "west_dateline": lon <= -179.75, "northern_high_latitude": lat >= 72,
                  "southern_high_latitude": lat <= -50,
                  "clelev_mask_boundary": coastal, "unmapped_projection_centers": ~finite}
    return {name: rng.choice(rows, min(len(rows), n), replace=False)
            for name, mask in candidates.items() if len(rows := np.flatnonzero(mask))}


def check_projection_seams(inputs, env, arr, era, coarse):
    """Check both sides of IGH cuts even when the adjacent strip has no joint SoilGrids pixels."""
    native = inputs.soil._open(inputs.path("Bd"))
    longitude, latitude = arr["lon"], arr["lat"]
    results = []
    for name, probe_latitude, lobes in (("north", [20, 45, 70], _NORTH), ("south", [-20, -35, -50], _SOUTH)):
        hemisphere = (latitude >= 0) if name == "north" else (latitude < 0)
        for _, _, cut in lobes[:-1]:
            lon, lat = np.tile([cut - .01, cut + .01], 3), np.repeat(probe_latitude, 2)
            x, y = map(np.asarray, inputs.soil.transform(WGS84, native.crs, lon, lat))
            roundtrip = inputs.soil._inverse(native, x, y)
            np.testing.assert_allclose(roundtrip, (lon, lat), atol=1e-8, rtol=0)
            gap = inputs.soil._inverse(native, x.reshape(-1, 2).mean(1), y.reshape(-1, 2).mean(1))
            _equal(np.isfinite(gap), np.zeros((2, 3), bool), f"IGH lobe gap at {cut} degrees")
            sides = {}
            for side, offset in (("west", cut - longitude), ("east", longitude - cut)):
                candidates = np.flatnonzero(hemisphere & (offset > 0))
                count = min(16, len(candidates))
                if not count:
                    sides[side] = {"soil_centers_checked": 0}
                    continue
                rows = candidates[np.argpartition(offset[candidates], count - 1)[:count]]
                point = env.get_points(arr["soil_id"][rows], "2000-02-29")
                lon, lat = inputs.soil._inverse(native, point["soil_x"], point["soil_y"])
                _equal(point["lon"], lon, f"IGH {side} soil longitude at {cut}")
                _equal(point["lat"], lat, f"IGH {side} soil latitude at {cut}")
                _equal(np.r_[era, -1][point["era5_index"]], _scalar_mapping(inputs.era, lat, lon), "IGH cut ERA5 containment")
                _equal(np.r_[coarse, -1][point["coarse_index"]], _scalar_mapping(inputs.coarse, lat, lon), "IGH cut coarse containment")
                sides[side] = {"soil_centers_checked": count, "closest_degrees_from_cut": float(offset[rows].min()),
                               "furthest_degrees_from_cut": float(offset[rows].max())}
            results.append({"hemisphere": name, "cut_degrees_east": cut, "projection_round_trips": 6,
                            "rejected_gap_midpoints": 3, "checked_soil_centers": sides})
    return results


def _read_batched(env, soils, days):
    chunks = [env.get_points(soils[i:i + 256], days[i:i + 256]) for i in range(0, len(soils), 256)]
    return {name: np.concatenate([batch[name] for batch in chunks]) for name in chunks[0]}


def _verify_access(env, ids):
    tested = 0
    windows = (("1979-01-01", 7), ("1999-12-30", 7), ("2000-02-29", 1), ("2000-12-15", 30),
               ("2011-11-22", 90), ("1999-01-01", 365), ("2000-01-01", 366),
               ("2024-08-01", 365), ("2025-12-31", 1))
    for date, days in windows:
        start = int(env._day_ids(date))
        sequence = env.get_sequences(ids, start, start + days)
        point = _read_batched(env, np.repeat(ids, days), np.tile(np.arange(start, start + days), len(ids)))
        for name, values in sequence.items():
            expected = point[name].reshape(len(ids), days, *point[name].shape[1:])
            if name in (*SOIL_METADATA, "static_continuous", "static_continuous_valid", "static_categorical",
                        "static_categorical_valid"):
                expected = expected[:, 0]
            _equal(values, expected, f"Point/sequence {name} {date} ({days} days)")
        seq_values, seq_mask, seq_flags = physics_for_environment(sequence)
        point_values, point_mask, point_flags = physics_for_environment(point)
        _equal(seq_values, point_values.reshape(seq_values.shape), f"Daily physics targets {date}")
        _equal(seq_mask, point_mask.reshape(seq_mask.shape), f"Daily physics validity {date}")
        for name, flags in seq_flags.items():
            _equal(flags, point_flags[name].reshape(flags.shape), f"Physics anomaly {name} {date}")
        annual_point = env.get_points(ids, start, annual_read=True)
        for name, values in annual_point.items():
            _equal(values, point[name][::days], f"Annual-buffer point access {name} {date}")
        tested += len(ids) * days
    return {"windows": [{"start": start, "days": days} for start, days in windows], "locations": len(ids),
            "exact_point_sequence_and_physics_location_days": tested}


def audit(config, *, n_samples, seed, workers, all_slabs=False):
    started = time.perf_counter()
    target = Path(config["output"]).resolve()
    manifest = json.loads(target.with_suffix(".manifest.json").read_text())
    if target.stat().st_size != manifest["file_bytes"]:
        raise ValueError("File size differs from its manifest")
    rng = np.random.default_rng(seed)
    with Inputs(config) as inputs, Environment(target, cache_static=True) as env:
        if identity(inputs.inventory) != manifest["definition"]["source_sha256"]:
            raise ValueError("Source inventory changed since the dataset build")
        inputs.check_axes()
        coarse_planes = inputs.coarse_planes()
        with netCDF4.Dataset(target) as file:
            arr = _check_metadata(file, manifest, inputs)
            static_names = (*SOIL_METADATA, "soil_continuous", "soil_continuous_valid", "coarse_continuous",
                            "coarse_continuous_valid", "static_categorical", "static_categorical_valid",
                            *(f"{name}_{col}" for name in ("era5", "coarse") for col in ("native_id", "row", "col", "lat", "lon")))
            # The writer hashes source dtypes. NetCDF stores boolean masks as uint8.
            fixed = {name: file[name][:] for name in static_names}
            for name in ("coarse_continuous_valid", "static_categorical_valid"):
                fixed[name] = fixed[name].astype(bool)
            if sha_arrays(fixed) != manifest["definition"]["spatial_sha256"]:
                raise ValueError("On-disk static schema or spatial arrays do not match the build hash")
            del fixed
            era, coarse = file["era5_native_id"][:], file["coarse_native_id"][:]
        print("Validated all fixed spatial arrays, index ranges and Gregorian dates", flush=True)
        groups = _edge_rows(arr, coarse, coarse_planes["clelev"], rng)
        n = len(env.soil_ids)
        rows = np.r_[rng.integers(0, n, n_samples), *groups.values()]
        days = rng.integers(0, len(env.time), len(rows))
        sample = _read_batched(env, env.soil_ids[rows], days)
        native = inputs.soil._open(inputs.path("Bd"))
        invalid = arr["projection_valid"] == 0
        if invalid.any():
            direct = inputs.soil._inverse(native, arr["soil_x"][invalid], arr["soil_y"][invalid])
            _equal(np.isfinite(direct), np.zeros((2, int(invalid.sum())), bool), "All unmapped projection centers")
        loc = sample["soil_row"], sample["soil_col"]
        for i, name in enumerate(SOIL):
            source = inputs.soil._open(inputs.path(name)).read(1, masked=True)[loc]
            _equal(sample["static_continuous"][:, i], source.data.astype(np.float32), f"{name} from native GeoTIFF")
            _equal(sample["static_continuous_valid"][:, i], ~np.ma.getmaskarray(source) & np.isfinite(source.data),
                   f"{name} native validity")
        lon, lat = inputs.soil._inverse(native, sample["soil_x"], sample["soil_y"])
        _equal(sample["lat"], lat, "SoilGrids center latitude from independent GDAL inverse")
        _equal(sample["lon"], lon, "SoilGrids center longitude from independent GDAL inverse")
        era_source = _scalar_mapping(inputs.era, lat, lon)
        coarse_source = _scalar_mapping(inputs.coarse, lat, lon)
        _equal(np.r_[era, -1][sample["era5_index"]], era_source, "Scalar ERA5 containment")
        _equal(np.r_[coarse, -1][sample["coarse_index"]], coarse_source, "Scalar coarse grid containment")
        for i, name in enumerate(("clelev", *STATIC_CATEGORICAL)):
            values = coarse_planes[name].ravel()
            expected = np.r_[values, np.nan][coarse_source]
            observed = np.isfinite(expected)
            if i == 0:
                _equal(sample["static_continuous"][:, -1], expected.astype(np.float32), name)
                _equal(sample["static_continuous_valid"][:, -1], observed, f"{name} validity")
            else:
                code = np.where(observed, expected, CATEGORY_FILL).astype(np.int16)
                valid = observed & (code >= 0) & (code < inputs.drivers[name].categories)
                _equal(sample["static_categorical"][:, i - 1], code, name)
                _equal(sample["static_categorical_valid"][:, i - 1], valid, f"{name} validity")
        expected = _check_source_dynamic(inputs, env.dates[days], era_source, workers)
        _equal(sample["dynamic"], expected, "Five native ERA5 drivers")
        _equal(sample["dynamic_valid"], np.isfinite(expected), "Native ERA5 validity")
        previous = env.dates[days].astype("datetime64[Y]").astype(int) + 1969
        annual = inputs.annual(inputs.years)
        expected = np.r_[annual, np.full((1, len(ANNUAL)), np.nan, np.float32)][
            np.searchsorted(inputs.years, previous, side="right") - 1]
        _equal(sample["annual"], expected, "Causal annual raw values")
        _equal(sample["annual_valid"], np.isfinite(expected), "Causal annual validity")
        print(f"Matched {len(rows):,} location-days to the 17 native source values and masks", flush=True)
        access_ids = np.r_[env.soil_ids[rows[:6]], *(env.soil_ids[indices[:1]] for indices in groups.values())]
        access = _verify_access(env, access_ids)
        leap = env.get_point(env.soil_ids[0], "2000-02-29")
        _equal(leap["date"], np.datetime64("2000-02-29"), "Leap day")
        annual_cases = {"1979-12-31": None, "2000-06-01": 1999, "2001-01-01": 2000}
        for day, year in annual_cases.items():
            visible = env.get_point(env.soil_ids[0], day)
            expected = np.full(len(ANNUAL), np.nan) if year is None else annual[inputs.years.index(year)]
            _equal(visible["annual"], expected, f"annual visibility on {day}")
        projection_seams = check_projection_seams(inputs, env, arr, era, coarse)
    if all_slabs:
        with netCDF4.Dataset(target) as file:
            file.set_auto_mask(False)
            for i, item in enumerate(manifest["slabs"], start=1):
                days = slice(item["start"], item["stop"])
                if sha_arrays({k: file[k][:, days] for k in ("dynamic", "dynamic_valid")}) != item["sha256"]:
                    raise ValueError(f"Payload checksum mismatch at day {item['start']}")
                if i % 8 == 0 or i == len(manifest["slabs"]):
                    print(f"Verified {i}/{len(manifest['slabs'])} payload checksums", flush=True)
    return {"dataset": str(target), "build_identity": manifest["build_identity"], "seed": seed,
            "random_location_day_samples": n_samples, "edge_location_day_samples": {k: len(v) for k, v in groups.items()},
            "source_drivers_compared": [x for group in FEATURES.values() for x in group],
            "matches": len(rows), "spatial_sha256_verified": True, "full_payload_checksums_verified": all_slabs,
            "gdal_invalid_native_centers_verified": int(invalid.sum()),
            "slabs_contiguous": len(manifest["slabs"]), "build_sessions": manifest["build_sessions"],
            "annual_visibility_cases": annual_cases, "projection_seams": projection_seams,
            "access": access, "storage_and_statistics": {"file_bytes": manifest["file_bytes"], "drivers": manifest["drivers"]},
            "audit_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="encoding/configs/global_environment_5km.yaml")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--all-slabs", action="store_true", help="Re-read and verify all dynamic payload checksums")
    args = parser.parse_args()
    if args.samples < 10000 or args.workers < 1:
        parser.error("Require at least 10,000 random samples and one source reader")
    config = read_config(args.config)
    report = audit(config, n_samples=args.samples, seed=args.seed, workers=args.workers, all_slabs=args.all_slabs)
    destination = Path(config["output"]).with_suffix(".audit.json")
    atomic_json(destination, report)
    print(f"Audited {report['matches']:,} location-days across 17 drivers in {report['audit_seconds']:.1f}s: {destination}", flush=True)


if __name__ == "__main__":
    main()
