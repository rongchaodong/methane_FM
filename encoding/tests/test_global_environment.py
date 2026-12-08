import json
from contextlib import closing
from datetime import datetime

import netCDF4
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
import yaml

from encoding.environment import DYNAMIC, Environment, physics_for_environment
from encoding.environment_loader import EnvironmentBatches, PointDataset, TemporalDataset, environment_loader
from encoding.sources import _axis_bounds, _axis_indices, containing_cells
from encoding.specs import DriverRegistry, normalize_longitude
from preprocessing.global_environment import SOIL, _extract_feature, build, calendar


YEARS = (1999, 2000)


@pytest.fixture(scope="module")
def environment_file(tmp_path_factory):
    root = tmp_path_factory.mktemp("global_environment")
    template = DriverRegistry.from_file("encoding/configs/environmental_jepa.yaml").to_dict()
    paths = {}
    for source in template["sources"]:
        for name, driver in source["drivers"].items():
            tail = driver["path"].rsplit("/", 1)[-1]
            driver["path"] = str(root / tail)
            paths[name] = driver["path"]
    for name, value in zip(SOIL, (132, 220, 60, 440, 470, 310)):
        data = np.full((8, 12), value, np.int16)
        if name == "SOC":
            data[0, 0] = -32768
        with rasterio.open(paths[name], "w", driver="GTiff", width=12, height=8, count=1, dtype="int16",
                           nodata=-32768, crs="EPSG:3857", transform=from_origin(-30000, 20000, 5000, 5000)) as raster:
            raster.write(data, 1)
    for i, name in enumerate(("clelev", "climatetype", "cltveg", "vegetation_type_11")):
        with netCDF4.Dataset(paths[name], "w") as file:
            for dim in ("lat", "lon"):
                file.createDimension(dim, 2)
                file.createVariable(dim, "f8", (dim,))[:] = [-.5, 0]
            file.createVariable(name, "f8", ("lat", "lon"), fill_value=np.nan)[:] = [[np.nan, i - 1 if i else 20], [i, i + 1]]
    registry = DriverRegistry.from_dict(template)
    for year in YEARS:
        dates = calendar([year])
        for col, name in enumerate(DYNAMIC):
            with netCDF4.Dataset(paths[name].format(year=year), "w") as file:
                for dim, values in (("latitude", [.25, 0, -.25]), ("longitude", [0, .25, .5, 359.5, 359.75]),
                                    ("time", dates.astype(np.int32))):
                    file.createDimension(dim, len(values))
                    coord = file.createVariable(dim, "i4" if dim == "time" else "f8", (dim,))
                    coord[:] = values
                file["time"].units = "days since 1970-01-01 00:00:00"
                file["time"].calendar = "proleptic_gregorian"
                grid = (np.arange(15, dtype=np.float32).reshape(3, 5, 1) + np.arange(len(dates)) / 100 + col)
                if name == "SM":
                    grid = np.broadcast_to(np.resize([0., .2, -.0005, .4], len(dates)), grid.shape).copy()
                grid[1, 0, 10] = np.nan
                by_day = name == "VAPR"
                coords = ("time", "latitude", "longitude") if by_day else ("latitude", "longitude", "time")
                chunks = (3, 2, 2) if by_day else (2, 2, 3)
                field = file.createVariable(name, "f4", coords, chunksizes=chunks, fill_value=np.nan)
                field.units = registry.drivers[name].units
                field[:] = grid.transpose(2, 0, 1) if by_day else grid
    for col, name in enumerate(("CH4_concentration", "CO2_concentration")):
        np.savetxt(paths[name], [[1999, col + .25], [2000, col + .75]])
    registry_file = root / "registry.yaml"
    registry_file.write_text(yaml.safe_dump(template, sort_keys=False))
    output = root / "test.nc"
    config = {"registry": str(registry_file), "output": str(output),
              "build": {"chunk_shape": [2, 128, 5], "compression_level": 1, "extract_workers": 1}}
    assert not build(config, max_slabs=1, years=YEARS, require_common=False)
    checkpoint = json.loads(output.with_suffix(".progress.json").read_text())
    assert checkpoint["slabs"][0]["stop"] == 384
    changed = {**config, "build": {**config["build"], "compression_level": 0}}
    with pytest.raises(ValueError, match="schema changed"):
        build(changed, years=YEARS, require_common=False)
    # Simulate an uncommitted append. Its records must be replaced by the resume.
    with netCDF4.Dataset(output.with_name("test.nc.partial"), "r+") as file:
        file["dynamic"][:, 384:, :] = -1000
        file["dynamic_valid"][:, 384:] = 0
    assert build(config, years=YEARS, require_common=False)
    manifest = json.loads(output.with_suffix(".manifest.json").read_text())
    assert manifest["build_sessions"] == 2
    assert [(item["start"], item["stop"]) for item in manifest["slabs"]] == [(0, 384), (384, 731)]
    assert not output.with_suffix(".progress.json").exists()
    return output


def test_vectorized_native_edges(tmp_path):
    with netCDF4.Dataset(tmp_path / "axes.nc", "w") as file:
        cases = [
            ("era_lon", np.arange(0, 360, .25), .25, True, [-180.125, -180, 180, 0, 359.875]),
            ("era_lat", np.arange(90, -90.25, -.25), .25, False, [-90, -89.875, 0, 89.875, 90]),
            ("coarse_lon", np.arange(-179.75, 180, .5), .5, True, [-180, -179.5, 0, 179.5, 180]),
        ]
        for name, axis, step, wrap, values in cases:
            file.createDimension(name, len(axis))
            file.createVariable(name, "f8", (name,))[:] = axis
            axis = normalize_longitude(axis) if wrap else axis
            bounds = _axis_bounds(file, name, axis, step, wrap)
            indexes, valid = containing_cells(bounds, np.asarray(values), longitude=wrap)
            assert valid.all()
            expected = [_axis_indices(axis, bounds, v, 0, step, "intersects", longitude=wrap)[0] for v in values]
            np.testing.assert_array_equal(indexes, expected)


def test_native_weather_calendar_preserves_missing_leap_day(tmp_path):
    path = tmp_path / "gap.nc"
    with netCDF4.Dataset(path, "w") as file:
        for dim, size in (("latitude", 1), ("longitude", 2), ("time", 2)):
            file.createDimension(dim, size)
            file.createVariable(dim, "i4", (dim,))
        file["time"].units = "days since 2000-02-28"
        file["time"][:] = [0, 2]
        field = file.createVariable("TAIR", "f4", ("time", "latitude", "longitude"), fill_value=np.nan)
        field[:] = [[[2, 3]], [[4, np.nan]]]
    result = np.empty((2, 3), dtype=np.float32)
    _extract_feature(path, "TAIR", ("latitude", "longitude", "time"), np.array([0, 1]),
                     [datetime(2000, 2, 28), datetime(2000, 2, 29), datetime(2000, 3, 1)], result)
    np.testing.assert_array_equal(result, [[2, np.nan, 4], [3, np.nan, np.nan]])


def test_rectangular_environment_resume_and_raw_windows(environment_file, tmp_path):
    from baseline.features import RawDrivers
    from encoding.gather import MultiResolutionGatherer
    from encoding.global_ae_data import dataset_identity
    from encoding.sources import build_data_sources
    from encoding.specs import QuerySpec
    from moe.rectangular_raw import RectangularRaw
    from preprocessing.rectangular_environment import build as build_rectangles

    positions = [[.25, .25, .5], [.5, .5, 1.]]
    registry_path = environment_file.parent / "registry.yaml"
    assert not build_rectangles(registry_path, environment_file, tmp_path, 1, locations=positions, max_slabs=1)
    products = build_rectangles(registry_path, environment_file, tmp_path, 1, locations=positions)
    assert [item["dynamic_shape"] for item in products] == [[1, 731, 5], [1, 731, 5]]
    registry = DriverRegistry.from_file(registry_path)
    sampling = {"history_days": 90, "daily_start": "1999-01-01", "spatial_selection": "intersects"}
    queries = [QuerySpec(.25, .25, "2000-02-29", "2000-03-01", .5, .5),
               QuerySpec(.5, .5, "2000-02-01", "2000-03-01", 1., 1.),
               QuerySpec(.25, .25, "1999-12-31", "2000-01-01", .5, .5),
               QuerySpec(.25, .25, "2000-01-01", "2000-01-02", .5, .5)]
    with Environment(environment_file) as env:
        identity = dataset_identity(env)
    with closing(MultiResolutionGatherer(registry, build_data_sources(registry, sampling), sampling)) as gather:
        reference = RawDrivers(registry, sampling).extract(gather.gather_sequences(queries)).numpy()
    with closing(RectangularRaw(registry, sampling, tmp_path, identity)) as reader:
        actual = reader.extract(reader.contexts(queries)).numpy()
    np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=0.)


@pytest.mark.parametrize("cache_static", [True, False])
def test_point_sequence_physics_and_resume(environment_file, cache_static):
    with Environment(environment_file, cache_static=cache_static, chunk_cache_mib=1) as env:
        ids = env.soil_ids[[55, 54, 55]]
        assert env.chunk_shape == [2, 128, 5]
        batch = env.get_sequences(ids, ["1999-12-28", "2000-02-27", "2000-12-31"],
                                  ["2000-01-04", "2000-03-05", "2001-01-01"])
        p = env.get_points(ids, ["1999-12-28", "2000-02-27", "2000-12-31"])
        yearly = env.get_points(ids, ["1999-12-28", "2000-02-27", "2000-12-31"], annual_read=True)
        for name, value in p.items():
            np.testing.assert_array_equal(value, yearly[name])
        for name in ("dynamic", "dynamic_valid", "annual", "annual_valid", "date", "time_valid"):
            np.testing.assert_array_equal(batch[name][:, 0], p[name])
        assert batch["date"][1, 2] == np.datetime64("2000-02-29")
        assert not batch["annual_valid"][0, :4].any()
        assert batch["annual_valid"][0, 4:].all()
        assert not batch["time_valid"][2, 1:].any()
        assert np.isnan(batch["dynamic"][2, 1:]).all()
        assert np.all(batch["dynamic"][2, 0] > -1000)
        assert p["static_categorical"].dtype == np.int16
        assert p["lat"].dtype == np.float64
        masked = env.get_point(ids[0], "1999-01-11")
        assert np.isnan(masked["dynamic"]).all() and not masked["dynamic_valid"].any()
        values, mask, _ = physics_for_environment(batch)
        point, point_mask, _ = physics_for_environment(p)
        np.testing.assert_array_equal(values[:, 0], point)
        np.testing.assert_array_equal(mask[:, 0], point_mask)
        assert not mask[2, 1:].any()
        assert np.ptp(values[0, :, 1]) > 0
        assert np.all(values[0, :, 0] == values[0, 0, 0])
        with pytest.raises(IndexError):
            env.get_sequence(ids[0], "2000-01-03", "2000-01-03")


def test_paired_reuse_and_shuffle_preserve_member_positions(environment_file):
    with Environment(environment_file, cache_static=True) as env:
        ids = env.soil_ids[[55, 54, 55]]
        calls = env.read_calls
        result = env.get_points(ids, [5, 5, 5])
        assert env.read_calls == calls + 2
        np.testing.assert_array_equal(result["soil_id"], ids)
        np.testing.assert_array_equal(result["dynamic"][0], result["dynamic"][1])
        points = PointDataset(env, np.tile(ids, 4), np.arange(12))
        a = EnvironmentBatches(points, 2, 4, seed=91)
        order = np.concatenate(list(a))
        np.testing.assert_array_equal(np.concatenate(list(a)), order)
        np.testing.assert_array_equal(np.sort(order), np.arange(12))
        a.set_epoch(2)
        assert np.any(np.concatenate(list(a)) != order)
        series = TemporalDataset(env, ids, [0, 12, 24], [7, 19, 31])
        batches = list(environment_loader(series, batch_size=2, workers=0, order="given"))
        assert batches[0]["dynamic"].shape == (2, 7, 5)
        np.testing.assert_array_equal(np.concatenate([b["soil_id"].numpy() for b in batches]), ids)
