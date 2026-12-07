from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from baseline.features import environment_config
from baseline.manifests import load_manifest
from baseline.raw_ablation import open_raw_cache
from baseline.train import CONFIG_PATH, ROLES
from encoding.environment import FEATURES, Environment
from encoding.global_ae import GlobalEncoder
from encoding.global_ae_data import RESEARCH_CONFIG, dataset_identity
from encoding.global_ae_downstream import (DEFAULT_INPUT, FrozenObservationRun, _archived_raw, _observation_catalogue,
                                           _score_archived_raw)
from encoding.global_ae_fallback import NativePointFallback
from encoding.global_ae_pool import DRIVER_KEYS, FrozenQueryEncoder, SoilGrid
from encoding.specs import QuerySpec
from encoding.training import load_config
from moe.data import cache_query_key


@pytest.fixture(scope="module")
def actual(tmp_path_factory):
    config = load_config(CONFIG_PATH)
    if not DEFAULT_INPUT.is_file() or not Path(config["manifest_dir"]).is_dir():
        pytest.skip("Published Task 1 NC and Task 6C observations are required")
    registry, sampling, _ = environment_config(config["environment_config"])
    cache = tmp_path_factory.mktemp("task3_native")
    with Environment(DEFAULT_INPUT) as env:
        identity = dataset_identity(env)
        with closing(NativePointFallback(env, registry, sampling, cache, identity)) as fallback:
            yield env, fallback, registry, sampling, config, cache, identity


def _encoder(temporal):
    config = load_config(RESEARCH_CONFIG)
    scale = {"static_continuous": [100, 250, 60, 500, 450, 280, 500],
             "dynamic": [15, 10, 8, 100, .3], "annual": [.08, 390]}
    stats = {name: {"mean": [0] * len(values), "std": values} for name, values in scale.items()}
    stats["categories"] = [list(range(n)) for n in (4, 36, 13)]
    torch.manual_seed(42)
    return GlobalEncoder(temporal, config, stats)


def test_native_years_match_nc_at_a_pixel_center(actual):
    env, fallback, registry, sampling, _, cache, identity = actual
    soil = SoilGrid(env).members(40, -92)[0]
    row = env._soil_rows(np.array([soil]))
    point = [(float(env._take("lat", row)[0]), float(env._take("lon", row)[0]))]
    starts = ["1979-01-01", "1999-12-31", "2001-02-27"]
    stops = ["1979-01-02", "2000-03-01", "2001-03-03"]
    original = fallback.get_sequences(point * 3, starts, stops)
    archived = env.get_sequences([soil] * 3, starts, stops)
    for key in (*DRIVER_KEYS, "day_id", "date", "time_valid"):
        np.testing.assert_array_equal(original[key], archived[key])
        assert original[key].dtype == archived[key].dtype
    assert not original["annual_valid"][0].any()
    assert original["date"][1, -1] == np.datetime64("2000-02-29")
    assert original["annual"][1, 0, 0] != original["annual"][1, 1, 0]
    with closing(NativePointFallback(env, registry, sampling, cache, identity)) as warm:
        with patch.object(warm, "_read_year", side_effect=AssertionError("Unexpected native reread")):
            cached = warm.get_sequences(point * 3, starts, stops)
        for key in original:
            np.testing.assert_array_equal(cached[key], original[key])
        assert warm.source_reads == 0 and warm.disk_hits == 4 and warm.sources is None
    with np.load(next(fallback.directory.glob("*.npz")), allow_pickle=False) as stored:
        assert stored["dynamic"].shape[0] in (365, 366)


@pytest.mark.parametrize("temporal", [False, True])
def test_real_point_and_monthly_queries_and_equal_area_pooling(actual, temporal):
    env, fallback, *_ = actual
    model = _encoder(temporal)
    before = {name: weight.clone() for name, weight in model.state_dict().items()}
    pool = FrozenQueryEncoder(env, model, fallback=fallback, batch_size=4)
    sites = [(40, -92), (40.8164, -74.0435), (41.3795, -82.5125)]
    windows = [("2000-02-29", "2000-03-01"), ("2000-02-01", "2000-03-01")]
    queries = [QuerySpec(*site, *window) for site in sites for window in windows]
    with patch.object(fallback, "get_sequences", wraps=fallback.get_sequences) as requests:
        result = pool.encode(queries)
    assert result["valid"].all() and np.isfinite(result["vectors"]).all()
    np.testing.assert_array_equal(result["fallback"], [False, False, True, True, True, True])
    np.testing.assert_array_equal(result["soil_variables"], [6, 6, 4, 4, 0, 0])
    raw_origin = fallback.get_points(sites[1:], windows[0][0])
    np.testing.assert_array_equal(raw_origin["static_continuous_valid"][:, :6],
                                  [[False, True, True, False, True, True], [False] * 6])
    np.testing.assert_array_equal(raw_origin["static_continuous"][0, :6], [np.nan, 97, 53, np.nan, 527, 376])
    assert raw_origin["dynamic_valid"].all()
    assert not model.training and all(not parameter.requires_grad for parameter in model.parameters())
    for key, weight in model.state_dict().items():
        torch.testing.assert_close(weight, before[key], rtol=0, atol=0)
    if temporal:
        for request in requests.call_args_list:
            np.testing.assert_array_equal(env.dates[request.args[1]], np.datetime64("2000-01-01"))
            np.testing.assert_array_equal(env.dates[request.args[2]], np.datetime64("2000-03-01"))

    def direct(reader, locations, start, stop):
        first = int(env._day_ids(start))
        end = int(env._day_ids(stop))
        if not temporal:
            days = np.arange(first, end)
            points = reader.get_points(np.repeat(locations, len(days), axis=0), np.tile(days, len(locations)))
            return model.encode_point(points).reshape(len(locations), len(days), -1).mean(dim=1)
        january = int(env._day_ids("2000-01-01"))
        raw = reader.get_sequences(locations, january, end)
        inputs = model._inference_batch(raw, temporal=True)
        return model.projection(model.hidden(inputs)[:, first - january:end - january].mean(dim=1))

    with torch.no_grad():
        for i, (lat, lon) in enumerate(sites):
            reader = env if i == 0 else fallback
            locations = pool.members(lat, lon) if i == 0 else np.array([[lat, lon]])
            for j, window in enumerate(windows):
                expected = direct(reader, locations, *window)[0]
                torch.testing.assert_close(torch.from_numpy(result["vectors"][2 * i + j]), expected, atol=1e-6, rtol=1e-5)
        area = pool.encode_region(*sites[0], *windows[0], delta_lat=.1, delta_lon=.12)
        cells = pool.members(*sites[0], .1, .12)
        assert len(cells) > 1 and area["soil_pixels"] == len(cells) and not area["fallback"]
        torch.testing.assert_close(torch.from_numpy(area["vectors"]), direct(env, cells, *windows[0]).mean(0),
                                   atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("product, expected", [
    ("fluxnet", ((17207, 4382, 2365), (5732, 1462, 788), (5732, 1462, 788))),
    ("chamber", ((3635, 131, 547), (1032, 40, 175), (1060, 40, 176))),
])
def test_task6c_full_membership_and_soil_groups(actual, product, expected):
    env, fallback, _, _, config, *_ = actual
    manifest = load_manifest(config["manifest_dir"], product)
    parts, queries, keys, membership = _observation_catalogue(config, manifest, product, None)
    grid = SoilGrid(env)
    sites = {}
    locations = dict.fromkeys((query.lat, query.lon) for query in queries)
    mapped = {}
    for horizontal in locations:
        cells = grid.members(*horizontal)
        if len(cells):
            mapped[horizontal] = cells[0]
        else:
            mask = fallback._static(*horizontal)["static_continuous_valid"]
            sites[horizontal] = 1 if mask[:6].any() else 2
    rows = env._soil_rows(np.asarray(list(mapped.values())))
    masks = env._take("soil_continuous_valid", rows)
    assert masks.all()
    sites.update(dict.fromkeys(mapped, 0))
    classes = np.array([sites[(query.lat, query.lon)] for query in queries])
    for role, counts in zip(ROLES, expected):
        rows = parts[role][0][0]
        assert len(rows) == sum(counts) == manifest["products"][product]["splits"][role]["stats"]["valid_labels"]
        np.testing.assert_array_equal(membership[role][:, 0], np.arange(len(rows)))
        assert all(keys[i] == cache_query_key(row["query"]) for row, i in zip(rows, membership[role][:, 1]))
        np.testing.assert_array_equal(np.bincount(classes[membership[role][:, 1]], minlength=3), counts)


def test_archived_raw_scores_without_training(actual, tmp_path):
    _, _, registry, sampling, config, *_ = actual
    product = "fluxnet"
    manifest = load_manifest(config["manifest_dir"], product)
    if not (Path(config["output_dir"]) / "raw" / product / "native" / "seed-42" / "best.pt").is_file():
        pytest.skip("Archived Task 6C Raw103D checkpoint is required")
    archived, weights, history, directory = _archived_raw(config, manifest, product, 42)
    parts, queries, _, membership = _observation_catalogue(config, manifest, product, None)
    stations = ("US-WPT", "US-OWC")
    rows = parts["testing"][0][0]
    positions = [next(i for i, row in enumerate(rows) if row["site_id"] == site) for site in stations]
    full = next(i for i, row in enumerate(rows) if row["site_id"] == "BW-Gum")
    ids = [full, *positions]
    with closing(open_raw_cache(config, manifest, product, registry, sampling)) as cache:
        raw = torch.stack(cache.read([{"product": product, "query": queries[i]} for i in membership["testing"][ids, 1]]))
    panel = [{**rows[i], "feature_index": j} for j, i in enumerate(ids)]
    subset = {role: ([panel], part[1]) for role, part in parts.items()}
    run = FrozenObservationRun(product, "raw103d", raw, torch.arange(3), subset, manifest,
                               archived["identity"]["options"], 42, torch.device("cpu"), {}, tmp_path, "smoke")
    score = _score_archived_raw(run, archived, weights, history, directory)
    assert score["testing"]["samples"] == 3
    assert all(group["samples"] == 1 and np.isfinite(group["rmse"]) for group in score["testing_soil_groups"].values())
    assert score["archived_checkpoint"] == str(directory / "best.pt")
    assert not list(tmp_path.rglob("*.pt"))
    assert _score_archived_raw(run, archived, weights, history, directory)["reused"]
