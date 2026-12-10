import csv
from copy import deepcopy
from datetime import datetime
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

from netCDF4 import Dataset
import numpy as np
import pytest
import torch

from encoding import DriverRegistry, MultiResolutionGatherer, QuerySpec, build_data_sources
from encoding.dataset import EnvironmentalCollator
from encoding.training import load_config
from moe import data
from moe.cache import EmbeddingCache, build_embedding_cache
from moe.encoder import load_feature_provider
from moe.checkpoint import FORMAT_VERSION, load_checkpoint, restore_model
from moe.model import ContinualMethaneMoE, MoELoss
from moe.simulation import (SimulationEpochSampler, SimulationMembers, _build_members, verify_simulation_members)
from moe import simulation
from moe.splits import _read_snapshot, loader_partitions, prepare_manifest, stage_manifests, training_label_statistics
from moe import training
from moe.training import run_training


def _grid_file(path, axes, variable, values):
    with Dataset(path, "w") as file:
        for name, coordinates in axes.items():
            file.createDimension(name, len(coordinates))
            file.createVariable(name, "f8", (name,))[:] = coordinates
        file.createVariable(variable, "f8", tuple(axes))[:] = values


def _grid_config(path):
    return {"simulation_dir": path, "simulation_date_range": ["1979-01-01", "2021-01-01"]}


def test_tem_daily_filters_without_clipping_and_skips_invalid_dates(tmp_path):
    path = tmp_path / "TEM_EMISSION"
    path.mkdir()
    axes = {"latitude": [0], "longitude": [0, 1, 2, 3], "month": [2], "day": [28, 29, 30]}
    raw = np.full((1, 4, 1, 3), 3.5)
    raw[0, :, 0, 0] = [-1.25, 0.0, np.nan, np.inf]
    for year in (1979, 1980):
        _grid_file(path / f"CH4_emission_intensity_{year}.nc", axes, "CH4_emission", raw)
    inputs = data.product_inputs(_grid_config(tmp_path), ["tem_emission"])["tem_emission"]
    grid = data.GridProduct("tem_emission", Path(inputs["path"]), inputs["options"],
                            data._date_range(inputs["date_range"]))
    assert [date for date, _, _ in grid.dates] == [datetime(1979, 2, 28), datetime(1980, 2, 28),
                                                  datetime(1980, 2, 29)]
    assert grid.invalid_calendar_periods == 3
    with Dataset(grid.files[1979]) as file:
        samples = [grid.sample(0, cell, file["CH4_emission"]) for cell in range(4)]
    assert [row["quality_mask"] for row in samples] == [False, True, False, False]
    assert [row["filter_reason"] for row in samples] == ["negative_emission", None, "missing_label", "missing_label"]
    assert [row["target"] for row in samples[:2]] == [-1.25, 0.0]


def test_memo_uses_calendar_days_and_negative_uptake(tmp_path):
    path = tmp_path / data.ADAPTERS["memo_uptake"]["path"]
    # February 1999 and February 2000 in the native 1-based month index.
    _grid_file(path, {"Time": [110, 122, 123], "Lat": [0], "Lon": [0]}, "CH4uptake", [[[28]], [[29]], [[-1]]])
    inputs = data.product_inputs(_grid_config(tmp_path), ["memo_uptake"])["memo_uptake"]
    grid = data.GridProduct("memo_uptake", path, inputs["options"], data._date_range(inputs["date_range"]))
    with Dataset(path) as file:
        samples = [grid.sample(index, 0, file["CH4uptake"]) for index in range(3)]
    assert [(row["query"].end_time - row["query"].start_time).days for row in samples] == [28, 29, 31]
    assert [row["target"] for row in samples[:2]] == [-1.0, -1.0]
    assert samples[2]["filter_reason"] == "negative_uptake_amount"


def test_tem_uptake_orients_the_field_and_keeps_both_signs(tmp_path, monkeypatch):
    path = tmp_path / data.ADAPTERS["tem_uptake"]["path"]
    axes = {"month": [1, 2, 3], "year": [1978, 2000, 2001], "longitude": np.arange(-180, -178, .5),
            "latitude": [90, 89.5, 89, 88.5]}
    values = np.ones(tuple(map(len, axes.values())))
    values[:2, 1] = -2
    values[1, :, 0] = 0
    values[:, 0] = -100
    values[..., 0] = np.nan
    _grid_file(path, axes, "ch4_oxidation", values)
    config = {**_grid_config(tmp_path), "simulation_date_range": ["1978-01-01", "2021-01-01"]}
    inputs = data.product_inputs(config, ["tem_uptake"])["tem_uptake"]
    monkeypatch.setitem(simulation.SIMULATION_YEARS, "tem_uptake", ((2000, 2000), (2001, 2001)))
    product = _build_members("tem_uptake", inputs, tmp_path)
    assert product["native_geometry"]["applied_sign"] == 1
    assert product["census_by_scope"]["train"]["negative"] > product["census_by_scope"]["train"]["positive"]
    assert product["census_by_scope"]["outside_split"]["negative"] > 0
    grid = simulation.open_grid("tem_uptake", inputs)
    split = product["splits"]["train"]
    segment = SimulationMembers(grid, tmp_path / split["file"], split)
    assert {segment[i]["target"] for i in range(len(segment))} == {-2, 0, 1}
    assert segment[0]["query"].latitude_bounds == (89.5, 90.0)
    assert set(product["splits"]) == {"train", "validation"}
    with pytest.raises(ValueError, match="native signed"):
        data.product_inputs({**config, "adapters": {"tem_uptake": {"sign": -1}}}, ["tem_uptake"])


def test_valid_monthly_label_in_polar_padding_raises(tmp_path, monkeypatch):
    path = tmp_path / data.ADAPTERS["tem_uptake"]["path"]
    _grid_file(path, {"month": [1], "year": [2000, 2001], "longitude": [-180], "latitude": [90, 89.5]},
               "ch4_oxidation", [[[[8., -1.]], [[np.nan, -2.]]]])
    config = _grid_config(tmp_path)
    monkeypatch.setitem(simulation.SIMULATION_YEARS, "tem_uptake", ((2000, 2000), (2001, 2001)))
    with pytest.raises(ValueError, match="polar padding contains a valid label"):
        _build_members("tem_uptake", data.product_inputs(config, ["tem_uptake"])["tem_uptake"], tmp_path)


@pytest.fixture
def simulation_config(tmp_path, monkeypatch):
    for product in data.GRID_PRODUCTS:
        monkeypatch.setitem(simulation.SIMULATION_YEARS, product, ((1999, 2000), (2001, 2001)))
    daily = tmp_path / "TEM_EMISSION"
    daily.mkdir()
    axes = {"latitude": [40.], "longitude": [-93.5, -93., -92.5], "month": [1, 2], "day": list(range(1, 12))}
    for year in (1999, 2000, 2001):
        labels = np.full((1, 3, 2, 11), np.nan)
        labels[0, 0] = np.arange(22).reshape(2, 11) + year - 1999
        labels[0, 1, 0, 0] = 2
        labels[0, 2, 0, 0] = 7 if year == 2001 else -1
        _grid_file(daily / f"CH4_emission_intensity_{year}.nc", axes, "CH4_emission", labels)
    _grid_file(tmp_path / data.ADAPTERS["tem_uptake"]["path"],
               {"month": [1, 2], "year": [1999, 2000, 2001], "longitude": [-90., -89.5],
                "latitude": [45., 44.5]}, "ch4_oxidation", np.arange(-12, 12).reshape(2, 3, 2, 2))
    _grid_file(tmp_path / data.ADAPTERS["memo_uptake"]["path"],
               {"Time": [109, 110, 121, 122, 133, 134], "Lat": [40.5, 41.5], "Lon": [-93.5, -92.5]},
               "CH4uptake", np.arange(24).reshape(6, 2, 2))
    return {"simulation_dir": tmp_path, "simulation_manifest_dir": tmp_path / "simulation"}


def _chamber(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site_unique_id", "lat", "lon", "dataset_no", "wetland", "FCH4_sample_year",
                         "FCH4_sample_month", "FCH4_sample_day", "FCH4_daily_mean", "FCH4_monthly_processed"))
        for site, lat, year, month, target in rows:
            writer.writerow((site, lat, 0, 1, "no", year, month, 1, -500, target))


def _observation_config(path):
    return {"observations_dir": path, "split_manifest_dir": path / "splits", "split_seed": 171}


@pytest.mark.parametrize(("unit", "factor"), [("nmol_ch4_m2_s", 1.386072), (data.FLUX_UNIT, 1.0)])
def test_fluxnet_units_qc_and_screening(tmp_path, unit, factor):
    root = tmp_path / "FLUXNET-CH4"
    root.mkdir()
    (root / "FLUXNET_CH4_2024.csv").write_text(
        "SITE_ID,LOCATION_LAT,LOCATION_LONG,IGBP\nUS-Wet,40,-90,WET\nUS-Crop,41,-90,CRO\n"
    )
    (root / "FLUXNET_T1_DD.csv").write_text(
        "Site,TIMESTAMP,FCH4_F_ANNOPTLM,FCH4_F,FCH4_F_ANNOPTLM_QC\n"
        "US.Wet,2020-01-01,2,-9999,3\nUS.Wet,2020-01-02,0,0,1\n"
        "US.Wet,2020-01-03,-2,-2,1\nUS.Wet,2020-01-04,-9999,-9999,-9999\nUS.Crop,2020-01-01,3,3,1\n"
    )
    config = {**_observation_config(tmp_path), "adapters": {"fluxnet": {"input_unit": unit}}}
    _, manifest = prepare_manifest(config, ["FLUXNET"], "finetune")
    product = manifest["products"]["fluxnet"]
    assert product["input_stats"]["input_rows"]["excluded_site_class"] == 1
    assert product["input_stats"]["qc_columns"] == ["FCH4_F_ANNOPTLM_QC"]
    assert [row["target"] for row in product["splits"]["train"]["members"]] == pytest.approx([2 * factor, 0])
    rejected = product["input_stats"]["scoped_unassigned_rows"]
    assert rejected["filtered_missing_label"] == rejected["filtered_negative_emission"] == 1
    counts = product["splits"]["train"]["stats"]["row_counts"]
    assert counts["annoptlm_available_when_fch4_f_missing"] == counts["qc:FCH4_F_ANNOPTLM_QC:3"] == 1


def test_spatial_chamber_keeps_sites_and_excludes_heldout_copies(tmp_path):
    table = tmp_path / "chamber_processed.csv"
    _chamber(table, [("A", 10, 2012, 1, 0), ("A", 10, 2012, 2, 2),
                     ("A", 10, 2012, 2, 2), ("B", 20, 2013, 1, -1),
                     ("C", 30, 2014, 1, 1), ("D", 40, 2016, 1, -3),
                     ("E", 10, 2012, 2, 2), ("E", 10, 2020, 1, 99)])
    config = {**_observation_config(tmp_path), "observation_split_mode": "spatial"}
    _, manifest = prepare_manifest(config, ["Chamber"], "finetune")
    chamber = manifest["products"]["chamber"]
    assert chamber["site_roles"] == {
        "a": "train", "b": "train", "c": "train", "d": "validation", "e": "testing",
    }
    splits = chamber["splits"]
    assert {row["target"] for row in splits["train"]["members"]} == {-1, 0, 1}
    assert {row["target"] for row in splits["testing"]["members"]} == {2, 99}
    assert splits["train"]["stats"]["row_counts"]["repeated_rows"] == 1
    assert splits["train"]["stats"]["row_counts"]["filtered_duplicate_held_out_support"] == 1
    assert all(not any(metrics.values()) for metrics in manifest["split_intersections"].values())
    assert manifest["location_diagnostics"]["chamber"]["train/testing"]["nearest_km"] == 0

    restricted = {**config, "split_manifest_dir": tmp_path / "nonpositive",
                  "adapters": {"chamber": {"nonpositive_uptake": True}}}
    _, filtered = prepare_manifest(restricted, ["Chamber"], "finetune")
    assert all(row["target"] <= 0 for split in filtered["products"]["chamber"]["splits"].values()
               for row in split["members"])


def test_training_seed_and_replay_use_the_frozen_fitting_partitions(tmp_path, monkeypatch):
    _chamber(tmp_path / "chamber_processed.csv",
             [("S", 1, 2010 + i, 1, float(i)) for i in range(5)])
    config = {
        "data": _observation_config(tmp_path),
        "training": {"common": {"training_seed": 3}, "finetune": {"sources": ["Chamber"]}},
    }
    before = run_training(config, "finetune", prepare_data=True)
    different_seed = deepcopy(config)
    different_seed["training"]["common"]["training_seed"] = 131
    assert run_training(different_seed, "finetune", prepare_data=True) == before
    active, _, _, _ = stage_manifests(config["data"], ["Chamber"], "finetune", None, resume=False, replay_sources=[])
    past_data = {"active_manifest": active[0], "historical_manifests": []}
    checkpoint = tmp_path / "finetune.pt"
    torch.save({"format_version": FORMAT_VERSION, "stage": "finetune", "progress": {"data_provenance": past_data},
                "effective_config": {"data": {"gather_mode": "history", "simulation_daily_start": "1979-01-01"}}},
               checkpoint)
    _chamber(tmp_path / "future.csv", [("S", 1, 2021, 5, 10), ("S", 1, 2022, 4, 11),
                                       ("S", 1, 2023, 2, 200)])
    future = {**config["data"], "observation_cohort": "future",
              "adapters": {"chamber": {"path": "future.csv"}}}
    different_seed["training"]["continual"] = {
        "sources": ["Chamber"], "growth_validation_sources": ["Chamber"], "data": future,
        "replay": {"observation": {"weight": 0.25, "sources": ["Chamber"]}},
    }
    summary = run_training(different_seed, "continual", checkpoint=checkpoint, prepare_data=True)
    assert summary["lineage_intersections"] == {
        "historical_train/replay_validation": 0, "historical_train/testing": 0,
    }
    new, history, names, _ = stage_manifests(future, ["Chamber"], "continual", past_data, resume=False,
                                             replay_sources=["Chamber"])
    assert new[1]["products"]["chamber"]["sites"]["testing"]["s"]["labels"] == 1
    for (segments, provenance), target in zip(loader_partitions([new]), (10, 11)):
        assert [row["target"] for segment in segments for row in segment] == [target]
        assert provenance["products"]["chamber"]["valid_labels"] == 1
    monkeypatch.setattr(data, "_collator", lambda *_: list)
    replay = loader_partitions(history, names)
    for seed in (3, 131):
        train, validation = data.build_loaders({}, replay, batch_size=4, training_seed=seed)
        assert train.generator.initial_seed() == seed
        assert {record["target"] for record in next(iter(train))} == {0, 1, 2}
        assert {record["target"] for record in next(iter(validation))} == {3}
        assert set(train.dataset.provenance["products"]["chamber"]) == {"target_type", "valid_labels"}

    duplicate = {**config["data"], "observation_cohort": "duplicate"}
    with pytest.raises(ValueError, match="overlap prior labels"):
        stage_manifests(duplicate, ["Chamber"], "continual", past_data, resume=False, replay_sources=["Chamber"])


def test_simulation_sampling_is_reproducible_complete_and_disjoint(tmp_path, simulation_config):
    snapshot = prepare_manifest(simulation_config, ["TEM", "MeMo"], "pretrain")
    regenerated = run_training({"data": {**simulation_config, "simulation_manifest_dir": tmp_path / "reproduced"}},
                               "pretrain", prepare_data=True)
    assert regenerated["manifest"]["sha256"] == snapshot[0]["sha256"]
    assert regenerated["max_epochs"] == 1
    parts = loader_partitions([snapshot])
    product = snapshot[1]["products"]["tem_emission"]["splits"]
    assert product["train"]["available_valid_labels"] == 46
    assert product["train"]["valid_labels"] == 5
    assert product["train"]["locations"] == 2
    assert product["validation"]["valid_labels"] == 4
    assert product["validation"]["locations"] == 3
    queries = []
    for segments, _ in parts:
        keys = [data.cache_query_key(segment[i]["query"]) for segment in segments for i in range(len(segment))]
        assert len(keys) == len(set(keys))
        queries.append(set(keys))
    assert not queries[0].intersection(queries[1])
    train = parts[0][0]
    monthly = [segment for segment in train if segment.grid.product != "tem_emission"]
    assert all(len(segment) == 16 for segment in monthly)
    stats = snapshot[1]["label_normalization"]
    uptake = [segment[i]["target"] for segment in monthly for i in range(len(segment))]
    assert stats["uptake"]["mean"] == pytest.approx(np.mean(uptake))
    assert stats["uptake"]["std"] == pytest.approx(np.std(uptake))
    assert stats["uptake"]["count"] == 32


def test_simulation_epoch_members_never_repeat_and_resume_uses_saved_order(simulation_config):
    snapshot = prepare_manifest(simulation_config, ["TEM", "MeMo"], "pretrain")
    train = data.MoEDatasetAdapter(*loader_partitions([snapshot])[0])
    sampler = SimulationEpochSampler(train, 3, samples_per_epoch=8)
    traversed = []
    counts = []
    for epoch in range(sampler.epochs):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        counts.append(sum(map(len, batches)))
        traversed.extend(chain.from_iterable(batches))
        restored = SimulationEpochSampler(train, 3, samples_per_epoch=8)
        restored.set_epoch(epoch, 1)
        assert list(restored) == batches[1:]
        assert restored.progress(1) == sampler.progress(1)
        assert restored.sequence_sha256 == sampler.sequence_sha256
    assert counts == [8, 8, 8, 8, 5]
    assert sorted(traversed) == list(range(len(train)))


def test_simulation_growth_probe_keeps_live_epoch_members_and_cursor(simulation_config):
    snapshot = prepare_manifest(simulation_config, ["TEM", "MeMo"], "pretrain")
    dataset = data.MoEDatasetAdapter(*loader_partitions([snapshot])[0])
    sampler = SimulationEpochSampler(dataset, 4, samples_per_epoch=8)
    sampler.set_epoch(1, 1)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler)
    order, progress = list(sampler), sampler.progress(1)

    first = training._validation_probe(loader, 4, 1, seed=43)
    second = training._validation_probe(loader, 4, 1, seed=43)
    assert first.batch_sampler == second.batch_sampler
    selected = list(chain.from_iterable(first.batch_sampler))
    assert len(selected) == len(set(selected)) == 12
    assert {dataset[index]["product"] for index in selected} == set(snapshot[1]["products"])
    assert list(sampler) == order and sampler.progress(1) == progress
    dataset.close()


def test_covered_simulation_config_requires_published_subset(simulation_config):
    config = {**simulation_config, "simulation_require_nc_coverage": True}
    with pytest.raises(FileNotFoundError, match="Publish the approved NC-covered"):
        simulation.prepare_simulation(config, publish_report=True)
    simulation.prepare_simulation(simulation_config, publish_report=True)
    with pytest.raises(ValueError, match="Expected the approved NC-covered"):
        simulation.prepare_simulation(config)


def test_simulation_loss_weights_each_label_once_across_products():
    criterion = MoELoss(sample_equal=True)
    values = torch.tensor([1., 2., 3., 4., 5.], requires_grad=True)
    output = {"emission": values, "uptake": values}
    batch = {"target": torch.tensor([0., 0., -1., 1., -1.]), "target_type": [0, 0, 1, 1, 1],
             "source": ["TEM", "TEM", "TEM", "MeMo", "MeMo"]}
    terms = criterion(output, batch)
    expected = (values - batch["target"]).square()
    torch.testing.assert_close(terms["loss"], expected.mean())
    torch.testing.assert_close(terms["task_objectives"][0], expected[:2].sum() / len(expected))
    torch.testing.assert_close(terms["task_objectives"][1], expected[2:].sum() / len(expected))
    torch.testing.assert_close(torch.autograd.grad(terms["loss"], values, retain_graph=True)[0],
                               torch.autograd.grad(expected.mean(), values)[0])


def test_online_simulation_weather_shares_reads_but_preserves_both_windows():
    from datetime import datetime
    from types import SimpleNamespace

    from encoding.specs import QuerySpec
    from moe.global_features import BatchWeather

    calls = []
    anchor = datetime(2019, 1, 1)

    def dynamic(cells, first, last):
        calls.append(list(zip(cells.tolist(), first.tolist(), last.tolist())))
        days = first[:, None] + np.arange((last - first).max())
        values = days + 1000 * cells[:, None]
        return values[..., None].astype(np.float32), ((days < last[:, None]) & (days != 365))[..., None]

    weather = BatchWeather.__new__(BatchWeather)
    weather.environment = SimpleNamespace(_year_edges=np.array([0, 365, 731]), years=np.array([2019, 2020]),
                                          time=np.arange(731), _dynamic=dynamic,
                                          _day_ids=lambda dates: np.array([(date - anchor).days for date in dates]))
    weather.shape = (1, 2)
    weather.compact = np.array([0, 1])
    weather.drivers = [None]
    weather.spec = SimpleNamespace(resolution=(1., 1.))
    weather.geometry = {"lat": np.array([0.]), "lat_bounds": np.array([[-.5, .5]]),
                        "lon": np.array([0., 1.]), "lon_bounds": np.array([[-.5, .5], [.5, 1.5]])}
    weather.read_profile = None
    query = QuerySpec(0., 0., datetime(2020, 1, 2), datetime(2020, 1, 4), .5, .5)
    encoded, valid = weather.prepare(
        [query], [datetime(2019, 12, 30)],
        encoder=(np.array([[0, 1], [1, 1]]), np.array([365, 365]), np.array([368, 367])))
    assert calls == [[(0, 363, 365), (0, 365, 368), (1, 365, 367)]]
    np.testing.assert_array_equal(encoded[..., 0], [[365, 366, 367], [1365, 1366, np.nan]])
    np.testing.assert_array_equal(valid[..., 0], [[False, True, True], [False, True, False]])
    raw = weather._read_daily([datetime(2019, 12, 31), datetime(2020, 1, 1), datetime(2020, 1, 3)],
                              np.array([0]), np.array([0]))
    np.testing.assert_array_equal(raw[:, 0, 0, 0], [364, np.nan, 367])


def test_temporal_groups_sort_by_period_and_keep_chamber_zero(tmp_path):
    rows = [("A", 41, 2020, m, value) for m, value in zip((5, 1, 4, 3, 2), (5, 0, 4, 3, 2))]
    rows.extend([("A", 41, 2020, 1, 0), ("Short", 42, 2020, 2, 22)])
    _chamber(tmp_path / "chamber_processed.csv", rows)
    config = _observation_config(tmp_path)
    _, manifest = prepare_manifest(config, ["Chamber"], "finetune")
    product = manifest["products"]["chamber"]
    assert product["input_stats"]["short_sites"]["labels"] == 1
    assert product["splits"]["train"]["stats"]["row_counts"]["repeated_rows"] == 1
    for split, months in {"train": [1, 2, 3], "validation": [4], "testing": [5]}.items():
        saved = product["splits"][split]["members"]
        assert sorted(int(row["query"][2][5:7]) for row in saved if row["site_id"] == "A") == months
    assert 0 in [row["target"] for row in product["splits"]["train"]["members"]]
    assert manifest["split_intersections"]["train/testing"]["shared_sites"] == 1
    assert manifest["split_intersections"]["train/testing"]["nonchronological_sites"] == 0

    restricted = {**config, "split_manifest_dir": tmp_path / "exclude", "observation_short_sites": "exclude"}
    _, excluded = prepare_manifest(restricted, ["Chamber"], "finetune")
    assert excluded["products"]["chamber"]["input_stats"]["scoped_unassigned_rows"]["filtered_short_site"] == 1


def test_fluxnet_temporal_daily_duplicate_is_a_single_group(tmp_path):
    root = tmp_path / "FLUXNET-CH4"
    root.mkdir()
    (root / "FLUXNET_CH4_2024.csv").write_text("SITE_ID,LOCATION_LAT,LOCATION_LONG,IGBP\nW,40,-90,WET\n")
    (root / "FLUXNET_T1_DD.csv").write_text(
        "Site,TIMESTAMP,FCH4_F_ANNOPTLM\n" +
        "".join(f"W,2020-01-0{day},{day}\n" for day in (4, 2, 5, 1, 3, 4))
    )
    _, manifest = prepare_manifest(_observation_config(tmp_path), ["FLUXNET"], "finetune")
    splits = manifest["products"]["fluxnet"]["splits"]
    assert [s["stats"]["valid_labels"] for s in map(splits.get, ("train", "validation", "testing"))] == [3, 2, 1]
    assert all(part["stats"]["sites"] == 1 for part in splits.values())
    assert all(item["exact_queries"] == item["nonchronological_sites"] == 0
               for item in manifest["split_intersections"].values())


def test_old_manifest_and_old_cache_are_rejected(tmp_path):
    old_manifest = tmp_path / "simulation.json"
    old_manifest.write_text('{"format_version":1}')
    with pytest.raises(ValueError, match="Unsupported split manifest"):
        _read_snapshot(old_manifest)
    metadata = {"weights_sha256": "old"}
    cache = tmp_path / "latents.pt"
    torch.save({"metadata": {**metadata, "gather_mode": "history"}, "rows": {}}, cache)
    with pytest.raises(ValueError, match="incompatible embedding cache"):
        data._collator({"embedding_mode": "cached", "cache_path": cache}, None, metadata)


def test_frozen_simulation_detects_member_and_identity_changes(simulation_config):
    ref, manifest = prepare_manifest(simulation_config, ["TEM", "MeMo"], "pretrain")
    path = Path(ref["path"])
    verify_simulation_members((ref, manifest))
    descriptor = manifest["products"]["memo_uptake"]["splits"]["train"]
    member = path.parent / descriptor["file"]
    contents = member.read_bytes()
    member.write_bytes(bytes([contents[0] ^ 1]) + contents[1:])
    with pytest.raises(ValueError, match="member content changed"):
        verify_simulation_members((ref, manifest))
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest identity changed"):
        _read_snapshot(path, ref)


def test_label_statistics_use_training_only_and_merge_product_moments():
    def grid(task, count, mean, std):
        return {"task": task, "bitmap": {}, "splits": {
            "train": {"stats": {"valid_labels": count, "distribution": {"mean": mean, "std": std}}},
            "validation": {"stats": {"valid_labels": 10, "distribution": {"mean": 900, "std": 50}}},
        }}

    manifest = {"products": {"tem_emission": grid("emission", 100, 20.0, 10.0),
                             "tem_uptake": grid("uptake", 2, -2.0, 1.0),
                             "memo_uptake": grid("uptake", 1, -8.0, 0.0)}}
    stats = training_label_statistics((None, manifest))
    assert stats["emission"] == {"count": 100, "mean": 20.0, "std": 10.0}
    assert stats["uptake"]["count"] == 3 and stats["uptake"]["mean"] == -4.0
    assert stats["uptake"]["std"] == pytest.approx(np.std([-3.0, -1.0, -8.0]))


def test_finetune_records_inherited_model_and_normalization_or_explicit_independent_run(tmp_path, monkeypatch, capsys):
    from hashlib import sha256
    import json

    class CachedEncoder(torch.nn.Module):
        latent_dim = 4
        recurrent = False
        provenance = {"weights_sha256": "frozen", "query_version": "test", "preprocessing_version": "test",
                      "sampling": {}, "drivers": {}, "model_config": {"latent_dim": 4}}

        def accept_cached(self, latent):
            return latent

    monkeypatch.setattr(training, "load_environmental_encoder", lambda *_args, **_kw: CachedEncoder())
    flux = tmp_path / "FLUXNET-CH4"
    flux.mkdir()
    (flux / "FLUXNET_CH4_2024.csv").write_text("SITE_ID,LOCATION_LAT,LOCATION_LONG,IGBP\nW,41,-90,WET\n")
    (flux / "FLUXNET_T1_DD.csv").write_text("Site,TIMESTAMP,FCH4_F_ANNOPTLM\n" +
        "".join(f"W,{year}-01-0{i},{i + year - 2000}\n" for year in (2020, 2021) for i in range(1, 7)))
    _chamber(tmp_path / "chamber_processed.csv",
             [("C", 42, year, i, -i - year + 2020) for year in (2020, 2021) for i in range(1, 7)])
    cache = tmp_path / "cache"
    settings = {"observations_dir": tmp_path, "split_manifest_dir": tmp_path / "splits",
                "embedding_mode": "cached", "cache_path": cache, "observation_date_range": ["2020-01-01", "2021-01-01"]}
    options = {"data": settings, "training": {"common": {"device": "cpu", "epochs": 1, "batch_size": 2,
                "cpu_threads": 2, "log_interval_steps": 2, "checkpoint_interval_steps": 1}}}
    with pytest.raises(ValueError, match="Finetune requires --checkpoint"):
        run_training(options, "finetune")
    sources = ["FLUXNET", "Chamber"]
    early = prepare_manifest(settings, sources, "finetune")
    later = {**settings, "observation_cohort": "later", "observation_date_range": ["2021-01-01", "2022-01-01"]}
    late = prepare_manifest(later, sources, "continual", history=[early])
    entries = [(row["query"], torch.ones(4)) for snapshot in (early, late)
               for parts, _ in loader_partitions([snapshot]) for segment in parts for row in segment]
    data.save_embedding_cache(cache, entries, CachedEncoder.provenance)
    parent = run_training(options, "finetune", from_scratch=True, output_dir=tmp_path / "first")["best_checkpoint"]
    inherited = run_training(options | {"data": later}, "finetune", checkpoint=parent, output_dir=tmp_path / "inherited")
    independent = run_training(options | {"data": {**later, "observation_cohort": None,
                               "split_manifest_dir": tmp_path / "independent_splits"}},
                               "finetune", from_scratch=True, output_dir=tmp_path / "independent")
    pre, new, scratch = [load_checkpoint(p)["effective_config"] for p in (parent, inherited["checkpoint"],
                                                                          independent["checkpoint"])]
    assert pre["label_normalization"] == new["label_normalization"] != scratch["label_normalization"]
    assert new["lineage"]["parent"]["sha256"] == sha256(Path(parent).read_bytes()).hexdigest()
    assert scratch["lineage"]["kind"] == "observation_from_scratch"
    terminal = capsys.readouterr().out
    assert '"event"' not in terminal and "\r" not in terminal and "Epoch 1/1" in terminal
    events = [json.loads(line) for line in (tmp_path / "first" / "metrics.jsonl").read_text().splitlines()]
    assert {row["event"] for row in events} == {"startup", "optimizer_progress", "epoch"}


def test_embedding_cache_resumes_after_committed_chunks(tmp_path, monkeypatch):
    class Encoder(torch.nn.Module):
        registry = DriverRegistry()
        provenance = {"weights_sha256": "test", "query_version": "test", "preprocessing_version": "test",
                      "sampling": {}, "drivers": {}, "model_config": {"latent_dim": 2}}

        def make_gatherer(self):
            return SimpleNamespace(registry=self.registry, sources={})

        def forward(self, values):
            seen.extend(values[:, 0].tolist())
            return values

    seen = []
    encoder = Encoder()
    rows = [{"query": QuerySpec(i, 10, "2020-01-01", "2020-01-02"), "product": "tem_emission"} for i in range(8)]
    config = {"cache_path": tmp_path / "cache", "cache_dtype": "float16", "cache_chunk_rows": 2}
    partitions = [([rows], {"split": "train"})]
    monkeypatch.setattr(data.MoECollator, "gather_context", lambda _, row: row["query"])
    monkeypatch.setattr(EnvironmentalCollator, "collate_contexts",
                        lambda _, queries: torch.tensor([[q.lat, q.lon] for q in queries], dtype=torch.float32))
    write = EmbeddingCache.write

    def interrupt(cache, entries):
        write(cache, entries)
        if len(seen) == 4:
            raise InterruptedError("stop after SQLite commit and before cursor publication")

    monkeypatch.setattr(EmbeddingCache, "write", interrupt)
    with pytest.raises(InterruptedError):
        build_embedding_cache(config, partitions, encoder, torch.device("cpu"), batch_size=2)
    monkeypatch.setattr(EmbeddingCache, "write", write)
    result = build_embedding_cache(config, partitions, encoder, torch.device("cpu"), batch_size=2)
    assert result["splits"]["train"]["batches"] == 4
    assert seen == list(range(8))
    cache = EmbeddingCache(config, encoder.provenance)
    try:
        expected = torch.tensor([[i, 10] for i in range(8)], dtype=torch.float32)
        torch.testing.assert_close(torch.stack(cache.read(rows)), expected, atol=0, rtol=0)
    finally:
        cache.close()


@pytest.mark.parametrize("damage", ["missing", "invalid_sqlite", "valid_size_payload", "invalid_key", "rollback"])
def test_cache_verifies_completed_cursors_and_repairs_only_affected_year(tmp_path, monkeypatch, damage):
    import sqlite3
    from contextlib import closing

    class Encoder(torch.nn.Module):
        registry = DriverRegistry()
        provenance = {"weights_sha256": "test", "query_version": "test", "preprocessing_version": "test",
                      "sampling": {}, "drivers": {}, "model_config": {"latent_dim": 2}}

        def make_gatherer(self):
            return SimpleNamespace(registry=self.registry, sources={})

        def forward(self, batch):
            seen.extend(batch[:, 0].tolist())
            return batch

    seen = []
    encoder = Encoder()
    rows = [{"query": QuerySpec(i, 10, f"{year}-01-01", f"{year}-01-02"), "product": "tem_emission"}
            for year, indices in ((2020, (0, 1, 2)), (2021, (10, 11))) for i in indices]
    rows.append(rows[0])
    config = {"cache_path": tmp_path / "cache", "cache_dtype": "float16", "cache_chunk_rows": 2}
    partitions = [([rows], {"split": "train"})]
    monkeypatch.setattr(data.MoECollator, "gather_context", lambda _, row: row["query"] if row["query"].lat != 2 else None)
    monkeypatch.setattr(EnvironmentalCollator, "collate_contexts",
                        lambda _, queries: torch.tensor([[q.lat, q.lon] for q in queries], dtype=torch.float32))

    def build(active):
        return build_embedding_cache(config, active, encoder, torch.device("cpu"), batch_size=2)

    shard = config["cache_path"] / "2020.sqlite3"
    if damage == "rollback":
        build([([rows[:2]], {"split": "train"})])
        backup = shard.read_bytes()
    result = build(partitions)
    assert result["shards"][2020]["keys"] == 3 and result["shards"][2020]["absent"] == 1
    assert result["shards"][2021]["embeddings"] == 2
    healthy = (config["cache_path"] / "2021.sqlite3").read_bytes()
    if damage == "missing":
        shard.unlink()
    elif damage == "invalid_sqlite":
        shard.write_bytes(b"invalid database")
    elif damage == "rollback":
        shard.write_bytes(backup)
    else:
        with closing(sqlite3.connect(shard)) as db, db:
            db.execute("UPDATE embeddings SET latent = zeroblob(4) WHERE latent IS NOT NULL" if damage == "valid_size_payload"
                       else "UPDATE embeddings SET query = zeroblob(length(query)) WHERE latent IS NULL")
    seen.clear()
    repaired = build(partitions)
    assert repaired["recovered_years"] == [2020]
    assert repaired["splits"]["train"]["scanned"] == len(rows)
    assert seen == [0, 1] and repaired["shards"] == result["shards"]
    assert (config["cache_path"] / "2021.sqlite3").read_bytes() == healthy
    with closing(EmbeddingCache(config, encoder.provenance)) as cache:
        read = cache.read(rows)
        assert read[2] is None
        assert torch.equal(read[-1], torch.tensor([0., 10.]))
    seen.clear()
    assert build(partitions)["recovered_years"] == []
    assert seen == []


@pytest.mark.parametrize("interruption_split", ["train", "validation"])
def test_pretraining_resumes_an_incomplete_data_pass(tmp_path, monkeypatch, interruption_split, simulation_config):
    class FrozenEncoder(torch.nn.Module):
        provenance = {}

        def accept_cached(self, latent):
            return latent

    snapshot = prepare_manifest(simulation_config, ["TEM", "MeMo"], "pretrain")
    partitions = loader_partitions([snapshot], ["memo_uptake"])
    seen = []
    entries = []
    for segments, _ in partitions:
        segment = segments[0]
        for index in range(len(segment)):
            query = segment[index]["query"]
            entries.append((query, torch.ones(4)))
        segment.close()
    metadata = {"weights_sha256": "test", "query_version": "test", "preprocessing_version": "test",
                "sampling": {}, "drivers": {}, "model_config": {"latent_dim": 4}}
    cache = data.save_embedding_cache(tmp_path / "cache", entries, metadata, simulation=True)
    collate = data._collator({"embedding_mode": "cached", "cache_path": cache}, None, metadata)

    def track(samples):
        seen.extend(data.cache_query_key(row["query"]) for row in samples)
        return collate(samples)

    monkeypatch.setattr(training, "_collator", lambda *_: track)
    options = {"training_seed": 9, "epochs": 1, "batch_size": 2, "learning_rate": 0.001, "num_workers": 0,
               "checkpoint_interval_steps": 1, "anchor_count": 2, "pin_memory": False, "growth": {"mode": "fixed"}}
    encoder, criterion = FrozenEncoder(), MoELoss(sample_equal=True)
    loaders = training._stage_loaders({}, partitions, options, encoder, None, simulation=True)
    save = training.save_checkpoint

    def interrupt(*args, **kwargs):
        save(*args, **kwargs)
        scan = kwargs["progress"].get("data_scan")
        if scan and scan["split"] == interruption_split:
            raise InterruptedError("stop after a persisted batch")

    monkeypatch.setattr(training, "save_checkpoint", interrupt)
    model = ContinualMethaneMoE(latent_dim=4, initial_num_experts=2, expert_hidden_dims=[4],
                                shared_hidden_dims=[4], dropout=0.2)
    reference = deepcopy(model)
    output = tmp_path / "run"
    with pytest.raises(InterruptedError):
        training._fit(model, encoder, criterion, loaders, None, {}, options, "pretrain", None, None,
                      torch.device("cpu"), None, output, [], {})
    checkpoint = load_checkpoint(output / "last.pt")
    assert checkpoint["progress"]["data_scan"]["batches"] == 1
    monkeypatch.setattr(training, "save_checkpoint", save)
    train_history = []
    resumed = restore_model(checkpoint)
    try:
        training._fit(resumed, encoder, criterion, loaders, None, {}, options, "pretrain",
                      checkpoint, None, torch.device("cpu"), None, output, train_history, {})
        assert len(seen) == len(set(seen)) == 20
        training._fit(reference, encoder, criterion, loaders, None, {}, options, "pretrain", None, None,
                      torch.device("cpu"), None, tmp_path / "reference", [], {})
        actual = resumed.state_dict()
        for name, value in reference.state_dict().items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(actual[name], value)
            else:
                assert actual[name] == value
    finally:
        for loader in loaders:
            loader.dataset.close()
        collate.cache.close()
    assert train_history[-1]["train"]["samples"] == 16
    assert train_history[-1]["validation"]["samples"] == 4


@pytest.mark.parametrize(("product", "raw_lat", "raw_lon", "value"), [
    ("tem_emission", 40.0, -100.0, 4166.9),
    ("tem_uptake", 40.5, -107.5, -0.39024143397705635),
])
def test_real_tem_query_centers_match_native_labels_and_era5(product, raw_lat, raw_lon, value):
    data_dir = Path("data/methane_data/simulations")
    native = data_dir / data.ADAPTERS[product]["path"].format(year=1980)
    if not native.is_file() or not Path("ERA5_daily/processed/daily_ERA5_TAIR_1980.nc").is_file():
        pytest.skip("Local TEM and ERA5 files are required for the real coordinate regression.")
    inputs = data.product_inputs({"simulation_dir": data_dir}, [product])[product]
    grid = data.GridProduct(product, Path(inputs["path"]), inputs["options"], data._date_range(inputs["date_range"]))
    y, x = int(np.flatnonzero(grid.raw_lat == raw_lat)[0]), int(np.flatnonzero(grid.raw_lon == raw_lon)[0])
    t = next(i for i, (date, _, _) in enumerate(grid.dates) if date == datetime(1980, 7, 1))
    _, year, time_indices = grid.dates[t]
    with Dataset(grid.files[year]) as file:
        variable = file[grid.options["variable"]]
        raw = variable[y, x, *time_indices] if product == "tem_emission" else variable[*time_indices, x, y]
        saved = grid.sample(t, y * len(grid.lon) + x, variable)
        assert saved["target"] == raw == value
    query = saved["query"]
    assert (query.lat, query.lon, query.delta_lat, query.delta_lon) == (raw_lat + .25, raw_lon + .25, .5, .5)
    assert (float(grid.lat[grid.physical_lat].min()), float(grid.lat[grid.physical_lat].max())) == (
        -89.75 if product == "tem_emission" else -89.25, 89.75)
    assert (float(grid.lon.min()), float(grid.lon.max())) == (-179.75, 179.75)
    source = load_config("encoding/configs/environmental_jepa.yaml")["registry"]["sources"][0]
    registry = DriverRegistry.from_dict({"sources": [source]})
    sources = build_data_sources(registry)
    try:
        context = MultiResolutionGatherer(registry, sources, {"history_days": 2}).gather(query)
        pairs = np.unique(context.blocks[0].metadata[:, :2], axis=0)
        assert len(pairs) == 9
        assert np.array_equal(np.unique(pairs[:, 0]), [raw_lat, raw_lat + .25, raw_lat + .5])
        assert np.array_equal(np.unique(pairs[:, 1]), [raw_lon, raw_lon + .25, raw_lon + .5])
    finally:
        for source in sources.values():
            source.close()


def test_feature_provider_fixes_definition_normalization_and_dimension():
    raw = load_feature_provider({"kind": "raw"})
    assert raw.latent_dim == 103
    assert raw.provenance["input_dimension"] == 103
    assert len(raw.provenance["feature_definition"]["columns"]) == 103
    torch.testing.assert_close(raw(torch.ones(2, 103)), torch.ones(2, 103))
    with pytest.raises(ValueError, match="Cached features must have shape"):
        raw.accept_cached(torch.ones(2, 64))
    custom = {"kind": "custom", "input_dimension": 17, "definition": {"name": "fixed-v1"},
              "normalization": {"kind": "identity"}, "preprocessing_sha256": "test"}
    fixed = load_feature_provider(custom)
    torch.testing.assert_close(fixed.accept_cached(torch.ones(2, 17)), torch.ones(2, 17))
    assert fixed.provenance["feature_sha256"] != raw.provenance["feature_sha256"]
    with pytest.raises(ValueError, match="Feature provider"):
        load_feature_provider({**custom, "normalization": {"kind": "standardized"}},
                              expected_provenance=fixed.provenance)


def test_existing_raw_feature_cache_requires_matching_baseline_manifest():
    from baseline.manifests import load_manifest, partitions
    from moe.cache import ProductFeatureCache

    path = next(Path("baseline/runs/features-v1/raw/chamber").glob("*/metadata.json"), None)
    if path is None:
        pytest.skip("Existing Chamber Raw Feature Cache is required")
    provider = load_feature_provider({"kind": "raw"})
    config = {"baseline_manifest_dir": "baseline/runs/manifests-v1", "cache_paths": {"chamber": str(path.parent)},
              "cache_dtype": "float16", "cache_export": {"precision": "fp32"}}
    cache = ProductFeatureCache(config, provider)
    try:
        manifest = load_manifest(config["baseline_manifest_dir"], "chamber", verify_sources=False)
        split = partitions(config["baseline_manifest_dir"], manifest, "chamber")[0]
        cache.validate_partition(split[1])
        rows = cache.read(split[0][0][:2])
        assert len(rows) == 2 and all(row.shape == (103,) and torch.isfinite(row).all() for row in rows)
        with pytest.raises(ValueError, match="matching baseline"):
            cache.validate_partition({"manifests": [{"sha256": "other"}]})
    finally:
        cache.close()


def test_baseline_manifest_adapter_uses_its_own_training_normalization():
    if not Path("baseline/runs/manifests-v1/baseline-temporal-v1.json").is_file():
        pytest.skip("Fixed Task 6B baseline manifest is required")
    settings = {"baseline_manifest_dir": "baseline/runs/manifests-v1"}
    active, history, replay, checks = stage_manifests(
        settings, ["FLUXNET", "Chamber"], "finetune", None, resume=False, replay_sources=[])
    assert not history and not replay
    assert checks["baseline_manifest_sha256"] == active[0]["sha256"]
    partitions = loader_partitions([active], ["fluxnet", "chamber"])
    assert [sum(map(len, segments)) for segments, _ in partitions] == [28267, 9229]
    assert all(part[1]["manifests"] == [active[0]] for part in partitions)
    scales = training_label_statistics(active, ["fluxnet", "chamber"])
    for product in ("fluxnet", "chamber"):
        row = active[1]["products"][product]
        assert scales[row["task"]]["count"] == row["training_normalization"]["count"]
        assert scales[row["task"]]["mean"] == row["training_normalization"]["mean"]
    inherited = {"active_manifest": active[0], "historical_manifests": []}
    resumed, past, _, _ = stage_manifests(settings, ["FLUXNET", "Chamber"], "finetune", inherited,
                                          resume=True, replay_sources=[])
    assert resumed[0] == active[0] and not past


def test_feature_cache_rejects_different_provider_provenance(tmp_path):
    from contextlib import closing
    import json

    raw = load_feature_provider({"kind": "raw"})
    query = QuerySpec(40, -90, "2020-01-01", "2020-01-02")
    path = data.save_embedding_cache(tmp_path / "cache", [(query, torch.ones(103))], raw.provenance)
    stored = json.loads((path / "metadata.json").read_text())
    assert stored["feature_sha256"] == raw.provenance["feature_sha256"]
    with closing(EmbeddingCache({"cache_path": path}, raw.provenance)) as cache:
        torch.testing.assert_close(cache.read([{"query": query, "product": "chamber"}])[0], torch.ones(103))
    changed = load_feature_provider({"kind": "custom", "input_dimension": 103,
                                     "definition": {"name": "different"},
                                     "normalization": {"kind": "identity"},
                                     "preprocessing_sha256": "different"})
    with pytest.raises(ValueError, match="Embedding cache version differs"):
        EmbeddingCache({"cache_path": path}, changed.provenance)
