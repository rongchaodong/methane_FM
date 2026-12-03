"""Verify fixed membership, model updates, cache isolation, and pooled methane metrics."""

from contextlib import closing
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from baseline.features import RawDrivers, feature_source
from baseline.manifests import (_daily_selection, _source_mask, digest, load_manifest, partitions)
from baseline.physics import (_verified_drivers, masked_physics_errors, mean_physics_error, physics_targets,
                              standardize_physics)
from baseline.raw_ablation import (RawAutoencoder, _reconstruction_epoch, fit_raw_autoencoder, group_mse, parameter_matched_mlp,
                                   reconstruction_directory)
from baseline.train import RegressionMetrics, RegressionRun, fit, make_loader, test as evaluate_best
from encoding.gather import GatheredSequence
from encoding.model import weights_fingerprint
from encoding.specs import QuerySpec
from encoding.tests.test_autoencoder import block, fixture_environment
from encoding.training import load_config
from moe.cache import EmbeddingCache
from moe.compare import _membership_audit, main as compare_main
from moe.data import SPLITS, ShardBatchSampler
from moe.simulation import open_grid
from moe.splits import _label_key


DIRECTORY = Path("baseline/runs/manifests-v1")
SOURCE = Path("moe/runs/splits-v3")


def test_raw_pooling_population_std_category_fractions_and_annual_visibility():
    registry = fixture_environment()
    anchor = datetime(2000, 1, 1)
    query = QuerySpec(40, -92, anchor, anchor + timedelta(days=2), .5, .5)
    dates = [anchor + timedelta(days=offset) for offset in (-90, -8, -7, -1, 0, 0, 0, 1, 2)]
    dynamic = block("day", ("weather",), [[value] for value in (1, 5, 2, 4, 3, 7, np.nan, 9, 999)], dates,
                    [date + timedelta(days=1) for date in dates], [[40, -92]] * len(dates))
    land = block("land", ("soil", "class"), [[2, 0], [6, 2], [np.nan, 2]],
                 [anchor] * 3, [anchor] * 3, [[40, -92]] * 3, static=True)
    gases = [block("annual", ("gas",), [[value]], [datetime(year, 1, 1)], [datetime(year + 1, 1, 1)], [[0, 0]],
                   resolution=(180, 360)) for year, value in ((1997, 100), (1998, 200), (1999, 300), (2000, 999))]
    raw = RawDrivers(registry, {})
    result = raw.extract([GatheredSequence(query, anchor - timedelta(days=90), [dynamic, land, *gases])])[0]
    by_names = dict(zip(raw.names, result.tolist()))
    for name, value in {
        "weather.current.mean": 7, "weather.current.std": 2,
        "weather.history_1_7.mean": 3, "weather.history_1_7.std": 1,
        "weather.history_8_90.mean": 3, "weather.history_8_90.std": 2,
        "soil.spatial_mean": 2, "class.fraction_category_0": 1/3,
        "class.fraction_category_1": 0, "class.fraction_category_2": 2/3,
        "gas.first_visible": 200, "gas.last_visible": 300,
        "season_sin": 0, "season_cos": 1, "year_minus_2000_over_100": 0}.items():
        assert by_names[name] == pytest.approx(value)


def test_full_metrics_globally_pooled_and_invariant_to_eval_batch_size():
    target = torch.tensor([-6., -1., 0., 9., 10.], dtype=torch.float64)
    prediction = torch.tensor([-1., -2., -1., 3., 4.])
    normal = {"mean": 2.5, "std": 3}
    error = prediction.numpy() * 3 + 2.5 - target.numpy()
    expected = {"loss": np.mean(error**2) / 9, "rmse": np.mean(error**2)**.5,
                "mae": np.mean(abs(error)), "mean_bias": np.mean(error),
                "r2": 1 - np.sum(error**2) / np.sum((target.numpy() - target.numpy().mean())**2), "samples": 5}
    for sizes in (1, 2, 4, 4096):
        metrics = RegressionMetrics(torch.device("cpu"), normal)
        for p, t in zip(prediction.split(sizes), target.split(sizes)):
            metrics.update(p, t)
        assert metrics.report() == pytest.approx(expected)


def test_raw_autoencoder_uses_linear_embeddings_and_equal_group_weights():
    model = RawAutoencoder()
    inputs = torch.randn(4, 103)
    predicted, latent = model(inputs)
    assert predicted.shape == inputs.shape and latent.shape == (4, 64)
    assert isinstance(model.encoder[-1], torch.nn.Linear)
    targets = torch.zeros_like(inputs)
    errors = targets.clone()
    errors[:, 37:90] = 1
    assert group_mse(errors, targets).mean().item() == pytest.approx(0.2)
    errors.zero_()
    errors[:, 90:94] = 1
    assert group_mse(errors, targets).mean().item() == pytest.approx(0.2)


def test_physics_targets_formulas_and_independent_validity():
    drivers = np.tile([132.5, 200, 500, 300, .25], (12, 1))
    drivers[:7, -1] = [0, .25, .49, .5, .501, -.001, -.0011]
    drivers[10, 0] = 265
    drivers[11, -1] = np.inf
    present = np.ones_like(drivers, dtype=bool)
    present[7, 2] = present[8, 1] = present[9, -1] = False
    targets, valid, flags = physics_targets(drivers, present)
    b = 15.9 * .2 + 2.91
    expected_diffusion = .5 ** (4 / 3) * .5 ** (1.5 + 3 / b)
    assert targets[1] == pytest.approx([.5, .25, .5, .313, expected_diffusion])
    np.testing.assert_allclose(targets[:4, 2], [0, .5, .98, 1])
    assert np.all(np.diff(targets[:4, 4]) < 0) and targets[3, 4] == 0
    np.testing.assert_array_equal(targets[5], targets[0])
    assert flags["sm_negative_noise_clipped"].nonzero()[0].tolist() == [5]
    assert flags["sm_below_negative_tolerance"].nonzero()[0].tolist() == [6]
    assert flags["sm_above_porosity"].nonzero()[0].tolist() == [4]
    assert valid[4:].tolist() == [
        [True, False, False, True, False], [True] * 5, [True, False, False, True, False],
        [True, True, True, False, True], [True, True, True, False, False],
        [True, False, False, True, False], [False, False, False, True, False],
        [True, False, False, True, False],
    ]
    assert np.isfinite(targets).all() and np.all(targets[~valid] == 0)


def test_physics_normalization_mean_fill_and_equal_target_loss():
    values = np.array([[.5, .3, 1], [.6, np.nan, 0]])
    valid = np.isfinite(values)
    normalization = {"mean": [.4, .2, 0], "std": [.1, .05, 1], "count": [4, 2, 0]}
    scaled, used = standardize_physics(values, valid, normalization)
    torch.testing.assert_close(scaled, torch.tensor([[1., 2., 0.], [2., 0., 0.]]))
    assert used.tolist() == [[True, True, False], [True, False, False]]
    predictions = torch.zeros_like(scaled, requires_grad=True)
    errors, counts = masked_physics_errors(predictions, scaled.masked_fill(~used, torch.nan), used)
    assert counts.tolist() == [2, 1, 0]
    loss = mean_physics_error(errors, counts)
    assert loss.item() == pytest.approx(((1 + 4) / 2 + 4) / 2)
    loss.backward()
    torch.testing.assert_close(predictions.grad, torch.tensor([[-.5, -2., 0.], [-1., 0., 0.]]))


def test_physics_cache_zero_uses_gather_validity(monkeypatch):
    means = np.array([115., 230., 440., 280., .25])
    scales = np.array([30., 100., 180., 120., .15])
    gathered = np.stack((means, np.full(5, np.nan)))
    monkeypatch.setattr("baseline.physics._gathered_means", lambda *_: gathered)
    cached = np.zeros((2, 5), dtype=np.float32)
    inverted, present, _ = _verified_drivers(None, ["present", "absent"], cached, means, scales, np.float16)
    np.testing.assert_array_equal(inverted[0], inverted[1])
    assert present.tolist() == [[True] * 5, [False] * 5]
    _, valid, _ = physics_targets(inverted, present)
    assert valid.tolist() == present.tolist()
    cached[0, 0] = 1
    with pytest.raises(ValueError, match="Raw cache and Gather disagree for Bd"):
        _verified_drivers(None, ["present", "absent"], cached, means, scales, np.float16)


def test_physics_empty_batch_uses_only_reconstruction():
    model = RawAutoencoder(physics=True)
    optimizer = torch.optim.AdamW(model.parameters())
    inputs, targets = torch.randn(4, 103), torch.randn(4, 5)
    device = torch.device("cpu")
    norms = []
    paired = _reconstruction_epoch(model, [(inputs, targets, torch.ones_like(targets, dtype=torch.bool))], device,
                                   len(inputs), optimizer, gradient_log=norms.append)
    assert isinstance(model.physics_head, torch.nn.Linear)
    assert paired["weighted_loss"] == .5 * (paired["reconstruction_loss"] + paired["physics_loss"])
    assert min(norms[0][name] for name in ("reconstruction_gradient_norm", "physics_gradient_norm")) > 0
    head = weights_fingerprint(model.physics_head.state_dict())
    encoder = weights_fingerprint(model.encoder.state_dict())
    empty = _reconstruction_epoch(model, [(inputs, targets, torch.zeros_like(targets, dtype=torch.bool))], device,
                                   len(inputs), optimizer)
    assert empty["weighted_loss"] == empty["reconstruction_loss"] and empty["physics_loss"] is None
    assert empty["batches_without_physics"] == 1
    assert head == weights_fingerprint(model.physics_head.state_dict())
    assert encoder != weights_fingerprint(model.encoder.state_dict())


def test_parameter_matched_dense_model_uses_raw_features_and_moe_budget():
    options = load_config("moe/configs/moe.yaml")["moe"]
    model, match = parameter_matched_mlp(options)
    inputs = torch.randn(7, 103, requires_grad=True)
    output = model(inputs)
    output.square().mean().backward()
    assert output.shape == (7,)
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert sum(parameter.numel() for parameter in model.parameters()) == match["trainable_parameters"]
    assert abs(match["relative_parameter_difference"]) < .005


def test_architecture_comparison_checks_observation_members_and_scope():
    baseline = load_config("baseline/configs/temporal.yaml")
    moe = load_config("moe/configs/moe.yaml")
    audit = _membership_audit(baseline, moe, "chamber")
    assert audit["counts"] == {"train": 4313, "validation": 1247, "testing": 1276}
    assert audit["task"] == "uptake" and audit["label_normalization"]["count"] == 4313
    with pytest.raises(SystemExit):
        compare_main(["--model", "raw_mlp", "--comparison-scope", "cross_product", "--epochs", "1"])


def test_real_raw_ablation_uses_fit_roles_and_frozen_encoder(real_manifest, tmp_path, monkeypatch):
    config = load_config("baseline/configs/temporal.yaml")
    if not list(Path(config["cache_dir"]).glob("raw/chamber/*/metadata.json")):
        pytest.skip("Chamber raw feature cache is required for the raw ablation integration test")
    config["output_dir"] = str(tmp_path)
    config["training"].update(device="cpu", mixed_precision="fp32", max_epochs=1)
    splits = real_manifest["products"]["chamber"]["splits"]
    seen = []
    read = EmbeddingCache.read

    def track_read(cache, members):
        assert not cache.writable and all(set(member) == {"product", "query"} for member in members)
        seen.append([member["query"] for member in members])
        return read(cache, members)

    with monkeypatch.context() as patch:
        patch.setattr(EmbeddingCache, "read", track_read)
        report = fit_raw_autoencoder(config, "chamber", epochs=2)
    assert seen == [[QuerySpec(*row["query"]) for row in splits[role]["members"]] for role in ("train", "validation")]
    assert len(report["embedding"]["covariance_spectrum"]) == 64
    assert report["embedding"]["vectors"] == splits["validation"]["stats"]["valid_labels"]
    destination = reconstruction_directory(config, "chamber", 42)
    saved = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
    assert set(saved) == {"encoder", "identity", "selected_best"}
    epochs = [json.loads(line) for line in (destination / "metrics.jsonl").read_text().splitlines()][1:]
    assert saved["selected_best"]["epoch"] == min(epochs, key=lambda row: row["validation"]["loss"])["epoch"]

    for experiment, trainable in (("raw_autoencoder", 2113), ("raw_deep_mlp", 23681)):
        run = RegressionRun(config, experiment, "chamber")
        assert run.parameters == {"trainable_parameters": trainable, "total_parameters": 23681}
        before = {name: parameter.detach().clone() for name, parameter in run.model.named_parameters()}
        fit(run)
        assert all(not torch.equal(before[name], parameter) for name, parameter in run.model.named_parameters())
        result = evaluate_best(run)
        assert result["testing"]["samples"] == splits["testing"]["stats"]["valid_labels"]
        if run.feature is not None:
            assert not run.feature.training and all(not p.requires_grad for p in run.feature.parameters())
            assert weights_fingerprint(run.feature.state_dict()) == saved["selected_best"]["weights_sha256"]


@pytest.mark.parametrize("size", [1, 4, 512, 4096])
def test_sampler_no_omission_on_mid_epoch_resume(size):
    lengths = [1026, 2353, 9, 1843]
    sampler = ShardBatchSampler(lengths, size, shuffle=True, seed=299)
    original = list(sampler)
    assert sorted(i for batch in original for i in batch) == list(range(sum(lengths)))
    offset = len(original) // 2
    sampler.set_progress(299, offset)
    assert list(sampler) == original[offset:]
    sampler.set_progress(700)
    assert sorted(i for batch in sampler for i in batch) == list(range(sum(lengths)))


def test_worker_prefetch_keeps_members_and_batch_cursor():
    start = datetime(2000, 1, 1)
    rows = [{"site_id": "same", "query": QuerySpec(40, -90, start + timedelta(days=i),
                                                  start + timedelta(days=i + 1)), "target": i} for i in range(1103)]
    part = [rows], {}

    def collate(batch):
        return [row["target"] for row in batch]

    whole = list(make_loader(part, collate, 512, 0, 17, shuffle=True))
    resumed = list(make_loader(part, collate, 512, 4, 17, shuffle=True, offset=1))
    assert sorted(value for batch in whole for value in batch) == list(range(len(rows)))
    assert resumed == whole[1:]


@pytest.fixture(scope="module")
def real_manifest():
    if not (DIRECTORY / "baseline-temporal-v1.json").is_file():
        pytest.skip("Prepare the Task 6B native manifests to run real-label regression checks")
    return load_manifest(DIRECTORY)


def test_real_daily_sampling_and_all_native_simulation_members(real_manifest):
    original = json.loads((SOURCE / "simulation.json").read_text())
    demo = json.loads((DIRECTORY / "tem_daily_spatial_v1.json").read_text())
    sample = demo["selected"]
    flats = np.array([row[2] for row in sample], dtype=np.int64)
    assert len(flats) == len(set(flats)) == demo["selected_grid_count"]
    assert demo["selected_grid_count"] == round(.1 * demo["candidate_grid_count"])
    assert real_manifest["products"]["tem_emission"]["spatial_sampling"]["content_sha256"] == digest(demo)
    for name, source in original["products"].items():
        current = real_manifest["products"][name]
        grid = open_grid(name, original["settings"]["inputs"][name])
        before = SOURCE / "indices" / source["bitmap"]["file"]
        after = DIRECTORY / "indices" / current["bitmap"]["file"]
        source_tiles = {}
        for role in source["splits"].values():
            for shard in role["shards"]:
                source_tiles.setdefault(tuple(shard["tile"]), []).append(shard)
        by_role = {role: {tuple(shard["tile"]): shard for shard in part["shards"]} for role, part in current["splits"].items()}
        with before.open("rb") as base, after.open("rb") as chosen:
            if name == "tem_emission":
                candidate, keep = _daily_selection(grid, base, source, demo["spatial_sampling_seed"], .1)
                assert candidate.sum() == demo["candidate_grid_count"]
                np.testing.assert_array_equal(np.flatnonzero(keep), flats)
                for y, x, index, lat, lon in sample:
                    assert index == y * len(grid.lon) + x
                    assert lat == grid.raw_lat[y] + .25 and lon == grid.raw_lon[x] + .25
            for tile, shards in source_tiles.items():
                periods, first, native = _source_mask(base, grid, tile, shards)
                if name == "tem_emission":
                    native &= keep[first:first + native.shape[1]]
                for role, part in current["splits"].items():
                    expected = native & np.isin(grid.period_years[periods], part["years"])[:, None]
                    if tile in by_role[role]:
                        _, _, actual = _source_mask(chosen, grid, tile, [by_role[role][tile]])
                        np.testing.assert_array_equal(actual, expected)
                    else:
                        assert not expected.any()
        assert current["training_normalization"]["count"] == current["splits"]["train"]["stats"]["valid_labels"]
    for role in SPLITS:
        assert real_manifest["products"]["tem_emission"]["splits"][role]["stats"]["grids"] == len(flats)


def test_observation_rows_and_roles_are_exact(real_manifest):
    original = json.loads((SOURCE / "initial_observation.json").read_text())
    for product in ("chamber", "fluxnet"):
        roles = real_manifest["products"][product]["splits"]
        keys = []
        for role, part in roles.items():
            rows = part["members"]
            assert rows == original["products"][product]["splits"][role]["members"]
            keys.append({_label_key(product, row) for row in rows})
        assert not any(first & second for i, first in enumerate(keys) for second in keys[i+1:])


def smoke_config(tmp_path):
    root = tmp_path / "smoke"
    config = load_config("baseline/configs/temporal_smoke.yaml")
    config.update(output_dir=str(root / "runs"), cache_dir=str(root / "features"), random_encoder_dir=str(root / "random"))
    config["training"].update(device="cpu", mixed_precision="fp32", pin_memory=False, max_epochs=2, cpu_threads=1)
    return config


def test_real_historical_jepa_compatibility_and_raw_width(real_manifest, tmp_path):
    config = smoke_config(tmp_path)
    raw = feature_source(config, "raw", 42)
    assert len(raw.names) == 103
    assert all(driver in " ".join(raw.names) for driver in raw.registry.drivers)
    frozen = feature_source(config, "jepa", 42)
    origin = frozen.provenance["definition"]
    assert origin["kind"] == "historical_jepa" and origin["epoch"] == 2
    assert origin["global_validation_loss"] == pytest.approx(.329796, abs=1e-6)
    assert frozen.registry.sources["land_05"].center_offset == (.25, .25)
    incompatible = load_config(config["environment_config"])
    incompatible["registry"]["sources"][0]["drivers"]["TAIR"]["normalization"][0] += 1
    changed_config = tmp_path / "incompatible_environment.json"
    changed_config.write_text(json.dumps(incompatible))
    config["environment_config"] = str(changed_config)
    with pytest.raises(ValueError, match="incompatible"):
        feature_source(config, "jepa", 42)


def test_real_frozen_cache_recovery_online_accuracy_and_resume(real_manifest, tmp_path):
    config = smoke_config(tmp_path)
    run = RegressionRun(config, "random", "tem_uptake")
    data = run.parts["train"][0][0]
    beginning = weights_fingerprint(run.feature.state_dict())
    with closing(run.collator()) as collator, torch.inference_mode():
        online = run.feature(collator(data)["inputs"])
    report = run.cache(("train", "validation", "testing"))
    assert report["splits"]["train"]["scanned"] == len(data)
    with closing(EmbeddingCache(run.cache_config, run.feature.provenance)) as cache:
        stored = torch.stack(cache.read(data))
    torch.testing.assert_close(online.half().float(), stored, atol=.001, rtol=.001)
    with torch.inference_mode():
        torch.testing.assert_close(run.model(online), run.model(stored), atol=.001, rtol=.001)
    cache_path = Path(report["cache_path"])
    shard = next(cache_path.glob("*.sqlite3"))
    year = int(shard.stem)
    shard.unlink()
    repaired = run.cache(("train", "validation", "testing"))
    assert year in repaired["recovered_years"]
    identity = {**run.cache_config["feature_identity"], "manifest_sha256": "wrong"}
    with pytest.raises(ValueError, match="feature_identity"):
        EmbeddingCache({**run.cache_config, "feature_identity": identity}, run.feature.provenance)
    config["frozen"]["features"] = "cached"
    run = RegressionRun(config, "random", "tem_uptake")
    fit(run, stop_after_steps=1)
    fit(run, resume=True)
    result = evaluate_best(run)
    assert result["testing"]["samples"] == run.counts["testing"]
    assert weights_fingerprint(run.feature.state_dict()) == beginning
    assert not run.feature.train(True).training and not any(p.requires_grad for p in run.feature.parameters())
    best = torch.load(run.destination / "best.pt", map_location="cpu", weights_only=True)
    assert best["epoch"] == result["selected_best"]["epoch"]
    assert set(best["model"]) == set(run.model.state_dict())


def test_real_end_to_end_core_updates_and_monthly_shards(real_manifest, tmp_path):
    run = RegressionRun(smoke_config(tmp_path), "end_to_end", "memo_uptake")
    encoder = run.model.encoder
    modules = [encoder.spatial.attention, encoder.gru, encoder.temporal_attention, encoder.temporal_query, run.model.head]
    before = [weights_fingerprint(module.state_dict()) for module in modules]
    with closing(run.collator()) as collator:
        loader = run.loader("train", collator, size=4)
        optimizer = torch.optim.AdamW(run.model.parameters(), lr=.001)
        metrics = RegressionMetrics(run.device, run.stats)
        run.epoch(loader, metrics, optimizer=optimizer)
    assert metrics.count == run.counts["train"]
    assert all(weights_fingerprint(module.state_dict()) != state for module, state in zip(modules, before))
    with pytest.raises(ValueError, match="no embedding cache"):
        run.cache(("train",))

    segment = partitions(DIRECTORY, real_manifest, "memo_uptake", ("validation",))[0][0][0]
    panel = segment.cache_batch([0, 1, 2])
    assert len({row["query"].lat for row in panel}) == 1 and len({row["query"].lon for row in panel}) == 1
    periods = [row["query"].start_time for row in panel]
    assert periods == sorted(periods) and all(row["query"].end_time > row["query"].start_time for row in panel)
    segment.close()
