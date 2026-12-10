import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from encoding.environment import Environment, physics_for_environment
from encoding.global_ae import GlobalAutoencoder, MODEL_NAMES, RECON_SIZE, error_totals, load_frozen_encoder, query_loss
from encoding.global_ae_contrastive import ContrastiveObjective, contrastive_config
from encoding.global_ae_data import (AnnualDataset, CoveragePlan, Inventory, QUERY_DAYS, RESEARCH_CONFIG,
                                     accumulate_moments, fixed_validation, normalization, prepare_normalization,
                                     query_starts, validation_members)
from encoding.tests.test_global_environment import environment_file
from encoding.train_global_ae import PassMetrics, _epoch_budget, device_batch, init_model, process_batch, train
from encoding.training import load_config


REAL_NC = Path(os.environ.get("GLOBAL_ENVIRONMENT_TEST_NC",
                             "/common/users/rd1281/methane_data/environment/global_environment_5km_v1.nc"))


def _small_config(path, output):
    config = load_config(RESEARCH_CONFIG)
    return {**config, "input": str(path), "output_root": str(output), "train_years": [1999, 1999],
            "validation_years": [2000, 2000], "validation": {"mode": "soil_coverage", "count": 5},
            "samples_per_epoch": 7, "physics_samples": 8, "batch_size": 3, "point_micro_batch": 1000,
            "workers": 0, "block_shuffle_size": 8, "device": "cpu", "precision": "fp32", "max_epochs": 2}


def _batch_prepared(raw):
    stats = {name: normalization(accumulate_moments(value.numpy(), raw[f"{name}_valid"].numpy()))
             for name, value in raw.items() if name in ("static_continuous", "dynamic", "annual", "physics")}
    stats["categories"] = [torch.unique(values[valid]).tolist() for values, valid in zip(
        raw["static_categorical"].T, raw["static_categorical_valid"].T)]
    return {"statistics": stats, "physics": stats["physics"]}


def _read_pair(environment, years):
    rows = np.flatnonzero(environment._take("era5_index", slice(None)) >= 0)[[0, -1]]
    members = (rows * len(environment.years) + np.searchsorted(environment.years, years)).astype(np.uint32)
    return {key: torch.as_tensor(value) for key, value in
            AnnualDataset(environment, members, 42, physics=True, queries=True)[np.arange(2)].items()}


def test_coverage_cycles_skip_invalid_members_and_apply_fixed_validation(environment_file):
    with Environment(environment_file, cache_static=True) as environment:
        inventory = Inventory(environment, np.full(len(environment._open().dimensions["era5_cell"]), 3, np.uint64))
        inventory.year_bits[inventory.rows[:3]] = [0, 1, 2]
        plan = CoveragePlan(inventory, (0, 2), 42)
        first, second = [codes for _, codes in plan.segments(0, plan.total)]
        assert len(np.unique(first // 2)) == len(first) == len(inventory.rows) - 1
        assert len(second) == len(first) - 2
        whole = np.r_[first, second]
        assert len(np.unique(whole)) == plan.total
        assert set(whole.tolist()) == {int(row) * 2 + year for row in inventory.rows for year in range(2)
                                       if int(inventory.year_bits[row]) & (1 << year)}
        prefix = np.concatenate([x for _, x in plan.segments(0, len(first) - 1)])
        suffix = np.concatenate([x for _, x in plan.segments(len(prefix), plan.total - len(prefix))])
        np.testing.assert_array_equal(whole, np.r_[prefix, suffix])
        shuffled = plan.epoch_members(len(first) - 2, 4, 1, 3)
        assert set(shuffled[:2]) == set(first[-2:])
        assert set(shuffled[2:]) == set(second[:2])
        assert _epoch_budget({"training_mode": "full_data", "max_epochs": "auto", "samples_per_epoch": plan.total - 1},
                             plan.total) == 2

        soil = validation_members(inventory, (0, 2), "soil_coverage", 42)
        era = validation_members(inventory, (0, 2), "era5_coverage", 42)
        full = validation_members(inventory, (0, 2), "full", 42)
        assert len(np.unique(soil // 2)) == len(first)
        assert len(np.unique(inventory.eras[era // 2])) == len(era)
        assert set(full) == set(whole)
        np.testing.assert_array_equal(soil, validation_members(inventory, (0, 2), "soil_coverage", 42))
        panel = validation_members(inventory, (0, 2), "soil_coverage", 42, count=7)
        assert len(panel) == 7 and set(panel) <= set(soil)
        assert abs(np.diff(np.bincount(soil % 2)))[0] <= 2


def test_query_reconstruction_mean_pooling_and_causality(environment_file):
    with Environment(environment_file, cache_static=True) as environment:
        raw = _read_pair(environment, [1999, 2000])
    config = load_config(RESEARCH_CONFIG)
    model = GlobalAutoencoder("temporal_physics", config, _batch_prepared(raw)).eval()
    assert model.encoder.inputs.width == 43
    raw["query_starts"] = torch.tensor([[364, 358, 335, 0], [365, 359, 336, 0]])
    captures = []
    hook = model.encoder.gru.register_forward_hook(lambda _, inputs, output: captures.append(output[0]))
    with torch.no_grad():
        batch = model.encoder.inputs.normalize(raw)
        z, reconstructed = model(batch)
    hook.remove()
    assert len(captures) == 1
    assert z.shape == (2, 4, 32)
    hidden = captures[0]
    for index, (prediction, targets) in enumerate(reconstructed):
        width = (*QUERY_DAYS, 366)[index]
        assert prediction["dynamic"].shape == (2, width, 5)
        assert prediction["annual"].shape == (2, width, 2)
        assert prediction["physics"].shape == (2, width, 5)
        for row in range(2):
            start = int(raw["query_starts"][row, index])
            end = min(start + width, 365 + row)
            torch.testing.assert_close(z[row, index], model.encoder.projection(hidden[row, start:end].mean(dim=0)))
            assert targets["physics_valid"][row, end - start:].count_nonzero() == 0
        assert targets["annual_valid"][0].count_nonzero() == 0
    torch.testing.assert_close(model.encoder.encode_sequence(raw), z[:, -1])
    expected = model.encoder.encode_temporal_query(raw, 25, 80)
    altered = {**raw, "dynamic": raw["dynamic"].clone()}
    altered["dynamic"][:, 80:] += 200
    torch.testing.assert_close(expected, model.encoder.encode_temporal_query(altered, 25, 80), rtol=0, atol=0)
    with pytest.raises(ValueError, match="outside"):
        model.encoder.encode_temporal_query(raw, 364, 366)
    soils = np.arange(16384)
    years, lengths = np.full_like(soils, 2000), np.full_like(soils, 366)
    starts = query_starts(soils, years, lengths, 42)
    np.testing.assert_array_equal(starts, query_starts(soils, years, lengths, 42))
    for i, length in enumerate(QUERY_DAYS):
        assert len(np.unique(starts[:, i])) == 367 - length


def test_equal_variable_query_weights_and_physics_fallback():
    sums = torch.zeros((4, RECON_SIZE + 5), requires_grad=True)
    counts = torch.zeros_like(sums, dtype=torch.long)
    with torch.no_grad():
        sums[0, :2] = torch.tensor([8., 18.])
        counts[0, :2] = torch.tensor([2, 18])
        sums[0, 7], counts[0, 7] = 4., 2
        sums[1, 10], counts[1, 10] = 4., 2
        sums[1, 15], counts[1, 15] = 16., 8
        sums[1, 17:19] = torch.tensor([8., 12.])
        counts[1, 17:19] = torch.tensor([8, 3])
        sums[2, 10], counts[2, 10] = 3., 1
        sums[3, 10], counts[3, 10] = 3600., 3600
    loss = query_loss(sums, counts)
    assert loss.item() == pytest.approx((2.25 + 2.25 + 3. + 1.) / 4)
    loss.backward()
    assert torch.isfinite(sums.grad).all()
    empty = query_loss(sums, torch.zeros_like(counts))
    assert empty.item() == 0
    assert empty.requires_grad


@pytest.mark.parametrize("family", ["point", "temporal"])
def test_matched_initial_weights_and_physics_updates_encoder(environment_file, family):
    with Environment(environment_file, cache_static=True) as environment:
        raw = _read_pair(environment, [1999, 2000])
    prepared = _batch_prepared(raw)
    config = load_config(RESEARCH_CONFIG)
    physics, optimizer = init_model(f"{family}_physics", config, prepared, torch.device("cpu"))
    vanilla, _ = init_model(f"{family}_vanilla", config, prepared, torch.device("cpu"))
    for name, param in vanilla.named_parameters():
        assert torch.equal(param, dict(physics.named_parameters())[name])
    batch = physics.encoder.inputs.normalize(raw)
    if family == "point":
        batch = {name: value[:, 3] if name.startswith(("dynamic", "annual", "physics")) else value
                 for name, value in batch.items() if name not in ("time_valid", "query_starts")}
        _, predicted = physics(batch)
        pairs = [(predicted, batch)]
    else:
        _, pairs = physics(batch)
    only_physics = sum(torch.where(target["physics_valid"], prediction["physics"] - target["physics"], 0).square().mean()
                       for prediction, target in pairs)
    parameter = list(physics.encoder.parameters())[-1]
    before = parameter.detach().clone()
    only_physics.backward()
    assert parameter.grad.abs().sum() > 0 and torch.isfinite(parameter.grad).all()
    optimizer.step()
    assert not torch.equal(parameter, before)


def test_point_microbatch_objective_and_pooled_validation(environment_file):
    with Environment(environment_file, cache_static=True) as environment:
        raw = _read_pair(environment, [1999, 2000])
    prepared = _batch_prepared(raw)
    config = {**load_config(RESEARCH_CONFIG), "precision": "fp32"}
    device = torch.device("cpu")
    runs = []
    for size in (121, 1000):
        model, optimizer = init_model("point_physics", config, prepared, device)
        metrics = PassMetrics(model, device, 32)
        process_batch(model, raw, metrics, {**config, "point_micro_batch": size}, device, optimizer=optimizer)
        runs.append((model, metrics.report()))
    for a, b in zip(runs[0][0].parameters(), runs[1][0].parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-7)
    manual = runs[0][1]
    assert manual["total_loss"] == pytest.approx(runs[1][1]["total_loss"], rel=1e-6)
    model = runs[0][0].eval()
    whole, split = PassMetrics(model, device, 32), PassMetrics(model, device, 32)
    with torch.no_grad():
        process_batch(model, raw, whole, config, device)
        for i in range(2):
            process_batch(model, {key: value[i:i + 1] for key, value in raw.items()}, split, config, device)
    torch.testing.assert_close(whole.state["counts"], split.state["counts"])
    assert whole.report()["total_loss"] == pytest.approx(split.report()["total_loss"], rel=1e-6)


def test_training_resume_validation_and_full_data_export(environment_file, tmp_path):
    config = _small_config(environment_file, tmp_path)
    with Environment(environment_file, cache_static=True) as environment:
        prepared = prepare_normalization(config, environment)
        inventory = Inventory(environment, prepared["daily_bits"].numpy().view(np.uint64))
        _, fixed = fixed_validation(config, inventory, create=True)
        assert fixed == fixed_validation(config, inventory)[1]
    uninterrupted = train("point_physics", config, run_name="continuous")
    interrupted = train("point_physics", config, run_name="resumed", stop_after_steps=1)
    paused = torch.load(interrupted / "last.pt", weights_only=True)
    assert paused["state"]["committed"] == paused["state"]["epoch_offset"] == 3
    paused["config"].pop("contrastive")
    torch.save(paused, interrupted / "last.pt")
    train("point_physics", config, run_name="resumed", resume=True)
    one, two = [torch.load(run / "last.pt", weights_only=True) for run in (uninterrupted, interrupted)]
    assert one["state"]["committed"] == two["state"]["committed"] == 14
    assert one["state"]["year_counts"] == two["state"]["year_counts"]
    assert one["state"]["history"][-1]["validation"]["sequences"] == 5
    for key in one["model"]:
        torch.testing.assert_close(one["model"][key], two["model"][key], rtol=0, atol=0)
    for index, values in one["optimizer"]["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(value, two["optimizer"]["state"][index][key], rtol=0, atol=0)

    full = {**config, "training_mode": "full_data", "train_years": [1999, 2000], "max_epochs": 1,
            "validation": False, "early_stopping": False}
    with Environment(environment_file, cache_static=True) as environment:
        prepare_normalization(full, environment)
        raw = environment.get_sequence(environment.soil_ids[55], "1999-01-01", "2000-01-01")
    run = train("temporal_vanilla", full)
    payload = torch.load(run / "last.pt", weights_only=True)
    assert "validation" not in payload["state"]["history"][0]
    assert not (run / "best.pt").exists()
    frozen = load_frozen_encoder(run / "encoder_last.pt")
    assert not any(param.requires_grad for param in frozen.parameters())
    assert frozen.encode_temporal_query(raw, 3, 112).shape == (1, 32)


def test_disabled_contrastive_preserves_the_original_temporal_update(environment_file):
    with Environment(environment_file, cache_static=True) as environment:
        raw = _read_pair(environment, [1999, 2000])
    prepared = _batch_prepared(raw)
    config = {**load_config(RESEARCH_CONFIG), "precision": "fp32"}
    legacy = {key: value for key, value in config.items() if key != "contrastive"}
    cpu = torch.device("cpu")
    reference, optimizer = init_model("temporal_physics", legacy, prepared, cpu)
    current, new_optimizer = init_model("temporal_physics", config, prepared, cpu)
    inputs = reference.encoder.inputs.normalize(device_batch(raw, cpu))
    z, predictions = reference(inputs)
    actual_z, actual_predictions = current(inputs)
    torch.testing.assert_close(actual_z, z, rtol=0, atol=0)
    for (expected, _), (actual, _) in zip(predictions, actual_predictions):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    sums, counts = (torch.stack(parts) for parts in zip(*(error_totals(*pair) for pair in predictions)))
    query_loss(sums, counts).backward()
    optimizer.step()
    expected_metrics = PassMetrics(reference, cpu, 32)
    expected_metrics.update(sums, counts, z)
    metrics = PassMetrics(current, cpu, 32)
    process_batch(current, raw, metrics, config, cpu, optimizer=new_optimizer)
    assert metrics.report() == expected_metrics.report()
    for expected, actual in zip(reference.parameters(), current.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_contrastive_validation_resume_and_encoder_export(environment_file, tmp_path):
    config = _small_config(environment_file, tmp_path)
    config.update(batch_size=8, samples_per_epoch=17, validation={"mode": "soil_coverage", "count": 17},
                  checkpoint_every_steps=1,
                  contrastive={"global": {"enabled": True, "positives": 1, "negatives": 2},
                               "local": {"enabled": True, "max_negatives": 4}})
    options = contrastive_config(config["contrastive"])
    cpu = torch.device("cpu")
    with Environment(environment_file, cache_static=True) as environment:
        prepared = prepare_normalization(config, environment)
        inventory = Inventory(environment, prepared["daily_bits"].numpy().view(np.uint64))
        members, _ = fixed_validation(config, inventory, create=True)
        raw = environment.get_sequence(environment.soil_ids[55], "2000-01-01", "2001-01-01")
        dataset = AnnualDataset(environment, members, config["seed"], physics=True, queries=True)
        batch = {key: torch.as_tensor(value) for key, value in dataset[np.arange(8)].items()}
        objective = ContrastiveObjective(options, environment)
        model, _ = init_model("temporal_physics", config, prepared, cpu)
        calls = []
        with model.encoder.gru.register_forward_hook(lambda *_: calls.append(1)):
            z, pairs = model(model.encoder.inputs.normalize(batch))
            cl, stats = objective(z, pairs, batch["soil_id"])
            cl.backward()
        assert calls == [1] and (stats[..., 1].sum(dim=1) > 0).all()
        assert torch.isfinite(model.encoder.gru.weight_ih_l0.grad).all()
        assert model.encoder.gru.weight_ih_l0.grad.abs().sum() > 0

    continuous = train("temporal_physics", config)
    assert continuous.name == "temporal_physics_global_local_cl"
    paused = train("temporal_physics", config, run_name="contrastive_resume", stop_after_steps=1)
    saved = torch.load(paused / "last.pt", weights_only=True)
    assert saved["state"]["metrics"]["contrastive_batches"] == 1
    changed = deepcopy(config)
    changed["contrastive"]["local"]["temperature"] = 0.2
    with pytest.raises(ValueError, match="same contrastive settings"):
        train("temporal_physics", changed, run_name=paused.name, resume=True)
    train("temporal_physics", config, run_name=paused.name, resume=True)
    one, two = (torch.load(run / "last.pt", weights_only=True) for run in (continuous, paused))
    torch.testing.assert_close(one["model"], two["model"], rtol=0, atol=0)
    torch.testing.assert_close(one["optimizer"]["state"], two["optimizer"]["state"], rtol=0, atol=0)
    for a, b in zip(one["state"]["history"], two["state"]["history"]):
        for phase in ("training", "validation"):
            expected, actual = a[phase], b[phase]
            assert actual["queries"] == expected["queries"]
            assert actual["contrastive"] == expected["contrastive"]
            assert actual["total_loss"] == expected["total_loss"]
            assert actual["total_loss"] == pytest.approx(
                actual["original_loss"] + sum(spec["weight"] * actual["contrastive"][name]["loss"]
                                              for name, spec in options.items()))
            assert actual["contrastive_performance"]["batches"] == 3
            assert actual["contrastive_performance"]["forward_seconds"] > 0
        assert b["validation"]["sequences"] == 17
    assert two["state"]["best_loss"] == min(row["validation"]["total_loss"] for row in two["state"]["history"])
    frozen = load_frozen_encoder(paused / "encoder_last.pt")
    model.load_state_dict(two["model"])
    embedding = frozen.encode_temporal_query(raw, 6, 36)
    assert embedding.shape == (1, 32)
    torch.testing.assert_close(embedding, model.encoder.encode_temporal_query(raw, 6, 36), rtol=0, atol=0)

    global_only = deepcopy(config)
    global_only["contrastive"]["local"]["enabled"] = False
    assert train("temporal_physics", global_only, stop_after_steps=1).name == "temporal_physics_global_cl"


@pytest.mark.skipif(not REAL_NC.is_file(), reason="The published Task 1 NetCDF is unavailable")
def test_real_nc_point_temporal_raw_masks_and_fp32_physics():
    with Environment(REAL_NC) as environment:
        soil = environment.soil_ids[[10_000, 2_040_000]]
        years = ["1999-01-01", "2000-01-01"]
        seq = environment.get_sequences(soil, years, ["2000-01-01", "2001-01-01"])
        days = np.array([364, 59])
        pts = environment.get_points(soil, seq["date"][np.arange(2), days])
    for name in ("dynamic", "dynamic_valid", "annual", "annual_valid", "time_valid"):
        np.testing.assert_array_equal(seq[name][np.arange(2), days], pts[name])
    for name in ("static_continuous", "static_continuous_valid", "static_categorical", "static_categorical_valid"):
        np.testing.assert_array_equal(seq[name], pts[name])
    point, point_valid, _ = physics_for_environment(pts, dtype=np.float32)
    annual, annual_valid, _ = physics_for_environment(seq, dtype=np.float32)
    audited, audited_valid, _ = physics_for_environment(seq)
    assert annual.dtype == point.dtype == np.float32
    np.testing.assert_array_equal(annual[np.arange(2), days], point)
    np.testing.assert_array_equal(annual_valid[np.arange(2), days], point_valid)
    np.testing.assert_array_equal(audited_valid, annual_valid)
    np.testing.assert_allclose(audited, annual, rtol=3e-6, atol=1e-8)
    assert not annual_valid[0, -1].any() and seq["date"][1, 59] == np.datetime64("2000-02-29")


@pytest.mark.skipif(not REAL_NC.is_file() or not torch.cuda.is_available(), reason="Published NetCDF and CUDA required")
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_real_cuda_bf16_update_and_validation(name):
    with Environment(REAL_NC) as environment:
        raw = _read_pair(environment, [1999, 2000])
    config = load_config(RESEARCH_CONFIG)
    prepared = _batch_prepared(raw)
    device = torch.device("cuda", torch.cuda.current_device())
    model, optimizer = init_model(name, config, prepared, device)
    if not model.physics:
        raw = {key: value for key, value in raw.items() if not key.startswith("physics")}
    if not model.temporal:
        raw.pop("query_starts")
    metrics = PassMetrics(model, device, 32)
    parameter = list(model.encoder.parameters())[-1]
    before = parameter.detach().clone()
    process_batch(model, device_batch(raw, device), metrics, config, device, optimizer=optimizer, transferred=True)
    assert torch.isfinite(parameter).all() and not torch.equal(parameter, before)
    with torch.no_grad():
        model.eval()
        process_batch(model, raw, metrics, config, device)
    assert np.isfinite(metrics.report()["total_loss"])
