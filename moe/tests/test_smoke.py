from copy import deepcopy
import os
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from encoding import DataSourceSpec, DriverRegistry, DriverSpec, EnvironmentalEncoder, QuerySpec
from encoding.model import save_encoder
from moe.checkpoint import load_checkpoint, restore_encoder, restore_model, restore_rng, save_checkpoint
from moe.data import _collator, save_embedding_cache
from moe.encoder import EnvironmentalEmbedding, driver_inventory, load_environmental_encoder, weights_fingerprint
from moe.growth import CandidateTrainer, GrowthManager, isolated_candidate_rng
from moe.model import TARGET_TYPES, ContinualMethaneMoE, MoELoss, physical_response_loss, task_mask
from moe.training import AnchorReservoir, _device_and_amp, _set_training_temperature, _settings, _teacher_snapshot, _teacher_state, run_epoch


@pytest.fixture(autouse=True)
def random_seed():
    torch.manual_seed(19)


def small_model(**options):
    return ContinualMethaneMoE(expert_hidden_dims=(12, 8), shared_hidden_dims=(12,),
                               **{"latent_dim": 128, **options})


def batch_for(latent, kind="emission"):
    return {
        "target": torch.randn(len(latent)),
        "target_type": [kind] * len(latent),
        "source": ["test"] * len(latent),
        "quality_mask": torch.ones(len(latent), dtype=torch.bool),
        "sample_weight": torch.ones(len(latent)),
    }


def encoder_fixture(path=""):
    registry = DriverRegistry(
        [DriverSpec("temperature", "daily", path=str(path))],
        [DataSourceSpec("daily", (0.25, 0.25), "daily", ("latitude", "longitude", "time"))],
    )
    encoder = EnvironmentalEncoder(registry, hidden_dim=16, latent_dim=128, dropout=0.2)
    provenance = {"weights_sha256": weights_fingerprint(encoder.state_dict()), "query_version": "test",
                  "preprocessing_version": "test", "sampling": {}, "drivers": driver_inventory(registry) if path else {},
                  "model_config": {"latent_dim": 128}}
    return EnvironmentalEmbedding(encoder, {}, provenance)


def test_checkpoint_precision_names_are_accepted():
    for saved, expected in (("bfloat16", torch.bfloat16), ("float16", torch.float16), ("fp32", None)):
        device, dtype = _device_and_amp({"device": "cpu", "mixed_precision": saved})
        assert device.type == "cpu" and dtype == expected


def test_forward_mask_and_backward():
    model = small_model()
    latent = torch.randn(8, 128)
    output = model(latent)
    assert set(output) == {*TARGET_TYPES, "routing", "latent", "expert_outputs", "base"}
    for name in TARGET_TYPES:
        assert output[name].shape == (8,)
    assert output["latent"].shape == (8, 128)
    assert output["expert_outputs"].shape == (8, 2, 4)
    assert output["routing"].shape == (8, 2, 4)
    assert all(torch.isfinite(tensor).all() for tensor in output.values())
    torch.testing.assert_close(output["routing"].sum(-1), torch.ones(8, 2))
    assert len({next(expert.parameters()).data_ptr() for expert in model.experts}) == 4

    batch = batch_for(latent)
    batch["target"][0] = torch.nan
    batch["quality_mask"][1] = False
    batch["sample_weight"][2] = 0
    result = MoELoss(kind="mse")(output, batch)
    torch.testing.assert_close(result["data_loss"], (output["emission"][3:] - batch["target"][3:]).square().mean())
    result["loss"].backward()
    for module in (model.shared, model.router, *model.experts):
        grads = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert any(grad.abs().sum() > 0 for grad in grads)
    assert torch.count_nonzero(model.shared[-1].weight.grad[1]) == 0
    for branch in model.router.branches:
        assert branch[0][-1].weight.grad.norm() > 0
        assert branch[1][-1].weight.grad.norm() == 0


def test_direct_experts_preserve_both_predictions_before_candidate_training():
    from encoding.training import load_config

    config = load_config("moe/configs/observation_experts_only.yaml")
    model = ContinualMethaneMoE(latent_dim=135, **config["moe"]).eval()
    assert model.shared is None and not any(key.startswith("shared.") for key in model.state_dict())
    assert sum(p.numel() for p in model.parameters()) == 18760
    latent = torch.randn(32, 135)
    model.signatures.update(latent, model(latent)["routing"], torch.ones(32, 2))
    before = model(latent)
    expected = (before["routing"] * before["expert_outputs"]).sum(-1)
    candidate = CandidateTrainer(model, parent=2, mode="growing_k")
    assert candidate.trainable_parameter_count == candidate.parameter_delta == 4690
    after = candidate.model(latent)
    for index, task in enumerate(TARGET_TYPES):
        torch.testing.assert_close(before[task], expected[:, index], rtol=0, atol=0)
        torch.testing.assert_close(after[task], before[task], rtol=0, atol=1e-6)
    for k in (2, candidate.index):
        torch.testing.assert_close(after["routing"][..., k], before["routing"][..., 2] / 2,
                                   rtol=0, atol=1e-6)


@pytest.mark.parametrize("temperature", [0.3, 1.0, 2.3])
def test_signature_and_function_preserving_split(temperature):
    model = small_model(routing_temperature=temperature, router_hidden_dims=[8], dropout=0.2).eval()
    latent = torch.randn(8, 128)
    batch = batch_for(latent)
    batch["target_type"][4:] = ["uptake"] * 4
    mask = task_mask(batch)
    routing = model(latent)["routing"].detach()
    for idx in (slice(0, 4), slice(4, 8)):
        model.signatures.update(latent[idx], routing[idx], mask[idx])
    latent64 = latent.double()
    weights = routing.double() * mask[..., None]
    mass = weights.sum(0)
    mean = torch.einsum("bqk,bd->qkd", weights, latent64) / mass.clamp_min(1e-10)[..., None]
    var = (weights[..., None] * (latent64[:, None, None, :] - mean).square()).sum(0)
    var = var / mass.clamp_min(1e-10)[..., None]
    torch.testing.assert_close(model.signatures.weight, mass)
    torch.testing.assert_close(model.signatures.mean, mean)
    torch.testing.assert_close(model.signatures.variance, var)

    model.signatures.set_anchors("emission", latent[:3], {"version": "test"})
    model.refresh_fingerprints()
    assert torch.isfinite(model.signatures.fingerprint).all()
    query_latent = torch.randn(8, 128)
    before = model(query_latent)
    model.signature_guided_routing = False
    pure = model(query_latent)
    model.signature_guided_routing = True
    assert not torch.allclose(before["routing"], pure["routing"])
    original = deepcopy(model)
    parent = int(before["routing"].sum(dim=(0, 1)).argmax())
    child = model.split_expert(parent)
    for first, second in zip(model.experts[parent].parameters(), model.experts[child].parameters()):
        torch.testing.assert_close(first, second)
        assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(model.signatures.mean[:, parent], model.signatures.mean[:, child])
    after = model(query_latent)
    for key in TARGET_TYPES:
        torch.testing.assert_close(after[key], before[key], atol=1e-6, rtol=0)
    torch.testing.assert_close(after["routing"][..., parent] + after["routing"][..., child],
                               before["routing"][..., parent], atol=1e-6, rtol=0)
    model.split_expert(child)
    for other_temperature in (temperature, 0.55):
        model.router.set_temperature(other_temperature)
        original.router.set_temperature(other_temperature)
        for key in TARGET_TYPES:
            torch.testing.assert_close(model(query_latent)[key], original(query_latent)[key], atol=1e-6, rtol=0)
    assert all(torch.isfinite(tensor).all() for tensor in model(query_latent).values())


def test_legacy_checkpoint_uses_product_coverage(tmp_path):
    driver = tmp_path / "driver.nc"
    driver.write_bytes(b"driver")
    encoder = encoder_fixture(driver).encoder
    path = tmp_path / "encoder.pt"
    save_encoder(path, encoder)
    original = {"spatial_selection": "centers", "max_tokens": 4096, "history_days": 14}
    torch.save({"epoch": 4, "history": [{"epoch": 4, "validation": {"jepa_loss": 0.1}}],
                "model": {f"online_encoder.{key}": value for key, value in encoder.state_dict().items()},
                "config": {"registry": encoder.registry.to_dict(), "model": encoder.to_config(), "sampling": original}},
               tmp_path / "last.pt")
    options = {"checkpoint": str(path)}
    product = load_environmental_encoder(options)
    assert product.sampling == {"spatial_selection": "intersects", "max_tokens": 5120, "history_days": 14}
    assert load_environmental_encoder({**options, "spatial_selection": "centers"}).sampling == original
    old = {**product.provenance, "query_version": "encoding-query-spec-v1"}
    with pytest.raises(ValueError, match="query_version"):
        load_environmental_encoder(options, expected_provenance=old)


def test_online_encoder_stays_frozen_through_optimizer_steps():
    encoder = encoder_fixture()
    values = torch.randn(2, 3, 1)
    query = torch.from_numpy(QuerySpec(42.0, -75.0, "2020-01-01", "2020-01-02").metadata())
    inputs = {
        "values": values,
        "variable_mask": torch.ones_like(values, dtype=torch.bool),
        "metadata": query.expand(2, 3, -1).clone(),
        "static_mask": torch.zeros(2, 3, dtype=torch.bool),
        "source_ids": torch.zeros(2, 3, dtype=torch.long),
        "token_mask": torch.ones(2, 3, dtype=torch.bool),
        "query": query.expand(2, -1).clone(),
    }
    frozen = encoder(inputs)
    assert frozen.shape == (2, 128)
    assert not frozen.requires_grad and torch.isfinite(frozen).all()
    torch.testing.assert_close(encoder.accept_cached(frozen), frozen)
    encoder.train()
    assert all(not module.training for module in encoder.modules())
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    before = deepcopy(encoder.state_dict())
    model = small_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batch = {**batch_for(frozen), "environment": inputs}
    assert run_epoch(model, encoder, MoELoss(), [batch], torch.device("cpu"), None,
                     optimizer=optimizer)["optimizer_steps"] == 1
    torch.testing.assert_close(encoder.state_dict(), before, atol=0, rtol=0)
    assert all(parameter.grad is None for parameter in encoder.parameters())
    values.requires_grad_()
    reference = torch.randn_like(values)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        output = model(encoder(inputs))
        response_loss = physical_response_loss(output["emission"], values, reference)
    response_loss.backward()
    assert torch.isfinite(response_loss)
    assert model.shared[-1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in encoder.parameters())
    with pytest.raises(ValueError, match="connected to raw drivers"):
        physical_response_loss(output["emission"], values.detach(), reference)


def test_checkpoint_after_growth(tmp_path):
    model = small_model().eval()
    latent = torch.randn(6, 128)
    batch = batch_for(latent)
    model.signatures.update(latent, model(latent)["routing"], task_mask(batch))
    model.signatures.set_anchors("emission", latent, {"version": "test"})
    model.refresh_fingerprints()
    model.split_expert(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = MoELoss()
    optimizer.zero_grad()
    criterion(model(latent), batch)["loss"].backward()
    optimizer.step()
    stale = model.signatures.fingerprint.clone()
    expected = torch.stack([expert(latent)[:, 0].detach() for expert in model.experts])
    assert not torch.equal(stale[0, :, :len(latent)], expected)
    growth = {"history": [{"expert_id": "expert_0004", "status": "accepted"}]}
    encoder = encoder_fixture()
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, encoder, {}, stage="continual", criterion=criterion,
                    optimizer=optimizer, growth=growth, progress={"epoch": 1})
    payload = load_checkpoint(path)
    restored = restore_model(payload).eval()
    assert payload["expert_count"] == 5
    assert payload["expert_ids"][-1] == "expert_0004"
    assert payload["expert_lineage"]["expert_0004"] == "expert_0000"
    restore_encoder(deepcopy(encoder), payload)
    assert restored.num_experts == 5 and restored.metadata() == model.metadata()
    assert restored.signatures.anchor_metadata == model.signatures.anchor_metadata
    torch.testing.assert_close(restored.signatures.fingerprint, model.signatures.fingerprint)
    torch.testing.assert_close(restored.signatures.fingerprint[0, :, :len(latent)], expected)
    restored.signatures.fingerprint.copy_(stale)
    report = restored.analyze(latent)
    torch.testing.assert_close(report["emission"]["response_fingerprint_normalized"][:, :len(latent)], expected)
    torch.testing.assert_close(restored.signatures.variance, model.signatures.variance)
    torch.testing.assert_close(restored(latent), model(latent))
    assert payload["growth"] == growth and payload["progress"]["epoch"] == 1
    resumed = torch.optim.AdamW(restored.parameters())
    resumed.load_state_dict(payload["optimizer"])
    child_weight = restored.experts[-1][0].weight
    assert any(parameter is child_weight for group in resumed.param_groups for parameter in group["params"])
    assert resumed.state
    expected = (random.random(), np.random.rand(), torch.rand(1))
    restore_rng(payload["rng"], torch.device("cpu"))
    baseline = (random.random(), np.random.rand(), torch.rand(1))
    restore_rng(payload["rng"], torch.device("cpu"))
    assert baseline == (random.random(), np.random.rand(), torch.rand(1))
    assert expected != baseline


def test_candidate_training_and_growth_decisions():
    model = small_model().eval()
    latent = torch.randn(8, 128)
    batch = batch_for(latent)
    batch["target"] = torch.tensor([20.0] * 4 + [0.0] * 4)
    batch["query"] = [QuerySpec(40, -90, f"2020-{1 + index % 2:02d}-01",
                                f"2020-{1 + index % 2:02d}-02") for index in range(8)]
    batch["site_id"] = [f"site-{index % 2}" for index in range(8)]
    batch["product"] = ["test"] * 8
    criterion = MoELoss()
    model.signatures.update(latent, model(latent)["routing"], task_mask(batch))
    original = deepcopy(model.state_dict())
    manager = GrowthManager(min_samples=4, min_validation_samples=4, min_replay_samples=4,
                            warmup_steps=1, monitoring_interval_steps=1, plateau_window=2,
                            cooldown_steps=2, min_relative_improvement=0.01, monitor_only=False,
                            min_effect_size=0.01, complexity_penalty=0.0,
                            max_historical_degradation=0.1, min_improved_fraction=0.5)
    assert manager.monitor(0, 1.0, 8, model.num_experts)["status"] == "warming_up"
    assert not manager.monitor(1, 1.0, 8, model.num_experts)["triggered"]
    assert not manager.monitor(2, 1.0, 8, model.num_experts)["triggered"]
    monitor = manager.monitor(3, 1.0, 8, model.num_experts)
    assert monitor["triggered"] and monitor["streak"] == 2
    proposed = manager.propose(model, model(latent), batch, criterion, step=3, monitor_event=monitor)
    assert proposed["ready"] and proposed["hard_samples"] >= 4
    assert proposed["time_periods"] == 2 and proposed["contexts"] == 2
    parent = proposed["parent"]
    candidates = {mode: CandidateTrainer(model, parent, expert_id=proposed["candidate_id"], mode=mode)
                  for mode in ("router_only", "fixed_k", "fixed_k_continued", "growing_k")}
    candidate = candidates["growing_k"]
    assert candidates["router_only"].trainable_parameter_count < candidates["fixed_k"].trainable_parameter_count
    assert candidates["fixed_k"].trainable_parameter_count < candidates["fixed_k_continued"].trainable_parameter_count
    assert candidate.parameter_delta > 0
    torch.testing.assert_close(candidate.model(latent)["emission"], model(latent)["emission"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(candidate.model(latent)["uptake"], model(latent)["uptake"], atol=1e-6, rtol=1e-6)
    child = candidate.index
    before = candidate.model.experts[child][0].weight.detach().clone()
    parent_before = candidate.model.experts[parent][0].weight.detach().clone()
    optimizer = torch.optim.AdamW(candidate.trainable_parameters(), lr=0.001)
    criterion(candidate.model(latent), batch)["loss"].backward()
    assert candidate.model.router.branches[child][0][-1].weight.grad.abs().sum() > 0
    assert candidate.model.router.branches[parent][0][-1].weight.grad is None
    optimizer.step()
    assert not torch.equal(candidate.model.experts[child][0].weight, before)
    assert torch.equal(candidate.model.experts[parent][0].weight, parent_before)
    assert candidate.model.experts[parent][0].weight.grad is None
    def metrics(loss, experts=4):
        row = {"samples": 8, "normalized_mse": loss}
        return {"samples": 8, "weighted_normalized_mse": loss, "by_task": {"emission": row},
                "by_product": {"test": row}, "by_source": {"test": {"emission": row}},
                "expert_weights": {"emission": [1 / experts] * experts}}

    target = {"live": metrics(1.0), "router_only": metrics(0.9),
              "fixed_k": metrics(0.8), "fixed_k_continued": metrics(0.7),
              "growing_k": metrics(0.5, 5)}
    history = {mode: metrics(1.0) for mode in target}
    reports = {mode: {"optimizer_steps": 1, "samples": 8, "seconds": 1.0, "member_sha256": "same",
                      "skipped_nonfinite_gradients": 0} for mode in candidates}
    history["growing_k"] = metrics(1.2, 5)
    selected, rejected = manager.decide_comparison(
        model, candidates, target, history, proposal=proposed, training_reports=reports,
        paired_improvement={"samples": 8, "improved_samples": 7, "median_gain": 0.2,
                            "by_task": {"emission": {"samples": 8, "improved_samples": 7}}}, step=3)
    assert selected is model and rejected["status"] == "rejected"
    assert "historical_degradation:task:emission" in rejected["reasons"]
    torch.testing.assert_close(model.state_dict(), original)
    history["growing_k"] = metrics(0.9, 5)
    strict = deepcopy(manager)
    strict.require_live_improvement = True
    for live_loss in (0.49, 0.5, 0.51):
        _, reasons = strict.assess_comparison(
            model, candidates, target | {"live": metrics(live_loss)}, history,
            proposal=proposed, training_reports=reports, step=5, historical_stage_validation=None,
            paired_improvement={"samples": 8, "improved_samples": 7,
                                "by_task": {"emission": {"samples": 8, "improved_samples": 7}}})
        assert reasons == (["no_live_improvement"] if live_loss <= 0.5 else [])
    selected, accepted = manager.decide_comparison(
        model, candidates, target, history, proposal=proposed, training_reports=reports,
        paired_improvement={"samples": 8, "improved_samples": 7, "median_gain": 0.2,
                            "by_task": {"emission": {"samples": 8, "improved_samples": 7}}}, step=5)
    assert selected is candidate.model and accepted["status"] == "accepted"
    assert selected.expert_records[child]["parent_expert_id"] == model.expert_records[parent]["expert_id"]
    assert selected.num_experts == 5 and selected.experts[parent][0].weight.requires_grad
    restored = GrowthManager()
    restored.load_state_dict(manager.state_dict())
    assert restored.history == manager.history
    assert restored.cooldown_until == 7


def test_candidate_rng_isolation():
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    with isolated_candidate_rng(torch.device("cpu"), 67):
        random.random()
        np.random.rand()
        torch.rand(2)
    after = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    assert before[0] == after[0]
    assert np.array_equal(before[1][1], after[1][1])
    assert torch.equal(before[2], after[2])


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_cached_adapter_and_single_training_step(tmp_path, dtype):
    encoder = encoder_fixture()
    model = small_model()
    criterion = MoELoss()
    latent = torch.randn(2, 128)
    queries = [
        QuerySpec(42.0, -75.0, "2020-01-01", "2020-01-02"),
        QuerySpec(40.0, -75.0, "2020-02-01", "2020-03-01", 0.5, 0.5),
    ]
    path = tmp_path / "latents"
    save_embedding_cache(path, zip(queries, latent), encoder.provenance, dtype=dtype)
    config = {"embedding_mode": "cached", "cache_path": path, "cache_dtype": dtype}
    collate = _collator(config, None, encoder.provenance)
    for key in ("weights_sha256", "query_version", "preprocessing_version", "sampling", "drivers"):
        with pytest.raises(ValueError, match=key):
            _collator(config, None, {**encoder.provenance, key: "different"})
    with pytest.raises(ValueError, match="gather_mode"):
        _collator({**config, "gather_mode": "query_window"}, None, encoder.provenance)
    samples = [
        {
            "query": query, "source": "test", "product": "test", "site_id": str(index),
            "spatial_support": (query.delta_lat, query.delta_lon),
            "temporal_support": (query.start_time, query.end_time),
            "target": float(target), "target_type": kind, "quality_mask": True,
            "sample_weight": 1.0,
        }
        for index, (query, target, kind) in enumerate(zip(queries, torch.randn(2), ("emission", "uptake")))
    ]
    batch = collate(samples)
    expected_latent = latent.half().float() if dtype == "float16" else latent
    torch.testing.assert_close(batch["latent"], expected_latent)
    changed = collate([{**row, "target": row["target"] + 1} for row in samples])
    torch.testing.assert_close(changed["latent"], batch["latent"])
    torch.testing.assert_close(changed["target"], batch["target"] + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    anchors = AnchorReservoir(2, 19, {}, encoder.provenance)
    metrics = run_epoch(model, encoder, criterion, [batch], torch.device("cpu"), None,
                        optimizer=optimizer, scaler=scaler, anchors=anchors, max_steps=1)
    anchors.apply(model)
    assert metrics["samples"] == 2
    assert all(row["rmse"] >= row["mae"] >= 0 for row in metrics["by_task"].values())
    assert set(metrics["expert_utilization"]) == {"emission", "uptake"}
    torch.testing.assert_close(model.signatures.anchors[:, 0], expected_latent)
    assert model.signatures.anchor_metadata[1]["samples"][0]["site_id"] == "1"
    collate.cache.close()


def test_two_task_normalization_and_site_equal_metrics():
    statistics = {"emission": {"mean": 100.0, "std": 10.0, "count": 100},
                  "uptake": {"mean": -5.0, "std": 2.0, "count": 20}}
    model = small_model(label_normalization=statistics)
    model.requires_grad_(False)
    for parameter in model.parameters():
        parameter.zero_()
    model.eval()
    criterion = MoELoss(label_normalization=model.label_normalization, sign_weight=1.0,
                        task_weights={"emission": 2.0, "uptake": 3.0}, source_weights={"TEM": 0.5})
    latent = torch.zeros(4, model.latent_dim)
    batch = {**batch_for(latent), "latent": latent, "source": ["TEM"] * 4,
             "target_type": ["emission", "emission", "emission", "uptake"],
             "target": torch.tensor([100.0, 110.0, 120.0, -3.0]), "site_id": ["A", "A", "B", "C"]}
    result = criterion(model(latent), batch)
    torch.testing.assert_close(result["by_source"]["emission"]["TEM"], torch.tensor(5.0 / 3.0))
    torch.testing.assert_close(result["by_source"]["uptake"]["TEM"], torch.tensor(1.0))
    torch.testing.assert_close(result["data_loss"], torch.tensor(5.0 / 3.0 + 1.5))
    assert result["sign_loss"] == 0
    physical = model.predict_physical(latent)
    torch.testing.assert_close(physical["emission"], torch.full((4,), 100.0))
    torch.testing.assert_close(physical["uptake"], torch.full((4,), -5.0))
    metrics = run_epoch(model, encoder_fixture(), criterion, [batch], torch.device("cpu"), None)
    assert metrics["by_source"]["TEM"]["emission"]["rmse"] == pytest.approx((500.0 / 3.0) ** 0.5)
    assert metrics["by_source"]["TEM"]["uptake"]["rmse"] == pytest.approx(2)
    assert metrics["by_task"]["emission"]["r2"] == pytest.approx(1 - 500 / 200)
    assert metrics["site_equal"]["by_task"]["emission"]["normalized_mse"] == pytest.approx(2.25)
    assert metrics["site_equal"]["by_task"]["emission"]["sites"] == 2
    for invalid in (0, 1e-10, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="label normalization"):
            small_model(label_normalization={**statistics, "uptake": {"mean": 0, "std": invalid}})


@pytest.mark.parametrize("precision", [None, torch.bfloat16, torch.float16])
def test_nonfinite_gradient_skips_optimizer_and_signatures(precision):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = small_model(activation="relu").to(device)
    encoder = encoder_fixture().to(device)
    latent = torch.randn(4, 128)
    batch = {**batch_for(latent), "latent": latent}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler(device.type, init_scale=64, enabled=precision == torch.float16)
    before = deepcopy(model.state_dict())
    parameter = model.shared[-1].weight
    hook = parameter.register_hook(lambda gradient: torch.full_like(gradient, torch.inf))
    criterion = MoELoss().to(device)
    metrics = run_epoch(model, encoder, criterion, [batch], device, precision,
                        optimizer=optimizer, scaler=scaler)
    assert metrics["optimizer_steps"] == 0 and metrics["skipped_nonfinite_gradients"] == 1
    assert not optimizer.state
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)
    if scaler.is_enabled():
        assert scaler.get_scale() < 64
    hook.remove()
    metrics = run_epoch(model, encoder, criterion, [batch], device, precision,
                        optimizer=optimizer, scaler=scaler)
    assert metrics["optimizer_steps"] == 1 and model.signatures.weight.sum() > 0
    with pytest.raises(FloatingPointError, match="loss is not finite"):
        run_epoch(model, encoder, criterion, [{**batch, "target": torch.full((4,), 1e30)}],
                  device, precision, optimizer=optimizer, scaler=scaler)


@pytest.mark.parametrize("shared_enabled", [True, False])
@pytest.mark.parametrize("replay, distill", [(False, False), (True, False), (False, True), (True, True)])
def test_independent_replay_and_fixed_teacher(replay, distill, shared_enabled):
    model = small_model(shared_enabled=shared_enabled)
    teacher = _teacher_snapshot(model) if distill else None
    initial_teacher = deepcopy(_teacher_state(teacher))
    latent = torch.randn(4, 128)
    batch = {**batch_for(latent), "latent": latent}
    replay_loader = DataLoader([{**batch, "target_type": ["uptake"] * len(latent)}], collate_fn=lambda rows: rows[0])
    opts = {"replay": {"simulation": {"weight": 0.5}}, "distillation_weight": 0.2 if distill else 0.0,
            "gradient_diagnostic_interval_steps": 1, "task_gradient_cosine": True}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    metrics = run_epoch(model, encoder_fixture(), MoELoss(), [batch] * 2, torch.device("cpu"), None,
                        optimizer=optimizer, options=opts, teacher=teacher,
                        replay_loaders={"simulation": replay_loader} if replay else None)
    assert ("replay_simulation_loss" in metrics) == replay
    assert ("distillation_loss" in metrics) == distill
    assert metrics["batches_by_task"] == {"emission": 2}
    gradients = metrics["gradient_diagnostics"]
    assert gradients["shared_supervised_grad_norm_emission"] > 0
    assert bool(gradients["shared_supervised_grad_norm_uptake"]) == replay
    assert ("task_gradient_cosine" in gradients) == replay
    if replay:
        assert metrics["replay_samples"]["simulation"]["test"]["uptake"] == 8
    if distill:
        assert metrics["distillation_loss"] > 0 and not teacher.training
        model.split_expert(0)
        restored = _teacher_snapshot(model, initial_teacher)
        assert restored.num_experts == teacher.num_experts < model.num_experts
        torch.testing.assert_close(_teacher_state(teacher)["model"], initial_teacher["model"], atol=0, rtol=0)


def test_cache_invalidates_after_in_place_driver_change(tmp_path):
    driver = tmp_path / "large-driver.nc"
    with driver.open("wb") as stream:
        stream.truncate(17 * 1024**2)
    encoder = encoder_fixture(driver)
    cache = save_embedding_cache(tmp_path / "cache", [], encoder.provenance)
    previous = driver.stat()
    with driver.open("r+b") as stream:
        stream.seek(2**23)
        stream.write(b"changed")
    os.utime(driver, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    changed = driver.stat()
    assert (previous.st_size, previous.st_mtime_ns) == (changed.st_size, changed.st_mtime_ns)
    new = {**encoder.provenance, "drivers": driver_inventory(encoder.registry)}
    with pytest.raises(ValueError, match="drivers"):
        _collator({"embedding_mode": "cached", "cache_path": cache}, None, new)


def test_stage_options_and_checkpoint_format(tmp_path):
    config = {"training": {"common": {"learning_rate": 0.01, "task_weights": {"emission": 0.6}},
                           "finetune": {"learning_rate": 0.001, "task_weights": {"uptake": 2.0}}}}
    _, _, _, options = _settings(config, "finetune")
    assert options["learning_rate"] == 0.001 and options["task_weights"] == {"emission": 0.6, "uptake": 2.0}
    assert options["loss"] == "mse" and not options["distillation_weight"]
    assert all(not value["weight"] for value in options["replay"].values())
    for incorrect in ({"encoder": {"freeze": False}}, {"training": {"finetune": {"phases": []}}}):
        with pytest.raises(ValueError, match="Unsupported"):
            _settings(incorrect, "finetune")
    model = small_model()
    _set_training_temperature(model, options, 4)
    assert model.router.temperature == 1.0
    options["temperature_schedule"] = {"kind": "linear", "end": 0.25, "steps": 8}
    for step, expected in ((0, 1.0), (4, 0.625), (8, 0.25), (12, 0.25)):
        _set_training_temperature(model, options, step)
        assert model.router.temperature == expected
    legacy = tmp_path / "old.pt"
    torch.save({"format_version": 1}, legacy)
    with pytest.raises(ValueError, match="feature provider"):
        load_checkpoint(legacy)


@pytest.mark.parametrize("prior", [2**25 - 2, 2**25, 350_000_000])
def test_signature_accumulates_small_mass_at_full_training_scale(prior):
    model = small_model()
    signature = model.signatures
    signature.weight.fill_(prior)
    signature.mean.fill_(10000)
    signature.m2.fill_(prior * 0.125)
    values = torch.tensor([9998, 10000, 10004, 10006, 10008, 10010, 10014, 10016], dtype=torch.float32)
    latent = values[:, None].expand(-1, model.latent_dim)
    route = torch.full((8, 2, model.num_experts), .25)
    route[:, :, 0] = 2**-12
    mask = torch.tensor([[1., 0.]]).expand(8, -1)
    signature.update(latent, route, mask)
    mass = route[:, 0, :].double().sum(0)
    total = prior + mass
    fraction = mass / total
    delta = values.double() - 10000
    torch.testing.assert_close(signature.weight[0], total, rtol=0, atol=0)
    torch.testing.assert_close(signature.mean[0, :, 0], 10000 + fraction * delta.mean(), rtol=0, atol=1e-12)
    expected_var = prior / total * .125 + fraction * delta.square().mean() - (fraction * delta.mean()).square()
    torch.testing.assert_close(signature.variance[0, :, 0], expected_var, rtol=1e-13, atol=1e-14)
    assert signature.distances(latent).dtype == torch.float32
    model.half()
    torch.testing.assert_close(model.signatures.weight[0], total, rtol=0, atol=0)
    assert model.signatures.mean.dtype == torch.float64 and next(model.router.parameters()).dtype == torch.float16


def test_legacy_fp32_signatures_load_and_continue_in_fp64(tmp_path):
    model = small_model()
    model.signatures.weight.fill_(2**25)
    model.signatures.mean.fill_(2.)
    model.signatures.m2.fill_(2**25)
    path = tmp_path / "legacy.pt"
    save_checkpoint(path, model, encoder_fixture(), {}, stage="pretrain")
    payload = load_checkpoint(path)
    assert payload["signature_statistics_dtype"] == "float64"
    payload["format_version"] = 3
    payload.pop("signature_statistics_dtype")
    for name in ("weight", "mean", "m2"):
        key = f"signatures.{name}"
        payload["model"][key] = payload["model"][key].float()
    torch.save(payload, path)
    restored = restore_model(load_checkpoint(path))
    assert restored.signatures.weight.dtype == torch.float64
    assert torch.equal(restored.signatures.variance, torch.ones_like(restored.signatures.mean))
    mask = torch.tensor([[1., 0.]]).expand(8, -1)
    restored.signatures.update(torch.ones((8, model.latent_dim)), torch.full((8, 2, 4), .25), mask)
    assert torch.equal(restored.signatures.weight[0], torch.full((4,), 2**25 + 2, dtype=torch.float64))
    save_checkpoint(path, restored, encoder_fixture(), {}, stage="pretrain")
    reloaded = restore_model(load_checkpoint(path))
    assert torch.equal(reloaded.signatures.weight, restored.signatures.weight)
