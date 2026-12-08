from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from encoding import QuerySpec
from moe.checkpoint import load_checkpoint, restore_encoder, restore_model
from moe.growth import CandidateTrainer, GrowthManager
from moe.growth_run import _copy_live_optimizer_state, fit_with_growth
from moe.model import ContinualMethaneMoE, MoELoss
from moe.training import _optimizer, _settings


class CachedProvider(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent_dim = 1
        self.provenance = {
            "feature_provider": "synthetic", "feature_definition": {"kind": "synthetic"},
            "feature_definition_sha256": "definition", "normalization": {"kind": "identity"},
            "normalization_sha256": "normalization", "input_dimension": 1,
            "feature_sha256": "synthetic-feature",
        }

    def accept_cached(self, features):
        return features


class CachedSamples(Dataset):
    streaming = False

    def __init__(self, count, month=1):
        self.count = count
        self.month = month
        self.segments = [self]
        self.provenance = {"kind": "synthetic", "count": count}

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        day = index + 1
        return {
            "latent": torch.tensor([float(index % 3 - 1)]),
            "target": float(index % 3 == 2),
            "target_type": 0,
            "source": "synthetic",
            "product": "synthetic",
            "site_id": f"site-{index % 2}",
            "query": QuerySpec(40, -90, f"2020-{self.month:02d}-{day:02d}",
                               f"2020-{self.month:02d}-{day + 1:02d}"),
        }


def collate_samples(rows):
    return {
        "latent": torch.stack([row["latent"] for row in rows]),
        "target": torch.tensor([row["target"] for row in rows]),
        "target_type": torch.tensor([row["target_type"] for row in rows]),
        "sample_weight": torch.ones(len(rows)),
        "quality_mask": torch.ones(len(rows), dtype=torch.bool),
        **{key: [row[key] for row in rows] for key in ("source", "product", "site_id", "query")},
    }


def assert_model_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        if isinstance(left[key], torch.Tensor):
            assert torch.equal(left[key], right[key]), key
        else:
            assert left[key] == right[key], key


def test_continued_fixed_candidate_copies_optimizer_moments_independently():
    model = ContinualMethaneMoE(latent_dim=1, initial_num_experts=1,
                                shared_hidden_dims=(), expert_hidden_dims=(),
                                router_hidden_dims=(), signature_guided_routing=False)
    live_optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    live_optimizer.zero_grad()
    model(torch.ones(4, 1))["emission"].square().mean().backward()
    live_optimizer.step()
    candidate = CandidateTrainer(model, mode="fixed_k_continued")
    candidate_optimizer = torch.optim.AdamW(candidate.trainable_parameters(), lr=0.001)
    _copy_live_optimizer_state(model, live_optimizer, candidate, candidate_optimizer)
    for name, source in model.named_parameters():
        target = candidate.model.get_parameter(name)
        if source not in live_optimizer.state:
            continue
        for key, value in live_optimizer.state[source].items():
            assert torch.equal(candidate_optimizer.state[target][key], value)
    target = next(iter(candidate.model.parameters()))
    source = next(iter(model.parameters()))
    candidate_optimizer.state[target]["exp_avg"].add_(1)
    assert not torch.equal(candidate_optimizer.state[target]["exp_avg"],
                           live_optimizer.state[source]["exp_avg"])


def test_monitor_only_cached_growth_resume_matches_continuous(tmp_path):
    config = {"training": {"common": {
        "device": "cpu", "batch_size": 4, "epochs": 2, "training_seed": 23,
        "optimizer": "adamw", "scheduler": "none", "learning_rate": 0.01,
        "growth": {"mode": "monitor", "warmup_steps": 0, "monitoring_interval_steps": 1,
                   "min_samples": 4},
        "training_probe_batches_per_product": 1,
    }}}
    _, _, _, options = _settings(config, "finetune")
    torch.manual_seed(11)
    initial = ContinualMethaneMoE(
        latent_dim=1, initial_num_experts=1, expert_hidden_dims=(),
        shared_hidden_dims=(), router_hidden_dims=(), signature_guided_routing=False,
    )
    train = DataLoader(CachedSamples(8), batch_size=4, collate_fn=collate_samples,
                       generator=torch.Generator())
    validation = DataLoader(CachedSamples(4), batch_size=4, collate_fn=collate_samples,
                            generator=torch.Generator())

    def fit(directory, epochs, checkpoint=None):
        current_options = {**options, "epochs": epochs}
        model = deepcopy(initial) if checkpoint is None else restore_model(checkpoint)
        provider = CachedProvider()
        if checkpoint is not None:
            restore_encoder(provider, checkpoint)
        criterion = MoELoss(label_normalization=model.label_normalization)
        return fit_with_growth(
            model, provider, criterion, (train, validation), {}, None, config, current_options,
            "finetune", checkpoint, None, torch.device("cpu"), None, directory,
            [] if checkpoint is None else list(checkpoint["progress"]["history"]),
            {"train": train.dataset.provenance, "validation": validation.dataset.provenance},
        )

    reference = fit(tmp_path / "reference", 2)
    partial = fit(tmp_path / "resumed", 1)
    resumed = fit(tmp_path / "resumed", 2, load_checkpoint(partial["checkpoint"]))
    full_state = load_checkpoint(reference["checkpoint"])
    resumed_state = load_checkpoint(resumed["checkpoint"])
    assert_model_equal(full_state["model"], resumed_state["model"])
    torch.testing.assert_close(full_state["optimizer"], resumed_state["optimizer"], rtol=0, atol=0)
    assert full_state["growth"] == resumed_state["growth"]
    assert full_state["expert_count"] == resumed_state["expert_count"] == 1
    assert all(event["status"] == "monitor_only" for event in resumed_state["growth"]["history"])


def test_rejected_growth_keeps_live_cached_training_unchanged(tmp_path):
    base = {"training": {"common": {
        "device": "cpu", "batch_size": 4, "epochs": 1, "training_seed": 31,
        "optimizer": "adamw", "scheduler": "none", "learning_rate": 0.01,
        "candidate_steps": 1, "training_probe_batches_per_product": 1,
        "historical_probe_batches_per_product": 1,
        "growth": {"mode": "monitor", "warmup_steps": 0, "monitoring_interval_steps": 1,
                   "plateau_window": 1, "min_relative_improvement": 1.0,
                   "min_samples": 4, "min_validation_samples": 4, "min_replay_samples": 4,
                   "min_time_periods": 1, "min_contexts": 2,
                   "min_effect_size": 1e9, "complexity_penalty": 0.0,
                   "max_historical_degradation": 0.0, "min_improved_fraction": 0.5},
    }}}
    torch.manual_seed(17)
    initial = ContinualMethaneMoE(
        latent_dim=1, initial_num_experts=1, expert_hidden_dims=(),
        shared_hidden_dims=(), router_hidden_dims=(), signature_guided_routing=False,
    )
    train = DataLoader(CachedSamples(16), batch_size=4, collate_fn=collate_samples,
                       generator=torch.Generator())
    validation = DataLoader(CachedSamples(4, month=2), batch_size=4, collate_fn=collate_samples,
                            generator=torch.Generator())
    historical = DataLoader(CachedSamples(4, month=3), batch_size=4, collate_fn=collate_samples,
                            generator=torch.Generator())

    def fit(directory, mode):
        config = deepcopy(base)
        config["training"]["common"]["growth"]["mode"] = mode
        _, _, _, options = _settings(config, "finetune")
        model = deepcopy(initial)
        return fit_with_growth(
            model, CachedProvider(), MoELoss(label_normalization=model.label_normalization),
            (train, validation), {}, historical, config, options, "finetune", None, None,
            torch.device("cpu"), None, directory, [],
            {"train": train.dataset.provenance, "validation": validation.dataset.provenance},
            historical_panels={"synthetic_history": historical},
        )

    monitored = load_checkpoint(fit(tmp_path / "monitor", "monitor")["checkpoint"])
    evaluated = load_checkpoint(fit(tmp_path / "evaluate", "evaluate")["checkpoint"])
    decisions = [row for row in evaluated["progress"]["history"] if row.get("event") == "growth"]
    assert decisions and all(row["decision"]["status"] == "rejected" for row in decisions)
    assert all(row["historical_stage_validation"]["synthetic_history"]["live"]["samples"] == 4
               for row in decisions)
    assert_model_equal(monitored["model"], evaluated["model"])
    torch.testing.assert_close(monitored["optimizer"], evaluated["optimizer"], rtol=0, atol=0)
    assert torch.equal(monitored["rng"]["torch"], evaluated["rng"]["torch"])
    assert evaluated["expert_count"] == 1


def test_accepted_growth_recovers_with_child_optimizer_state(tmp_path, monkeypatch):
    config = {"training": {"common": {
        "device": "cpu", "batch_size": 4, "epochs": 1, "training_seed": 41,
        "optimizer": "adamw", "scheduler": "none", "learning_rate": 0.01,
        "max_experts": 2, "candidate_steps": 2,
        "training_probe_batches_per_product": 1,
        "historical_probe_batches_per_product": 1,
        "growth": {"mode": "evaluate", "warmup_steps": 0, "monitoring_interval_steps": 1,
                   "plateau_window": 1, "min_relative_improvement": 1.0,
                   "min_samples": 4, "min_validation_samples": 4, "min_replay_samples": 4,
                   "min_time_periods": 1, "min_contexts": 2},
    }}}
    _, _, _, options = _settings(config, "finetune")
    torch.manual_seed(29)
    initial = ContinualMethaneMoE(
        latent_dim=1, initial_num_experts=1, expert_hidden_dims=(),
        shared_hidden_dims=(), router_hidden_dims=(), signature_guided_routing=False,
    )
    train = DataLoader(CachedSamples(16), batch_size=4, collate_fn=collate_samples,
                       generator=torch.Generator())
    validation = DataLoader(CachedSamples(4, month=2), batch_size=4, collate_fn=collate_samples,
                            generator=torch.Generator())
    historical = DataLoader(CachedSamples(4, month=3), batch_size=4, collate_fn=collate_samples,
                            generator=torch.Generator())
    captured = {}

    def accept_for_recovery_test(self, model, candidates, target_validation, historical_validation,
                                 *, proposal, training_reports, paired_improvement, step, birth_checkpoint,
                                 historical_stage_validation):
        growing = candidates["growing_k"]
        assert growing.model.num_experts == 2
        assert all(torch.equal(old, cloned) for old, cloned in zip(
            model.experts[0].parameters(), growing.model.experts[0].parameters()))
        assert all(parameter.grad is None for parameter in growing.model.experts[0].parameters())
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                   for parameter in growing.model.experts[1].parameters())
        assert any(not torch.equal(parent, child) for parent, child in zip(
            model.experts[0].parameters(), growing.model.experts[1].parameters()))
        assert len({(report["optimizer_steps"], report["samples"], report["member_sha256"])
                    for report in training_reports.values()}) == 1
        selected = growing.promote()
        selected.expert_records[-1]["status"] = "active"
        self.cooldown_until = step + self.cooldown_steps
        event = {"status": "accepted", "proposal_id": proposal["proposal_id"],
                 "expert_count": selected.num_experts}
        self.history.append(event)
        captured["candidate_id"] = proposal["candidate_id"]
        return selected, event

    monkeypatch.setattr(GrowthManager, "decide_comparison", accept_for_recovery_test)

    def fit(epochs, checkpoint=None):
        current_options = {**options, "epochs": epochs}
        model = deepcopy(initial) if checkpoint is None else restore_model(checkpoint)
        provider = CachedProvider()
        if checkpoint is not None:
            restore_encoder(provider, checkpoint)
        return fit_with_growth(
            model, provider, MoELoss(label_normalization=model.label_normalization),
            (train, validation), {}, historical, config, current_options, "finetune", checkpoint,
            None, torch.device("cpu"), None, tmp_path / "accepted",
            [] if checkpoint is None else list(checkpoint["progress"]["history"]),
            {"train": train.dataset.provenance, "validation": validation.dataset.provenance},
        )

    first = fit(1)
    birth = load_checkpoint(tmp_path / "accepted" / f"birth-{captured['candidate_id']}.pt")
    before = load_checkpoint(tmp_path / "accepted" / f"before-{captured['candidate_id']}.pt")
    assert before["expert_ids"] == birth["expert_ids"][:-1]
    assert before["progress"]["optimizer_steps"] == birth["progress"]["optimizer_steps"]
    assert not any(row.get("event") == "growth" for row in before["progress"]["history"])
    event = birth["progress"]["history"][-1]
    assert event["decision"]["status"] == "accepted"
    assert event["before_checkpoint"].endswith(f"before-{captured['candidate_id']}.pt")
    assert birth["expert_count"] == 2
    birth_model = restore_model(birth)
    birth_optimizer = _optimizer(birth_model, MoELoss(label_normalization=birth_model.label_normalization), options)
    birth_optimizer.load_state_dict(birth["optimizer"])
    assert all(parameter in birth_optimizer.state for parameter in birth_model.experts[1].parameters())
    resumed = fit(2, load_checkpoint(first["checkpoint"]))
    final = load_checkpoint(resumed["checkpoint"])
    assert final["expert_count"] == 2
    assert final["progress"]["optimizer_steps"] > birth["progress"]["optimizer_steps"]
    assert any(not torch.equal(birth["model"][key], final["model"][key])
               for key in birth["model"] if key.startswith("experts.1.") and isinstance(birth["model"][key], torch.Tensor))


@pytest.mark.parametrize("new_pattern", [False, True])
def test_synthetic_growth_requires_advantage_over_fixed_k(new_pattern):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    inputs = torch.linspace(-1, 1, 128)[:, None]
    target = (torch.where(inputs[:, 0] < 0, 2 * inputs[:, 0], -2 * inputs[:, 0])
              if new_pattern else 2 * inputs[:, 0])
    model = ContinualMethaneMoE(
        latent_dim=1, initial_num_experts=1, shared_hidden_dims=(),
        expert_hidden_dims=(), router_hidden_dims=(), signature_guided_routing=False,
    ).eval()
    with torch.no_grad():
        model.shared[0].weight.fill_(2)
        model.shared[0].bias.zero_()
        model.experts[0][0].weight.zero_()
        model.experts[0][0].bias.zero_()
    candidates = {mode: CandidateTrainer(model, 0, "expert_g000000", mode)
                  for mode in ("router_only", "fixed_k", "fixed_k_continued", "growing_k")}
    for candidate in candidates.values():
        optimizer = torch.optim.Adam(candidate.trainable_parameters(), lr=0.02)
        for _ in range(300):
            optimizer.zero_grad()
            loss = (candidate.model(inputs)["emission"] - target).square().mean()
            loss.backward()
            optimizer.step()

    def report(active, selected):
        with torch.no_grad():
            output = active(inputs[selected])
            error = (output["emission"] - target[selected]).square()
            row = {"samples": int(selected.sum()), "normalized_mse": float(error.mean())}
            return {"samples": row["samples"], "weighted_normalized_mse": row["normalized_mse"],
                    "by_task": {"emission": row}, "by_product": {"synthetic": row},
                    "by_source": {"synthetic": {"emission": row}},
                    "expert_weights": {"emission": output["routing"][:, 0].mean(dim=0).tolist()}}

    all_rows = torch.ones(len(inputs), dtype=torch.bool)
    old_rows = inputs[:, 0] < 0
    target_validation = {"live": report(model, all_rows)}
    historical_validation = {"live": report(model, old_rows)}
    for mode, candidate in candidates.items():
        target_validation[mode] = report(candidate.model, all_rows)
        historical_validation[mode] = report(candidate.model, old_rows)
    best_fixed = min(("router_only", "fixed_k", "fixed_k_continued"),
                     key=lambda mode: target_validation[mode]["weighted_normalized_mse"])
    with torch.no_grad():
        growing_error = (candidates["growing_k"].model(inputs)["emission"] - target).square()
        fixed_error = (candidates[best_fixed].model(inputs)["emission"] - target).square()
        wins = int((growing_error < fixed_error).sum())
    paired = {"samples": len(inputs), "improved_samples": wins,
              "median_gain": float((fixed_error - growing_error).median()),
              "by_task": {"emission": {"samples": len(inputs), "improved_samples": wins}}}
    reports = {mode: {"optimizer_steps": 300, "samples": 300 * len(inputs),
                      "member_sha256": "same_synthetic_members", "skipped_nonfinite_gradients": 0,
                      "seconds": 1.0} for mode in candidates}
    manager = GrowthManager(max_experts=2, min_validation_samples=32, min_replay_samples=32,
                            monitor_only=False, min_effect_size=0.1, complexity_penalty=0,
                            max_historical_degradation=0.1, min_improved_fraction=0.5)
    selected, decision = manager.decide_comparison(
        model, candidates, target_validation, historical_validation,
        proposal={"proposal_id": 0, "candidate_id": "expert_g000000",
                  "parent_expert_id": "expert_0000", "task": "emission"},
        training_reports=reports, paired_improvement=paired, step=300,
    )
    assert (decision["status"] == "accepted") is new_pattern
    assert selected.num_experts == (2 if new_pattern else 1)
    if new_pattern:
        degraded_stage = deepcopy(historical_validation)
        for name in ("by_task", "by_product"):
            key = "emission" if name == "by_task" else "synthetic"
            degraded_stage["growing_k"][name][key]["normalized_mse"] = (
                degraded_stage["live"][name][key]["normalized_mse"] + 1.0)
        degraded_stage["growing_k"]["by_source"]["synthetic"]["emission"]["normalized_mse"] = (
            degraded_stage["live"]["by_source"]["synthetic"]["emission"]["normalized_mse"] + 1.0)
        stage_manager = GrowthManager(max_experts=2, min_validation_samples=32, min_replay_samples=32,
                                      monitor_only=False, min_effect_size=0.1, complexity_penalty=0,
                                      max_historical_degradation=0.1, min_improved_fraction=0.5)
        retained, stage_decision = stage_manager.decide_comparison(
            model, candidates, target_validation, historical_validation,
            proposal={"proposal_id": 1, "candidate_id": "expert_g000000",
                      "parent_expert_id": "expert_0000", "task": "emission"},
            training_reports=reports, paired_improvement=paired, step=300,
            historical_stage_validation={"earlier": historical_validation, "later": degraded_stage},
        )
        assert retained is model and stage_decision["status"] == "rejected"
        assert any(reason.startswith("historical_stage_degradation:later:")
                   for reason in stage_decision["reasons"])
        short_reports = deepcopy(reports)
        for report in short_reports.values():
            report["requested_optimizer_steps"] = report["optimizer_steps"] + 1
        budget_manager = GrowthManager(max_experts=2, min_validation_samples=32, min_replay_samples=32,
                                       monitor_only=False, min_effect_size=0.1, complexity_penalty=0,
                                       max_historical_degradation=0.1, min_improved_fraction=0.5)
        retained, budget_decision = budget_manager.decide_comparison(
            model, candidates, target_validation, historical_validation,
            proposal={"proposal_id": 2, "candidate_id": "expert_g000000",
                      "parent_expert_id": "expert_0000", "task": "emission"},
            training_reports=short_reports, paired_improvement=paired, step=300,
        )
        assert retained is model and "candidate_budget_not_met" in budget_decision["reasons"]
