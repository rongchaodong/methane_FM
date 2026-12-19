from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from encoding import QuerySpec
from moe.checkpoint import load_checkpoint, restore_encoder, restore_model
from moe.growth import CandidateTrainer, GrowthManager
from moe.growth_run import GrowthEvaluation, _copy_live_optimizer_state, _paired_improvement, fit_with_growth
from moe.model import ContinualMethaneMoE, MoELoss
from moe.training import ObservationBatchSampler, _optimizer, _pass_batches, _settings, _verify_observation_sampling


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


def test_observation_resume_preserves_order_with_persistent_workers():
    class Members(Dataset):
        provenance = {"kind": "synthetic", "members": 28267}

        def __len__(self):
            return self.provenance["members"]

        def __getitem__(self, index):
            return index

    def loader():
        members = Members()
        return DataLoader(members, batch_sampler=ObservationBatchSampler(members, 512, 42),
                          num_workers=4, persistent_workers=True, generator=torch.Generator())

    uninterrupted = loader()
    first = torch.cat(list(_pass_batches(uninterrupted, 42)))
    boundary = {"epoch": 1, "observation_sampling": uninterrupted.batch_sampler.progress(0, 56)}
    second = torch.cat(list(_pass_batches(uninterrupted, 43)))
    assert not torch.equal(first, second)
    torch.testing.assert_close(second.sort().values, torch.arange(len(uninterrupted.dataset)))
    restarted = loader()
    _verify_observation_sampling(restarted, boundary, 42)
    torch.testing.assert_close(torch.cat(list(_pass_batches(restarted, 43))), second)
    for step in (75, 100):
        cursor = step - 56
        restarted = loader()
        progress = {"epoch": 1, "observation_sampling": uninterrupted.batch_sampler.progress(1, cursor)}
        _verify_observation_sampling(restarted, progress, 42, cursor)
        tail = torch.cat(list(_pass_batches(restarted, 43, cursor)))
        torch.testing.assert_close(torch.cat((second[:cursor * 512], tail)), second)
        with pytest.raises(ValueError, match="committed Training cursor"):
            _verify_observation_sampling(restarted, progress, 42, cursor - 1)


def test_target_paired_wins_use_target_best_fixed_candidate():
    class Errors(nn.Module):
        def __init__(self, squared_errors):
            super().__init__()
            self.errors = torch.tensor(squared_errors).sqrt()

        def forward(self, index):
            return dict.fromkeys(("emission", "uptake"), self.errors[index[:, 0].long()])

    errors = {"router_only": [3.] * 10, "fixed_k": [0., 0., 0., 0., 10.] + [2.] * 5,
              "fixed_k_continued": [1., 1., 1., 1., 8.] + [1.] * 5,
              "growing_k": [0.2, 0.2, 0.2, 0.2, 4.] + [0.1] * 5}
    candidates = {name: SimpleNamespace(model=Errors(values)) for name, values in errors.items()}
    validation = {name: {"weighted_normalized_mse": sum(values) / 10,
                         "by_task": {"uptake": {"normalized_mse": sum(values[:5]) / 5}}}
                  for name, values in errors.items()}
    batch = {"latent": torch.arange(10).repeat_interleave(32)[:, None], "target": torch.zeros(320),
             "target_type": torch.tensor([1] * 160 + [0] * 160), "source": ["synthetic"] * 320,
             "sample_weight": torch.ones(320), "quality_mask": torch.ones(320, dtype=torch.bool)}
    paired = _paired_improvement(candidates, validation, "uptake", CachedProvider(), MoELoss(),
                                 [batch], torch.device("cpu"), None)
    assert paired["overall"]["comparator_id"] == "fixed_k_continued"
    assert paired["overall"]["win_rate"] == 1.0
    assert paired["target_task"]["comparator_id"] == "fixed_k"
    assert paired["target_task"]["samples"] == 160
    assert paired["target_task"]["win_rate"] == 0.20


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


def test_formal_simulation_growth_changes_only_candidate_and_output_options():
    from encoding.training import load_config

    base = load_config("moe/configs/moe.yaml")
    candidate = load_config("moe/configs/moe_simulation_growth.yaml")
    fixed, growing = _settings(base, "pretrain"), _settings(candidate, "pretrain")
    assert fixed[:3] == growing[:3]
    changes = {key for key, value in fixed[3].items() if value != growing[3][key]}
    assert changes == {"output_dir", "growth", "max_experts", "candidate_steps",
                       "training_probe_batches_per_product", "growth_validation_probe_batches_per_product"}
    assert growing[3]["growth"]["mode"] == "evaluate"
    assert fixed[3]["samples_per_epoch"] == growing[3]["samples_per_epoch"] == 2_000_000
    candidate["training"]["pretrain"]["growth"]["min_effect_size"] = None
    with pytest.raises(ValueError, match="min_effect_size"):
        _settings(candidate, "pretrain")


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


def test_observation_early_stopping_uses_full_validation_and_resumes(tmp_path, monkeypatch):
    from moe import training

    config = {"training": {"common": {
        "device": "cpu", "batch_size": 4, "epochs": 8, "patience": 2, "min_delta": 0.1,
        "validation_probe_batches_per_product": 1,
        "growth": {"mode": "monitor", "warmup_steps": 100},
    }}}
    _, _, _, options = _settings(config, "finetune")
    train = DataLoader(CachedSamples(8), batch_size=4, collate_fn=collate_samples,
                       generator=torch.Generator())
    validation = DataLoader(CachedSamples(8, month=2), batch_size=4, collate_fn=collate_samples,
                            generator=torch.Generator())
    initial = ContinualMethaneMoE(latent_dim=1, initial_num_experts=1,
                                 expert_hidden_dims=(), shared_hidden_dims=())
    scores = iter([1.0, 0.97, 0.94])
    run_epoch = training.run_epoch

    def controlled_score(model, provider, criterion, batches, *args, **kwargs):
        metrics = run_epoch(model, provider, criterion, batches, *args, **kwargs)
        if kwargs.get("optimizer") is None:
            assert batches is validation and metrics["samples"] == 8
            metrics["weighted_normalized_mse"] = next(scores)
        return metrics

    monkeypatch.setattr(training, "run_epoch", controlled_score)

    def fit(saved=None, stop=None):
        model = deepcopy(initial) if saved is None else restore_model(saved)
        return fit_with_growth(
            model, CachedProvider(), MoELoss(label_normalization=model.label_normalization),
            (train, validation), {}, None, config, options, "finetune", saved, None,
            torch.device("cpu"), None, tmp_path, [] if saved is None else list(saved["progress"]["history"]),
            {}, stop_after_steps=stop,
        )

    partial = load_checkpoint(fit(stop=4)["checkpoint"])
    assert partial["progress"]["epoch"] == partial["progress"]["best_epoch"] == 1
    last = load_checkpoint(fit(partial)["checkpoint"])
    best = load_checkpoint(tmp_path / "best.pt")
    assert last["progress"]["epoch"] == best["progress"]["best_epoch"] == 3
    assert last["progress"]["stale_epochs"] == 2
    assert last["progress"]["history"][-1]["early_stopping"]["stopped"]
    assert last["progress"]["best_epoch_score"] == 1.0
    assert last["progress"]["best_score"] == 0.94
    assert load_checkpoint(fit(last)["checkpoint"])["progress"]["optimizer_steps"] == 6


def test_unscreened_proposal_keeps_diagnostics_ranking_and_safety_checks():
    model = ContinualMethaneMoE(latent_dim=1, initial_num_experts=2, shared_enabled=False)
    model.signatures.weight.fill_(1)
    samples = CachedSamples(8)
    batch = collate_samples([samples[i] for i in range(len(samples))])
    batch["target_type"][4:] = 1
    batch["target"].zero_()
    batch["site_id"] = ["single"] * 8
    output = {"latent": torch.tensor([[-1.], [1.], [0.], [0.]] * 2),
              "emission": torch.tensor([-1., 1., 0., 0.] * 2),
              "uptake": torch.tensor([-2., 2., 0., 0.] * 2)}
    options = dict(min_samples=6, candidate_fraction=0.5, min_time_periods=3, min_contexts=3,
                   max_environment_dispersion_ratio=1.25, min_signed_residual_consistency=0.6,
                   warmup_steps=0, monitor_only=False)

    def propose(manager):
        return manager.propose(model, output, batch, MoELoss(), step=1, monitor_event={"triggered": True})

    assert not propose(GrowthManager(**options))["ready"]
    screened = propose(GrowthManager(**{**options, "min_samples": 2}))
    assert not screened["ready"]
    manager = GrowthManager(**options, proposal_screening=False)
    assert manager.monitor(1, 1., 5, 2)["status"] == "pending_insufficient_data"
    proposal = propose(manager)
    assert proposal["ready"] and proposal["task"] == "uptake"
    assert proposal["task_evidence"] == screened["task_evidence"]
    assert proposal["hard_samples"] == 2 and proposal["task_samples"] == 4
    assert proposal["time_periods"] == proposal["contexts"] == 1
    assert proposal["environment_dispersion_ratio"] == pytest.approx(2.)
    assert proposal["residual_sign_counts"] == {"positive": 1, "negative": 1}
    assert proposal["residual_sign_consistency"] == 0.5
    hard = propose(GrowthManager(**options, proposal_screening=False, hard_sample_training=True))
    assert sorted(hard["hard_indices"]) == [4, 5]
    assert "hard_indices" not in proposal
    assert not propose(GrowthManager(**options, proposal_screening=False, max_experts=2))["ready"]
    model.signatures.weight[1].zero_()
    assert propose(manager)["task"] == "emission"
    output["emission"][0] = torch.nan
    assert not propose(manager)["ready"]
    batch["quality_mask"].zero_()
    assert not propose(manager)["task_evidence"]


def test_independent_signature_uses_only_new_responsibilities():
    model = ContinualMethaneMoE(latent_dim=1, initial_num_experts=2, shared_enabled=False).eval()
    model.signatures.weight.fill_(120)
    model.signatures.mean.fill_(3)
    model.signatures.m2.fill_(60)
    x = torch.tensor([[-1.], [1.], [5.]])
    candidate = CandidateTrainer(model, 1)
    assert candidate.start_independent_signature(x, 1) < 1e-6
    sig = candidate.model.signatures
    assert not sig.initialized[:, 2].any()
    routing = torch.tensor([[[.25, .5, .25]], [[.25, .25, .5]], [[0., 0., 1.]]]).expand(-1, 2, -1)
    sig.update(x, routing, torch.tensor([[0., 1.], [0., 1.], [0., 0.]]), expert_indices=[2])
    for field in sig.statistics:
        assert torch.equal(getattr(sig, field)[:, :2], getattr(model.signatures, field))
    assert sig.initialized[:, 2].tolist() == [False, True]
    assert sig.weight[1, 2].item() == .75
    assert sig.mean[1, 2].item() == pytest.approx(1 / 3)
    assert sig.variance[1, 2].item() == pytest.approx(8 / 9)
    assert torch.isfinite(sig.distances(x)).all()
    promoted = candidate.promote()
    restored = ContinualMethaneMoE.from_metadata(promoted.metadata())
    restored.load_state_dict(promoted.state_dict())
    assert_model_equal(promoted.state_dict(), restored.state_dict())
    restored.signatures.update(x, routing, torch.ones(3, 2))
    assert restored.signatures.initialized.all()
    assert (restored.signatures.weight[:, :2] > 120).all()


@pytest.mark.parametrize("screening, shared, guided, selection, hard", [
    (True, True, False, "nearest", False), (False, False, True, "nearest", False),
    (False, False, True, "all", False), (False, False, True, "all", True),
])
def test_rejected_growth_keeps_live_cached_training_unchanged(tmp_path, screening, shared, guided, selection, hard):
    count = 3 if selection == "all" else 1
    base = {"training": {"common": {
        "device": "cpu", "batch_size": 4, "epochs": 1, "training_seed": 31,
        "optimizer": "adamw", "scheduler": "plateau", "learning_rate": 0.01,
        "candidate_steps": 1, "training_probe_batches_per_product": 1,
        "historical_probe_batches_per_product": 1,
        "growth": {"mode": "monitor", "warmup_steps": 0, "monitoring_interval_steps": 1,
                   "plateau_window": 1, "min_relative_improvement": 1.0,
                   "min_samples": 4, "min_validation_samples": 4, "min_replay_samples": 4,
                   "proposal_screening": screening, "parent_selection": selection,
                   "hard_sample_training": hard, "independent_child_signature": hard,
                   "require_live_improvement": hard,
                   "min_time_periods": 1 if screening else 3, "min_contexts": 2,
                   "min_effect_size": 1e9, "complexity_penalty": 0.0,
                   "max_historical_degradation": 0.0, "min_improved_fraction": 0.5},
    }}}
    torch.manual_seed(17)
    initial = ContinualMethaneMoE(
        latent_dim=1, initial_num_experts=count, expert_hidden_dims=(), shared_enabled=shared,
        shared_hidden_dims=(), router_hidden_dims=(), signature_guided_routing=guided,
    )
    train = DataLoader(CachedSamples(16), batch_size=4, collate_fn=collate_samples,
                       generator=torch.Generator())
    validation = DataLoader(CachedSamples(4, month=2), batch_size=4, collate_fn=collate_samples,
                            generator=torch.Generator())
    historical = DataLoader(CachedSamples(4, month=3), batch_size=4, collate_fn=collate_samples,
                            generator=torch.Generator())

    def fit(directory, mode, resume=None):
        config = deepcopy(base)
        config["training"]["common"]["growth"]["mode"] = mode
        _, _, _, options = _settings(config, "finetune")
        model = restore_model(resume) if resume else deepcopy(initial)
        return fit_with_growth(
            model, CachedProvider(), MoELoss(label_normalization=model.label_normalization),
            (train, validation), {}, historical, config, options, "finetune", resume, None,
            torch.device("cpu"), None, directory, list(resume["progress"]["history"]) if resume else [],
            {"train": train.dataset.provenance, "validation": validation.dataset.provenance},
            historical_panels={"synthetic_history": historical},
        )

    monitored = load_checkpoint(fit(tmp_path / "monitor", "monitor")["checkpoint"])
    evaluated = load_checkpoint(fit(tmp_path / "evaluate", "evaluate")["checkpoint"])
    decisions = [row for row in evaluated["progress"]["history"] if row.get("event") == "growth"]
    assert decisions and all(row["decision"]["status"] == "rejected" for row in decisions)
    if not screening:
        assert all(row["proposal"]["hard_samples"] == 1 for row in decisions)
        assert all(report["samples"] == (1 if hard else 4)
                   for row in decisions for report in row["training_reports"].values())
    if hard:
        before = load_checkpoint(tmp_path / "evaluate" / "before-expert_g000000.pt")
        resumed = load_checkpoint(fit(tmp_path / "resume", "evaluate", before)["checkpoint"])
        first = next(x for x in resumed["progress"]["history"] if x["event"] == "growth")
        assert first["proposal"]["hard_indices"] == decisions[0]["proposal"]["hard_indices"]
        assert first["hard_training"] == decisions[0]["hard_training"]
        assert first["target_validation"]["live"]["samples"] == 4
        assert_model_equal(evaluated["model"], resumed["model"])
        for trial in first["parent_candidates"]:
            reports = trial["evidence"]["training_reports"]
            assert len({r["member_sha256"] for r in reports.values()}) == 1
            assert reports["growing_k"]["child_initialized"] == [True, False]
    assert all(row["historical_stage_validation"]["synthetic_history"]["live"]["samples"] == 4
               for row in decisions)
    assert_model_equal(monitored["model"], evaluated["model"])
    torch.testing.assert_close(monitored["optimizer"], evaluated["optimizer"], rtol=0, atol=0)
    assert monitored["scheduler"] == evaluated["scheduler"]
    assert torch.equal(monitored["rng"]["torch"], evaluated["rng"]["torch"])
    assert evaluated["expert_count"] == count
    if selection == "all":
        for row in decisions:
            assert row["decision"]["selected_parent_expert_id"] is None
            assert len(row["parent_candidates"]) == count
            assert all(not p["passed"] and not p["selected"] for p in row["parent_candidates"])
            assert row["candidate_cost"]["optimizer_steps"] == 3 + count


def test_all_parents_share_controls_and_promote_only_lowest_passing_loss(tmp_path, monkeypatch):
    settings = {"training": {"common": {
        "device": "cpu", "batch_size": 4, "candidate_steps": 2,
        "training_probe_batches_per_product": 1, "growth_validation_probe_batches_per_product": 1,
    }}}
    _, _, _, options = _settings(settings, "finetune")
    torch.manual_seed(31)
    model = ContinualMethaneMoE(latent_dim=1, initial_num_experts=4, shared_enabled=False)
    criterion = MoELoss(label_normalization=model.label_normalization)
    optimizer = _optimizer(model, criterion, options)
    loaders = [DataLoader(CachedSamples(4, month=m), batch_size=4, collate_fn=collate_samples)
               for m in (1, 2)]
    growth = GrowthManager(parent_selection="all", proposal_screening=False, monitor_only=False)
    evaluation = GrowthEvaluation(growth, CachedProvider(), criterion, loaders, options, torch.device("cpu"),
                                  None, protect_history=False)
    batch = next(iter(loaders[0]))
    model.signatures.weight.fill_(1)
    proposal = growth.propose(model, model(batch["latent"]), batch, criterion, step=10,
                              monitor_event={"triggered": True})
    assert "parent" not in proposal and len(proposal["parent_expert_ids"]) == 4
    original = deepcopy(model.state_dict())
    branches = []

    def assess(live, pool, scores, historical, **kwargs):
        parent = kwargs["proposal"]["parent"]
        assert live is model and parent == len(branches)
        assert all(c.original is live for c in pool.values())
        assert len({q["member_sha256"] for q in kwargs["training_reports"].values()}) == 1
        branches.append(pool)
        # The lowest loss fails another requirement. Two other parents qualify.
        scores["growing_k"]["weighted_normalized_mse"] = [0.1, 0.4, 0.2, 0.3][parent]
        return {"step": 10, "target_validation": scores, "historical_validation": historical,
                "historical_stage_validation": {}}, (["target_task_effect_size"] if parent in (0, 3) else [])

    monkeypatch.setattr(growth, "assess_comparison", assess)
    chosen, child_optimizer, record = evaluation.compare(
        model, optimizer, proposal, loaders[0], {}, None, "finetune", 1, tmp_path / "birth.pt")
    assert len(branches) == 4
    for mode in ("router_only", "fixed_k", "fixed_k_continued"):
        assert len({id(pool[mode]) for pool in branches}) == 1
    assert len({id(pool["growing_k"].model) for pool in branches}) == 4
    assert chosen is branches[2]["growing_k"].model
    assert chosen.expert_records[-1]["parent_expert_id"] == "expert_0002"
    assert all(p in child_optimizer.state for p in chosen.experts[-1].parameters())
    assert [trial["selected"] for trial in record["parent_candidates"]] == [False, False, True, False]
    assert record["candidate_cost"]["optimizer_steps"] == 14
    assert [row["status"] for row in growth.history] == ["proposed", "accepted"]
    assert_model_equal(original, model.state_dict())


@pytest.mark.parametrize("shared_enabled", [True, False])
def test_accepted_growth_recovers_with_child_optimizer_state(tmp_path, monkeypatch, shared_enabled):
    config = {"training": {"common": {
        "device": "cpu", "batch_size": 4, "epochs": 1, "training_seed": 41,
        "optimizer": "adamw", "scheduler": "plateau", "learning_rate": 0.01,
        "max_experts": 2, "candidate_steps": 2,
        "training_probe_batches_per_product": 1,
        "historical_probe_batches_per_product": 1,
        "growth": {"mode": "evaluate", "warmup_steps": 0, "monitoring_interval_steps": 1,
                   "plateau_window": 1, "min_relative_improvement": 1.0,
                   "min_samples": 4, "min_validation_samples": 4, "min_replay_samples": 4,
                   "min_time_periods": 1, "min_contexts": 2, "min_effect_size": 0.0,
                   "complexity_penalty": 0.0, "max_historical_degradation": 0.0,
                   "min_improved_fraction": 0.2},
    }}}
    _, _, _, options = _settings(config, "finetune")
    torch.manual_seed(29)
    initial = ContinualMethaneMoE(
        latent_dim=1, initial_num_experts=1, expert_hidden_dims=(), shared_enabled=shared_enabled,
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

    def fit(epochs, checkpoint=None, directory="accepted"):
        current_options = {**options, "epochs": epochs}
        model = deepcopy(initial) if checkpoint is None else restore_model(checkpoint)
        provider = CachedProvider()
        if checkpoint is not None:
            restore_encoder(provider, checkpoint)
        return fit_with_growth(
            model, provider, MoELoss(label_normalization=model.label_normalization),
            (train, validation), {}, historical, config, current_options, "finetune", checkpoint,
            None, torch.device("cpu"), None, tmp_path / directory,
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
    assert before["progress"]["pending_growth"]["candidate_id"] == captured["candidate_id"]
    assert "pending_growth" not in birth["progress"]
    assert birth["progress"]["growth_cost"] == {"optimizer_steps": 8, "training_samples": 32}
    birth_model = restore_model(birth)
    birth_optimizer = _optimizer(birth_model, MoELoss(label_normalization=birth_model.label_normalization), options)
    birth_optimizer.load_state_dict(birth["optimizer"])
    assert all(parameter in birth_optimizer.state for parameter in birth_model.experts[1].parameters())
    first_final = load_checkpoint(first["checkpoint"])
    for snapshot, directory in ((before, "resume-before"), (birth, "resume-birth")):
        continued = load_checkpoint(fit(1, snapshot, directory)["checkpoint"])
        assert_model_equal(first_final["model"], continued["model"])
        torch.testing.assert_close(first_final["optimizer"], continued["optimizer"], rtol=0, atol=0)
        assert continued["progress"]["growth_cost"] == first_final["progress"]["growth_cost"]
    reduced = deepcopy(before)
    reduced["optimizer"]["param_groups"][0]["lr"] = 0.005
    reduced["scheduler"]["_last_lr"] = [0.005]
    reduced["progress"].update(stale_epochs=2, best_epoch_score=0.03)
    fit(1, reduced, "reduced-lr")
    after_split = load_checkpoint(tmp_path / "reduced-lr" / f"birth-{captured['candidate_id']}.pt")
    assert after_split["optimizer"]["param_groups"][0]["lr"] == 0.005
    assert after_split["scheduler"]["_last_lr"] == [0.005]
    assert after_split["progress"]["stale_epochs"] == 2
    assert after_split["progress"]["best_epoch_score"] == 0.03
    resumed = fit(2, load_checkpoint(first["checkpoint"]))
    final = load_checkpoint(resumed["checkpoint"])
    assert final["expert_count"] == 2
    assert final["progress"]["optimizer_steps"] > birth["progress"]["optimizer_steps"]
    assert any(not torch.equal(birth["model"][key], final["model"][key])
               for key in birth["model"] if key.startswith("experts.1.") and isinstance(birth["model"][key], torch.Tensor))


@pytest.mark.parametrize("shared_enabled", [True, False])
@pytest.mark.parametrize("new_pattern", [False, True])
def test_synthetic_growth_requires_advantage_over_fixed_k(new_pattern, shared_enabled):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    inputs = torch.linspace(-1, 1, 128)[:, None]
    target = (torch.where(inputs[:, 0] < 0, 2 * inputs[:, 0], -2 * inputs[:, 0])
              if new_pattern else 2 * inputs[:, 0])
    model = ContinualMethaneMoE(
        latent_dim=1, initial_num_experts=1, shared_hidden_dims=(), shared_enabled=shared_enabled,
        expert_hidden_dims=(), router_hidden_dims=(), signature_guided_routing=False,
    ).eval()
    with torch.no_grad():
        if shared_enabled:
            model.shared[0].weight.fill_(2)
            model.shared[0].bias.zero_()
        model.experts[0][0].weight.fill_(0 if shared_enabled else 2)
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
