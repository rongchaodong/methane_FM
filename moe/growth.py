"""Step based growth monitoring and isolated expert adaptation candidates."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import math

import torch

from encoding.training import restore_rng, rng_state, seed_everything

from .model import TARGET_TYPES, supervision


CANDIDATE_MODES = ("router_only", "fixed_k", "fixed_k_continued", "growing_k")
FIXED_MODES = CANDIDATE_MODES[:-1]


def fixed_comparators(validation, task):
    overall = {mode: validation[mode].get("weighted_normalized_mse") for mode in FIXED_MODES}
    target = {mode: validation[mode].get("by_task", {}).get(task, {}).get("normalized_mse") for mode in FIXED_MODES}
    return tuple(min(scores, key=scores.get) if all(value is not None and math.isfinite(value)
                                                    for value in scores.values()) else None
                 for scores in (overall, target))


@contextmanager
def isolated_candidate_rng(device, seed):
    saved = rng_state(device)
    try:
        seed_everything(seed)
        yield
    finally:
        restore_rng(saved, device)


class CandidateTrainer:
    def __init__(self, model, parent=None, expert_id=None, mode="growing_k"):
        if mode not in CANDIDATE_MODES:
            raise ValueError(f"Unknown adaptation mode: {mode}")
        self.original = model
        self.mode = mode
        self.model = deepcopy(model)
        self.index = None
        if mode == "growing_k":
            if parent is None:
                raise ValueError("Growing-K adaptation requires a parent expert")
            self.index = self.model.split_expert(parent, expert_id=expert_id)
        self.model.requires_grad_(False)
        if mode == "growing_k":
            self.model.experts[self.index].requires_grad_(True)
            self.model.router.branches[self.index].requires_grad_(True)
        elif mode == "router_only":
            self.model.router.requires_grad_(True)
        elif mode == "fixed_k":
            self.model.experts.requires_grad_(True)
            self.model.router.requires_grad_(True)
        else:
            for name, parameter in self.original.named_parameters():
                self.model.get_parameter(name).requires_grad_(parameter.requires_grad)
        self.enable_training_mode()

    def enable_training_mode(self):
        self.model.eval()
        if self.mode == "fixed_k_continued":
            self.model.train()
        elif self.mode == "fixed_k":
            self.model.experts.train()
            self.model.router.train()
        elif self.mode == "router_only":
            self.model.router.train()
        else:
            self.model.experts[self.index].train()
            self.model.router.branches[self.index].train()

    def trainable_parameters(self):
        return (parameter for parameter in self.model.parameters() if parameter.requires_grad)

    @torch.no_grad()
    def start_independent_signature(self, latent, parent):
        """Check the copied split before discarding the child's inherited moments."""
        self.model.eval()
        live = self.original(latent)
        split = self.model(latent)
        for task in TARGET_TYPES:
            torch.testing.assert_close(split[task], live[task], atol=1e-6, rtol=1e-5)
        for index in (parent, self.index):
            torch.testing.assert_close(split["routing"][..., index], live["routing"][..., parent] / 2,
                                       atol=1e-6, rtol=1e-5)
        signatures = self.model.signatures
        for name in signatures.statistics:
            values = getattr(signatures, name)
            # split() halved the parent mass and M2. Keep its entire original history.
            values[:, parent].copy_(getattr(self.original.signatures, name)[:, parent])
            values[:, self.index].zero_()
        self.enable_training_mode()
        return max(float((split[task] - live[task]).abs().max()) for task in TARGET_TYPES)

    @property
    def trainable_parameter_count(self):
        return sum(parameter.numel() for parameter in self.trainable_parameters())

    @property
    def total_parameter_count(self):
        return sum(parameter.numel() for parameter in self.model.parameters())

    @property
    def parameter_delta(self):
        return self.total_parameter_count - sum(parameter.numel() for parameter in self.original.parameters())

    def promote(self):
        for name, parameter in self.original.named_parameters():
            self.model.get_parameter(name).requires_grad_(parameter.requires_grad)
        if self.index is not None:
            self.model.experts[self.index].requires_grad_(True)
            self.model.router.branches[self.index].requires_grad_(True)
        self.model.train(self.original.training)
        return self.model


class GrowthManager:
    def __init__(
        self, max_experts=32, min_samples=32, min_validation_samples=32, min_replay_samples=32,
        warmup_steps=100, monitoring_interval_steps=100, plateau_window=3, cooldown_steps=100,
        min_relative_improvement=None, monitor_only=True, candidate_fraction=0.25,
        min_time_periods=2, min_contexts=2, min_effect_size=None, complexity_penalty=None,
        max_historical_degradation=None, min_improved_fraction=None, min_new_expert_weight=None,
        max_environment_dispersion_ratio=None, min_signed_residual_consistency=None,
        # Read old checkpoint configurations without using their matching rule.
        persistence=2, latent_weight=1.0, response_weight=1.0, distance_threshold=None,
        loss_threshold=None, gain_threshold=0.0, forgetting_weight=1.0, parameter_weight=0.0,
        max_forgetting=0.0, *, proposal_screening=True, parent_selection="nearest",
        hard_sample_training=False, independent_child_signature=False, require_live_improvement=False,
    ):
        integers = (max_experts, min_samples, min_validation_samples, min_replay_samples,
                    monitoring_interval_steps, plateau_window, min_time_periods, min_contexts)
        if any(not isinstance(value, int) or value < 1 for value in integers):
            raise ValueError("Expert cap, monitoring interval, windows and support minima must be positive integers")
        if any(not isinstance(value, int) or value < 0 for value in (warmup_steps, cooldown_steps)):
            raise ValueError("Warm-up and cooldown steps must be nonnegative integers")
        if not 0 < candidate_fraction <= 1:
            raise ValueError("Candidate fraction must be in (0, 1]")
        if not isinstance(proposal_screening, bool):
            raise ValueError("proposal_screening must be a boolean")
        if parent_selection not in ("nearest", "all"):
            raise ValueError("parent_selection must be nearest or all")
        if not all(isinstance(v, bool) for v in (hard_sample_training, independent_child_signature,
                                                require_live_improvement)):
            raise ValueError("Growth training, signature and live improvement switches must be boolean")
        for name, value in (
            ("min_relative_improvement", min_relative_improvement),
            ("min_effect_size", min_effect_size),
            ("complexity_penalty", complexity_penalty),
            ("max_historical_degradation", max_historical_degradation),
            ("min_new_expert_weight", min_new_expert_weight),
            ("max_environment_dispersion_ratio", max_environment_dispersion_ratio),
        ):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if min_improved_fraction is not None and not 0 <= min_improved_fraction <= 1:
            raise ValueError("min_improved_fraction must be in [0, 1]")
        if min_signed_residual_consistency is not None and not 0 <= min_signed_residual_consistency <= 1:
            raise ValueError("min_signed_residual_consistency must be in [0, 1]")
        self.max_experts = max_experts
        self.min_samples = min_samples
        self.min_validation_samples = min_validation_samples
        self.min_replay_samples = min_replay_samples
        self.warmup_steps = warmup_steps
        self.monitoring_interval_steps = monitoring_interval_steps
        self.plateau_window = plateau_window
        self.cooldown_steps = cooldown_steps
        self.min_relative_improvement = min_relative_improvement
        self.monitor_only = monitor_only
        self.candidate_fraction = candidate_fraction
        self.proposal_screening = proposal_screening
        self.parent_selection = parent_selection
        self.hard_sample_training = hard_sample_training
        self.independent_child_signature = independent_child_signature
        self.require_live_improvement = require_live_improvement
        self.min_time_periods = min_time_periods
        self.min_contexts = min_contexts
        self.min_effect_size = min_effect_size
        self.complexity_penalty = complexity_penalty
        self.max_historical_degradation = max_historical_degradation
        self.min_improved_fraction = min_improved_fraction
        self.min_new_expert_weight = min_new_expert_weight
        self.max_environment_dispersion_ratio = max_environment_dispersion_ratio
        self.min_signed_residual_consistency = min_signed_residual_consistency
        self.next_proposal = 0
        self.last_monitor_step = -1
        self.last_probe_loss = None
        self.plateau_streak = 0
        self.cooldown_until = 0
        self.history = []

    def state_dict(self):
        return {key: deepcopy(getattr(self, key)) for key in (
            "next_proposal", "last_monitor_step", "last_probe_loss", "plateau_streak",
            "cooldown_until", "history",
        )}

    def load_state_dict(self, state):
        for key in ("next_proposal", "last_monitor_step", "last_probe_loss", "plateau_streak",
                    "cooldown_until", "history"):
            if key in state:
                setattr(self, key, deepcopy(state[key]))

    def monitor(self, step, probe_loss, probe_samples, expert_count):
        if step < self.last_monitor_step:
            raise ValueError("Growth monitoring steps must be monotonic")
        event = {"step": step, "loss": probe_loss, "samples": probe_samples,
                 "expert_count": expert_count, "triggered": False, "streak": self.plateau_streak}
        if step < self.warmup_steps:
            event.update(status="warming_up", reason="warmup_steps")
            return event
        if self.last_monitor_step >= 0 and step - self.last_monitor_step < self.monitoring_interval_steps:
            event.update(status="waiting", reason="monitoring_interval_steps")
            return event
        if probe_samples < self.min_samples or probe_loss is None or not math.isfinite(probe_loss):
            event.update(status="pending_insufficient_data", reason="training_probe")
            return event
        previous = self.last_probe_loss
        self.last_monitor_step = step
        self.last_probe_loss = float(probe_loss)
        improvement = ((previous - probe_loss) / max(abs(previous), 1e-12)
                       if previous is not None else None)
        event["relative_improvement"] = improvement
        if improvement is not None and self.min_relative_improvement is not None:
            self.plateau_streak = (self.plateau_streak + 1
                                   if improvement < self.min_relative_improvement else 0)
        event["streak"] = self.plateau_streak
        if self.monitor_only or self.min_relative_improvement is None:
            event.update(status="monitor_only", reason="acceptance_not_calibrated")
        elif step < self.cooldown_until:
            event.update(status="cooldown", reason="cooldown_steps")
        elif expert_count >= self.max_experts:
            event.update(status="max_experts", reason="max_experts")
        elif self.plateau_streak >= self.plateau_window:
            event.update(status="plateau", reason="relative_loss_improvement", triggered=True)
        else:
            event.update(status="monitoring", reason="plateau_window")
        self.history.append(deepcopy(event))
        return event

    @staticmethod
    def _period(query):
        start = getattr(query, "start_time", None)
        if start is None:
            return None
        return str(start)[:7]

    @torch.no_grad()
    def propose(self, model, output, batch, criterion, *, step, monitor_event):
        event = {"step": step, "ready": False, "triggered": False,
                 "expert_count": model.num_experts, "monitor": deepcopy(monitor_event)}
        if not monitor_event.get("triggered"):
            event.update(status="not_triggered", reason="monitor")
            return event
        latent = output["latent"].detach()
        labels = supervision(batch, latent.device)
        errors = criterion.normalized_error(output, batch, labels).detach()
        _, types, _, valid = labels
        queries = batch.get("query", [None] * len(latent))
        contexts = batch.get("site_id", [None] * len(latent))
        choices = []
        hard_indices = {}
        minimum = self.min_samples if self.proposal_screening else 1
        for task_index, task in enumerate(TARGET_TYPES):
            indices = torch.where(valid & types.eq(task_index))[0]
            if len(indices) < minimum:
                continue
            count = max(minimum, math.ceil(len(indices) * self.candidate_fraction))
            hard = indices[errors[indices].square().topk(count).indices]
            if self.hard_sample_training:
                hard_indices[task] = hard
            periods = {self._period(queries[int(index)]) for index in hard.tolist()}
            periods.discard(None)
            sites = {str(contexts[int(index)]) for index in hard.tolist() if contexts[int(index)] is not None}
            centroid = latent[hard].double().mean(dim=0).to(latent.dtype)
            known = model.signatures.initialized[task_index]
            distances = model.signatures.distances(centroid[None])[0, task_index]
            available = known & torch.isfinite(distances)
            if not bool(available.any()):
                continue
            parent = int(distances.masked_fill(~available, torch.inf).argmin())
            variance = model.signatures.variance[task_index, parent].to(latent.dtype)
            scale = variance + model.signatures.epsilon
            within = ((latent[hard] - centroid).square() / scale).mean(dim=-1).mean()
            background = ((latent[indices] - latent[indices].mean(dim=0)).square() / scale).mean(dim=-1).mean()
            ratio = float(within / background.clamp_min(1e-12))
            signed = errors[hard]
            positive = int((signed > 0).sum())
            negative = int((signed < 0).sum())
            choices.append({
                "task": task, "task_index": task_index, "parent": parent,
                "parent_expert_id": model.expert_records[parent]["expert_id"],
                "hard_samples": count, "task_samples": len(indices), "time_periods": len(periods),
                "contexts": len(sites), "environment_distance": float(distances[parent]),
                "environment_dispersion_ratio": ratio,
                "mean_squared_residual": float(signed.square().mean()),
                "mean_signed_residual": float(signed.mean()),
                "residual_sign_counts": {"positive": positive, "negative": negative},
                "residual_sign_consistency": max(positive, negative) / count,
            })
        event["task_evidence"] = choices
        supported = [row for row in choices if math.isfinite(row["environment_dispersion_ratio"])
                     and math.isfinite(row["mean_squared_residual"])]
        if self.proposal_screening:
            supported = [row for row in supported if row["time_periods"] >= self.min_time_periods
                         and row["contexts"] >= self.min_contexts
                         and (self.max_environment_dispersion_ratio is None or
                              row["environment_dispersion_ratio"] <= self.max_environment_dispersion_ratio)
                         and (self.min_signed_residual_consistency is None or
                              row["residual_sign_consistency"] >= self.min_signed_residual_consistency)]
        if model.num_experts >= self.max_experts:
            event.update(status="skipped", reason="max_experts")
        elif not supported:
            event.update(status="skipped", reason="candidate_structure_or_support" if self.proposal_screening
                         else "no_valid_candidate")
        else:
            selected = max(supported, key=lambda row: row["mean_squared_residual"])
            proposal_id = self.next_proposal
            existing_ids = {record["expert_id"] for record in model.expert_records}
            while f"expert_g{proposal_id:06d}" in existing_ids:
                proposal_id += 1
            self.next_proposal = proposal_id + 1
            event.update(selected, ready=True, triggered=True, status="proposed",
                         proposal_id=proposal_id, candidate_id=f"expert_g{proposal_id:06d}")
            if self.hard_sample_training:
                event["hard_indices"] = hard_indices[selected["task"]].tolist()
            if self.parent_selection == "all":
                # The centroid match is diagnostic only. Reserve one child ID for the whole round.
                event["nearest_parent"] = event.pop("parent")
                event["nearest_parent_expert_id"] = event.pop("parent_expert_id")
                event["parent_expert_ids"] = [record["expert_id"] for record in model.expert_records]
        if not event["ready"]:
            self.plateau_streak = 0
            self.cooldown_until = step + self.cooldown_steps
            event["cooldown_until"] = self.cooldown_until
        self.history.append(deepcopy(event))
        return event

    @staticmethod
    def _group_rows(metrics):
        for task, row in metrics.get("by_task", {}).items():
            yield f"task:{task}", row
        for product, row in metrics.get("by_product", {}).items():
            yield f"product:{product}", row
        for source, tasks in metrics.get("by_source", {}).items():
            for task, row in tasks.items():
                yield f"source:{source}:{task}", row

    def decide_comparison(
        self, model, candidates, target_validation, historical_validation, *, proposal,
        training_reports=None, paired_improvement=None, step, birth_checkpoint=None,
        historical_stage_validation=None,
    ):
        evidence, reasons = self.assess_comparison(
            model, candidates, target_validation, historical_validation, proposal=proposal,
            training_reports=training_reports, paired_improvement=paired_improvement, step=step,
            historical_stage_validation=historical_stage_validation,
        )
        return self.commit_comparison(model, candidates["growing_k"], evidence, reasons, birth_checkpoint)

    def assess_comparison(
        self, model, candidates, target_validation, historical_validation, *, proposal,
        training_reports, paired_improvement, step, historical_stage_validation,
    ):
        """Evaluate the existing acceptance rules without changing candidates or growth state."""
        reasons = []
        required = (*FIXED_MODES, "growing_k")
        if (any(mode not in candidates for mode in required) or
                any(mode not in target_validation or (historical_validation is not None and mode not in historical_validation)
                    for mode in ("live", *required))):
            raise ValueError("Growth comparison requires live and all four adaptation models on every validation pool")
        for mode, candidate in candidates.items():
            if candidate.original is not model or candidate.mode != mode:
                raise ValueError("Candidate comparison contains a model from a different live checkpoint")
        evidence = {"step": step, "proposal_id": proposal.get("proposal_id"),
                    "parent_expert_id": proposal.get("parent_expert_id"),
                    "candidate_id": proposal.get("candidate_id"),
                    "target_validation": deepcopy(target_validation),
                    "historical_validation": deepcopy(historical_validation),
                    "historical_stage_validation": deepcopy(historical_stage_validation or {}),
                    "training_reports": deepcopy(training_reports),
                    "paired_improvement": deepcopy(paired_improvement),
                    "candidate_parameters": {mode: {"trainable": candidate.trainable_parameter_count,
                                                     "total": candidate.total_parameter_count,
                                                     "added": candidate.parameter_delta}
                                             for mode, candidate in candidates.items()}}
        if self.monitor_only:
            reasons.append("monitor_only")
        if any(value is None for value in (self.min_effect_size, self.complexity_penalty,
                                           self.max_historical_degradation, self.min_improved_fraction)):
            reasons.append("acceptance_thresholds_unconfigured")
        if training_reports is None:
            reasons.append("candidate_budget_unreported")
        else:
            budgets = {(training_reports.get(mode, {}).get("optimizer_steps"),
                        training_reports.get(mode, {}).get("samples")) for mode in required}
            if len(budgets) != 1 or any(None in budget or min(budget) < 1 for budget in budgets):
                reasons.append("unequal_candidate_budget")
            if any(training_reports.get(mode, {}).get("requested_optimizer_steps") is not None and
                   training_reports[mode]["optimizer_steps"] !=
                   training_reports[mode]["requested_optimizer_steps"] for mode in required):
                reasons.append("candidate_budget_not_met")
            membership = {training_reports.get(mode, {}).get("member_sha256") for mode in required}
            if len(membership) != 1 or None in membership:
                reasons.append("candidate_membership_unverified")
            if any(training_reports.get(mode, {}).get("skipped_nonfinite_gradients", 0) for mode in required):
                reasons.append("nonfinite_gradients")
        counts = {target_validation[mode].get("samples") for mode in ("live", *required)}
        if len(counts) != 1 or next(iter(counts)) is None or next(iter(counts)) < self.min_validation_samples:
            reasons.append("target_validation_support")
        if historical_validation is not None:
            historical_counts = {historical_validation[mode].get("samples") for mode in ("live", *required)}
            if len(historical_counts) != 1 or next(iter(historical_counts)) is None or next(iter(historical_counts)) < self.min_replay_samples:
                reasons.append("historical_validation_support")
        task = proposal.get("task")
        best_fixed, best_task_fixed = fixed_comparators(target_validation, task)
        if target_validation["growing_k"].get("by_task", {}).get(task, {}).get("samples", 0) < self.min_validation_samples:
            reasons.append("target_task_support")
        scores = {mode: target_validation[mode].get("weighted_normalized_mse") for mode in ("live", *required)}
        if any(value is None or not math.isfinite(value) for value in scores.values()):
            reasons.append("nonfinite_validation")
        else:
            if self.require_live_improvement and scores["growing_k"] >= scores["live"]:
                reasons.append("no_live_improvement")
            raw_gain = scores[best_fixed] - scores["growing_k"]
            penalty = (self.complexity_penalty or 0) * candidates["growing_k"].parameter_delta
            evidence.update(best_fixed=best_fixed, raw_gain=raw_gain,
                            complexity_penalty_value=penalty, adjusted_gain=raw_gain - penalty)
            target_grow = target_validation["growing_k"].get("by_task", {}).get(task, {}).get("normalized_mse")
            if target_grow is None or not math.isfinite(target_grow) or best_task_fixed is None:
                reasons.append("target_task_metrics_missing")
            else:
                target_fixed = target_validation[best_task_fixed]["by_task"][task]["normalized_mse"]
                evidence["best_target_task_fixed"] = best_task_fixed
                evidence["target_task_gain"] = target_fixed - target_grow
                if self.min_effect_size is not None and target_fixed - target_grow <= self.min_effect_size:
                    reasons.append("target_task_effect_size")
            if self.min_effect_size is not None and raw_gain <= self.min_effect_size:
                reasons.append("effect_size")
            if self.complexity_penalty is not None and raw_gain - penalty <= 0:
                reasons.append("complexity_penalty")
        if paired_improvement is None:
            reasons.append("paired_sample_support_unreported")
        else:
            overall_pairs = paired_improvement.get("overall", paired_improvement)
            task_pairs = paired_improvement.get("target_task")
            if "overall" not in paired_improvement and best_fixed == best_task_fixed:
                task_pairs = paired_improvement.get("by_task", {}).get(task)
            paired_count = overall_pairs.get("samples", 0)
            wins = overall_pairs.get("improved_samples", 0)
            if overall_pairs.get("comparator_id", best_fixed) != best_fixed:
                reasons.append("paired_comparator_mismatch")
            if paired_count < self.min_validation_samples or wins > paired_count or wins < 0:
                reasons.append("paired_sample_support")
            elif self.min_improved_fraction is not None and wins / paired_count <= self.min_improved_fraction:
                reasons.append("improvement_concentrated")
            if task_pairs is None:
                reasons.append("target_task_paired_support_unreported")
            else:
                if (task_pairs.get("comparator_id", best_task_fixed) != best_task_fixed or
                        task_pairs.get("task", task) != task):
                    reasons.append("target_task_paired_comparator_mismatch")
                task_count = task_pairs.get("samples", 0)
                task_wins = task_pairs.get("improved_samples", 0)
                if task_count < self.min_validation_samples or task_wins > task_count or task_wins < 0:
                    reasons.append("target_task_paired_support")
                elif self.min_improved_fraction is not None and task_wins / task_count <= self.min_improved_fraction:
                    reasons.append("target_task_improvement_concentrated")
        historical_live = (dict(self._group_rows(historical_validation["live"])) if historical_validation is not None else {})
        historical_grow = (dict(self._group_rows(historical_validation["growing_k"])) if historical_validation is not None else {})
        degradations = {}
        if historical_validation is not None and not historical_live:
            reasons.append("historical_metrics_missing")
        for name, baseline in historical_live.items():
            candidate_row = historical_grow.get(name)
            if (candidate_row is None or baseline.get("samples", 0) < self.min_replay_samples
                    or candidate_row.get("samples") != baseline.get("samples")):
                reasons.append(f"historical_support:{name}")
                continue
            old = baseline.get("normalized_mse")
            new = candidate_row.get("normalized_mse")
            if old is None or new is None or not math.isfinite(old) or not math.isfinite(new):
                reasons.append(f"historical_nonfinite:{name}")
                continue
            degradations[name] = new - old
            if self.max_historical_degradation is not None and new - old > self.max_historical_degradation:
                reasons.append(f"historical_degradation:{name}")
        evidence["historical_degradation"] = degradations
        stage_degradations = {}
        for stage_name, stage_metrics in (historical_stage_validation or {}).items():
            if any(mode not in stage_metrics for mode in ("live", *required)):
                reasons.append(f"historical_stage_metrics_missing:{stage_name}")
                continue
            live_stage = dict(self._group_rows(stage_metrics["live"]))
            grow_stage = dict(self._group_rows(stage_metrics["growing_k"]))
            if not live_stage:
                reasons.append(f"historical_stage_support:{stage_name}")
            for name, baseline in live_stage.items():
                candidate_row = grow_stage.get(name)
                if (candidate_row is None or baseline.get("samples", 0) < self.min_replay_samples
                        or candidate_row.get("samples") != baseline.get("samples")):
                    reasons.append(f"historical_stage_support:{stage_name}:{name}")
                    continue
                old = baseline.get("normalized_mse")
                new = candidate_row.get("normalized_mse")
                if old is None or new is None or not math.isfinite(old) or not math.isfinite(new):
                    reasons.append(f"historical_stage_nonfinite:{stage_name}:{name}")
                    continue
                change = new - old
                stage_degradations.setdefault(stage_name, {})[name] = change
                if self.max_historical_degradation is not None and change > self.max_historical_degradation:
                    reasons.append(f"historical_stage_degradation:{stage_name}:{name}")
        evidence["historical_stage_degradation"] = stage_degradations
        target_live = dict(self._group_rows(target_validation["live"]))
        target_grow = dict(self._group_rows(target_validation["growing_k"]))
        target_degradations = {}
        for name, baseline in target_live.items():
            if name == f"task:{task}":
                continue
            candidate_row = target_grow.get(name)
            if candidate_row is None or candidate_row.get("samples") != baseline.get("samples"):
                reasons.append(f"target_group_support:{name}")
                continue
            old = baseline.get("normalized_mse")
            new = candidate_row.get("normalized_mse")
            if old is None or new is None or not math.isfinite(old) or not math.isfinite(new):
                reasons.append(f"target_group_nonfinite:{name}")
                continue
            target_degradations[name] = new - old
            if self.max_historical_degradation is not None and new - old > self.max_historical_degradation:
                reasons.append(f"target_group_degradation:{name}")
        evidence["target_group_degradation"] = target_degradations
        expert_weight = target_validation["growing_k"].get("expert_weights", {}).get(task)
        if not expert_weight or not math.isfinite(expert_weight[-1]) or expert_weight[-1] <= 0:
            reasons.append("new_expert_inactive")
        elif self.min_new_expert_weight is not None and expert_weight[-1] < self.min_new_expert_weight:
            reasons.append("new_expert_inactive")
        return evidence, sorted(set(reasons))

    def commit_comparison(self, model, growing, evidence, reasons, birth_checkpoint):
        accepted = not reasons
        selected = model
        if accepted:
            selected = growing.promote()
            selected.refresh_fingerprints()
            record = selected.expert_records[-1]
            record.update(status="active", validation=deepcopy(evidence),
                          birth_checkpoint=str(birth_checkpoint) if birth_checkpoint is not None else None)
        self.plateau_streak = 0
        self.cooldown_until = evidence["step"] + self.cooldown_steps
        event = {**evidence, "status": "accepted" if accepted else "rejected",
                 "reasons": reasons, "expert_count": selected.num_experts,
                 "cooldown_until": self.cooldown_until}
        self.history.append(deepcopy(event))
        return selected, event
