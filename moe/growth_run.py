"""Normal MoE fitting with step-based growth evaluation between training chunks."""

from copy import deepcopy
from hashlib import sha256
import json
import math
from time import perf_counter

import torch

from encoding.training import TrainingLog, restore_rng, seed_everything, to_device

from .checkpoint import save_checkpoint
from .global_features import GLOBAL_FEATURE
from .growth import FIXED_MODES, CandidateTrainer, GrowthManager, fixed_comparators, isolated_candidate_rng
from .model import TARGET_TYPES, supervision
from .simulation import SimulationMembers


def _training_probe(model, provider, criterion, loader, device, amp_dtype):
    from .training import EpochMetrics, _forward, _usable

    model.eval()
    criterion.eval()
    stats = EpochMetrics(criterion)
    outputs, batches = [], []
    with torch.no_grad():
        for raw in loader:
            if not _usable(raw):
                continue
            batch = to_device(raw, device)
            output, batch = _forward(model, provider, batch, device, amp_dtype)
            objective = criterion(output, batch)["loss"]
            stats.batches += 1
            stats.update(output, batch, objective, {}, False)
            outputs.append({key: value.detach() for key, value in output.items()})
            batches.append({key: batch[key] for key in
                            ("target", "target_type", "sample_weight", "quality_mask", "query", "source", "product", "site_id")})
    if not outputs:
        return stats.result(model.num_experts), None, None
    merged_output = {key: torch.cat([row[key] for row in outputs]) for key in outputs[0]}
    merged_batch = {}
    for key in ("target", "target_type", "sample_weight", "quality_mask"):
        merged_batch[key] = torch.cat([row[key] for row in batches])
    for key in ("query", "source", "product", "site_id"):
        merged_batch[key] = [value for row in batches for value in row[key]]
    return stats.result(model.num_experts), merged_output, merged_batch


def _hard_batches(latent, labels, indices, batch_size):
    """Use the frozen probe positions, including when resuming a pending comparison."""
    batches = []
    for start in range(0, len(indices), batch_size):
        rows = indices[start:start + batch_size]
        batch = {key: value[rows].cpu() if torch.is_tensor(value) else [value[i] for i in rows]
                 for key, value in labels.items()}
        batch["latent"] = latent[rows].cpu()
        batches.append(batch)
    return batches


@torch.no_grad()
def _hard_metrics(model, provider, criterion, batches, device, amp_dtype, task):
    # Individual expert errors are diagnostics only. The optimizer uses the full MoE loss.
    metrics, output, batch = _training_probe(model, provider, criterion, batches, device, amp_dtype)
    target, types, _, _ = supervision(batch, device)
    reference = criterion.label_normalization.normalize(target.float(), types)
    experts = output["expert_outputs"][:, TARGET_TYPES.index(task)]
    return {"normalized_mse": metrics["by_task"][task]["normalized_mse"],
            "expert_mse": (experts - reference[:, None]).double().square().mean(0).tolist(),
            "expert_weights": metrics["expert_weights"][task]}


def _candidate_batches(loader, digest, max_batches):
    count = 0
    while count < max_batches:
        produced = False
        for batch in loader:
            if batch is None:
                continue
            produced = True
            count += 1
            members = [(row[0], repr(row[1]), row[2], float(row[3]))
                       for row in zip(batch["product"], batch["query"], batch["source"], batch["target"])]
            digest.update(json.dumps(members, separators=(",", ":")).encode())
            yield batch
            if count >= max_batches:
                return
        if not produced:
            raise RuntimeError("The fixed Training probe contains no usable candidate samples")


@torch.no_grad()
def _paired_improvement(candidates, validation, task, provider, criterion, loader, device, amp_dtype):
    from .training import _forward, _usable

    overall, target = fixed_comparators(validation, task)
    growing = candidates["growing_k"].model.eval()
    fixed = {name: candidates[name].model.eval() for name in (overall, target) if name is not None}
    changes = {"overall": [], "target_task": []}
    for raw in loader:
        if not fixed or not _usable(raw):
            continue
        batch = to_device(raw, device)
        grow_output, _ = _forward(growing, provider, batch, device, amp_dtype)
        labels = supervision(batch, device)
        _, types, _, valid = labels
        grow_error = criterion.normalized_error(grow_output, batch, labels).square()
        gains = {}
        for name, model in fixed.items():
            output, _ = _forward(model, provider, batch, device, amp_dtype)
            gains[name] = criterion.normalized_error(output, batch, labels).square() - grow_error
        if overall:
            changes["overall"].extend(gains[overall][valid].cpu().tolist())
        if target:
            changes["target_task"].extend(gains[target][valid & types.eq(TARGET_TYPES.index(task))].cpu().tolist())
    result = {}
    for scope, comparator in (("overall", overall), ("target_task", target)):
        values = sorted(changes[scope])
        wins = sum(value > 0 for value in values)
        result[scope] = {"comparator_id": comparator, "samples": len(values), "improved_samples": wins,
                         "win_rate": wins / len(values) if values else None,
                         "median_gain": values[len(values) // 2] if values else None}
    result["target_task"]["task"] = task
    return result


def _migrate_optimizer(model, selected, live_optimizer, candidate_optimizer, criterion, options):
    from .training import _optimizer

    next_optimizer = _optimizer(selected, criterion, options)
    old_parameters = dict(model.named_parameters())
    for name, parameter in selected.named_parameters():
        if parameter in candidate_optimizer.state:
            next_optimizer.state[parameter] = deepcopy(candidate_optimizer.state[parameter])
        elif name in old_parameters and old_parameters[name] in live_optimizer.state:
            next_optimizer.state[parameter] = deepcopy(live_optimizer.state[old_parameters[name]])
    for parameter in criterion.parameters():
        if parameter in live_optimizer.state:
            next_optimizer.state[parameter] = deepcopy(live_optimizer.state[parameter])
    return next_optimizer


def _rank_parent(trial):
    # If none pass, keep the lowest-loss rejection for the single-round summary.
    loss = trial["validation_loss"]
    return (not trial["passed"], loss if loss is not None and math.isfinite(loss) else math.inf)


def _copy_live_optimizer_state(model, live_optimizer, candidate, candidate_optimizer):
    """Continue the fixed topology with independent copies of live optimizer moments."""
    existing = dict(model.named_parameters())
    for name, parameter in candidate.model.named_parameters():
        source = existing[name]
        if source in live_optimizer.state:
            candidate_optimizer.state[parameter] = deepcopy(live_optimizer.state[source])


@torch.no_grad()
def _probe_features(loader, provider, device):
    """Encode a fixed probe once for the candidates in this growth check."""
    batches = []
    provider.eval()
    for raw in loader:
        if raw is None or "latent" in raw:
            batches.append(raw)
        else:
            environment = to_device(raw["environment"], device, non_blocking=True)
            with torch.autocast(device.type, enabled=False):
                latent = provider(environment)
            batches.append({key: value for key, value in raw.items() if key != "environment"}
                           | {"latent": latent.cpu()})
    return batches


def _probe_identity(loader):
    batches = loader.batch_sampler
    return {"samples": sum(map(len, batches)),
            "members_sha256": sha256(json.dumps(batches, separators=(",", ":")).encode()).hexdigest()}


class GrowthEvaluation:
    """Compare the same four candidates at a durable boundary in either fit loop."""

    def __init__(self, growth, provider, criterion, loaders, options, device, amp_dtype, *,
                 historical=None, historical_panels=None, protect_history=True):
        from .training import _validation_probe

        self.growth, self.provider, self.criterion = growth, provider, criterion
        self.options, self.device, self.amp_dtype = options, device, amp_dtype
        self.reuse_features = getattr(provider, "kind", None) == GLOBAL_FEATURE and not options["physical_response_weight"]

        def probe(loader, setting, offset):
            simulation = all(isinstance(segment, SimulationMembers) for segment in loader.dataset.segments)
            observation = not loader.dataset.streaming
            seed = options["training_seed"] + offset if simulation or observation else None
            return _validation_probe(loader, options["batch_size"], options[setting], seed=seed, observation=observation)

        train, validation = loaders
        self.train = probe(train, "training_probe_batches_per_product", 1)
        self.validation = probe(validation, "growth_validation_probe_batches_per_product", 2)
        self.historical = (probe(historical, "historical_probe_batches_per_product", 3)
                           if historical is not None else self.validation if protect_history else None)
        self.historical_panels = {
            name: (self.historical if loader is historical else probe(loader, "historical_probe_batches_per_product", 3))
            for name, loader in (historical_panels or {}).items()
        }
        self.identity = {"train": _probe_identity(self.train), "validation": _probe_identity(self.validation),
                         "historical": _probe_identity(self.historical) if self.historical is not None else None,
                         "historical_stages": {name: _probe_identity(panel)
                                               for name, panel in self.historical_panels.items()}}
        if not train.dataset.streaming:
            self.identity["observation_sampling"] = "site_time_label_v1"
        self.historical_scope = ("historical_validation" if historical is not None else
                                 "active_validation" if protect_history else "none")

    def restore_progress(self, progress):
        saved = progress.setdefault("growth_probes", self.identity)
        if saved == self.identity:
            return
        if ("observation_sampling" in self.identity and "observation_sampling" not in saved
                and not progress.get("batch") and "pending_growth" not in progress):
            progress["growth_probes"] = self.identity
            self.growth.last_probe_loss = None
            self.growth.plateau_streak = 0
            return
        raise ValueError("Growth probe membership changed since the checkpoint was saved")

    def next_step(self, progress):
        if not self.growth.monitor_only and progress.get("growth_evaluations", 0) >= self.options["max_growth_evaluations"]:
            return math.inf
        last = progress.get("last_growth_check_step", self.growth.last_monitor_step)
        return max(1, self.growth.warmup_steps, last + self.growth.monitoring_interval_steps if last >= 0 else 1)

    def check(self, current, progress, persist, output, stage, epoch, log, replay, teacher):
        if progress["optimizer_steps"] < self.next_step(progress) and "pending_growth" not in progress:
            return current

        steps = progress["optimizer_steps"]
        pending = progress.get("pending_growth")
        model, optimizer, scheduler = current
        options = self.options
        device, amp_dtype = self.device, self.amp_dtype
        criterion, provider, growth = self.criterion, self.provider, self.growth
        started = perf_counter()
        train = _probe_features(self.train, provider, device) if self.reuse_features else self.train
        probe_seconds = perf_counter() - started
        if pending is None or growth.hard_sample_training or growth.independent_child_signature:
            metrics, prediction, labels = _training_probe(model, provider, criterion, train, device, amp_dtype)
        if pending is None:
            monitor = growth.monitor(steps, metrics["data_loss"], metrics["samples"], model.num_experts)
            progress.update(last_growth_check_step=steps, epoch_growth_monitor=monitor)
            log.record({"event": "growth_monitor", "stage": stage, "epoch": epoch + 1,
                        "optimizer_steps": steps, "monitor": monitor, "training_probe": metrics,
                        "training_probe_preparation_seconds": probe_seconds, "seconds": perf_counter() - started})
            if not monitor["triggered"] or prediction is None:
                return current
            proposal = growth.propose(model, prediction, labels, criterion, step=steps, monitor_event=monitor)
            if not proposal["ready"] or not options["candidate_training"]:
                log.record({"event": "growth_proposal", "stage": stage, "proposal": proposal})
                return current
            progress["pending_growth"] = proposal
        else:
            proposal = pending

        if growth.hard_sample_training:
            train = _hard_batches(prediction["latent"], labels, proposal["hard_indices"], options["batch_size"])
        split_inputs = prediction["latent"] if growth.independent_child_signature else None
        before = output / f"before-{proposal['candidate_id']}.pt"
        birth = output / f"birth-{proposal['candidate_id']}.pt"
        if pending is None or not before.exists():
            persist(before, current=current)
        persist(output / "last.pt", current=current)
        comparison_started = perf_counter()
        selected, candidate_optimizer, record = self.compare(model, optimizer, proposal, train, replay, teacher,
                                                              stage, epoch + 1, birth, split_inputs=split_inputs)
        if selected is not model:
            from .training import _scheduler

            next_optimizer = _migrate_optimizer(model, selected, optimizer, candidate_optimizer, criterion, options)
            next_scheduler = _scheduler(next_optimizer, options, options["epochs"])
            if next_scheduler is not None:
                next_scheduler.load_state_dict(scheduler.state_dict())
            for target, source in zip(next_optimizer.param_groups, optimizer.param_groups):
                target.update({key: value for key, value in source.items() if key != "params"})
            current = selected, next_optimizer, next_scheduler
            record.update(before_checkpoint=str(before.resolve()), birth_checkpoint=str(birth.resolve()))
        cost = record["candidate_cost"]
        cost.update(training_probe_preparation_seconds=probe_seconds, comparison_seconds=perf_counter() - comparison_started,
                    seconds=perf_counter() - started)
        total = progress.setdefault("growth_cost", {"training_samples": 0, "optimizer_steps": 0})
        for key in total:
            total[key] += cost[key]
        progress["growth_evaluations"] = progress.get("growth_evaluations", 0) + 1
        progress.pop("pending_growth")
        progress["history"].append(record)
        if selected is not model:
            persist(birth, current=current)
        persist(output / "last.pt", current=current)
        log.record(record)
        log.summary(f"Growth {record['decision']['status']} | step {steps:,} | experts {selected.num_experts} | "
                    f"{cost['optimizer_steps']} candidate updates | {cost['seconds']:.1f}s")
        return current

    def compare(self, model, optimizer, proposal, train, replay, teacher, stage, epoch, birth, *, split_inputs=None):
        from .training import _optimizer, _set_training_temperature, run_epoch

        options, criterion, provider = self.options, self.criterion, self.provider
        device, amp_dtype = self.device, self.amp_dtype
        steps = proposal["step"]
        all_parents = self.growth.parent_selection == "all"
        parents = ({f"growing_k:{i}": i for i in range(model.num_experts)}
                   if all_parents else {"growing_k": proposal["parent"]})
        candidates, optimizers, reports = {}, {}, {}
        candidate_options = {**options, "learning_rate": options["candidate_learning_rate"]}
        live_temperature = float(model.router.temperature)
        live_lrs = [group["lr"] for group in optimizer.param_groups]
        for key in (*FIXED_MODES, *parents):
            mode = "growing_k" if key in parents else key
            started = perf_counter()
            digest = sha256()
            independent = mode == "growing_k" and self.growth.independent_child_signature
            with isolated_candidate_rng(device, options["training_seed"] + steps):
                candidate = CandidateTrainer(model, parents.get(key), proposal["candidate_id"], mode)
                if independent:
                    split_error = candidate.start_independent_signature(split_inputs, parents[key])
                candidate_criterion = deepcopy(criterion).requires_grad_(False).eval()
                candidate_optimizer = _optimizer(candidate.model, candidate_criterion, candidate_options)
                if mode == "fixed_k_continued":
                    _copy_live_optimizer_state(model, optimizer, candidate, candidate_optimizer)
                signatures_before = candidate.model.signatures.weight.clone()
                _set_training_temperature(candidate.model, candidate_options, steps)
                first_temperature = float(candidate.model.router.temperature)
                metrics = run_epoch(
                    candidate.model, provider, candidate_criterion,
                    _candidate_batches(train, digest, options["candidate_max_batches"] or 2 * options["candidate_steps"]),
                    device, amp_dtype, optimizer=candidate_optimizer, options=candidate_options, replay_loaders=replay,
                    replay_seed=options["training_seed"] + steps, teacher=teacher, candidate=candidate, step_offset=steps,
                    max_steps=options["candidate_steps"], strict_batches=self.train.dataset.streaming,
                )
            ids = [entry["expert_id"] for entry in candidate.model.expert_records]
            changed = (candidate.model.signatures.weight != signatures_before).cpu().tolist()
            reports[key] = {"optimizer_steps": metrics["optimizer_steps"], "samples": metrics["samples"],
                             "requested_optimizer_steps": options["candidate_steps"],
                             "skipped_nonfinite_gradients": metrics["skipped_nonfinite_gradients"],
                             "seconds": perf_counter() - started, "member_sha256": digest.hexdigest(),
                             "trainable_parameters": candidate.trainable_parameter_count,
                             "total_parameters": candidate.total_parameter_count,
                             "live_learning_rates": live_lrs, "live_temperature": live_temperature,
                             "learning_rates": [group["lr"] for group in candidate_optimizer.param_groups],
                             "first_temperature": first_temperature,
                             "last_temperature": float(candidate.model.router.temperature),
                             "validation_temperature": live_temperature,
                             "signature_update_expert_ids": ids if candidate.index is None else [ids[candidate.index]],
                             "signature_updated": {task: [name for name, update in zip(ids, mask) if update]
                                                   for task, mask in zip(TARGET_TYPES, changed)},
                             "optimizer_initialization": ("independent_live_state_copy" if mode == "fixed_k_continued"
                                                          else "fresh")}
            if independent:
                sig = candidate.model.signatures
                parent, child = parents[key], candidate.index
                distance = sig.diagnostics()["signature_distance"]
                reports[key].update(split_max_error=split_error,
                                    child_mass=sig.weight[:, child].tolist(),
                                    parent_distance=distance[:, parent, child].tolist(),
                                    child_initialized=sig.initialized[:, child].tolist())
            candidate.model.router.set_temperature(live_temperature)
            candidates[key], optimizers[key] = candidate, candidate_optimizer

        prepared, evaluated = {}, {}
        validation_feature_seconds = 0.

        def evaluate(loader):
            nonlocal validation_feature_seconds
            if loader not in evaluated:
                started = perf_counter()
                data = _probe_features(loader, provider, device) if self.reuse_features else loader
                validation_feature_seconds += perf_counter() - started
                prepared[loader] = data
                models = {"live": model, **{name: candidate.model for name, candidate in candidates.items()}}
                evaluated[loader] = {name: run_epoch(net, provider, criterion, data, device, amp_dtype,
                                                     strict_batches=loader.dataset.streaming)
                                     for name, net in models.items()}
            return evaluated[loader]

        target = evaluate(self.validation)
        historical = evaluate(self.historical) if self.historical is not None else None
        panels = {name: evaluate(loader) for name, loader in self.historical_panels.items()}
        hard_metrics = {}
        if self.growth.hard_sample_training:
            models = {"live": model, **{name: candidate.model for name, candidate in candidates.items()}}
            hard_metrics = {name: _hard_metrics(net, provider, criterion, train, device, amp_dtype, proposal["task"])
                            for name, net in models.items()}

        def comparison(values, key):
            if values is None:
                return None
            return {name: row for name, row in values.items() if name not in parents} | {"growing_k": values[key]}

        trials = []
        chosen_key = "growing_k"
        for key, parent in parents.items():
            pool = comparison(candidates, key)
            scores = comparison(target, key)
            paired = _paired_improvement(pool, scores, proposal["task"], provider, criterion,
                                         prepared[self.validation], device, amp_dtype)
            parent_id = model.expert_records[parent]["expert_id"]
            args = dict(proposal={**proposal, "parent": parent, "parent_expert_id": parent_id},
                        training_reports=comparison(reports, key), paired_improvement=paired, step=steps,
                        historical_stage_validation={name: comparison(panel, key) for name, panel in panels.items()})
            if not all_parents:
                selected, decision = self.growth.decide_comparison(
                    model, pool, scores, historical, birth_checkpoint=birth, **args)
                break
            evidence, reasons = self.growth.assess_comparison(
                model, pool, scores, comparison(historical, key), **args)
            loss = scores["growing_k"]["weighted_normalized_mse"]
            live_loss = scores["live"]["weighted_normalized_mse"]
            trials.append({"parent": parent, "parent_expert_id": parent_id,
                           "validation_loss": loss,
                           "gain_vs_live": live_loss - loss if None not in (live_loss, loss) else None,
                           "gain_vs_best_fixed": evidence.get("raw_gain"),
                           "passed": not reasons, "reasons": reasons, "evidence": evidence})

        if all_parents:
            best = min(trials, key=_rank_parent)
            for trial in trials:
                trial["selected"] = trial is best and trial["passed"]
            chosen_key = f"growing_k:{best['parent']}"
            evidence = best["evidence"]
            evidence["selected_parent_expert_id"] = best["parent_expert_id"] if best["passed"] else None
            selected, decision = self.growth.commit_comparison(
                model, candidates[chosen_key], evidence, best["reasons"], birth)
            target, historical, panels = (evidence["target_validation"], evidence["historical_validation"],
                                          evidence["historical_stage_validation"])
        decision["historical_scope"] = self.historical_scope
        if selected is not model:
            selected.expert_records[-1]["creation_stage"] = stage
        return selected, optimizers[chosen_key], {
            "event": "growth", "stage": stage, "epoch": epoch, "optimizer_steps": steps, "proposal": proposal,
            "decision": decision, "target_validation": target, "historical_validation": historical,
            "historical_stage_validation": panels, "training_reports": comparison(reports, chosen_key),
            **({"parent_candidates": trials} if all_parents else {}),
            **({"hard_training": hard_metrics} if hard_metrics else {}),
            "growth_validation_members_sha256": self.identity["validation"]["members_sha256"],
            "expert_count": selected.num_experts,
            "candidate_cost": {"training_samples": sum(report["samples"] for report in reports.values()),
                               "optimizer_steps": sum(report["optimizer_steps"] for report in reports.values()),
                               "training_probe_samples": self.identity["train"]["samples"],
                               "validation_probe_samples": sum(item["live"]["samples"] for item in evaluated.values()),
                               "validation_probe_preparation_seconds": validation_feature_seconds},
        }


def fit_with_growth(
    model, provider, criterion, loaders, replay, historical, config, options, stage, resume, teacher,
    device, amp_dtype, output, history, provenance, log=None, *, historical_panels=None, stop_after_steps=None,
):
    from .training import (_checkpoint_progress, _epoch_summary, _export_metrics, _optimizer, _pass_batches,
                           _scheduler, _update_early_stopping, _validation_score, _verify_observation_sampling,
                           AnchorReservoir, EpochMetrics, ObservationBatchSampler, run_epoch)

    output.mkdir(parents=True, exist_ok=True)
    log = log or TrainingLog(output)
    epochs, patience = options["epochs"], options["patience"]
    growth = GrowthManager(max_experts=options["max_experts"],
                           **{key: value for key, value in options["growth"].items() if key != "mode"})
    evaluation = GrowthEvaluation(growth, provider, criterion, loaders, options, device, amp_dtype,
                                  historical=historical, historical_panels=historical_panels,
                                  protect_history=config.get("lineage", {}).get("kind") != "observation_from_scratch")
    optimizer = _optimizer(model, criterion, options)
    scheduler = _scheduler(optimizer, options, epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    progress = {"epoch": 0, "batch": 0, "optimizer_steps": 0, "best_score": None, "best_epoch": None,
                "best_epoch_score": None, "stale_epochs": 0, "train_stats": None, "growth_evaluations": 0}
    if resume:
        saved = resume["progress"]
        progress.update(deepcopy(saved))
        if "stale_epochs" not in saved:
            for record in (row for row in history if row["event"] == "epoch"):
                _update_early_stopping(progress, _validation_score(record["validation"], options), options)
                if record["best_checkpoint"]:
                    progress["best_epoch"] = record["epoch"]
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None and resume["scheduler"] is not None:
            scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        growth.load_state_dict(resume["growth"])
        restore_rng(resume["rng"], device)
    progress.update(history=history, data_provenance=provenance)
    train, validation = loaders
    if resume:
        if progress["train_stats"] is not None and progress["train_stats"]["batches"] != progress["batch"]:
            raise ValueError("Observation checkpoint Training metrics differ from its committed batch cursor")
        _verify_observation_sampling(train, progress, options["training_seed"], progress["batch"] or None)
    evaluation.restore_progress(progress)

    def persist(path, *, current=None):
        net, optim, schedule = current or (model, optimizer, scheduler)
        save_checkpoint(path, net, provider, config, stage=stage, criterion=criterion, optimizer=optim,
                        scheduler=schedule, scaler=scaler, progress=_checkpoint_progress(progress), growth=growth,
                        teacher=None if teacher is None else {"model_config": teacher.metadata(),
                                                              "model": teacher.state_dict()})

    for epoch in range(progress["epoch"], epochs):
        if patience and progress["stale_epochs"] >= patience:
            break
        seed = options["training_seed"] + epoch
        if not progress["batch"]:
            seed_everything(seed)
        anchor_count = min(options["anchor_count"], model.signatures.anchors.shape[1])
        anchors = (AnchorReservoir(anchor_count, options["training_seed"], train.dataset.provenance, provider.provenance)
                   if anchor_count and epoch == 0 and not bool(model.signatures.anchor_mask.any()) else None)
        if anchors is not None and progress.get("anchor_state") is not None:
            anchors.selected, generator_state = progress["anchor_state"]
            anchors.generator.set_state(generator_state)
        stats = EpochMetrics(criterion)
        if progress["train_stats"] is not None:
            stats.load_state_dict(progress["train_stats"])
        batches = _pass_batches(train, seed, progress["batch"])
        replay_state = progress.setdefault("replay_state", {})

        def save_train_state():
            progress["train_stats"] = stats.state_dict()
            if isinstance(train.batch_sampler, ObservationBatchSampler):
                progress["observation_sampling"] = train.batch_sampler.progress(epoch, progress["batch"])
            if anchors is not None:
                progress["anchor_state"] = (anchors.selected, anchors.generator.get_state())

        while True:
            step = progress["optimizer_steps"]
            target = evaluation.next_step(progress)
            if step >= target or "pending_growth" in progress:
                save_train_state()
                model, optimizer, scheduler = evaluation.check(
                    (model, optimizer, scheduler), progress, persist, output, stage, epoch, log, replay, teacher)
                target = evaluation.next_step(progress)
            if stop_after_steps is not None:
                if step >= stop_after_steps:
                    save_train_state()
                    persist(output / "last.pt")
                    return {"checkpoint": str(output / "last.pt"), "best_checkpoint": progress.get("best_checkpoint"),
                            "experts": model.num_experts, "history": history}
                target = min(target, stop_after_steps)
            before_batch = progress["batch"]
            base_step = step - stats.optimizer_steps

            def on_step(current, updated):
                progress.update(batch=progress["batch"] + 1, optimizer_steps=base_step + current.optimizer_steps)
                if updated and progress["optimizer_steps"] % options["checkpoint_interval_steps"] == 0:
                    save_train_state()
                    persist(output / "last.pt")

            run_epoch(model, provider, criterion, batches, device, amp_dtype, optimizer=optimizer, scaler=scaler,
                      options=options, replay_loaders=replay, replay_state=replay_state, replay_seed=seed,
                      step_offset=base_step, teacher=teacher, anchors=anchors, stats=stats, on_step=on_step,
                      on_warning=log.failure, max_steps=target - base_step,
                      require_samples=False, strict_batches=train.dataset.streaming)
            if progress["batch"] == before_batch:
                break
        train_metrics = stats.result(model.num_experts)
        if isinstance(train.batch_sampler, ObservationBatchSampler):
            progress["observation_sampling"] = train.batch_sampler.progress(epoch, progress["batch"])
        if train_metrics["samples"] != len(train.dataset):
            raise RuntimeError("Growth training did not consume the full frozen Training manifest")
        if anchors is not None:
            anchors.apply(model)
            model.refresh_fingerprints()
            progress.pop("anchor_state", None)
        validation_metrics = run_epoch(model, provider, criterion, validation, device, amp_dtype,
                                       strict_batches=validation.dataset.streaming)
        if validation_metrics["samples"] != len(validation.dataset):
            raise RuntimeError("Growth validation did not consume the full frozen Validation manifest")
        score = _validation_score(validation_metrics, options)
        if score is None or not math.isfinite(score):
            raise FloatingPointError("Validation model-selection score is not finite")
        early = _update_early_stopping(progress, score, options)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(score)
        elif scheduler is not None:
            scheduler.step()
        progress.update(epoch=epoch + 1, batch=0, train_stats=None)
        progress.pop("replay_state")
        best = progress["best_score"] is None or score < progress["best_score"]
        if best:
            progress.update(best_score=score, best_epoch=epoch + 1, best_checkpoint=str((output / "best.pt").resolve()))
        record = {"event": "epoch", "stage": stage, "epoch": epoch + 1, "epochs": epochs,
                  "optimizer_steps": progress["optimizer_steps"], "expert_count": model.num_experts,
                  "temperature": float(model.router.temperature), "train": train_metrics,
                  "validation": validation_metrics, "score": score, "best_checkpoint": best,
                  "best_epoch": progress["best_epoch"], "early_stopping": early,
                  "learning_rates": [group["lr"] for group in optimizer.param_groups]}
        monitor = progress.pop("epoch_growth_monitor", None)
        if monitor is not None:
            record["growth_monitor"] = monitor
        history.append(record)
        if best:
            persist(output / "best.pt")
        persist(output / "last.pt")
        _export_metrics(output, history)
        log.record(record)
        _epoch_summary(log, record, epochs)
    return {"checkpoint": str(output / "last.pt"), "best_checkpoint": progress.get("best_checkpoint"),
            "experts": model.num_experts, "history": history}
