"""Normal MoE fitting with step-based growth evaluation between training chunks."""

from copy import deepcopy
from hashlib import sha256
import json
import math
from time import perf_counter

import torch

from encoding.training import TrainingLog, restore_rng, seed_everything, to_device

from .checkpoint import save_checkpoint
from .growth import CANDIDATE_MODES, CandidateTrainer, GrowthManager, isolated_candidate_rng
from .model import TARGET_TYPES, supervision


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
            batches.append(batch)
    if not outputs:
        return stats.result(model.num_experts), None, None
    merged_output = {key: torch.cat([row[key] for row in outputs]) for key in outputs[0]}
    merged_batch = {}
    for key in ("target", "target_type", "sample_weight", "quality_mask"):
        merged_batch[key] = torch.cat([row[key] for row in batches])
    for key in ("query", "source", "product", "site_id"):
        merged_batch[key] = [value for row in batches for value in row[key]]
    return stats.result(model.num_experts), merged_output, merged_batch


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
def _paired_improvement(growing, fixed, provider, criterion, loader, device, amp_dtype):
    from .training import _forward, _usable

    growing.eval()
    fixed.eval()
    changes = []
    by_task = {task: {"samples": 0, "improved_samples": 0} for task in TARGET_TYPES}
    for raw in loader:
        if not _usable(raw):
            continue
        batch = to_device(raw, device)
        grow_output, _ = _forward(growing, provider, batch, device, amp_dtype)
        fixed_output, _ = _forward(fixed, provider, batch, device, amp_dtype)
        labels = supervision(batch, device)
        _, types, _, valid = labels
        improvement = (criterion.normalized_error(fixed_output, batch, labels).square()
                       - criterion.normalized_error(grow_output, batch, labels).square())
        for index, task in enumerate(TARGET_TYPES):
            selected = improvement[valid & types.eq(index)].detach().cpu()
            by_task[task]["samples"] += len(selected)
            by_task[task]["improved_samples"] += int((selected > 0).sum())
            changes.extend(selected.tolist())
    ordered = sorted(changes)
    return {"samples": len(ordered), "improved_samples": sum(value > 0 for value in ordered),
            "median_gain": ordered[len(ordered) // 2] if ordered else None, "by_task": by_task}


def _migrate_optimizer(model, candidate, live_optimizer, candidate_optimizer, criterion, options):
    from .training import _optimizer

    next_optimizer = _optimizer(candidate.model, criterion, options)
    old_parameters = dict(model.named_parameters())
    for name, parameter in candidate.model.named_parameters():
        if parameter in candidate_optimizer.state:
            next_optimizer.state[parameter] = deepcopy(candidate_optimizer.state[parameter])
        elif name in old_parameters and old_parameters[name] in live_optimizer.state:
            next_optimizer.state[parameter] = deepcopy(live_optimizer.state[old_parameters[name]])
    for parameter in criterion.parameters():
        if parameter in live_optimizer.state:
            next_optimizer.state[parameter] = deepcopy(live_optimizer.state[parameter])
    return next_optimizer


def _copy_live_optimizer_state(model, live_optimizer, candidate, candidate_optimizer):
    """Continue the fixed topology with independent copies of live optimizer moments."""
    existing = dict(model.named_parameters())
    for name, parameter in candidate.model.named_parameters():
        source = existing[name]
        if source in live_optimizer.state:
            candidate_optimizer.state[parameter] = deepcopy(live_optimizer.state[source])


def fit_with_growth(
    model, provider, criterion, loaders, replay, historical, config, options, stage, resume, teacher,
    device, amp_dtype, output, history, provenance, log=None, *, historical_panels=None,
):
    from .training import (_checkpoint_progress, _export_metrics, _optimizer, _pass_batches,
                           _scheduler, _validation_probe, AnchorReservoir, EpochMetrics, run_epoch)

    output.mkdir(parents=True, exist_ok=True)
    log = log or TrainingLog(output)
    growth_options = dict(options["growth"])
    mode = growth_options.pop("mode")
    growth_options["monitor_only"] = mode != "evaluate"
    growth = GrowthManager(max_experts=options["max_experts"], **growth_options)
    optimizer = _optimizer(model, criterion, options)
    scheduler = _scheduler(optimizer, options, options["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    progress = {"epoch": 0, "batch": 0, "optimizer_steps": 0, "best_score": None,
                "train_stats": None, "growth_evaluations": 0}
    if resume:
        progress.update(resume["progress"])
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None and resume["scheduler"] is not None:
            scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        growth.load_state_dict(resume["growth"])
        restore_rng(resume["rng"], device)
    progress.update(history=history, data_provenance=provenance)
    train, validation = loaders
    probe = _validation_probe(train, options["batch_size"], options["training_probe_batches_per_product"])
    if probe is None:
        raise ValueError("Growth monitoring requires a fixed Training probe")
    selection_probe = _validation_probe(validation, options["batch_size"],
                                        options["validation_probe_batches_per_product"])
    growth_validation = _validation_probe(validation, options["batch_size"],
                                          options["growth_validation_probe_batches_per_product"])
    historical_probe = (_validation_probe(historical, options["batch_size"],
                                          options["historical_probe_batches_per_product"])
                        if historical is not None else None)
    historical_stage_probes = {
        name: (_validation_probe(loader, options["batch_size"],
                                 options["historical_probe_batches_per_product"]) or loader)
        for name, loader in (historical_panels or {}).items()}
    growth_validation = growth_validation or validation
    historical_loader = historical_probe or historical or growth_validation
    growth_validation_members_sha256 = sha256(json.dumps(
        list(growth_validation.batch_sampler), separators=(",", ":")).encode()).hexdigest()

    def persist(path, growth_state=None):
        save_checkpoint(path, model, provider, config, stage=stage, criterion=criterion, optimizer=optimizer,
                        scheduler=scheduler, scaler=scaler, progress=_checkpoint_progress(progress),
                        growth=growth if growth_state is None else growth_state,
                        teacher=None if teacher is None else {"model_config": teacher.metadata(),
                                                              "model": teacher.state_dict()})

    for epoch in range(progress["epoch"], options["epochs"]):
        if not progress["batch"]:
            seed_everything(options["training_seed"] + epoch)
        anchor_count = min(options["anchor_count"], model.signatures.anchors.shape[1])
        anchors = (AnchorReservoir(anchor_count, options["training_seed"], train.dataset.provenance,
                                   provider.provenance)
                   if anchor_count and epoch == 0 and not bool(model.signatures.anchor_mask.any()) else None)
        if anchors is not None and progress.get("anchor_state") is not None:
            anchors.selected, generator_state = progress["anchor_state"]
            anchors.generator.set_state(generator_state)
        stats = EpochMetrics(criterion)
        if progress.get("train_stats") is not None:
            stats.load_state_dict(progress["train_stats"])
        batches = iter(_pass_batches(train, options["training_seed"] + epoch, progress["batch"]))
        while True:
            before_batch = progress["batch"]
            base_step = progress["optimizer_steps"] - stats.optimizer_steps
            next_monitor = max(growth.warmup_steps,
                               growth.last_monitor_step + growth.monitoring_interval_steps)
            if growth.last_monitor_step < 0 and progress["optimizer_steps"] >= growth.warmup_steps:
                next_monitor = progress["optimizer_steps"] + 1
            target_step = max(progress["optimizer_steps"] + 1, next_monitor)

            def on_step(current, updated):
                progress["batch"] += 1
                progress["optimizer_steps"] = base_step + current.optimizer_steps
                if updated and progress["optimizer_steps"] % options["checkpoint_interval_steps"] == 0:
                    progress["train_stats"] = current.state_dict()
                    if anchors is not None:
                        progress["anchor_state"] = (anchors.selected, anchors.generator.get_state())
                    persist(output / "last.pt")

            result = run_epoch(
                model, provider, criterion, batches, device, amp_dtype, optimizer=optimizer, scaler=scaler,
                options=options, replay_loaders=replay, replay_seed=options["training_seed"] + epoch,
                step_offset=base_step, teacher=teacher, anchors=anchors, stats=stats, on_step=on_step,
                on_warning=log.failure, max_steps=target_step - base_step,
                require_samples=False, strict_batches=train.dataset.streaming,
            )
            if progress["batch"] == before_batch:
                break
            if progress["optimizer_steps"] < target_step:
                continue
            probe_metrics, probe_output, probe_batch = _training_probe(
                model, provider, criterion, probe, device, amp_dtype)
            monitor = growth.monitor(progress["optimizer_steps"], probe_metrics["data_loss"],
                                     probe_metrics["samples"], model.num_experts)
            log.record({"event": "growth_monitor", "stage": stage, "epoch": epoch + 1,
                        "optimizer_steps": progress["optimizer_steps"], "monitor": monitor,
                        "training_probe": probe_metrics})
            if not monitor["triggered"] or probe_output is None:
                continue
            if progress["growth_evaluations"] >= options["max_growth_evaluations"]:
                log.record({"event": "growth_skipped", "reason": "max_growth_evaluations",
                            "optimizer_steps": progress["optimizer_steps"]})
                continue
            proposal = growth.propose(model, probe_output, probe_batch, criterion,
                                      step=progress["optimizer_steps"], monitor_event=monitor)
            if not proposal["ready"] or not options["candidate_training"]:
                log.record({"event": "growth_proposal", "stage": stage, "proposal": proposal})
                continue
            if historical is None:
                historical_scope = "active_validation"
            else:
                historical_scope = "historical_validation"
            candidates, candidate_optimizers, training_reports = {}, {}, {}
            progress["growth_evaluations"] += 1
            candidate_options = {**options, "learning_rate": options["candidate_learning_rate"]}
            for candidate_mode in CANDIDATE_MODES:
                candidate = CandidateTrainer(model, proposal["parent"], proposal["candidate_id"], candidate_mode)
                candidate_criterion = deepcopy(criterion).requires_grad_(False).eval()
                candidate_optimizer = _optimizer(candidate.model, candidate_criterion, candidate_options)
                if candidate_mode == "fixed_k_continued":
                    _copy_live_optimizer_state(model, optimizer, candidate, candidate_optimizer)
                candidate_scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
                member_digest = sha256()
                started = perf_counter()
                with isolated_candidate_rng(device, options["training_seed"] + progress["optimizer_steps"]):
                    candidate_metrics = run_epoch(
                        candidate.model, provider, candidate_criterion,
                        _candidate_batches(probe, member_digest, options["candidate_max_batches"] or
                                           2 * options["candidate_steps"]),
                        device, amp_dtype, optimizer=candidate_optimizer, scaler=candidate_scaler,
                        options=candidate_options, replay_loaders=replay,
                        replay_seed=options["training_seed"] + progress["optimizer_steps"], teacher=teacher,
                        candidate=candidate, max_steps=options["candidate_steps"],
                        strict_batches=train.dataset.streaming,
                    )
                training_reports[candidate_mode] = {
                    "optimizer_steps": candidate_metrics["optimizer_steps"], "samples": candidate_metrics["samples"],
                    "requested_optimizer_steps": options["candidate_steps"],
                    "skipped_nonfinite_gradients": candidate_metrics["skipped_nonfinite_gradients"],
                    "seconds": perf_counter() - started, "member_sha256": member_digest.hexdigest(),
                    "trainable_parameters": candidate.trainable_parameter_count,
                    "total_parameters": candidate.total_parameter_count,
                    "optimizer_initialization": ("independent_live_state_copy" if candidate_mode == "fixed_k_continued"
                                                 else "fresh"),
                }
                candidates[candidate_mode] = candidate
                candidate_optimizers[candidate_mode] = candidate_optimizer
            target_validation = {"live": run_epoch(model, provider, criterion, growth_validation, device, amp_dtype)}
            historical_validation = {"live": run_epoch(model, provider, criterion, historical_loader, device, amp_dtype)}
            for candidate_mode, candidate in candidates.items():
                candidate.model.router.set_temperature(float(model.router.temperature))
                target_validation[candidate_mode] = run_epoch(
                    candidate.model, provider, criterion, growth_validation, device, amp_dtype)
                historical_validation[candidate_mode] = run_epoch(
                    candidate.model, provider, criterion, historical_loader, device, amp_dtype)
            historical_stage_validation = {}
            for name, panel in historical_stage_probes.items():
                stage_metrics = {"live": run_epoch(model, provider, criterion, panel, device, amp_dtype)}
                for candidate_mode, candidate in candidates.items():
                    stage_metrics[candidate_mode] = run_epoch(
                        candidate.model, provider, criterion, panel, device, amp_dtype)
                historical_stage_validation[name] = stage_metrics
            best_fixed = min(CANDIDATE_MODES[:-1],
                             key=lambda name: target_validation[name]["weighted_normalized_mse"])
            paired = _paired_improvement(candidates["growing_k"].model, candidates[best_fixed].model,
                                         provider, criterion, growth_validation, device, amp_dtype)
            before_state = growth.state_dict()
            before_path = output / f"before-{proposal['candidate_id']}.pt"
            birth_path = output / f"birth-{proposal['candidate_id']}.pt"
            selected, decision = growth.decide_comparison(
                model, candidates, target_validation, historical_validation, proposal=proposal,
                training_reports=training_reports, paired_improvement=paired, step=progress["optimizer_steps"],
                birth_checkpoint=birth_path,
                historical_stage_validation=historical_stage_validation,
            )
            decision["historical_scope"] = historical_scope
            progress["train_stats"] = stats.state_dict()
            if anchors is not None:
                progress["anchor_state"] = (anchors.selected, anchors.generator.get_state())
            if selected is not model:
                # Preserve the exact pre-adaptation function for paired anchor diagnostics.
                persist(before_path, before_state)
                next_optimizer = _migrate_optimizer(model, candidates["growing_k"], optimizer,
                                                    candidate_optimizers["growing_k"], criterion, options)
                model, optimizer = selected, next_optimizer
                if scheduler is not None:
                    state = scheduler.state_dict()
                    scheduler = _scheduler(optimizer, options, options["epochs"])
                    scheduler.load_state_dict(state)
            record = {"event": "growth", "stage": stage, "epoch": epoch + 1,
                      "optimizer_steps": progress["optimizer_steps"], "proposal": proposal,
                      "decision": decision, "target_validation": target_validation,
                      "historical_validation": historical_validation,
                      "historical_stage_validation": historical_stage_validation,
                      "training_reports": training_reports,
                      "growth_validation_members_sha256": growth_validation_members_sha256,
                      "expert_count": model.num_experts}
            if decision["status"] == "accepted":
                record.update(before_checkpoint=str(before_path.resolve()), birth_checkpoint=str(birth_path.resolve()))
            history.append(record)
            log.record(record)
            if decision["status"] == "accepted":
                persist(birth_path)
            persist(output / "last.pt")
        if train.dataset.streaming and result["samples"] != len(train.dataset):
            raise RuntimeError("Growth training did not consume the full frozen Training manifest")
        if anchors is not None:
            anchors.apply(model)
            model.refresh_fingerprints()
            progress.pop("anchor_state", None)
        train_metrics = stats.result(model.num_experts)
        validation_metrics = run_epoch(model, provider, criterion, validation, device, amp_dtype,
                                       strict_batches=validation.dataset.streaming)
        selected = (run_epoch(model, provider, criterion, selection_probe, device, amp_dtype)
                    if selection_probe is not None else validation_metrics)
        score = selected["weighted_normalized_mse"]
        if score is None or not math.isfinite(score):
            raise FloatingPointError("Validation model-selection score is not finite")
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(score)
        elif scheduler is not None:
            scheduler.step()
        progress.update(epoch=epoch + 1, batch=0, train_stats=None)
        best = progress["best_score"] is None or score < progress["best_score"]
        if best:
            progress.update(best_score=score, best_checkpoint=str((output / "best.pt").resolve()))
            persist(output / "best.pt")
        record = {"event": "epoch", "stage": stage, "epoch": epoch + 1, "epochs": options["epochs"],
                  "optimizer_steps": progress["optimizer_steps"], "expert_count": model.num_experts,
                  "temperature": float(model.router.temperature), "train": train_metrics,
                  "validation": validation_metrics, "validation_probe": selected if selection_probe else None,
                  "score": score, "best_checkpoint": best,
                  "learning_rates": [group["lr"] for group in optimizer.param_groups]}
        history.append(record)
        persist(output / "last.pt")
        _export_metrics(output, history)
        log.record(record)
    return {"checkpoint": str(output / "last.pt"), "best_checkpoint": progress.get("best_checkpoint"),
            "experts": model.num_experts, "history": history}
