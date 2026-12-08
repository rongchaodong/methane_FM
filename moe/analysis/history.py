"""Growth decisions, lineage and matched before/after anchor responses."""

from pathlib import Path

import numpy as np

from ..model import TARGET_TYPES
from .inference import expert_color, expert_ids
from .inputs import checkpoint_model, checkpoint_provenance, file_sha256, require_same_features, write_csv, write_json, write_npz
from .response import read_anchors, response_batches


def growth_records(payload):
    progress = payload.get("progress", {})
    history = progress.get("history", [])
    internal = (payload.get("growth") or {}).get("history", [])
    epochs = [row for row in history if row.get("event") == "epoch"]
    records = {(row["optimizer_steps"], row["decision"]["candidate_id"]): row
               for row in history if row.get("event") == "growth"}
    proposals = {(row["step"], row["candidate_id"]): row for row in internal if row.get("status") == "proposed"}
    for decision in internal:
        if decision.get("status") not in {"accepted", "rejected"}:
            continue
        key = decision["step"], decision["candidate_id"]
        if key not in records:
            records[key] = {"event": "growth", "stage": payload.get("stage"), "optimizer_steps": key[0],
                            "expert_count": decision["expert_count"], "decision": decision,
                            "proposal": proposals.get(key, {})}
    return epochs, sorted(records.values(), key=lambda row: row["optimizer_steps"]), internal


def _timeline(output, payload, model, epochs, events):
    from .plots import plt, save_figure

    final_step = payload.get("progress", {}).get("optimizer_steps", 0)
    initial = (events[0]["proposal"].get("expert_count", events[0]["expert_count"] -
                                       int(events[0]["decision"]["status"] == "accepted")) if events else model.num_experts)
    steps = [0] + [row["optimizer_steps"] for row in events] + [final_step]
    counts = [initial] + [row["expert_count"] for row in events] + [model.num_experts]
    write_csv(output / "expert_count.csv",
              [dict(optimizer_step=step, expert_count=count) for step, count in zip(steps, counts)],
              ("optimizer_step", "expert_count"))
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.step(steps, counts, where="post", color="#32537b")
    axis.set(xlabel="Optimizer step", ylabel="Active expert count", yticks=sorted(set(counts)))
    save_figure(figure, output / "expert_count")

    validation = [(row["optimizer_steps"], row.get("validation", {}).get("weighted_normalized_mse")) for row in epochs]
    validation = [(step, value) for step, value in validation if value is not None]
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    if validation:
        axis.plot(*zip(*validation), ".-", color="#303030", label="Epoch Validation")
    statuses = set()
    for record in events:
        decision = record["decision"]
        step, status = record["optimizer_steps"], decision["status"]
        target = record.get("target_validation", decision.get("target_validation", {}))
        scores = [target.get(name, {}).get("weighted_normalized_mse") for name in ("live", "growing_k")]
        if all(value is not None for value in scores):
            color = "#25815d" if status == "accepted" else "#a14732"
            axis.plot([step, step], scores, color=color, alpha=.7)
            axis.scatter(step, scores[-1], color=color, marker="o" if status == "accepted" else "x",
                         label=f"Growing-K candidate ({status})" if status not in statuses else None)
            statuses.add(status)
    axis.set(xlabel="Optimizer step", ylabel="Validation weighted normalized MSE")
    if validation or statuses:
        axis.legend()
    save_figure(figure, output / "growth_validation")

    positions, levels = {}, {}
    figure, axis = plt.subplots(figsize=(9, max(3, .42 * model.num_experts + 1)), layout="constrained")
    for row in model.expert_records:
        expert, parent = row["expert_id"], row["parent_expert_id"]
        level = positions[parent][0] + 1 if parent in positions else 0
        height = levels.get(level, 0)
        levels[level] = height + 1
        positions[expert] = level, height
        if parent in positions:
            x, y = positions[parent]
            axis.annotate("", (level, height), (x, y), arrowprops={"arrowstyle": "->", "color": "#777777",
                                                                  "shrinkB": 7, "shrinkA": 7})
        axis.plot(level, height, "o", color=expert_color(expert))
        axis.annotate(expert, (level, height), xytext=(8, 7), textcoords="offset points", fontsize=9)
    axis.margins(x=.4, y=.2)
    axis.set_axis_off()
    axis.set_title("Expert lineage")
    save_figure(figure, output / "expert_lineage")


def _comparison_path(explicit, recorded, checkpoint):
    if explicit:
        return Path(explicit)
    if recorded:
        path = Path(recorded)
        if path.is_file():
            return path
        sibling = Path(checkpoint).parent / path.name
        if sibling.is_file():
            return sibling
    return None


def _growth_response(output, checkpoint, payload, model, record, anchors_path, before, after, precision, batch_size):
    decision = record["decision"]
    child, parent = decision["candidate_id"], decision["parent_expert_id"]
    lineage = next((row for row in model.expert_records if row["expert_id"] == child), {})
    previous = _comparison_path(before, record.get("before_checkpoint"), checkpoint)
    birth = _comparison_path(after, record.get("birth_checkpoint") or lineage.get("birth_checkpoint"), checkpoint)
    if not previous or not birth:
        return {"candidate_id": child, "status": "unavailable",
                "reason": "Exact pre-growth and birth checkpoints are required"}
    device = next(model.parameters()).device
    previous_payload, prior_model = checkpoint_model(previous, device)
    birth_payload, birth_model = checkpoint_model(birth, device)
    old_ids, new_ids = expert_ids(prior_model), expert_ids(birth_model)
    if set(new_ids) - set(old_ids) != {child} or parent not in old_ids or set(old_ids) - set(new_ids):
        if before or after:
            return {"candidate_id": child, "status": "unavailable",
                    "reason": "Supplied checkpoints do not bracket this expert birth"}
        raise ValueError("Recorded growth checkpoint pair does not match its lineage")
    provenance = checkpoint_provenance(payload)
    for current in (previous_payload, birth_payload):
        require_same_features(provenance, checkpoint_provenance(current))
    if prior_model.label_normalization.statistics != birth_model.label_normalization.statistics:
        raise ValueError("Before and after models must share label normalization")
    anchors, info = read_anchors(anchors_path, provenance)
    prior = response_batches(prior_model, anchors["features"], batch_size, precision)
    later = response_batches(birth_model, anchors["features"], batch_size, precision)
    metadata = {
        "candidate_id": child, "parent_id": parent,
        "before": {"path": str(previous.resolve()), "sha256": file_sha256(previous),
                   "optimizer_step": previous_payload.get("progress", {}).get("optimizer_steps")},
        "after": {"path": str(birth.resolve()), "sha256": file_sha256(birth),
                  "optimizer_step": birth_payload.get("progress", {}).get("optimizer_steps")},
        "anchors": {"path": str(Path(anchors_path).resolve()), "sha256": file_sha256(anchors_path), **info},
        "precision": precision, "status": "analyzed",
    }
    index = record["optimizer_steps"]
    filename = f"growth-response-{index:08d}.npz"
    write_npz(output / filename, metadata, anchor_id=anchors["anchor_id"],
              task=np.asarray(TARGET_TYPES), before_expert_id=np.asarray(old_ids), after_expert_id=np.asarray(new_ids),
              **{f"before_{key}": value for key, value in prior.items()},
              **{f"after_{key}": value for key, value in later.items()})
    rows = []
    pairs = (("parent_before_vs_parent_after", old_ids.index(parent), new_ids.index(parent)),
             ("parent_before_vs_child_after", old_ids.index(parent), new_ids.index(child)))
    for q, task in enumerate(TARGET_TYPES):
        for comparison, i, j in pairs:
            delta = later["residual_normalized"][:, q, j] - prior["residual_normalized"][:, q, i]
            rows.append({"task": task, "comparison": comparison, "anchor_count": len(delta),
                         "residual_response_rmse": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
                         "mean_base_change_physical": float(np.mean(later["base_physical"][:, q] - prior["base_physical"][:, q])),
                         "mean_prediction_change_physical": float(np.mean(later["prediction_physical"][:, q]
                                                                         - prior["prediction_physical"][:, q]))})
        delta = later["residual_normalized"][:, q, new_ids.index(child)] - later["residual_normalized"][:, q, new_ids.index(parent)]
        rows.append({"task": task, "comparison": "parent_after_vs_child_after", "anchor_count": len(delta),
                     "residual_response_rmse": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
                     "mean_base_change_physical": None, "mean_prediction_change_physical": None})
    write_csv(output / f"growth-response-{index:08d}.csv", rows, rows[0].keys())
    return {"candidate_id": child, "status": "analyzed", "file": filename}


def growth_history(output, checkpoint, payload, model, metadata, *, anchors_path=None,
                   before=None, after=None, batch_size=2048, precision="fp32"):
    from .plots import plt, save_figure

    epochs, events, internal = growth_records(payload)
    rows, candidates, changes, comparisons = [], [], [], []
    for record in events:
        decision, proposal, step = record["decision"], record["proposal"], record["optimizer_steps"]
        rows.append({"optimizer_step": step, "stage": record.get("stage"), "expert_count": record["expert_count"],
                     "trigger": proposal.get("monitor", {}).get("reason"), "task": proposal.get("task"),
                     "parent_expert_id": decision["parent_expert_id"], "proposed_expert_id": decision["candidate_id"],
                     "new_expert_id": decision["candidate_id"] if decision["status"] == "accepted" else None,
                     "status": decision["status"], "rejection_reasons": "; ".join(decision.get("reasons", [])),
                     "raw_gain": decision.get("raw_gain"), "complexity_penalty": decision.get("complexity_penalty_value"),
                     "adjusted_gain": decision.get("adjusted_gain")})
        panels = {"target": record.get("target_validation", decision.get("target_validation", {})),
                  "historical": record.get("historical_validation", decision.get("historical_validation", {})),
                  **record.get("historical_stage_validation", decision.get("historical_stage_validation", {}))}
        for panel, results in panels.items():
            for candidate, values in results.items():
                candidates.append({"optimizer_step": step, "panel": panel, "candidate": candidate,
                                   "samples": values.get("samples"),
                                   "weighted_normalized_mse": values.get("weighted_normalized_mse")})
        historical = {"historical": decision.get("historical_degradation", {}),
                      **decision.get("historical_stage_degradation", {})}
        for panel, metrics in historical.items():
            changes.extend({"optimizer_step": step, "panel": panel, "group": group, "normalized_mse_change": value}
                           for group, value in metrics.items())
        if decision["status"] == "accepted":
            comparisons.append(_growth_response(
                output, checkpoint, payload, model, record, anchors_path, before, after, precision, batch_size
            ) if anchors_path else {"candidate_id": decision["candidate_id"], "status": "unavailable",
                                    "reason": "Supply common reference anchors with --anchors"})

    write_csv(output / "growth_events.csv", rows, ("optimizer_step", "stage", "expert_count", "trigger", "task",
              "parent_expert_id", "proposed_expert_id", "new_expert_id", "status", "rejection_reasons", "raw_gain",
              "complexity_penalty", "adjusted_gain"))
    write_csv(output / "candidate_validation.csv", candidates,
              ("optimizer_step", "panel", "candidate", "samples", "weighted_normalized_mse"))
    write_csv(output / "historical_changes.csv", changes,
              ("optimizer_step", "panel", "group", "normalized_mse_change"))
    lineage = [{key: record.get(key) for key in ("expert_id", "parent_expert_id", "creation_stage", "birth_checkpoint")}
               for record in model.expert_records]
    write_csv(output / "expert_lineage.csv", lineage, lineage[0].keys())
    write_json(output / "growth_history.json", {**metadata, "expert_count": model.num_experts, "events": events,
               "monitoring_and_proposals": [row for row in internal if row.get("status") not in {"accepted", "rejected"}],
               "anchor_comparisons": comparisons})
    _timeline(output, payload, model, epochs, events)
    if candidates:
        figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        for candidate in dict.fromkeys(row["candidate"] for row in candidates):
            points = [(row["optimizer_step"], row["weighted_normalized_mse"]) for row in candidates
                      if row["panel"] == "target" and row["candidate"] == candidate
                      and row["weighted_normalized_mse"] is not None]
            if points:
                axis.plot(*zip(*points), "o-", label=candidate)
        axis.set(xlabel="Optimizer step", ylabel="Target Validation weighted normalized MSE")
        if axis.lines:
            axis.legend()
        save_figure(figure, output / "candidate_validation")
def plot_losses(history, output):
    from .plots import plt, save_figure

    epochs = [row for row in history if row.get("event") == "epoch"]
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for role, label in (("train", "Training"), ("validation", "Validation")):
        axis.plot([row["epoch"] for row in epochs], [row[role]["data_loss"] for row in epochs],
                  ".-", label=label)
    axis.set(xlabel="Epoch", ylabel="Normalized MSE")
    axis.legend()
    save_figure(figure, output / "loss_curves")
