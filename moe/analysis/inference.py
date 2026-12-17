"""Read-only task-specific attribution for a restored MoE."""

import colorsys
from hashlib import sha256
from math import log
import re

import numpy as np
import torch

from ..model import TARGET_TYPES


INITIAL_PALETTE = ("#286fa8", "#db7515", "#25874a", "#bf3345", "#8b6243", "#c8589a", "#68747e", "#827615")
GROWTH_PALETTE = ("#754aae", "#087f84", "#a85331", "#4c78af", "#96771c", "#aa5d9e", "#587c74", "#ae4768")


def expert_code(expert_id):
    """A persistent NetCDF integer code with -1 reserved for missing data."""
    return int.from_bytes(sha256(expert_id.encode()).digest()[:8], "big") >> 1


def expert_color(expert_id):
    """Map an ID to the same color wherever it appears."""
    if match := re.fullmatch(r"expert_(g?)([0-9]+)", expert_id):
        palette = GROWTH_PALETTE if match[1] else INITIAL_PALETTE
        index = int(match[2])
        if index < len(palette):
            return palette[index]
    hue = expert_code(expert_id) / (1 << 63)
    rgb = colorsys.hsv_to_rgb(hue, .72, .82)
    return "#" + "".join(f"{round(255 * channel):02x}" for channel in rgb)


def expert_ids(model):
    return tuple(row["expert_id"] for row in model.expert_records)


def autocast_dtype(device, precision):
    if precision == "fp32":
        return None
    if precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    raise ValueError("Analysis precision must be fp32 or bf16 on a BF16-capable CUDA device")


@torch.inference_mode()
def infer_experts(model, features, *, precision="fp32", include_signature=True, signature_distances=False):
    """Return [sample, task, expert] tensors and IDs in parameter order.

    Task order is emission, uptake. The legacy residual_* fields hold direct
    expert predictions when the shared branch is disabled.
    """
    device = next(model.parameters()).device
    features = torch.as_tensor(features, device=device, dtype=torch.float32)
    dtype = autocast_dtype(device, precision)
    training = [module for module in model.modules() if module.training]
    if training:
        model.eval()
    try:
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            output = model(features)
    finally:
        for module in training:
            module.training = True

    ids = expert_ids(model)
    weights = output["routing"].float()
    experts = output["expert_outputs"].float()
    base = output["base"].float()
    prediction = torch.stack([output[task].float() for task in TARGET_TYPES], dim=-1)
    normalization = model.label_normalization
    scale = normalization.std[:, None]
    physical_experts = experts * scale
    if model.shared is None:
        # Routing sums to one, so each direct predictor carries the label offset.
        physical_base = torch.zeros_like(base)
        physical_experts = physical_experts + normalization.mean[:, None]
        contribution = weights * physical_experts
    else:
        physical_base = normalization.denormalize(base)
        contribution = (weights * experts) * scale
    total = contribution.sum(dim=-1)
    physical_prediction = normalization.denormalize(prediction)
    # Bound both evaluation orders by the magnitudes of the additive terms,
    # including when a large base and residual nearly cancel.
    magnitude = normalization.mean.abs() + (base * normalization.std).abs() + contribution.abs().sum(dim=-1)
    tolerance = 16 * torch.finfo(torch.float32).eps * magnitude + torch.finfo(torch.float32).tiny
    if not torch.all((physical_base + total - physical_prediction).abs() <= tolerance):
        raise FloatingPointError("Physical prediction does not match base plus weighted expert contributions")

    dominant = weights.argmax(dim=-1)
    entropy = -(weights * weights.clamp_min(torch.finfo(weights.dtype).tiny).log()).sum(dim=-1)
    result = {
        "tasks": TARGET_TYPES,
        "expert_ids": ids,
        "expert_parent_ids": tuple(row["parent_expert_id"] for row in model.expert_records),
        "routing_weights": weights,
        "dominant_index": dominant,
        "dominant_expert_id": np.asarray(ids)[dominant.cpu().numpy()],
        "routing_entropy": entropy,
        "normalized_entropy": entropy / log(len(ids)) if len(ids) > 1 else torch.zeros_like(entropy),
        "base_normalized": base,
        "residual_normalized": experts,
        "prediction_normalized": prediction,
        "base_physical": physical_base,
        "residual_physical": physical_experts,
        "contribution_physical": contribution,
        "total_contribution_physical": total,
        "prediction_physical": physical_prediction,
    }
    signature = model.signatures
    if include_signature:
        result["signature"] = {name: getattr(signature, name).clone()
                               for name in ("weight", "mean", "m2", "variance")}
    if signature_distances:
        result["signature_distance"] = signature.distances(features).masked_fill(~signature.initialized, torch.nan)
    return result
