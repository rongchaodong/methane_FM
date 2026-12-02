"""Offline expert attribution and diagnostics for fixed and growing MoE checkpoints."""

from .inference import expert_color, infer_experts

__all__ = ["expert_color", "infer_experts"]
