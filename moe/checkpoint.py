from pathlib import Path

import torch

from encoding.training import _save_checkpoint, restore_rng, rng_state

from .encoder import EMBEDDING_VERSION_KEYS, weights_fingerprint

FORMAT_VERSION = 5

FEATURE_LINEAGE_KEYS = (
    "feature_provider", "feature_definition", "feature_definition_sha256",
    "normalization", "normalization_sha256", "input_dimension", "feature_sha256",
    "preprocessing_version", "weights_sha256", "query_version", "sampling", "drivers", "model_config",
    "checkpoint_sha256", "pixel_batch_size",
)


def save_checkpoint(path, model, encoder, effective_config, *, stage, criterion=None,
                    optimizer=None, scheduler=None, scaler=None, progress=None, growth=None, teacher=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.refresh_fingerprints()
    payload = {
        "format_version": FORMAT_VERSION,
        "signature_statistics_dtype": "float64",
        "stage": stage,
        "effective_config": effective_config,
        "model_config": model.metadata(),
        "model": model.state_dict(),
        "expert_count": model.num_experts,
        "expert_ids": [record["expert_id"] for record in model.expert_records],
        "expert_lineage": {record["expert_id"]: record["parent_expert_id"]
                           for record in model.expert_records},
        "encoder_provenance": encoder.provenance,
        "feature_provenance": encoder.provenance,
        "encoder": encoder.state_dict(),
        "criterion": criterion.state_dict() if criterion is not None else None,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "progress": progress or {},
        "growth": growth.state_dict() if hasattr(growth, "state_dict") else growth,
        "teacher": teacher,
        "rng": rng_state(next(model.parameters()).device),
    }
    _save_checkpoint(path, payload)
    return path


def load_checkpoint(path, map_location="cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("format_version") not in (3, 4, FORMAT_VERSION):
        raise ValueError(f"Incompatible MoE checkpoint: {path}. Start a new run with an explicit feature provider "
                         "and frozen split manifests.")
    return payload


def restore_model(payload):
    from .model import ContinualMethaneMoE

    model = ContinualMethaneMoE.from_metadata(payload["model_config"])
    if payload.get("expert_count", model.num_experts) != model.num_experts:
        raise ValueError("MoE checkpoint expert count does not match the saved topology")
    if payload.get("expert_ids", [record["expert_id"] for record in model.expert_records]) != [
        record["expert_id"] for record in model.expert_records
    ]:
        raise ValueError("MoE checkpoint expert IDs do not match the saved topology")
    model.load_state_dict(payload["model"], strict=True)
    return model


def restore_encoder(encoder, payload):
    saved = payload["feature_provenance"] if "feature_provenance" in payload else payload["encoder_provenance"]
    if "feature_sha256" in saved or "feature_sha256" in encoder.provenance:
        keys = FEATURE_LINEAGE_KEYS
    else:
        keys = EMBEDDING_VERSION_KEYS
    if any(encoder.provenance.get(key) != saved.get(key) for key in keys):
        raise ValueError("Feature provider provenance does not match the MoE checkpoint")
    if weights_fingerprint(encoder.state_dict()) != weights_fingerprint(payload["encoder"]):
        raise ValueError("MoE checkpoint feature provider state differs from the frozen provider")
    return encoder.eval()
