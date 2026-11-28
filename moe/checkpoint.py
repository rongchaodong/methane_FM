from pathlib import Path

import torch

from encoding.training import _save_checkpoint, restore_rng, rng_state

from .encoder import EMBEDDING_VERSION_KEYS, weights_fingerprint

FORMAT_VERSION = 4


def save_checkpoint(path, model, encoder, effective_config, *, stage, criterion=None,
                    optimizer=None, scheduler=None, scaler=None, progress=None, growth=None, teacher=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "signature_statistics_dtype": "float64",
        "stage": stage,
        "effective_config": effective_config,
        "model_config": model.metadata(),
        "model": model.state_dict(),
        "encoder_provenance": encoder.provenance,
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
    if payload.get("format_version") not in (3, FORMAT_VERSION):
        raise ValueError(f"Incompatible MoE checkpoint: {path}. Start a new MoE run with an explicit JEPA encoder "
                         "and the existing Task 1 split manifests.")
    return payload


def restore_model(payload):
    from .model import ContinualMethaneMoE

    model = ContinualMethaneMoE.from_metadata(payload["model_config"])
    model.load_state_dict(payload["model"], strict=True)
    return model


def restore_encoder(encoder, payload):
    saved = payload["encoder_provenance"]
    if any(encoder.provenance.get(key) != saved.get(key)
           for key in EMBEDDING_VERSION_KEYS):
        raise ValueError("JEPA encoder provenance does not match the MoE checkpoint")
    if weights_fingerprint(encoder.state_dict()) != weights_fingerprint(payload["encoder"]):
        raise ValueError("MoE checkpoint encoder state differs from the frozen JEPA parameters or buffers")
    return encoder.eval()
