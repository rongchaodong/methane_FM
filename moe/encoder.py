import hashlib
from inspect import getsource
import json
from pathlib import Path
from platform import python_version

import netCDF4
import numpy as np
import rasterio
import torch
from torch import nn

from encoding import DriverRegistry, MultiResolutionGatherer, build_data_sources, build_encoder
from encoding.model import ENCODER_FORMAT, SpatioTemporalEnvironmentalEncoder, weights_fingerprint
from encoding.sources import driver_inventory
from encoding.specs import DEFAULT_MAX_TOKENS, QUERY_VERSION
from encoding.training import load_config, source_cache_options, to_device


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_VERSION = "environmental-jepa-online-v3"
ONLINE_PREFIX = "online_encoder."
EMBEDDING_VERSION_KEYS = ("weights_sha256", "query_version", "preprocessing_version", "sampling", "drivers", "model_config")
ENCODER_OPTIONS = {"checkpoint", "expected_best_epoch", "best_metric", "checkpoint_dir", "latent_dim",
                   "jepa_config", "spatial_selection", "max_tokens"}


def runtime_versions():
    return {"python": python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
            "netcdf4": netCDF4.__version__, "netcdf_c": netCDF4.__netcdf4libversion__,
            "hdf5": netCDF4.__hdf5libversion__, "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__, "proj": rasterio.__proj_version__}


def preprocessing_fingerprint(registry, model_config):
    digest = hashlib.sha256(json.dumps([registry, model_config, runtime_versions()], sort_keys=True).encode())
    modules = ("encoding/specs.py", "encoding/sources.py", "encoding/projected.py", "encoding/gather.py",
               "encoding/model.py", "encoding/dataset.py", "moe/data.py", "moe/encoder.py", "moe/cache.py")
    for module in modules:
        digest.update(module.encode())
        digest.update((REPO_ROOT / module).read_bytes())
    for function in (source_cache_options, to_device):
        digest.update(getsource(function).encode())
    return digest.hexdigest()


def _validation_record(checkpoint, metric):
    records = [record for record in checkpoint.get("history", [])
               if record.get("validation") and metric in record["validation"]]
    if not records:
        return None
    return min(records, key=lambda record: record["validation"][metric])


def _resolve_checkpoint(config):
    requested = config.get("checkpoint", "auto")
    expected = config.get("expected_best_epoch", 4)
    metric = config.get("best_metric", "jepa_loss")
    if requested != "auto":
        return Path(requested), expected, metric
    if expected is None:
        raise ValueError("Auto JEPA checkpoint selection requires expected_best_epoch")
    root = Path(config.get("checkpoint_dir", REPO_ROOT / "encoding/model_save"))
    matches = []
    for export in sorted(root.glob("*/encoder_best.pt")):
        state = torch.load(export, map_location="cpu", weights_only=True)
        selection = state.get("provenance", {}).get("selection")
        if selection and selection["epoch"] == expected and selection["metric"] == metric:
            matches.append(export)
    for export in sorted(root.glob("*/encoder.pt")):
        training = export.with_name("last.pt")
        if not training.is_file():
            continue
        state = torch.load(training, map_location="cpu", weights_only=True)
        best = _validation_record(state, metric)
        if best and state.get("pass_state") is None and state.get("epoch") == best["epoch"] == expected:
            matches.append(export)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one exported JEPA checkpoint from best epoch {expected} "
                         f"by validation {metric} in {root}, found: {matches}. Set encoder.checkpoint explicitly.")
    return matches[0], expected, metric


def _online_weights(training):
    return {key.removeprefix(ONLINE_PREFIX): value for key, value in training["model"].items()
            if key.startswith(ONLINE_PREFIX)}


def _training_identity(training, metric):
    completed = training["epoch"]
    active = training.get("pass_state")
    step = training.get("optimizer_step")
    if step is None and "step_base" in training:
        step = training["step_base"] + (active or {}).get("optimizer_steps", 0)
    elif step is None and any("optimizer_steps" in row["train"] for row in training.get("history", []) if "train" in row):
        step = sum(row.get("train", {}).get("optimizer_steps", 0) for row in training["history"])
    best = _validation_record(training, metric)
    value = best["validation"][metric] if best and best["epoch"] == completed and active is None else None
    return completed + int(active is not None), completed, step, value


class EnvironmentalEmbedding(nn.Module):
    def __init__(self, encoder, sampling, provenance):
        super().__init__()
        self.encoder, self.sampling, self.provenance = encoder, sampling, provenance
        self.registry = encoder.registry
        self.latent_dim = encoder.latent_dim
        self.recurrent = isinstance(encoder, SpatioTemporalEnvironmentalEncoder)
        self.encoder.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def make_gatherer(self):
        return MultiResolutionGatherer(self.registry, build_data_sources(self.registry, self.sampling), self.sampling)

    def forward(self, batch):
        # Physical response supervision differentiates with respect to raw drivers.
        if batch["values"].requires_grad:
            return self.encoder(batch)
        with torch.no_grad():
            return self.encoder(batch)

    def accept_cached(self, latent):
        if latent.ndim != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"Cached embeddings must have shape [B, {self.latent_dim}]")
        return latent.detach()


class FrozenFeatureProvider(nn.Module):
    """Expose the same frozen feature interface for raw and encoded inputs."""

    def __init__(self, source, kind, definition, normalization):
        super().__init__()
        self.source = source
        self.kind = kind
        self.latent_dim = source.latent_dim
        self.registry = getattr(source, "registry", None)
        self.sampling = getattr(source, "sampling", None)
        self.recurrent = getattr(source, "recurrent", False)
        base = source.provenance
        definition_hash = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
        normalization_hash = hashlib.sha256(json.dumps(normalization, sort_keys=True).encode()).hexdigest()
        identity = {"provider": kind, "definition": definition_hash, "normalization": normalization_hash,
                    "input_dimension": self.latent_dim, "weights": base.get("weights_sha256"),
                    "query_version": base.get("query_version"), "sampling": base.get("sampling"),
                    "drivers": base.get("drivers"), "preprocessing_version": base.get("preprocessing_version"),
                    "model_config": base.get("model_config")}
        self.provenance = {**base, "feature_provider": kind, "feature_definition": definition,
                           "feature_definition_sha256": definition_hash, "normalization": normalization,
                           "normalization_sha256": normalization_hash, "input_dimension": self.latent_dim,
                           "feature_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()}
        self.source.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def make_gatherer(self):
        if self.registry is None:
            raise ValueError("A custom cached feature provider has no online extractor")
        return MultiResolutionGatherer(self.registry, build_data_sources(self.registry, self.sampling), self.sampling)

    def extract(self, contexts):
        if self.kind != "raw":
            raise ValueError("Only the raw provider extracts features from gathered contexts")
        return self.source.extract(contexts)

    def forward(self, batch):
        return self.source(batch)

    def accept_cached(self, features):
        if features.ndim != 2 or features.shape[-1] != self.latent_dim:
            raise ValueError(f"Cached features must have shape [B, {self.latent_dim}]")
        return features.detach()


class _CachedFeatureSource(nn.Module):
    def __init__(self, dimension, provenance):
        super().__init__()
        self.latent_dim = dimension
        self.provenance = provenance

    def forward(self, features):
        return features


def load_feature_provider(feature_config, encoder_options=None, expected_provenance=None):
    """Load one immutable feature definition and reject incompatible recovery."""
    if feature_config is None:
        return load_environmental_encoder(encoder_options or {}, expected_provenance)
    kind = feature_config.get("kind", "raw")
    if kind == "custom":
        dimension = feature_config["input_dimension"]
        definition = feature_config["definition"]
        normalization = feature_config["normalization"]
        if not isinstance(dimension, int) or dimension < 1 or not definition or not normalization:
            raise ValueError("A custom feature provider requires a positive dimension, definition, and normalization")
        source = _CachedFeatureSource(dimension, {"model_config": {"latent_dim": dimension},
            "weights_sha256": feature_config.get("weights_sha256"),
            "query_version": feature_config.get("query_version", "custom-fixed-query-v1"),
            "preprocessing_version": feature_config["preprocessing_sha256"],
            "sampling": feature_config.get("sampling", {}), "drivers": feature_config.get("drivers", {})})
    elif kind == "jepa":
        source = load_environmental_encoder(feature_config.get("encoder", encoder_options or {}))
        definition = {"kind": "frozen_jepa", "architecture": source.provenance["model_config"]}
        normalization = {"kind": "registry_fixed", "registry": source.registry.to_dict()}
    elif kind in {"raw", "random", "autoencoder"}:
        from baseline.features import feature_source

        defaults = load_config(REPO_ROOT / "baseline/configs/temporal.yaml")
        settings = {**defaults, **feature_config}
        source = feature_source(settings, kind, feature_config.get("encoder_seed", defaults["encoder_seed"]),
                                persist=feature_config.get("persist", True))
        definition = source.provenance.get("definition", {"kind": kind, "architecture": source.provenance["model_config"]})
        normalization = {"kind": "registry_fixed", "registry": source.registry.to_dict()}
    else:
        raise ValueError(f"Unsupported feature provider: {kind}")
    provider = FrozenFeatureProvider(source, kind, definition, normalization)
    if expected_provenance is not None:
        if (expected_provenance.get("feature_sha256") != provider.provenance["feature_sha256"]
                or any(expected_provenance.get(key) != provider.provenance.get(key)
                       for key in EMBEDDING_VERSION_KEYS)):
            raise ValueError("Feature provider, definition, normalization, or input dimension differs from the checkpoint")
    return provider


def load_environmental_encoder(config, expected_provenance=None):
    if unknown := config.keys() - ENCODER_OPTIONS:
        raise ValueError(f"Unsupported encoder options: {sorted(unknown)}")
    path, expected, metric = _resolve_checkpoint(config)
    item = torch.load(path, map_location="cpu", weights_only=True)
    export_identity = None
    if "state_dict" in item and "registry" in item:
        if item.get("format_version", 1) not in (1, ENCODER_FORMAT):
            raise ValueError("Unsupported environmental encoder export version")
        registry, model_config, weights = item["registry"], item["model_config"], item["state_dict"]
        export_identity = item.get("provenance")
        checkpoint_name = "last.pt"
        if export_identity is not None:
            checkpoint_name = export_identity["checkpoint"]
            if checkpoint_name not in {"best.pt", "last.pt"} or export_identity["weight_type"] != "online":
                raise ValueError(f"Invalid exported Encoder provenance: {path}")
            if export_identity["weights_sha256"] != weights_fingerprint(weights):
                raise ValueError(f"Exported Encoder weights hash mismatch: {path}")
        companion = path.with_name(checkpoint_name)
        training = torch.load(companion, map_location="cpu", weights_only=True) if companion.is_file() else None
        if training is not None:
            if export_identity is not None and export_identity["checkpoint_sha256"] != hashlib.sha256(companion.read_bytes()).hexdigest():
                raise ValueError(f"Exported Encoder checkpoint hash mismatch: {companion}")
            online = _online_weights(training)
            if weights.keys() != online.keys() or any(not torch.equal(weights[key], online[key]) for key in weights):
                raise ValueError(f"Export does not match the online context encoder in {companion}")
            training_registry = DriverRegistry.from_dict(training["config"]["registry"]).to_dict()
            if registry != training_registry or any(model_config.get(key, "cross_attention") != value
                                                   for key, value in training["config"].get("model", {}).items()):
                raise ValueError(f"Export configuration does not match {companion}")
            if item.get("sampling") is not None and item["sampling"] != training["config"].get("sampling", {}):
                raise ValueError(f"Export sampling configuration does not match {companion}")
    elif "model" in item and "config" in item:
        training = item
        registry = DriverRegistry.from_dict(item["config"]["registry"]).to_dict()
        model_config, weights = item["config"]["model"], _online_weights(item)
        if not weights:
            raise ValueError(f"No online context encoder in JEPA training checkpoint {path}")
    else:
        raise ValueError(f"Unsupported JEPA checkpoint format: {path}")
    epoch, completed, step, best_value = (None, None, None, None) if training is None else _training_identity(training, metric)
    if export_identity is not None:
        recorded = tuple(export_identity[key] for key in ("epoch", "completed_epochs", "optimizer_step"))
        if training is not None and recorded != (epoch, completed, step):
            raise ValueError(f"Exported Encoder progress does not match {companion}")
        epoch, completed, step = recorded
        selection_record = export_identity.get("selection")
        if selection_record is not None:
            if any(export_identity[key] != selection_record[key] for key in ("epoch", "optimizer_step", "weights_sha256")):
                raise ValueError(f"Best Encoder selection does not match the exported weights: {path}")
            if training is not None and training.get("selected_best") != selection_record:
                raise ValueError(f"Best Encoder selection does not match {companion}")
            if selection_record["metric"] == metric:
                best_value = selection_record["value"]
    if expected is not None and (best_value is None or epoch != expected):
        raise ValueError(f"Cannot verify {path} as best epoch {expected} by validation {metric}")
    sampling = training["config"].get("sampling", {}) if training is not None else item.get("sampling")
    if sampling is None:
        if "jepa_config" not in config:
            raise ValueError("An older standalone JEPA export requires encoder.jepa_config for its sampling settings")
        sampling = load_config(config["jepa_config"])["sampling"]
    encoder = build_encoder(DriverRegistry.from_dict(registry), model_config)
    recurrent = isinstance(encoder, SpatioTemporalEnvironmentalEncoder)
    if recurrent:
        sampling = {"history_days": 90, "spatial_selection": "intersects", **sampling}
    selection = config.get("spatial_selection", sampling["spatial_selection"] if recurrent else "intersects")
    budget_key = "max_daily_tokens" if recurrent else "max_tokens"
    budget = (sampling.get(budget_key, DEFAULT_MAX_TOKENS)
              if selection == sampling.get("spatial_selection", "centers") else DEFAULT_MAX_TOKENS)
    sampling = {**sampling, "spatial_selection": selection, budget_key: config.get("max_tokens", budget)}
    model_config = {**model_config, "architecture": "spatio_temporal_gru" if recurrent else "cross_attention",
                    "latent_dim": encoder.latent_dim}
    manifests = (export_identity.get("manifests") if export_identity else
                 training.get("effective_config", {}).get("manifests") if training else None)
    provenance = dict(checkpoint=str(path.resolve()), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      weights_sha256=weights_fingerprint(weights),
                      role="online_context", weight_type="online", version=EXPORT_VERSION, epoch=epoch,
                      completed_epochs=completed, optimizer_step=step,
                      best_metric=metric, best_metric_value=best_value,
                      model_config=model_config, registry=registry, sampling=sampling,
                      training_manifests=manifests,
                      query_version=QUERY_VERSION, preprocessing_version=preprocessing_fingerprint(registry, model_config),
                      drivers=driver_inventory(DriverRegistry.from_dict(registry), sample_large=True),
                      software=runtime_versions())
    if expected_provenance:
        for key in EMBEDDING_VERSION_KEYS:
            if provenance[key] != expected_provenance.get(key):
                raise ValueError(f"JEPA embedding provenance differs from the MoE checkpoint: {key}")
    if encoder.latent_dim != config.get("latent_dim", encoder.latent_dim):
        raise ValueError("JEPA checkpoint latent dimension does not match encoder.latent_dim")
    encoder.load_state_dict(weights, strict=True)
    return EnvironmentalEmbedding(encoder, sampling, provenance)
