"""Open verified checkpoints, feature sources and frozen analysis partitions."""

from contextlib import ExitStack, contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from encoding.training import to_device

from ..checkpoint import load_checkpoint, restore_encoder, restore_model
from ..data import MoEDatasetAdapter, ShardBatchSampler, _collator
from ..global_features import GLOBAL_FEATURE, load_feature_provider
from ..splits import _read_snapshot, loader_partitions


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_model(path, device):
    payload = load_checkpoint(path)
    with torch.random.fork_rng(devices=[]):
        model = restore_model(payload).to(device).eval()
    return payload, model


def checkpoint_provenance(payload):
    return payload.get("feature_provenance", payload["encoder_provenance"])


def require_same_features(expected, current):
    """Compare new providers by their full identity, and old ones by encoder lineage."""
    from ..encoder import EMBEDDING_VERSION_KEYS

    keys = EMBEDDING_VERSION_KEYS
    if "feature_sha256" in expected or "feature_sha256" in current:
        keys = (*keys, "feature_sha256")
    if any(expected.get(key) != current.get(key) for key in keys):
        raise ValueError("Incompatible feature definition, normalization, or checkpoint lineage")


def checkpoint_provider(payload, device, config=None):
    from encoding.model import build_encoder, weights_fingerprint
    from encoding.sources import driver_inventory
    from encoding.specs import DriverRegistry
    from ..encoder import EnvironmentalEmbedding, FrozenFeatureProvider, preprocessing_fingerprint

    config = config or {}
    saved = checkpoint_provenance(payload)
    kind = saved.get("feature_provider")
    with torch.random.fork_rng(devices=[]):
        if "feature" in config or "encoder" in config:
            feature = config.get("feature")
            if feature is not None and feature.get("kind") != GLOBAL_FEATURE:
                feature = {**feature, "persist": False}
            provider = load_feature_provider(feature, config.get("encoder", {}), saved)
        elif kind == GLOBAL_FEATURE:
            provider = load_feature_provider(saved["feature_config"], expected_provenance=saved)
        elif kind == "custom":
            provider = load_feature_provider({
                **saved, "kind": kind, "definition": saved["feature_definition"],
                "preprocessing_sha256": saved["preprocessing_version"],
            }, expected_provenance=saved)
        else:
            registry = DriverRegistry.from_dict(saved["registry"])
            sampling, architecture = saved["sampling"], saved["model_config"]
            if kind in {"raw", "random", "autoencoder"}:
                from baseline.features import RawDrivers, _feature_provenance

                current = _feature_provenance(registry, sampling, architecture,
                                              saved["weights_sha256"], saved["feature_definition"])
            else:
                current = {
                    "drivers": driver_inventory(registry, sample_large=True),
                    "preprocessing_version": preprocessing_fingerprint(registry.to_dict(), architecture),
                }
            if any(current[key] != saved[key] for key in ("drivers", "preprocessing_version")):
                raise ValueError("Current drivers or preprocessing differ from the checkpoint")
            if kind == "raw":
                source = RawDrivers(registry, sampling)
                if list(source.names) != saved["feature_definition"]["columns"]:
                    raise ValueError("Raw feature columns differ from the checkpoint")
                source.provenance = saved
            else:
                encoder_options = dict(architecture)
                if encoder_options.get("architecture") == "spatio_temporal_gru":
                    # Checkpoint provenance also carries the output dimension for cache readers.
                    encoder_options.pop("latent_dim", None)
                source = EnvironmentalEmbedding(build_encoder(registry, encoder_options), sampling, saved)
            provider = (FrozenFeatureProvider(source, kind, saved["feature_definition"], saved["normalization"])
                        if kind is not None else source)
            provider.load_state_dict(payload["encoder"], strict=True)
            if kind != "raw" and weights_fingerprint(source.encoder.state_dict()) != saved["weights_sha256"]:
                raise ValueError("Frozen Encoder weights do not match the checkpoint provenance")
    return restore_encoder(provider, payload).to(device)


def analysis_data(payload, config=None, *, online=False):
    saved = payload.get("effective_config", {}).get("data", {})
    # A supplied config can relocate caches without changing feature provenance.
    override = (config or {}).get("data", {})
    keys = ("cache_path", "cache_paths", "cache_dtype", "baseline_manifest_dir", "embedding_mode")
    data = {**saved, **{key: override[key] for key in keys if key in override}}
    data["cache_export"] = {"precision": "fp32", **saved.get("cache_export", {}), **override.get("cache_export", {})}
    if online:
        data["embedding_mode"] = "online"
    return data


@torch.inference_mode()
def batch_features(provider, batch, device):
    if "latent" in batch:
        return provider.accept_cached(batch["latent"].to(device))
    with torch.autocast(device.type, enabled=False):
        return provider(to_device(batch["environment"], device))


@contextmanager
def partition_batches(payload, provider, device, products, split, batch_size, *, config=None, online=False):
    """Stream a checkpoint's frozen Training or Validation members."""
    if split not in {"train", "validation"}:
        raise ValueError("Expert analysis partitions must be train or validation")
    settings = payload["effective_config"]
    ref = payload["progress"]["data_provenance"]["active_manifest"]
    if Path(ref["path"]).name == "baseline-temporal-v1.json":
        from baseline.manifests import load_manifest

        manifest = load_manifest(Path(ref["path"]).parent)
        if manifest["content_sha256"] != ref["sha256"]:
            raise ValueError("Baseline manifest differs from the checkpoint")
    else:
        manifest = _read_snapshot(Path(ref["path"]), ref)
    active_products = set(settings["training"]["products"])
    products = sorted(set(products or active_products))
    if set(products) - active_products:
        raise ValueError("Choose products in the checkpoint's active partition")
    data = analysis_data(payload, config, online=online)
    segments, provenance = loader_partitions([(ref, manifest)], products, roles=(split,))[0]
    if provenance["manifests"] != [ref] or not segments:
        raise ValueError(f"No frozen {split} members match the requested products")
    with ExitStack() as resources:
        dataset = MoEDatasetAdapter(segments, provenance)
        resources.callback(dataset.close)
        gatherer = provider.make_gatherer() if data.get("embedding_mode", "online") == "online" else None
        if gatherer is not None:
            resources.callback(gatherer.close)
        collator = _collator(data, gatherer, provider.provenance, provider)
        cache = collator.cache
        if cache is not None:
            resources.callback(cache.close)
        if hasattr(cache, "validate_partition"):
            cache.validate_partition(provenance)
        if dataset.streaming:
            sampler = ShardBatchSampler(dataset.shard_lengths, batch_size, shuffle=False, seed=0)
            loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator, num_workers=0)
        else:
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator, num_workers=0)
        yield loader, {"partition": provenance, "cache_identity": cache.identity if cache else None}


def arrays(result, *names):
    return {name: result[name].detach().cpu().numpy() for name in names}


def write_npz(path, metadata, **values):
    np.savez_compressed(path, metadata=np.asarray(json.dumps(metadata, allow_nan=False, default=str)), **values)
