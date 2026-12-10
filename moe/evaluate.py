"""Evaluate a selected MoE checkpoint on frozen Testing members."""

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from encoding.training import load_config

from .checkpoint import load_checkpoint, restore_encoder, restore_model
from .data import MoEDatasetAdapter, ShardBatchSampler, _collator
from .global_features import GLOBAL_FEATURE, load_feature_provider
from .splits import _read_snapshot, loader_partitions
from .training import _device_and_amp, _make_criterion, run_epoch


def evaluate_checkpoint(config, checkpoint, *, products=None, device="auto", batch_size=2048):
    payload = load_checkpoint(checkpoint)
    settings = payload["effective_config"]
    if settings.get("simulation_scope") is not None:
        raise ValueError("Use an Observation checkpoint to evaluate Testing metrics")
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    if products is None:
        products = settings["training"]["products"]
    if set(products) != set(settings["training"]["products"]):
        raise ValueError("Testing products must match the selected checkpoint Training products")
    options = {**settings["training"], "device": device}
    target_device, amp_dtype = _device_and_amp(options)
    saved = payload["encoder_provenance"]
    feature = config.get("feature")
    if feature and feature.get("kind") == GLOBAL_FEATURE and not feature.get("rectangle_index"):
        index = saved.get("feature_config", {}).get("rectangle_index")
        if index:
            feature = {**feature, "rectangle_index": index}
    provider = load_feature_provider(feature, config.get("encoder", {}), saved).to(target_device)
    restore_encoder(provider, payload)
    model = restore_model(payload).to(target_device).eval()
    criterion = _make_criterion(options, model, target_device, payload["criterion"]).eval()
    ref = payload["progress"]["data_provenance"]["active_manifest"]
    if Path(ref["path"]).name == "baseline-temporal-v1.json":
        from baseline.manifests import load_manifest

        manifest = load_manifest(Path(ref["path"]).parent)
    else:
        ref, manifest = _read_snapshot(Path(ref["path"]), ref)
    segments, provenance = loader_partitions([(ref, manifest)], products, roles=("testing",))[0]
    if provenance["manifests"] != [ref] or not segments:
        raise ValueError("Testing partition differs from the selected Training manifest")
    data = {**config.get("data", {}), **settings["data"]}
    data["cache_export"] = config.get("data", {}).get("cache_export", {})
    global_features = getattr(provider, "kind", None) == GLOBAL_FEATURE
    gatherer = provider.make_gatherer() if data["embedding_mode"] == "online" and not global_features else None
    collator = provider.make_collator() if global_features else _collator(data, gatherer, provider.provenance, provider)
    dataset = MoEDatasetAdapter(segments, provenance)
    cache = getattr(collator, "cache", None)
    if hasattr(cache, "validate_partition"):
        cache.validate_partition(provenance)
    if dataset.streaming:
        sampler = ShardBatchSampler(dataset.shard_lengths, batch_size, shuffle=False, seed=0)
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator, num_workers=0)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator, num_workers=0)
    try:
        metrics = run_epoch(model, provider, criterion, loader, target_device, amp_dtype,
                            strict_batches=dataset.streaming)
        if metrics["samples"] != len(dataset):
            raise RuntimeError("Testing scan did not consume every frozen member")
        return {"checkpoint": str(Path(checkpoint).resolve()), "manifest": ref,
                "products": products, "feature_sha256": provider.provenance.get("feature_sha256"),
                "metrics": metrics}
    finally:
        dataset.close()
        if cache is not None:
            cache.close()
        if global_features:
            collator.close()
        if gatherer is not None:
            for source in gatherer.sources.values():
                source.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args(argv)
    report = evaluate_checkpoint(load_config(args.config), args.checkpoint,
                                 device=args.device, batch_size=args.batch_size)
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
