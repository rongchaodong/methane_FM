"""Command line entry points for offline MoE expert analysis."""

import argparse
from pathlib import Path

import numpy as np
import torch

from encoding.training import load_config

from ..data import ADAPTERS, GRID_PRODUCTS
from ..model import TARGET_TYPES
from .inference import autocast_dtype, expert_color, infer_experts
from .inputs import (analysis_data, arrays, checkpoint_model, checkpoint_provenance, checkpoint_provider,
                     file_sha256, partition_batches, write_json, write_npz)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    helps = {
        "infer": "Attribute a matrix of fixed input features",
        "maps": "Write native-query map shards and temporal aggregates",
        "signature": "Compare checkpoint and descriptive Signature statistics",
        "anchors": "Select shared reference anchors from frozen data",
        "fingerprint": "Compare expert functions on shared anchors",
        "drivers": "Analyze named raw-driver sensitivity on fixed anchors",
        "ablation": "Measure expert removal on fixed Validation data",
        "history": "Export Growth Decisions and paired birth diagnostics",
    }
    options = {}
    for name, description in helps.items():
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True, help="New directory for all analysis outputs")
        cmd.add_argument("--device", default="auto")
        cmd.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
        cmd.add_argument("--batch-size", type=int, default=2048)
        cmd.add_argument("--cpu-threads", type=int)
        options[name] = cmd
    for name in ("signature", "anchors", "ablation", "maps"):
        options[name].add_argument("--config", type=Path, help="Optional feature/cache settings")
    for name in ("signature", "anchors", "ablation"):
        options[name].add_argument("--product", choices=sorted(ADAPTERS), action="append")
        options[name].add_argument("--online", action="store_true", help="Gather instead of using checkpoint caches")
    for name in ("signature", "anchors"):
        options[name].add_argument("--split", choices=("train", "validation"), default="validation")
    options["signature"].add_argument("--observed-tasks", action="store_true")
    options["anchors"].add_argument("--count", type=int, default=96)
    options["anchors"].add_argument("--seed", type=int, default=42)
    options["infer"].add_argument("--features", type=Path, required=True, help="A finite [sample, feature] NPY matrix")
    for name in ("fingerprint", "drivers", "history"):
        options[name].add_argument("--anchors", type=Path, required=name != "history")
    options["history"].add_argument("--before-checkpoint", type=Path)
    options["history"].add_argument("--after-checkpoint", type=Path)

    maps = options["maps"]
    time = maps.add_mutually_exclusive_group(required=True)
    time.add_argument("--date")
    time.add_argument("--month")
    time.add_argument("--start")
    maps.add_argument("--end", help="Exclusive UTC calendar date, for --start")
    maps.add_argument("--interval", choices=("day", "month"), default="day")
    grid = maps.add_mutually_exclusive_group()
    grid.add_argument("--resolution", type=float, default=.5, help="Full regular grid cell width in degrees")
    grid.add_argument("--grid-product", choices=sorted(GRID_PRODUCTS), help="Use the simulation product's native centers and widths")
    maps.add_argument("--bounds", type=float, nargs=4, metavar=("SOUTH", "NORTH", "WEST", "EAST"),
                      default=(-90., 90., -180., 180.))
    maps.add_argument("--read-batch-size", type=int, default=32, help="Bound native data read and encoder batches")
    maps.add_argument("--rows-per-shard", type=int, default=16)
    cache = maps.add_mutually_exclusive_group()
    cache.add_argument("--cache-path", type=Path, help="Versioned direct feature cache with exact Query keys")
    cache.add_argument("--cache-product", choices=sorted(ADAPTERS), help="Use the configured product's verified cache")
    maps.add_argument("--write-feature-cache", type=Path, help="Save generated exact-query features to a new cache")
    maps.add_argument("--plots", action="store_true", help="Write PDF and PNG maps")
    maps.add_argument("--contribution-limit", type=float, help="Symmetric physical color scale for contribution plots")
    return parser


def _matrix_inference(args, model, metadata):
    features = np.load(args.features, mmap_mode="r", allow_pickle=False)
    if features.ndim != 2 or features.shape[1] != model.latent_dim or not len(features):
        raise ValueError("Expected a nonempty two-dimensional feature matrix matching the checkpoint")
    shards = []
    for start in range(0, len(features), args.batch_size):
        batch = np.array(features[start:start + args.batch_size])
        if not np.isfinite(batch).all():
            raise ValueError(f"Nonfinite input features at sample offset {start}")
        result = infer_experts(model, batch, precision=args.precision, include_signature=start == 0)
        if start == 0:
            write_npz(args.output / "checkpoint_signature.npz", metadata,
                      **{name: value.cpu().numpy() for name, value in result["signature"].items()})
        names = ("routing_weights", "dominant_index", "routing_entropy", "normalized_entropy", "base_normalized",
                 "residual_normalized", "prediction_normalized", "base_physical", "residual_physical",
                 "contribution_physical", "total_contribution_physical", "prediction_physical")
        path = args.output / f"samples-{start:08d}.npz"
        write_npz(path, {"sample_offset": start}, **arrays(result, *names),
                  dominant_expert_id=result["dominant_expert_id"])
        shards.append(path.name)
    write_json(args.output / "inference.json", {**metadata, "shards": shards, "samples": len(features),
               "features_path": str(args.features.resolve()), "features_sha256": file_sha256(args.features)})


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.cpu_threads is not None and args.cpu_threads < 1):
        parser.error("Batch size and CPU threads must be positive")
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    autocast_dtype(device, args.precision)
    config_path = getattr(args, "config", None)
    config = load_config(config_path) if config_path else None
    payload, model = checkpoint_model(args.checkpoint, device)
    provenance = checkpoint_provenance(payload)
    metadata = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": file_sha256(args.checkpoint),
                "precision": args.precision, "device": str(device), "feature_provenance": provenance,
                "shared_enabled": model.shared is not None,
                "label_normalization": model.label_normalization.statistics,
                "tasks": TARGET_TYPES, "experts": [
                    {"expert_id": row["expert_id"], "parent_expert_id": row["parent_expert_id"],
                     "color": expert_color(row["expert_id"])} for row in model.expert_records]}
    args.output.mkdir(parents=True, exist_ok=False)

    if args.command == "infer":
        _matrix_inference(args, model, metadata)
    elif args.command == "history":
        from .history import growth_history

        growth_history(args.output, args.checkpoint, payload, model, metadata, anchors_path=args.anchors,
                       before=args.before_checkpoint, after=args.after_checkpoint,
                       batch_size=args.batch_size, precision=args.precision)
    elif args.command in {"fingerprint", "drivers"}:
        from .response import driver_sensitivity, read_anchors, save_fingerprint

        anchors, anchor_metadata = read_anchors(args.anchors, provenance)
        metadata["anchors"] = {**anchor_metadata, "file": str(args.anchors.resolve()), "sha256": file_sha256(args.anchors)}
        if args.command == "fingerprint":
            save_fingerprint(args.output, model, anchors, metadata, args.batch_size, args.precision)
        else:
            driver_sensitivity(args.output, model, anchors, provenance, metadata, args.batch_size, args.precision)
    else:
        provider = checkpoint_provider(payload, device, config)
        if args.command == "maps":
            from .maps import calendar_windows, global_maps

            if bool(args.start) != bool(args.end):
                parser.error("--start and --end are required together")
            windows = list(calendar_windows(date=args.date, month=args.month, start=args.start,
                                            end=args.end, interval=args.interval))
            global_maps(args.output, model, provider, device, analysis_data(payload, config), windows, metadata,
                        resolution=args.resolution, bounds=args.bounds, grid_product=args.grid_product,
                        batch_size=args.batch_size, read_batch_size=args.read_batch_size, rows_per_shard=args.rows_per_shard,
                        precision=args.precision, cache_path=args.cache_path, cache_product=args.cache_product,
                        write_feature_cache=args.write_feature_cache, plots=args.plots,
                        contribution_limit=args.contribution_limit)
        else:
            from .response import select_anchors
            from .statistics import ablation_analysis, signature_analysis

            with partition_batches(payload, provider, device, args.product, getattr(args, "split", "validation"),
                                   args.batch_size, config=config, online=args.online) as (loader, support):
                metadata.update(support, manifest_samples=len(loader.dataset))
                if args.command == "anchors":
                    anchors = select_anchors(loader, provider, device, args.count, args.seed)
                    write_npz(args.output / "anchors.npz", {
                        **metadata, "seed": args.seed, "requested_anchors": args.count,
                        "selection": "Stable hash reservoirs by region and season with supplementary raw-driver ranks",
                        "regions": sorted(set(anchors["region"])), "seasons": sorted(set(anchors["season"])),
                    }, **anchors)
                elif args.command == "signature":
                    signature_analysis(args.output, model, provider, loader, device, args.precision, metadata,
                                       observed_tasks=args.observed_tasks)
                else:
                    ablation_analysis(args.output, model, provider, loader, device, args.precision, metadata)
    print(f"{args.command}: {args.output.resolve()}")


if __name__ == "__main__":
    main()
