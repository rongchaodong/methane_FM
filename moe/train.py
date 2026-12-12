"""Command-line entry point for methane MoE training."""

import argparse
import json
from pathlib import Path

from encoding.training import load_config

from .training import run_training


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train or resume the Methane Continual MoE")
    parser.add_argument("--config", type=Path, required=True, help="MoE YAML or JSON configuration")
    parser.add_argument("--stage", choices=("pretrain", "finetune", "continual"), required=True)
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--checkpoint", type=Path, help="Initialize a new stage from the previous stage")
    checkpoints.add_argument("--resume", type=Path, help="Resume a checkpoint from this stage")
    checkpoints.add_argument("--from-scratch", action="store_true", help="Run an independent observation-only finetune experiment")
    parser.add_argument("--label-normalization-manifest", type=Path,
                        help="Read label scales only from a Simulation Training manifest for --from-scratch")
    parser.add_argument("--output-dir", type=Path, help="Override checkpoint and metrics output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-data", action="store_true", help="Freeze data splits and print an audit without training")
    mode.add_argument("--build-cache", action="store_true", help="Build frozen features or the Observation Raw103D cache")
    args = parser.parse_args(argv)
    if args.stage == "continual" and not (args.checkpoint or args.resume):
        parser.error(f"{args.stage} requires --checkpoint or --resume")
    if args.stage == "pretrain" and args.checkpoint:
        parser.error("Use --resume to continue pretraining")
    if args.from_scratch and (args.stage != "finetune" or args.prepare_data or args.build_cache):
        parser.error("--from-scratch requires finetune training")
    if args.stage == "finetune" and not (args.checkpoint or args.resume or args.from_scratch or args.prepare_data or args.build_cache):
        parser.error("Finetune requires --checkpoint or --resume. Use --from-scratch for an independent observation experiment")
    if args.label_normalization_manifest is not None and (args.stage != "finetune" or not (args.from_scratch or args.resume)):
        parser.error("--label-normalization-manifest requires --stage finetune with --from-scratch or --resume")
    config = load_config(args.config)
    if args.label_normalization_manifest is not None:
        config.setdefault("training", {}).setdefault("finetune", {})["label_normalization_manifest"] = str(
            args.label_normalization_manifest)
    result = run_training(config, args.stage, args.checkpoint, args.resume, args.output_dir,
                          prepare_data=args.prepare_data, build_cache=args.build_cache, from_scratch=args.from_scratch)
    if args.prepare_data or args.build_cache:
        print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
