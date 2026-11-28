#!/usr/bin/env python3
"""Train Environmental JEPA from configured environmental data files."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from encoding.sampling import GlobalQueryPlan, VALIDATION_MANIFEST, summarize_plan
from encoding.specs import DriverRegistry
from encoding.training import freeze_training_plan, load_config, run_training, training_epochs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/environmental_jepa.yaml")
    parser.add_argument("--output-dir", type=Path, help="Override the training output directory")
    parser.add_argument("--resume", type=Path, help="Resume from a training checkpoint")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--global", dest="global_sampling", action="store_true", help="Train with the global sampling plan")
    mode.add_argument("--plan-global", action="store_true", help="Freeze the validation manifest and report planned workload")
    parser.add_argument("--plan-epochs", type=int, help="Override the number of epochs in the workload report")
    parser.add_argument("--epochs", type=int, help="Total training epochs, including epochs already completed before resume")
    parser.add_argument("--max-steps", type=int, help="Stop at this total number of successful optimizer updates")
    args = parser.parse_args(argv)
    if args.plan_global and any(value is not None for value in (args.epochs, args.max_steps, args.resume)):
        parser.error("--plan-global cannot be combined with --epochs, --max-steps, or --resume")
    if not args.plan_global and args.plan_epochs is not None:
        parser.error("--plan-epochs requires --plan-global. Use --epochs for training")
    for key in ("epochs", "plan_epochs", "max_steps"):
        if (value := getattr(args, key)) is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    config = load_config(args.config)
    try:
        epochs = training_epochs(config, global_sampling=args.plan_global or args.global_sampling,
                                 override=args.plan_epochs if args.plan_global else args.epochs)
    except ValueError as error:
        parser.error(str(error))
    if args.plan_global:
        options = {**config.get("training", {}), **config.get("global_training", {})}
        validation = config.get("global_validation", {})
        plan = GlobalQueryPlan(DriverRegistry.from_dict(config["registry"]), config.get("sampling", {}),
                               config["global_sampling"], config["dataset"].get("target_source", "era5_daily"), validation)
        output = Path(args.output_dir or options.get("output_dir", "encoding/runs/environmental_jepa"))
        destination = validation.get("manifest_path") or output / VALIDATION_MANIFEST
        scope = validation.get("scope", "full")
        batches, digest = plan.freeze_validation(destination, batch_sizes=validation.get("batch_sizes"), scope=scope)
        summary = summarize_plan(plan, epochs, batches)
        summary.update(training_manifest=freeze_training_plan(output, plan), validation_manifest=str(destination),
                       validation_sha256=digest, validation_scope=scope,
                       validation_coverage=plan.validation_summary)
        print(json.dumps(summary, indent=2))
        return summary
    return run_training(config, output_dir=args.output_dir, resume=args.resume, epochs=epochs,
                        global_sampling=args.global_sampling, max_steps=args.max_steps,
                        argv=list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()
