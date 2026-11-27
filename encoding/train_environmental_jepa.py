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
from encoding.training import load_config, run_training


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/environmental_jepa.yaml")
    parser.add_argument("--output-dir", type=Path, help="Override the training output directory")
    parser.add_argument("--resume", type=Path, help="Resume from a training checkpoint")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--global", dest="global_sampling", action="store_true", help="Train with the global sampling plan")
    mode.add_argument("--plan-global", action="store_true", help="Freeze the validation manifest and report planned workload")
    parser.add_argument("--plan-epochs", type=int, help="Override the number of epochs in the workload report")
    parser.add_argument("--max-steps", type=int, help="Stop at this total number of successful optimizer updates")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.plan_global:
        options = config["global_training"]
        validation = config.get("global_validation", {})
        plan = GlobalQueryPlan(DriverRegistry.from_dict(config["registry"]), config.get("sampling", {}),
                               config["global_sampling"], config["dataset"].get("target_source", "era5_daily"), validation)
        destination = validation.get("manifest_path") or Path(args.output_dir or options["output_dir"]) / VALIDATION_MANIFEST
        scope = validation.get("scope", "full")
        batches, digest = plan.freeze_validation(destination, batch_sizes=validation.get("batch_sizes"), scope=scope)
        epochs = options["epochs"] if args.plan_epochs is None else args.plan_epochs
        summary = summarize_plan(plan, epochs, batches)
        summary.update(validation_manifest=str(destination), validation_sha256=digest, validation_scope=scope,
                       validation_coverage=plan.validation_summary)
        print(json.dumps(summary, indent=2))
        return summary
    result = run_training(config, output_dir=args.output_dir, resume=args.resume,
                          global_sampling=args.global_sampling, max_steps=args.max_steps)
    print(f"Encoder saved: {result['encoder_path']}")
    return result


if __name__ == "__main__":
    main()
