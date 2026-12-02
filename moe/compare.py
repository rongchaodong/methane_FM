"""Run raw dense baselines and MoE variants with an explicit data budget."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

from encoding.training import load_config


BASELINES = {"raw_mlp": "raw", "raw_deep_mlp": "raw_deep_mlp",
             "parameter_matched_mlp": "parameter_matched_mlp"}
MOE_MODELS = {"fixed_k_moe", "growing_k_moe"}
OBSERVATION_PRODUCTS = {"fluxnet", "chamber"}
SIMULATION_PRODUCTS = {"tem_emission", "tem_uptake", "memo_uptake"}
PRODUCTS = OBSERVATION_PRODUCTS | SIMULATION_PRODUCTS


def _membership_audit(baseline_config, moe_config, product):
    """Require identical observed labels in all three temporal roles."""
    from baseline.manifests import load_manifest

    baseline = load_manifest(baseline_config["manifest_dir"], product, verify_sources=False)
    source_name = "simulation.json" if product in SIMULATION_PRODUCTS else "initial_observation.json"
    source_path = Path(moe_config["data"]["split_manifest_dir"]) / source_name
    source = json.loads(source_path.read_text())
    if baseline["flux_unit"] != source["flux_unit"]:
        raise ValueError("Baseline and MoE flux units differ")
    left, right = baseline["products"][product], source["products"][product]
    if (left["task"], left["source"]) != (right["task"], right["source"]):
        raise ValueError("Baseline and MoE task or source definitions differ")
    if product in SIMULATION_PRODUCTS:
        source_ref = next((ref for ref in baseline["source_manifests"]
                           if Path(ref["path"]).resolve() == source_path.resolve()), None)
        if source_ref is None or source_ref["sha256"] != sha256(source_path.read_bytes()).hexdigest():
            raise ValueError("Baseline sampled Simulation manifest has a different Task 1 source")
        counts = {role: left["splits"][role]["stats"]["valid_labels"]
                  for role in ("train", "validation", "testing")}
        digest = sha256(json.dumps(left["splits"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    else:
        counts = {}
        for role in ("train", "validation", "testing"):
            members = left["splits"][role]["members"]
            if members != right["splits"][role]["members"]:
                raise ValueError(f"Baseline and MoE {product} {role} members differ")
            counts[role] = len(members)
        digest = sha256(json.dumps([left["splits"][role]["members"]
                                    for role in ("train", "validation", "testing")],
                                   sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"baseline_manifest_sha256": baseline["content_sha256"],
            "moe_manifest_sha256": source["content_sha256"], "members_sha256": digest,
            "counts": counts, "task": left["task"], "source": left["source"],
            "label_normalization": left["training_normalization"], "flux_unit": baseline["flux_unit"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(*BASELINES, *sorted(MOE_MODELS)))
    parser.add_argument("--comparison-scope", required=True, choices=("independent_product", "cross_product"))
    parser.add_argument("--product", choices=sorted(PRODUCTS))
    parser.add_argument("--stage", choices=("pretrain", "finetune"), default="finetune")
    parser.add_argument("--baseline-config", type=Path, default=Path("baseline/configs/temporal.yaml"))
    parser.add_argument("--moe-config", type=Path, default=Path("moe/configs/moe.yaml"))
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--precision", choices=("fp32", "bf16"))
    parser.add_argument("--device")
    parser.add_argument("--growth-mode", choices=("monitor", "evaluate"), default="monitor")
    parser.add_argument("--growth-warmup-steps", type=int)
    parser.add_argument("--growth-monitoring-interval-steps", type=int)
    parser.add_argument("--growth-plateau-window", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true", help="Start the requested training run")
    parser.add_argument("--test", action="store_true", help="Evaluate the validation-selected checkpoint on Testing")
    args = parser.parse_args(argv)

    if (args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0
            or args.weight_decay < 0):
        parser.error("Invalid training budget or optimizer settings")
    if args.comparison_scope == "independent_product":
        expected_stage = "pretrain" if args.product in SIMULATION_PRODUCTS else "finetune"
        if args.product not in PRODUCTS or args.stage != expected_stage or args.checkpoint:
            parser.error("Independent product comparisons require the product's pretrain or finetune stage")
    elif args.product or args.model in BASELINES:
        parser.error("Cross-product comparisons require a MoE model and no product selection")
    if args.resume and args.checkpoint:
        parser.error("Choose resume or an initial checkpoint")
    if args.execute and args.test:
        parser.error("Choose training or Testing evaluation")
    if (args.execute or args.test) and args.output_dir is None:
        parser.error("Training and Testing require an explicit output directory")

    baseline_config = load_config(args.baseline_config)
    moe_config = load_config(args.moe_config)
    if moe_config.get("feature", {}).get("kind") != "raw":
        parser.error("This raw architecture comparison requires the 103-dimensional raw provider")
    audit = (_membership_audit(baseline_config, moe_config, args.product)
             if args.comparison_scope == "independent_product" else None)
    if args.product:
        from baseline.features import environment_config
        from baseline.manifests import load_manifest
        from baseline.raw_ablation import open_raw_cache

        manifest = load_manifest(baseline_config["manifest_dir"], args.product, verify_sources=False)
        registry, sampling, _ = environment_config(baseline_config["environment_config"])
        with closing(open_raw_cache(baseline_config, manifest, args.product, registry, sampling)) as cache:
            moe_config["data"].update(embedding_mode="cached", cache_path=None,
                                      cache_paths={args.product: str(cache.path)},
                                      baseline_manifest_dir=baseline_config["manifest_dir"])
            audit["raw_cache_sha256"] = cache.identity
            audit["raw_cache_path"] = str(cache.path)
    baseline_config["parameter_match_moe_config"] = str(args.moe_config)
    baseline_config["reuse_existing_raw_cache"] = True
    precision = args.precision or ("fp32" if args.device == "cpu" else "bf16")
    if args.device == "cpu" and precision != "fp32":
        parser.error("CPU comparisons require fp32 precision")
    baseline_config["training"].update(training_seed=args.training_seed, early_stopping_patience=0,
                                      mixed_precision=precision, learning_rate=args.learning_rate,
                                      weight_decay=args.weight_decay, gradient_clip=1.0)
    baseline_config["frozen"]["training_batch_size"] = args.batch_size
    if args.product:
        baseline_config.setdefault("product_overrides", {}).setdefault("frozen", {}).setdefault(args.product, {})[
            "training_batch_size"] = args.batch_size
    moe_config["training"]["common"].update(training_seed=args.training_seed, batch_size=args.batch_size,
                                             patience=0, mixed_precision=precision,
                                             learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                                             gradient_clip=1.0)
    stage_options = moe_config["training"].setdefault(args.stage, {})
    stage_options.update(epochs=args.epochs, batch_size=args.batch_size,
                         learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                         mixed_precision=precision, gradient_clip=1.0, patience=0)
    if args.product:
        stage_options["products"] = [args.product]
    mode = "fixed" if args.model == "fixed_k_moe" else args.growth_mode
    stage_options["growth"] = {**stage_options.get("growth", {}), "mode": mode}
    for name, value in (("warmup_steps", args.growth_warmup_steps),
                        ("monitoring_interval_steps", args.growth_monitoring_interval_steps),
                        ("plateau_window", args.growth_plateau_window)):
        if value is not None:
            stage_options["growth"][name] = value
    if args.device:
        baseline_config["training"]["device"] = args.device
        moe_config["training"]["common"]["device"] = args.device
        if args.device == "cpu":
            baseline_config["training"]["pin_memory"] = False
    plan = {"model": args.model, "comparison_scope": args.comparison_scope, "product": args.product,
            "stage": args.stage, "training_seed": args.training_seed, "epochs": args.epochs,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay, "precision": precision,
            "growth_mode": mode if args.model in MOE_MODELS else None,
            "growth_monitoring": stage_options["growth"] if args.model in MOE_MODELS else None,
            "feature_provider": "raw", "membership_audit": audit,
            "execute": args.execute, "test": args.test,
            "output_dir": str(args.output_dir) if args.output_dir else None}
    if not args.execute and not args.test:
        print(json.dumps(plan, indent=2, allow_nan=False))
        return plan

    if args.model in BASELINES:
        if args.resume and args.output_dir is None:
            parser.error("Resume requires the original baseline output directory")
        from baseline.train import RegressionRun, fit

        baseline_config["output_dir"] = str(args.output_dir)
        run = RegressionRun(baseline_config, BASELINES[args.model], args.product,
                            training_seed=args.training_seed, device=args.device)
        run.options["max_epochs"] = args.epochs
        if args.test:
            from baseline.train import test

            result = test(run)
        else:
            result = fit(run, resume=args.resume)
    else:
        if args.test:
            from .evaluate import evaluate_checkpoint

            result = evaluate_checkpoint(moe_config, args.output_dir / "best.pt",
                                         device=args.device or "auto", batch_size=args.batch_size)
        else:
            from .training import run_training

            moe_config["training"]["common"]["epochs"] = args.epochs
            resume = args.output_dir / "last.pt" if args.resume else None
            result = run_training(moe_config, args.stage, checkpoint=args.checkpoint, resume=resume,
                                  output_dir=args.output_dir,
                                  from_scratch=(args.comparison_scope == "independent_product"
                                                and args.stage == "finetune" and not args.resume))
    print(json.dumps({**plan, "result": result}, indent=2, allow_nan=False, default=str))
    return result


if __name__ == "__main__":
    main()
