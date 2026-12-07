"""Evaluate one frozen Task 2 Encoder on the two Task 6C observation products."""

import argparse
from contextlib import ExitStack, closing, contextmanager
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from baseline.features import MethaneMLP, environment_config
from baseline.manifests import digest, load_manifest, partitions
from baseline.raw_ablation import RAW_DIM, open_raw_cache
from baseline.train import (CONFIG_PATH, ROLES, RegressionMetrics, RegressionRun, fit,
                            panel_samples, test as evaluate_best)
from moe.cache import _write_json
from moe.data import cache_query_key
from .environment import Environment
from .global_ae import INPUT_VERSION, MODEL_NAMES, load_frozen_encoder
from .global_ae_data import dataset_identity
from .global_ae_fallback import NativePointFallback
from .global_ae_pool import EMBEDDING_DIM, SOIL_DIM, STATUS_NAMES, VALID, FrozenQueryEncoder
from .model import weights_fingerprint
from .training import _save_checkpoint, load_config, seed_everything, to_device
from .validation import LatentMetrics


VERSION = "global-ae-observations-v2"
PRODUCTS = ("fluxnet", "chamber")
FEATURES = ("embedding_only", "raw_plus_embedding")
SOIL_GROUPS = ("all_valid", "partially_missing", "all_missing")
DATA_ROOT = Path("/common/users/rd1281/methane_data/environment")
DEFAULT_INPUT = DATA_ROOT / "global_environment_5km_v1.nc"
DEFAULT_SHARED = DATA_ROOT / "task3_global_ae_downstream_v1"


@contextmanager
def _result_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".downstream.lock").open("a") as stream:
        # Two Encoders can finish at the same time and request the same Raw run.
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _observation_catalogue(config, manifest, product, smoke_rows):
    index, queries, parts, membership = {}, [], {}, {}
    for role, (segments, provenance) in zip(ROLES, partitions(config["manifest_dir"], manifest, product)):
        rows = [{**row, "manifest_index": ordinal} for ordinal, row in enumerate(segments[0])]
        if smoke_rows is not None:
            rows = panel_samples(rows, smoke_rows)
        for row in rows:
            query = row["query"]
            key = cache_query_key(query)
            if key not in index:
                index[key] = len(queries)
                queries.append(query)
            row["embedding_index"] = index[key]
        parts[role] = ([rows], provenance)
        membership[role] = torch.tensor([[row["manifest_index"], row["embedding_index"]] for row in rows], dtype=torch.int64)
    return parts, queries, list(index), membership


def _embedding_checksum(payload):
    checksum = hashlib.sha256()
    for name in ("vectors", "status", "soil_pixels", "fallback", "soil_variables"):
        checksum.update(memoryview(payload[name].numpy()))
    return checksum.hexdigest()


def _cached_embeddings(pool, queries, keys, membership, identity, output):
    identity = {**identity, "membership_sha256": digest({role: rows.tolist() for role, rows in membership.items()})}
    directory = output / "embeddings" / identity["product"] / digest(identity)[:24]
    path = directory / "embeddings.pt"
    with _result_lock(directory):
        reused = path.is_file()
        if reused:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        else:
            started = perf_counter()
            source_reads, disk_hits = pool.fallback.source_reads, pool.fallback.disk_hits
            encoded = pool.encode(queries)
            payload = {key: torch.from_numpy(value) for key, value in encoded.items()}
            payload.update(identity=identity, query_keys=keys, roles=membership, seconds=perf_counter() - started)
            payload["fallback_years"] = {"source_reads": pool.fallback.source_reads - source_reads,
                                         "disk_hits": pool.fallback.disk_hits - disk_hits}
            payload["content_sha256"] = _embedding_checksum(payload)
        if (payload["identity"] != identity or payload["query_keys"] != keys
                or any(not torch.equal(payload["roles"][role], membership[role]) for role in ROLES)
                or payload["content_sha256"] != _embedding_checksum(payload)):
            raise ValueError(f"Embedding cache does not match the frozen observation queries: {path}")
        valid, vectors, status, pixels, soil = (payload[key] for key in ("valid", "vectors", "status", "soil_pixels", "soil_variables"))
        if (vectors.shape != (len(keys), EMBEDDING_DIM) or status.shape != (len(keys),)
                or not torch.equal(valid, status == VALID) or not torch.equal(valid, pixels > 0)
                or (status >= len(STATUS_NAMES)).any() or not torch.isfinite(vectors[valid]).all()
                or (soil[valid] < 0).any() or (soil[valid] > SOIL_DIM).any()
                or not torch.isnan(vectors[~valid]).all()):
            raise ValueError(f"Invalid embedding availability or vector data in {path}")
        if not valid.all():
            first = int((~valid).nonzero()[0, 0])
            raise ValueError(f"{int((~valid).sum())} observation queries have no embedding after native fallback. "
                             f"First query {keys[first]}, status {STATUS_NAMES[int(status[first])]}.")
        if not reused:
            _save_checkpoint(path, payload)
    report = {"path": str(path), "seconds": payload["seconds"], "reused": reused, "unique_queries": len(keys),
              "fallback_queries": int(payload["fallback"].sum()), "fallback_years": payload["fallback_years"],
              "content_sha256": payload["content_sha256"]}
    return payload, report


def _all_members(parts, payload, manifest, product):
    soil = payload["soil_variables"]
    classes = torch.where(soil == SOIL_DIM, 0, torch.where(soil == 0, 2, 1))
    indexed, counts, ordinals = {}, {}, {}
    for role, (segments, provenance) in parts.items():
        rows, indices = segments[0], payload["roles"][role]
        positions = indices[:, 1]
        labels = [{**row, "feature_index": position} for row, position in zip(rows, positions.tolist())]
        ordinals[role] = indices[:, 0].tolist()
        indexed[role] = ([labels], {**provenance, "samples": len(labels)})
        histogram = torch.bincount(classes[positions], minlength=len(SOIL_GROUPS)).tolist()
        fallback = int(payload["fallback"][positions].sum())
        counts[role] = {"manifest": manifest["products"][product]["splits"][role]["stats"]["valid_labels"],
                        "evaluated": len(labels), "nc": len(labels) - fallback, "fallback": fallback,
                        "soil_groups": dict(zip(SOIL_GROUPS, histogram))}
    return indexed, counts, digest(ordinals), classes


class CachedVectorCollator:
    def __init__(self, vectors, soil_classes):
        self.vectors, self.soil_classes = vectors, soil_classes

    def __call__(self, rows):
        indices = [row["feature_index"] for row in rows]
        return {"inputs": self.vectors[indices], "soil_class": self.soil_classes[indices],
                "target": torch.tensor([row["target"] for row in rows], dtype=torch.float64)}

    def close(self):
        pass


class FrozenObservationRun(RegressionRun):
    """Use the baseline regression loop with precomputed, aligned task features."""

    def __init__(self, product, experiment, vectors, soil_classes, parts, manifest, options, seed, device, source, root, scope):
        self.product, self.experiment, self.vectors, self.parts = product, experiment, vectors, parts
        self.soil_classes = soil_classes
        self.mode, self.feature = "cached", None
        self.options = {**options, "pin_memory": options.get("pin_memory", False) and device.type == "cuda"}
        self.seed, self.device = seed, device
        self.precision, self.scope = options["mixed_precision"], scope
        self.stats = manifest["products"][product]["training_normalization"]
        self.counts = {role: len(part[0][0]) for role, part in parts.items()}
        self.identity = {"format": VERSION, "scope": scope, "experiment": experiment, "product": product,
                         "training_seed": seed, "device": str(device), "options": self.options, "counts": self.counts,
                         "manifest_sha256": manifest["content_sha256"], "input_dimension": vectors.shape[-1],
                         "target_normalization": self.stats, "flux_unit": manifest["flux_unit"],
                         "evaluation_scope": manifest["evaluation_scope"], "source": source}
        self.destination = root / product / f"seed-{seed}" / digest(self.identity)[:24]
        seed_everything(seed)
        self.model = MethaneMLP(vectors.shape[-1]).to(device)
        parameters = sum(param.numel() for param in self.model.parameters())
        self.parameters = {"trainable_parameters": parameters, "total_parameters": parameters}

    def collator(self, role="train"):
        return CachedVectorCollator(self.vectors, self.soil_classes)


def _effective_rank(vectors, parts):
    ranks = {}
    for role, (segments, _) in parts.items():
        metric = LatentMetrics(())
        metric.update_embeddings(vectors[[row["feature_index"] for row in segments[0]]])
        ranks[role] = metric.report()["context"]["effective_rank"]
    return ranks


@torch.inference_mode()
def _test_with_groups(run):
    overall = RegressionMetrics(run.device, run.stats)
    grouped = {group: RegressionMetrics(run.device, run.stats) for group in SOIL_GROUPS}
    started = perf_counter()
    run.model.eval()
    with closing(run.collator("testing")) as collator:
        loader = run.loader("testing", collator)
        for batch in loader:
            batch = to_device(batch, run.device, non_blocking=loader.pin_memory)
            prediction = run.predict(batch)
            overall.update(prediction, batch["target"])
            for index, metrics in enumerate(grouped.values()):
                mask = batch["soil_class"] == index
                metrics.update(prediction[mask], batch["target"][mask])
        loader.dataset.close()
    if overall.count != run.counts["testing"] or sum(item.count for item in grouped.values()) != overall.count:
        raise ValueError("Soil groups did not cover the complete testing membership")
    empty = {"samples": 0, "loss": None, "rmse": None, "mae": None, "r2": None, "mean_bias": None}
    return {**overall.report(), "seconds": perf_counter() - started}, {
        group: metrics.report() if metrics.count else empty.copy() for group, metrics in grouped.items()}


def _fit_or_reuse(run, *, embedding_rank=None):
    result_path = run.destination / "result.json"
    with _result_lock(run.destination):
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            if result["identity"] != run.identity:
                raise ValueError(f"A downstream result has a different run identity: {result_path}")
            return {**result, "reused": True, "path": str(result_path)}
        fit(run, resume=(run.destination / "last.pt").is_file())
        report = evaluate_best(run)
        _, test_groups = _test_with_groups(run)
        last = torch.load(run.destination / "last.pt", map_location="cpu", weights_only=True)
        result = {"identity": run.identity, "selected_best": report["selected_best"], "parameters": report["parameters"],
                  "epochs_completed": last["epoch"], "training_seconds": sum(row["training_seconds"] for row in last["history"]),
                  "validation_seconds": sum(row["validation"]["seconds"] for row in last["history"]),
                  "effective_rank": _effective_rank(run.vectors, run.parts), "embedding_effective_rank": embedding_rank,
                  "testing_soil_groups": test_groups,
                  **{role: report[key] for role, key in zip(ROLES, ("training", "validation", "testing"))}}
        _write_json(result_path, result)
    return {**result, "reused": False, "path": str(result_path)}


def _archived_raw(config, manifest, product, seed):
    directory = Path(config["output_dir"]) / "raw" / product / "native" / f"seed-{seed}"
    if any(not (directory / name).is_file() for name in ("best.pt", "last.pt", "testing.json")):
        raise FileNotFoundError(f"The saved Task 6C Raw103D reference for {product}, seed {seed}, is missing in {directory}")
    archived = json.loads((directory / "testing.json").read_text())
    best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
    identity = archived["identity"]
    data = manifest["products"][product]
    selected = archived["selected_best"]
    if (identity["data"]["manifest_sha256"] != manifest["content_sha256"] or identity["training_seed"] != seed
            or identity["product"] != product or identity["experiment"] != "raw"
            or identity["target_normalization"] != data["training_normalization"]
            or identity["counts"] != {role: data["splits"][role]["stats"]["valid_labels"] for role in ROLES}
            or best["identity"] != identity or last["identity"] != identity
            or selected != best["selected_best"] or selected != last["selected_best"]
            or best["epoch"] != selected["epoch"] or weights_fingerprint(best["model"]) != selected["weights_sha256"]):
        raise ValueError(f"Archived Raw103D report or checkpoints have a different observation identity: {directory}")
    return archived, best["model"], last["history"], directory.resolve()


def _score_archived_raw(run, archived, weights, history, directory):
    result_path = run.destination / "raw_reference.json"
    with _result_lock(run.destination):
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            if result["identity"] != run.identity:
                raise ValueError(f"Cached Raw103D reference identity differs: {result_path}")
            return {**result, "reused": True, "path": str(result_path)}
        run.model.load_state_dict(weights)
        measured, groups = _test_with_groups(run)
        result = {"identity": run.identity, "archived_result": str(directory / "testing.json"),
                  "archived_checkpoint": str(directory / "best.pt"), "selected_best": archived["selected_best"],
                  "epochs_completed": len(history), "training_seconds": sum(row["training_seconds"] for row in history),
                  "parameters": archived["parameters"], "effective_rank": _effective_rank(run.vectors, run.parts),
                  "testing": archived["testing"] if run.scope == "formal" else measured,
                  "testing_recomputed": measured, "testing_soil_groups": groups}
        _write_json(result_path, result)
    return {**result, "reused": False, "path": str(result_path)}


def _write_results(output, summary):
    rows = []
    for result in summary["experiments"]:
        identity = result["identity"]
        product, seed = identity["product"], identity["training_seed"]
        raw = summary["shared_raw_baselines"][product][str(seed)]
        row = {"model": summary["model"], "product": product, "seed": seed, "features": identity["experiment"],
               "dimension": identity["input_dimension"], "epochs": result["epochs_completed"],
               "best_epoch": result["selected_best"]["epoch"], "training_seconds": result["training_seconds"],
               "embedding_seconds": summary["embedding_caches"][product]["seconds"],
               "raw103d_rmse": raw["testing"]["rmse"], "raw103d_mae": raw["testing"]["mae"],
               "raw103d_r2": raw["testing"]["r2"]}
        for role in ROLES:
            counts = summary["coverage"][product][role]
            row.update({f"{role}_{key}": counts[key] for key in ("manifest", "evaluated", "nc", "fallback")})
            row.update({f"{role}_{key}": result[role][key] for key in ("rmse", "mae", "r2")})
            row[f"{role}_effective_rank"] = result["effective_rank"][role]
            row[f"{role}_embedding_effective_rank"] = result["embedding_effective_rank"][role]
        for group in SOIL_GROUPS:
            for key in ("samples", "rmse", "mae", "r2"):
                row[f"testing_{group}_{key}"] = result["testing_soil_groups"][group][key]
                row[f"raw103d_{group}_{key}"] = raw["testing_soil_groups"][group][key]
        rows.append(row)
    _write_json(output / "results.json", summary)
    with (output / ".results.csv.tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / ".results.csv.tmp").replace(output / "results.csv")


def run_downstream(args):
    config = load_config(args.config)
    if config["scope"] != "formal" or "smoke_rows_per_role" in config:
        raise ValueError("Use the Task 6C formal configuration and --smoke-rows for a bounded run")
    if args.smoke_rows is not None and args.smoke_rows < 1 or args.epochs is not None and args.epochs < 1:
        raise ValueError("Smoke rows and epoch overrides must be positive")
    if args.encoder_batch_size < 1:
        raise ValueError("Encoder batch size must be positive")
    seed_list = sorted(set(args.seed or [config["training"]["training_seed"]]))
    device = torch.device(args.device or config["training"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for a CPU run")
    torch.set_num_threads(config["training"].get("cpu_threads", 2))
    scope = "formal" if args.smoke_rows is None else "smoke"
    output = Path(args.output_dir).resolve()
    encoded = Path(args.encoder).read_bytes()
    checkpoint = torch.load(io.BytesIO(encoded), map_location="cpu", weights_only=True)
    if (checkpoint.get("format") != INPUT_VERSION or checkpoint["temporal"] != args.model.startswith("temporal")
            or checkpoint["architecture"]["embedding_dim"] != EMBEDDING_DIM):
        raise ValueError("Expected a 32D Task 2 Frozen Encoder with the requested Point or Temporal architecture")
    encoder_sha = hashlib.sha256(encoded).hexdigest()
    summary = {"format": VERSION, "scope": scope, "model": args.model, "encoder": str(Path(args.encoder).resolve()),
               "encoder_sha256": encoder_sha, "encoder_precision": "fp32", "seeds": seed_list, "coverage": {},
               "embedding_caches": {}, "shared_raw_baselines": {}, "experiments": []}
    registry, sampling, _ = environment_config(config["environment_config"])
    with _result_lock(output), Environment(args.input) as environment, ExitStack() as readers:
        data_identity = dataset_identity(environment)
        identity_keys = ("schema", "build", "spatial", "size")
        if any(checkpoint["data_identity"][key] != data_identity[key] for key in identity_keys):
            raise ValueError("The Task 2 Frozen Encoder and environment NC data identities differ")
        summary["data_identity"] = data_identity
        fallback = readers.enter_context(closing(NativePointFallback(environment, registry, sampling,
                                                                    args.fallback_cache_dir, data_identity)))
        summary["fallback_cache"] = str(fallback.directory.resolve())
        pool = FrozenQueryEncoder(environment, load_frozen_encoder(io.BytesIO(encoded), device), fallback=fallback,
                                  batch_size=args.encoder_batch_size)
        for product in PRODUCTS:
            manifest = load_manifest(config["manifest_dir"], product)
            references = {seed: _archived_raw(config, manifest, product, seed) for seed in seed_list}
            summary["manifest_sha256"] = manifest["content_sha256"]
            parts, queries, keys, memberships = _observation_catalogue(config, manifest, product, args.smoke_rows)
            identity = {"format": VERSION, "product": product, "scope": scope, "model": args.model,
                        "encoder_sha256": encoder_sha, "manifest_sha256": manifest["content_sha256"],
                        "data_identity": data_identity, "fallback_sha256": fallback.fingerprint,
                        "encoder_device": str(device), "precision": "fp32"}
            payload, cache_record = _cached_embeddings(pool, queries, keys, memberships, identity, output)
            parts, counts, cohort_sha, soil_classes = _all_members(parts, payload, manifest, product)
            summary["coverage"][product], summary["embedding_caches"][product] = counts, cache_record
            for role, stats in counts.items():
                if scope == "formal" and stats["evaluated"] != stats["manifest"]:
                    raise ValueError(f"{product}/{role} must use all archived Task 6C labels")
                print(f"{product}/{role} encoded {stats['evaluated']:,}. "
                      f"NC {stats['nc']:,}, native fallback {stats['fallback']:,}", flush=True)
            embeddings = payload["vectors"]
            embedding_rank = _effective_rank(embeddings, parts)
            with closing(open_raw_cache(config, manifest, product, registry, sampling)) as raw_cache:
                samples = [{"product": product, "query": query} for query in queries]
                raw_rows = raw_cache.read(samples)
                if any(row is None for row in raw_rows):
                    raise ValueError(f"A {product} Task 6C observation has no existing Raw103D cache row")
                raw = torch.stack(raw_rows)
                source = {"raw_cache_sha256": raw_cache.identity, "cohort_sha256": cohort_sha,
                          "soil_classes_sha256": digest(soil_classes.tolist())}
            if raw.shape != (len(embeddings), RAW_DIM):
                raise ValueError("Raw103D and cached observation embeddings are misaligned")
            joined = torch.cat((raw, embeddings), dim=-1)
            options = {**config["training"], **config["frozen"], **config["product_overrides"]["frozen"][product]}
            if args.epochs is not None:
                options["max_epochs"] = args.epochs
            if args.precision is not None:
                options["mixed_precision"] = args.precision
            summary["shared_raw_baselines"][product] = {}
            for seed in seed_list:
                archived, weights, history, directory = references[seed]
                archived_cache = archived["identity"]["source"].get("raw_cache_sha256")
                if archived_cache is not None and archived_cache != source["raw_cache_sha256"]:
                    raise ValueError(f"The {product} Raw103D cache differs from the archived baseline inputs")
                raw_source = {**source, "archived_weights_sha256": archived["selected_best"]["weights_sha256"]}
                raw_options = archived["identity"]["options"]
                raw_run = FrozenObservationRun(product, "raw103d", raw, soil_classes, parts, manifest, raw_options,
                                               seed, device, raw_source, Path(args.shared_baseline_dir).resolve(), scope)
                summary["shared_raw_baselines"][product][str(seed)] = _score_archived_raw(raw_run, archived, weights, history, directory)
                embedding_source = {**source, "encoder": args.model, "encoder_sha256": encoder_sha,
                                    "embedding_sha256": cache_record["content_sha256"]}
                for name, vectors in zip(FEATURES, (embeddings, joined)):
                    run = FrozenObservationRun(product, name, vectors, soil_classes, parts, manifest, options, seed, device,
                                               embedding_source, output / "runs" / args.model / name, scope)
                    summary["experiments"].append(_fit_or_reuse(run, embedding_rank=embedding_rank))
        _write_results(output, summary)
    print(f"Wrote {len(summary['experiments'])} downstream results to {output}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=CONFIG_PATH, help="Task 6C temporal regression configuration")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Task 1 environment NetCDF")
    parser.add_argument("--shared-baseline-dir", default=DEFAULT_SHARED / "raw_baselines",
                        help="Shared cache of evaluation results from archived Raw103D weights")
    parser.add_argument("--fallback-cache-dir", default=DEFAULT_SHARED / "fallback",
                        help="Shared native site-year cache for every Frozen Encoder")
    parser.add_argument("--seed", type=int, action="append", help="MLP seed. May be supplied more than once")
    parser.add_argument("--device", help="Override the Task 6C device for both encoding and regression")
    parser.add_argument("--precision", choices=("fp32", "bf16"), help="Override MLP precision. Embeddings use FP32")
    parser.add_argument("--encoder-batch-size", type=int, default=128)
    parser.add_argument("--smoke-rows", type=int, help="Use fixed observation panels of at most this many rows per split")
    parser.add_argument("--epochs", type=int, help="Override the Task 6C epoch budget")
    run_downstream(parser.parse_args(argv))


if __name__ == "__main__":
    main()
