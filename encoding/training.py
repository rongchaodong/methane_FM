"""Training, chronological validation, and checkpointing for Environmental JEPA."""

import hashlib
import json
import os
import random
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import FUTURE_DAYS, EnvironmentalCollator, EnvironmentalJEPADataset, build_queries, future_query, future_window
from .gather import MultiResolutionGatherer
from .jepa import EnvironmentalJEPA
from .model import ENCODER_FORMAT, SpatioTemporalEnvironmentalEncoder, build_encoder, weights_fingerprint
from .sampling import GlobalQueryPlan, PLAN_VERSION, VALIDATION_MANIFEST, publish_manifest
from .sources import build_data_sources
from .specs import QUERY_VERSION, DriverRegistry
from .validation import LatentMetrics, ValidationMetrics, pooled_variance_penalty


JEPA_CHECKPOINT_VERSION = 3
TRAINING_MANIFEST = "training_plan_v3.json"


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream) if Path(path).suffix.lower() == ".json" else yaml.safe_load(stream)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state(device):
    kind, values, index, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, values.tolist(), index, has_gauss, cached),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    if (state["cuda"] is not None) != (device.type == "cuda"):
        raise ValueError("Resume requires the same device type for the saved RNG state")
    random.setstate(state["python"])
    kind, values, index, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.array(values, dtype=np.uint32), index, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


class TrainingLog:
    def __init__(self, directory):
        self.path = directory / "metrics.jsonl"
        self.interactive = sys.stdout.isatty()
        self.progress_time = 0.0
        self.progress_width = 0

    def record(self, event):
        row = {"time": datetime.now(timezone.utc).isoformat(), **event}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, default=str, allow_nan=False) + "\n")

    def progress(self, phase, epoch, epochs, batch, total):
        if self.interactive and (now := perf_counter()) - self.progress_time >= 0.5:
            self.progress_time = now
            filled = min(20, 20 * batch // max(total, 1))
            line = f"Epoch {epoch}/{epochs} {phase} [{'#' * filled}{'-' * (20 - filled)}] {batch}/{total}"
            print("\r" + line.ljust(self.progress_width), end="", flush=True)
            self.progress_width = len(line)

    def clear(self):
        if self.progress_width:
            print("\r" + " " * self.progress_width + "\r", end="", flush=True)
            self.progress_width = 0
            self.progress_time = 0.0

    def summary(self, message):
        self.clear()
        print(message, flush=True)

    def failure(self, message):
        self.clear()
        print(message, file=sys.stderr, flush=True)


def check_run_directory(destination, resume):
    if any(destination.glob("*.pt")) and (resume is None or Path(resume).resolve() != (destination / "last.pt").resolve()):
        raise ValueError(f"Training output already contains weights: {destination}. "
                         "Use a new output directory or resume its last.pt")


@contextmanager
def directory_lock(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open("a") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing {directory}") from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def training_epochs(config, *, global_sampling=False, override=None):
    base = config.get("training", {}).get("epochs")
    legacy = config.get("global_training", {}).get("epochs") if global_sampling else None
    if override is None and base is not None and legacy is not None and base != legacy:
        raise ValueError("training.epochs and global_training.epochs conflict. Set --epochs or keep one YAML setting")
    value = next((epochs for epochs in (override, base, legacy) if epochs is not None), 1)
    if type(value) is not int or value < 1:
        raise ValueError("epochs must be a positive integer")
    return value


def to_device(value, device, *, non_blocking=False):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, dict):
        return {key: to_device(item, device, non_blocking=non_blocking) for key, item in value.items()}
    if isinstance(value, list):
        return [to_device(item, device, non_blocking=non_blocking) for item in value]
    return value


def split_queries(queries, validation_fraction, future_targets, *, history_days=None):
    """Keep dates together and purge training targets extending into validation."""
    queries = sorted(queries, key=lambda query: query.start_time)
    if not validation_fraction:
        return queries, []
    dates = sorted({query.start_time for query in queries})
    if not 0 < validation_fraction < 1 or len(dates) < 2:
        raise ValueError("Validation requires at least two dates and a fraction in (0, 1)")
    split_index = max(1, min(len(dates) - 1, int(len(dates) * (1 - validation_fraction))))
    validation_start = dates[split_index]
    if history_days is None:
        train = [query for query in queries
                 if max(future_query(query, target).end_time for target in future_targets) <= validation_start]
    else:
        boundary = validation_start - timedelta(days=history_days)
        train = [query for query in queries if future_window(query, max(FUTURE_DAYS)).end_time <= boundary]
    validation = [query for query in queries if query.start_time >= validation_start]
    if not train:
        raise ValueError("No training queries remain after purging future targets; extend the date range")
    return train, validation


class QueryBatchSampler:
    def __init__(self, batches=()):
        self.batches = batches
        self.cursor = 0

    def __iter__(self):
        return iter(self.batches[self.cursor:])

    def __len__(self):
        return len(self.batches) - self.cursor


def query_loader(dataset, sampler, options, device, seed, *, collator=None):
    workers = options.get("num_workers", 0)
    settings = {"prefetch_factor": options.get("prefetch_factor", 2)} if workers else {}
    return DataLoader(dataset, batch_sampler=sampler, generator=torch.Generator().manual_seed(seed),
                      collate_fn=collator or EnvironmentalCollator(dataset.gatherer.registry), num_workers=workers,
                      pin_memory=options.get("pin_memory", device.type == "cuda"),
                      persistent_workers=bool(workers and options.get("persistent_workers", True)), **settings)


def source_cache_options(sampling, runtime):
    cache = runtime.get("source_cache", {})
    if cache.keys() - {"static_cache_entries", "temporal_cache_entries", "temporal_cache_days", "netcdf_chunk_cache_mib"}:
        raise ValueError("source_cache can only override reader cache limits")
    return {**sampling, **cache}


@torch.inference_mode()
def evaluate_jepa(model, loader, device, amp_dtype, target_names, *, expected=None, grouped=True, on_batch=None):
    model.eval()
    metrics = ValidationMetrics(model, target_names, grouped=grouped)
    batches = empty = 0
    start = perf_counter()
    for raw in loader:
        batches += 1
        if on_batch is not None:
            on_batch(batches)
        if raw is None:
            empty += 1
            continue
        batch = to_device(raw, device, non_blocking=loader.pin_memory)
        with torch.autocast(device.type, enabled=amp_dtype is not None, dtype=amp_dtype):
            output = model(batch)
        if not torch.isfinite(output["loss"]):
            raise FloatingPointError("JEPA validation produced a non-finite loss")
        metrics.update(raw["context"]["query"], output)
    result = metrics.report()
    return {**result, "batches": batches, "empty_batches": empty, "planned_samples": expected,
            "dropped_samples": expected - result["samples"] if expected is not None else None,
            "seconds": perf_counter() - start}


def _local_batches(queries, size, seed=None, homogeneous=False):
    rng = np.random.default_rng(seed)
    groups = {}
    for query in queries:
        key = (query.delta_lat, query.delta_lon, query.end_time - query.start_time) if homogeneous else None
        groups.setdefault(key, []).append(query)
    batches = []
    for values in groups.values():
        if seed is not None:
            rng.shuffle(values)
        batches.extend(values[first:first + size] for first in range(0, len(values), size))
    if seed is not None:
        rng.shuffle(batches)
    return batches


def _new_pass(target_names):
    return {"batches": 0, "samples": 0, "optimizer_steps": 0, "forwards": 0,
            "empty_batches": 0, "totals": dict.fromkeys(("loss", "jepa_loss", "variance_loss", *target_names), 0.0),
            "regimes": {}, "latents": {}, "seconds": 0.0}


def _work(batch):
    context, targets = batch["context"], batch["targets"]
    if "day_query" not in context:
        return "cross_attention", {"native_rows": int(context["token_mask"].sum())}
    query = context["query"][0]
    regime = f"{query[2].item():.4g}deg/{(query[5] - query[4]).item():.0f}day"
    recurrent = (context, targets)
    return regime, {
        "daily_spatial_encodings": sum(len(item["day_query"]) for item in recurrent),
        "gru_steps": sum(sum(item["lengths"]) for item in recurrent),
        "native_rows": sum(len(item["values"]) for item in recurrent),
        "tokens_attended": sum(int(item["day_tokens"].ge(0).sum()) for item in recurrent),
        "missing_dynamic_days": sum(int((~item["daily_dynamic_mask"]).sum()) for item in recurrent),
    }


def _pass_metrics(state, model, target_names):
    result = {key: value / state["samples"] for key, value in state["totals"].items()}
    latents = LatentMetrics(target_names, state["latents"]).report()
    context = latents["context"]
    return {**result, "prediction_mse": result["jepa_loss"], "batch_variance_penalty": result["variance_loss"],
            "global_variance_penalty": pooled_variance_penalty(
                np.asarray(context["variance_by_dimension"]), model.variance_target, model.variance_weight),
            "latent_variance": context["latent_variance"], "effective_rank": context["effective_rank"],
            "variance_loss_scope": "per_training_batch", "latents": latents,
            **{key: state[key] for key in ("samples", "batches", "optimizer_steps", "empty_batches", "forwards",
                                           "regimes", "seconds")}}


def _epoch(model, loader, device, state, *, optimizer=None, scaler=None,
           amp_dtype=None, gradient_clip=1.0, on_step=None, on_batch=None, on_overflow=None, target_names=()):
    training = optimizer is not None
    model.train(training)
    latent_metrics = LatentMetrics(target_names, state["latents"])
    before = perf_counter()
    for batch in loader:
        loaded = perf_counter()
        state["batches"] += 1
        if on_batch is not None:
            on_batch(state["batches"])
        if batch is None:
            state["empty_batches"] += 1
            state["seconds"] += loaded - before
            before = perf_counter()
            continue
        regime, counts = _work(batch)
        batch = to_device(batch, device, non_blocking=loader.pin_memory)
        size = batch["context"]["query"].shape[0]
        updated = False
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                output = model(batch)
            if not torch.isfinite(output["loss"]):
                raise FloatingPointError("JEPA loss is not finite; check data and normalization")
            if training:
                scaler.scale(output["loss"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip or float("inf"),
                                              error_if_nonfinite=not scaler.is_enabled())
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # AMP may skip an optimizer step after overflow.
                if scaler.get_scale() >= previous_scale:
                    model.update_target()
                    updated = True
                elif on_overflow is not None:
                    on_overflow(state["batches"])
        metrics = {name: output[name].detach().item() for name in ("loss", "jepa_loss", "variance_loss")}
        metrics.update(zip(target_names, output["target_losses"].detach().tolist()))
        for key, loss in metrics.items():
            state["totals"][key] += loss * size
        state["samples"] += size
        state["optimizer_steps"] += int(updated)
        latent_metrics.update(output)
        state["forwards"] += 2 if isinstance(batch["targets"], dict) else 1 + len(batch["targets"])
        group = state["regimes"].setdefault(regime, {})
        finished = perf_counter()
        state["seconds"] += finished - before
        counts.update(samples=size, batches=1, data_wait_seconds=loaded - before, compute_seconds=finished - loaded)
        for key, value in counts.items():
            group[key] = group.get(key, 0) + value
        if on_step is not None and updated and on_step(state, {**metrics, "regime": regime, **counts}):
            return False
        before = perf_counter()
    if not state["samples"]:
        raise RuntimeError("No valid samples in this epoch; check data coverage and missing values")
    return True


def _save_checkpoint(path, checkpoint):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _query_row(query):
    return [query.lat, query.lon, query.delta_lat, query.delta_lon,
            query.start_time.isoformat(), query.end_time.isoformat()]


def _manifest(path, content):
    payload = json.dumps(content, sort_keys=True, separators=(",", ":"), default=str) + "\n"
    if publish_manifest(path, payload) != payload:
        raise ValueError(f"Manifest differs at {path}. Choose a new run directory")
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(payload.encode()).hexdigest(), **{
        key: content[key] for key in ("role", "mode", "samples") if key in content}}


def freeze_training_plan(destination, plan):
    return _manifest(Path(destination) / TRAINING_MANIFEST, {
        "mode": "global", "role": "train", "version": PLAN_VERSION, "query_version": QUERY_VERSION,
        "plan_sha256": plan.fingerprint, "date_range": plan.validation_provenance["bounds"]["train"],
        "sampling": plan.options, "eligible_subcells": len(plan.subcells), "eligible_coarse_cells": len(plan.children),
    })


def _export_checkpoint_encoder(path, destination, encoder, sampling):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    weights = {key.removeprefix("online_encoder."): value for key, value in payload["model"].items()
               if key.startswith("online_encoder.")}
    identity = {"weight_type": "online", "epoch": payload["current_epoch"],
                "completed_epochs": payload["epoch"], "optimizer_step": payload["optimizer_step"],
                "weights_sha256": weights_fingerprint(weights), "checkpoint": path.name,
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "manifests": payload["effective_config"]["manifests"],
                "selection": payload.get("selected_best") if path.name == "best.pt" else None}
    if identity["selection"] is not None and any(identity[key] != identity["selection"][key]
                                                for key in ("epoch", "optimizer_step", "weights_sha256")):
        raise ValueError(f"Best Encoder identity does not match the selected checkpoint: {path}")
    _save_checkpoint(destination, {"format_version": ENCODER_FORMAT, "registry": encoder.registry.to_dict(),
                                  "model_config": encoder.to_config(), "sampling": sampling,
                                  "state_dict": weights, "provenance": identity})
    return identity


def run_training(config, output_dir=None, resume=None, *, global_sampling=False, epochs=None, max_steps=None, argv=None):
    """Train using versioned data plans, immutable epoch snapshots, and bound exports."""
    epochs = training_epochs(config, global_sampling=global_sampling, override=epochs)
    options = {"seed": 42, "batch_size": 8, "optimizer": "adamw", "learning_rate": 1e-3,
               "weight_decay": 1e-4, "gradient_clip": 1.0, "log_every_steps": 0,
               "validate_every_steps": 0, "checkpoint_every_steps": 0, **config.get("training", {}),
               **(config.get("global_training", {}) if global_sampling else {}), "epochs": epochs}
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    for key in ("log_every_steps", "validate_every_steps", "checkpoint_every_steps"):
        if type(options[key]) is not int or options[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if "deterministic" in options and type(options["deterministic"]) is not bool:
        raise ValueError("training.deterministic must be true or false")
    destination = Path(output_dir or (Path(resume).parent if resume else
                       options.get("output_dir", "encoding/runs/environmental_jepa")))
    check_run_directory(destination, resume)
    with directory_lock(destination, ".training.lock"):
        check_run_directory(destination, resume)
        saved_determinism = (torch.are_deterministic_algorithms_enabled(),
                             torch.is_deterministic_algorithms_warn_only_enabled())
        if "deterministic" in options:
            torch.use_deterministic_algorithms(options["deterministic"])
        try:
            return _run_training(config, options, destination, resume, global_sampling, max_steps, argv)
        finally:
            torch.use_deterministic_algorithms(saved_determinism[0], warn_only=saved_determinism[1])


def _run_training(config, options, destination, resume, global_sampling, max_steps, argv):
    checkpoint = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if checkpoint is not None and checkpoint.get("format_version") != JEPA_CHECKPOINT_VERSION:
        raise ValueError("Resume requires a v3 JEPA training checkpoint with the current Query and batch plan")
    validation_options = config.get("global_validation", {}) if global_sampling else {}
    epochs = options["epochs"]
    seed = options["seed"]
    seed_everything(seed)
    if "cpu_threads" in options:
        torch.set_num_threads(options["cpu_threads"])
    requested_device = options.get("device", "auto")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested JEPA training device is unavailable: {device}")
    precision = options.get("mixed_precision", False)
    if isinstance(precision, bool):
        precision = "fp16" if precision and device.type == "cuda" else "fp32"
    amp_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("FP16 JEPA training requires CUDA")
    options.update(device=str(device), mixed_precision=precision, output_dir=str(destination.resolve()),
                   cpu_threads=torch.get_num_threads(), deterministic=torch.are_deterministic_algorithms_enabled(),
                   deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                   float32_matmul_precision=torch.get_float32_matmul_precision())
    registry = DriverRegistry.from_dict(config["registry"])
    sampling = config.get("sampling", {})
    def make_gatherer(runtime):
        settings = source_cache_options(sampling, runtime)
        return MultiResolutionGatherer(registry, build_data_sources(registry, settings), settings)

    gatherer = make_gatherer(options)
    dataset_options = config["dataset"]
    encoder = build_encoder(registry, config.get("model", {}))
    recurrent = isinstance(encoder, SpatioTemporalEnvironmentalEncoder)
    future_targets = dataset_options.get("future_targets", ())
    if recurrent and future_targets:
        raise ValueError("Recurrent JEPA uses exactly the 1-day and 30-day future windows")
    target_source = dataset_options.get("target_source", "era5_daily") if recurrent else None
    target_names = (tuple(f"target_{days}day_loss" for days in FUTURE_DAYS) if recurrent else
                    tuple(f"target_{i + 1}_loss" for i in range(len(future_targets))))
    batch_size = options["batch_size"]
    scope = validation_options.get("scope", "full")
    mode = "global" if global_sampling else "local"
    manifest_common = {"mode": mode, "version": PLAN_VERSION, "query_version": QUERY_VERSION}
    if global_sampling:
        if not recurrent:
            raise ValueError("Global sampling requires the spatio-temporal JEPA architecture")
        plan = GlobalQueryPlan(registry, sampling, config["global_sampling"], target_source, validation_options)
        manifest_path = Path(validation_options.get("manifest_path") or destination / VALIDATION_MANIFEST)
        validation_batches, validation_digest = plan.freeze_validation(
            manifest_path, batch_sizes=validation_options.get("batch_sizes"), scope=scope)
        validation_count = sum(map(len, validation_batches))
        planned_count = plan.validation_summary["queries" if scope == "full" else "common_queries"]
        if validation_count != planned_count or plan.validation_summary["uncovered_coarse_cells"]:
            raise ValueError("Global validation differs from the fixed member count or geographic coverage")
        validation_manifest = {"path": str(manifest_path.resolve()), "sha256": validation_digest,
                               "samples": validation_count, "role": "validation", "mode": scope}
        training_manifest = freeze_training_plan(destination, plan)
    else:
        train_queries, validation_queries = split_queries(
            build_queries(config["queries"]), dataset_options.get("validation_fraction", 0.2), future_targets,
            history_days=gatherer.history_days if recurrent else None,
        )
        validation_batches = _local_batches(validation_queries, batch_size, homogeneous=recurrent)
        validation_manifest = _manifest(destination / VALIDATION_MANIFEST, {
            **manifest_common, "role": "validation", "samples": len(validation_queries),
            "queries": [_query_row(query) for query in validation_queries]})
        training_manifest = _manifest(destination / TRAINING_MANIFEST, {
            **manifest_common, "role": "train", "samples": len(train_queries),
            "queries": [_query_row(query) for query in train_queries]})
    train_sampler = QueryBatchSampler()
    dataset = EnvironmentalJEPADataset(gatherer, (), future_targets, target_source=target_source)
    train_loader = query_loader(dataset, train_sampler, options, device, seed)
    eval_options = {**options, **validation_options}
    if global_sampling:
        eval_options["batch_sizes"] = validation_options.get("batch_sizes", plan.sizes)
    eval_gatherer = make_gatherer(eval_options)
    eval_dataset = EnvironmentalJEPADataset(eval_gatherer, (), future_targets, target_source=target_source)
    validation_loader = (query_loader(eval_dataset, QueryBatchSampler(validation_batches), eval_options, device, seed + 1)
                         if validation_batches else None)
    validation_count = sum(map(len, validation_batches))
    probe_size = int(validation_options.get("probe_queries", 0))
    probe_loader, probe_count = None, 0
    if global_sampling and probe_size and options.get("validate_every_steps"):
        candidates = [query for group in plan.validation_groups for query in group]
        indices = np.linspace(0, len(candidates) - 1, min(probe_size, len(candidates)), dtype=int)
        probe = _local_batches([candidates[i] for i in indices], batch_size, homogeneous=True)
        probe_count = sum(map(len, probe))
        probe_loader = query_loader(eval_dataset, QueryBatchSampler(probe),
                                    {**eval_options, "num_workers": 0}, device, seed + 2)
    model = EnvironmentalJEPA(encoder, **config.get("jepa", {})).to(device)
    optimizer_class = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[options["optimizer"].lower()]
    optimizer = optimizer_class(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=options["learning_rate"], weight_decay=options["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start_epoch, history, pass_state, step_base, selected_best = 0, [], None, 0, None
    checkpoint_path = destination / "last.pt"
    best_path = destination / "best.pt"
    encoder_path = destination / "encoder_last.pt"
    best_encoder_path = destination / "encoder_best.pt"
    log = TrainingLog(destination)
    config_record = json.loads(json.dumps(config, default=str))
    resume_options = {key: options[key] for key in ("seed", "batch_size", "optimizer", "learning_rate",
                                                  "weight_decay", "gradient_clip", "mixed_precision", "deterministic",
                                                  "deterministic_warn_only", "float32_matmul_precision")}
    if device.type == "cpu":
        resume_options["cpu_threads"] = options["cpu_threads"]
    resume_options.update(mode=mode, validation_scope=scope,
                          validation_sha256=validation_manifest["sha256"], training_sha256=training_manifest["sha256"],
                          validation_batch_sizes=validation_options.get("batch_sizes"))
    if resume:
        if (any(checkpoint["config"].get(key) != config_record.get(key)
                for key in ("registry", "sampling", "queries", "dataset", "model", "jepa"))
                or checkpoint["resume_options"] != resume_options):
            raise ValueError("Resume requires the saved data, model, optimizer, precision, and batch plan")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, history = checkpoint["epoch"], checkpoint["history"]
        pass_state, step_base = checkpoint["pass_state"], checkpoint["step_base"]
        selected_best = checkpoint["selected_best"]
        if epochs <= start_epoch:
            raise ValueError(f"Requested epochs ({epochs}) must exceed the {start_epoch} completed epochs")
        if max_steps is not None and max_steps <= checkpoint["optimizer_step"]:
            raise ValueError("max_steps must exceed the saved optimizer step on resume")
        restore_rng(checkpoint["rng"], device)
        if selected_best is not None:
            parent = Path(resume).parent
            snapshot = f"epoch_{selected_best['epoch']:03d}.pt"
            saved_best = torch.load(parent / snapshot, map_location="cpu", weights_only=True)
            if (saved_best["epoch"] != selected_best["epoch"] or saved_best["selected_best"] != selected_best):
                raise ValueError("Saved best JEPA epoch does not match the resumed selection")
            if not (destination / snapshot).exists():
                _save_checkpoint(destination / snapshot, saved_best)
            found = torch.load(best_path, map_location="cpu", weights_only=True) if best_path.exists() else None
            if not found or found.get("selected_best") != selected_best:
                _save_checkpoint(best_path, saved_best)
            _export_checkpoint_encoder(best_path, best_encoder_path, encoder, sampling)

    effective = json.loads(json.dumps({
        "run_mode": "step_limited" if max_steps is not None else mode,
        "data_mode": scope if global_sampling else "local",
        "epoch_limit": epochs, "max_steps": max_steps, "argv": argv,
        "training": {**options, "batch_size": batch_size if not global_sampling else plan.sizes},
        "validation": eval_options, "registry": registry.to_dict(), "sampling": sampling,
        "model": encoder.to_config(), "jepa": {"ema_momentum": model.ema_momentum,
                                               "variance_weight": model.variance_weight,
                                               "variance_target": model.variance_target,
                                               "target_weights": config.get("jepa", {}).get("target_weights")},
        "targets": list(FUTURE_DAYS) if recurrent else future_targets,
        "manifests": {"train": training_manifest, "validation": validation_manifest},
        "selection_metric": "validation.loss",
    }, default=str))

    def checkpoint_payload(completed_epochs, state):
        return {"format_version": JEPA_CHECKPOINT_VERSION, "epoch": completed_epochs,
                "current_epoch": completed_epochs + int(state is not None), "pass_state": state,
                "step_base": step_base, "optimizer_step": step_base + (state or {}).get("optimizer_steps", 0),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "config": config_record, "effective_config": effective, "history": history,
                "precision": precision, "selected_best": selected_best,
                "validation_sha256": validation_manifest["sha256"], "validation_scope": scope,
                "training_plan_sha256": plan.fingerprint if global_sampling else training_manifest["sha256"],
                "resume_options": resume_options, "rng": rng_state(device)}

    def persist_last(completed_epochs, state):
        _save_checkpoint(checkpoint_path, checkpoint_payload(completed_epochs, state))
        _export_checkpoint_encoder(checkpoint_path, encoder_path, encoder, sampling)

    def validate(epoch, *, probe=False):
        loader = probe_loader if probe and global_sampling else validation_loader
        if loader is None:
            return None
        result = evaluate_jepa(
            model, loader, device, amp_dtype, target_names,
            expected=probe_count if probe and global_sampling else validation_count,
            grouped=global_sampling and not probe,
            on_batch=None if probe else lambda batch: log.progress("validation", epoch, epochs, batch, len(loader)),
        )
        if not probe and result["dropped_samples"]:
            log.record({"event": "validation_incomplete", "epoch": epoch, **result})
            raise RuntimeError(f"{mode.title()} validation lost {result['dropped_samples']} of {validation_count} planned samples")
        if global_sampling and not probe and validation_options.get("dynamic_diagnostics", True):
            from .benchmark import diagnose_dynamics

            start = perf_counter()
            diagnostic_year = validation_options.get("diagnostic_year", 2023)
            with_history = datetime(diagnostic_year - 1, 7, 1) - timedelta(days=gatherer.history_days)
            diagnostic_end = datetime(diagnostic_year, 11, 1) + timedelta(days=60)
            lower, upper = plan.bounds["validation"]
            if lower <= with_history.toordinal() and diagnostic_end.toordinal() <= upper:
                result["dynamic_diagnostics"] = diagnose_dynamics(
                    model, make_gatherer(eval_options), device, year=diagnostic_year, target_source=target_source)
            else:
                result["dynamic_diagnostics"] = {"status": "Dates outside the configured validation partition"}
            result["diagnostic_seconds"] = perf_counter() - start
            result["seconds"] += result["diagnostic_seconds"]
        return result

    try:
        log.record({"event": "startup", "completed_epochs": start_epoch, "resume": str(resume) if resume else None,
                    "effective_config": effective})
        limit = f" | max steps {max_steps}" if max_steps is not None else ""
        log.summary(f"JEPA {mode} | {epochs} epochs ({start_epoch} completed){limit} | {device} {precision} | {destination.resolve()}")
        log.summary(f"Model {json.dumps(effective['model'], sort_keys=True)}")
        for ref in (training_manifest, validation_manifest):
            count = f" | {ref['samples']:,} queries" if "samples" in ref else ""
            log.summary(f"{ref['role'].title()} {ref['mode']} manifest {ref['path']} | SHA-256 {ref['sha256']}{count}")
        train_count = 0
        for epoch in range(start_epoch, epochs):
            if max_steps is not None and step_base >= max_steps:
                break
            if global_sampling:
                batches, children, alignments = plan.epoch(epoch)
                sampling_record = {"valid_centers_sampled": len(children), "aligned_centers": alignments}
            else:
                batches = _local_batches(train_queries, batch_size, seed + epoch, homogeneous=recurrent)
                sampling_record = {}
            train_count = sum(map(len, batches))
            order_sha256 = hashlib.sha256(json.dumps([[_query_row(q) for q in batch] for batch in batches],
                                                     separators=(",", ":")).encode()).hexdigest()
            log.record({"event": "sampling", "epoch": epoch + 1, "batch_order_sha256": order_sha256,
                        "planned_batches": len(batches), "planned_sequences": train_count, **sampling_record})
            if pass_state is None:
                seed_everything(seed + epoch)
                pass_state = {**_new_pass(target_names), "batch_order_sha256": order_sha256}
            elif pass_state["batch_order_sha256"] != order_sha256 or not 0 <= pass_state["batches"] <= len(batches):
                raise ValueError("The saved JEPA cursor does not match this epoch's batch order")
            train_sampler.batches, train_sampler.cursor = batches, pass_state["batches"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            def on_step(state, metrics):
                step = step_base + state["optimizer_steps"]
                stop = max_steps is not None and step >= max_steps and state["batches"] < len(batches)
                progress = {"epoch": epoch + 1, "optimizer_step": step, "batch": state["batches"]}
                if stop or ((interval := options["checkpoint_every_steps"]) and step % interval == 0):
                    persist_last(epoch, state)
                if (interval := options["log_every_steps"]) and step % interval == 0:
                    log.record({"event": "train_step", **progress, **metrics})
                if not stop and (interval := options["validate_every_steps"]) and step % interval == 0:
                    if (evaluation := validate(epoch + 1, probe=True)) is not None:
                        log.record({"event": "validation_probe", **progress, **evaluation})
                        model.train()
                return stop

            completed = _epoch(model, train_loader, device, pass_state, optimizer=optimizer, scaler=scaler,
                               amp_dtype=amp_dtype, gradient_clip=options["gradient_clip"], on_step=on_step,
                               on_batch=lambda batch: log.progress("training", epoch + 1, epochs, batch, len(batches)),
                               on_overflow=lambda batch: log.failure(f"JEPA skipped a non-finite gradient at batch {batch}"),
                               target_names=target_names)
            if not completed:
                log.summary(f"JEPA paused at optimizer step {step_base + pass_state['optimizer_steps']} | {checkpoint_path}")
                break
            # Preserve the completed training pass so validation can be retried after a failure.
            if validation_loader is not None:
                persist_last(epoch, pass_state)
            train_metrics = _pass_metrics(pass_state, model, target_names)
            validation_metrics = validate(epoch + 1)
            step_base += pass_state["optimizer_steps"]
            pass_state = None
            is_best = validation_metrics is not None and (selected_best is None or validation_metrics["loss"] < selected_best["value"])
            if is_best:
                selected_best = {"epoch": epoch + 1, "optimizer_step": step_base, "metric": "loss",
                                 "value": validation_metrics["loss"],
                                 "weights_sha256": weights_fingerprint(model.online_encoder.state_dict())}
            lr = optimizer.param_groups[0]["lr"]
            record = {"epoch": epoch + 1, "epochs": epochs, "train": train_metrics, "validation": validation_metrics,
                      "optimizer_step": step_base, "learning_rate": lr, "best_checkpoint": is_best}
            history.append(record)
            payload = checkpoint_payload(epoch + 1, None)
            _save_checkpoint(destination / f"epoch_{epoch + 1:03d}.pt", payload)
            exports = {}
            if is_best:
                _save_checkpoint(best_path, payload)
                exports["best"] = _export_checkpoint_encoder(best_path, best_encoder_path, encoder, sampling)
            _save_checkpoint(checkpoint_path, payload)
            exports["last"] = _export_checkpoint_encoder(checkpoint_path, encoder_path, encoder, sampling)
            log_record = {"event": "epoch", **record, "exports": exports}
            if device.type == "cuda":
                log_record.update(cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                                  cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
            log.record(log_record)
            val = validation_metrics or {}
            loss = f"{val['loss']:.5g}" if val else "n/a"
            target_summary = " ".join(
                f"{name.removeprefix('target_').removesuffix('_loss')} {train_metrics[name]:.4g}/"
                f"{format(val[name], '.4g') if val else 'n/a'}" for name in target_names)
            latent = val or train_metrics
            log.summary(f"Epoch {epoch + 1}/{epochs} | loss train {train_metrics['loss']:.5g} val {loss} | "
                        f"targets train/val {target_summary} | LR {lr:.3g} | "
                        f"{('val' if val else 'train')} latent var {latent['latent_variance']:.4g} rank {latent['effective_rank']:.3g} | "
                        f"train {train_metrics['seconds']:.1f}s val {val.get('seconds', 0):.1f}s | best {'yes' if is_best else 'no'}")
    except Exception as error:
        log.failure(f"JEPA failed in {destination}: {error}")
        raise
    finally:
        log.clear()
        gatherer.close()
        eval_gatherer.close()
    return {"history": history, "encoder_path": str(encoder_path),
            "encoder_best_path": str(best_encoder_path) if selected_best is not None else None,
            "log_path": str(log.path), "checkpoint_path": str(checkpoint_path),
            "train_queries": train_count, "validation_queries": validation_count,
            "optimizer_steps": step_base + (pass_state or {}).get("optimizer_steps", 0)}
