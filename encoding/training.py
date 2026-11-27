"""Training, chronological validation, and checkpointing for Environmental JEPA."""

import json
import os
import random
from datetime import datetime, timedelta, timezone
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
from .model import SpatioTemporalEnvironmentalEncoder, build_encoder
from .sampling import GlobalQueryPlan, VALIDATION_MANIFEST
from .sources import build_data_sources
from .specs import DriverRegistry
from .validation import ValidationMetrics


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream) if Path(path).suffix.lower() == ".json" else yaml.safe_load(stream)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def query_loader(dataset, sampler, options, device, seed):
    workers = options.get("num_workers", 0)
    settings = {"prefetch_factor": options.get("prefetch_factor", 2)} if workers else {}
    return DataLoader(dataset, batch_sampler=sampler, generator=torch.Generator().manual_seed(seed),
                      collate_fn=EnvironmentalCollator(dataset.gatherer.registry), num_workers=workers,
                      pin_memory=options.get("pin_memory", device.type == "cuda"),
                      persistent_workers=bool(workers and options.get("persistent_workers", True)), **settings)


def source_cache_options(sampling, runtime):
    cache = runtime.get("source_cache", {})
    if cache.keys() - {"static_cache_entries", "temporal_cache_entries", "temporal_cache_days", "netcdf_chunk_cache_mib"}:
        raise ValueError("source_cache can only override reader cache limits")
    return {**sampling, **cache}


@torch.inference_mode()
def evaluate_jepa(model, loader, device, amp_dtype, target_names, *, expected=None, grouped=True):
    model.eval()
    metrics = ValidationMetrics(model, target_names, grouped=grouped)
    batches = empty = 0
    start = perf_counter()
    for raw in loader:
        batches += 1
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
            "regimes": {}}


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


def _pass_metrics(state):
    return {**{key: value / state["samples"] for key, value in state["totals"].items()},
            **{key: state[key] for key in ("samples", "batches", "optimizer_steps", "empty_batches", "forwards", "regimes")}}


def _epoch(model, loader, device, state, *, optimizer=None, scaler=None,
           amp_dtype=None, gradient_clip=1.0, on_step=None, target_names=()):
    training = optimizer is not None
    model.train(training)
    before = perf_counter()
    for batch in loader:
        loaded = perf_counter()
        state["batches"] += 1
        if batch is None:
            state["empty_batches"] += 1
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
        metrics = {name: output[name].detach().item() for name in ("loss", "jepa_loss", "variance_loss")}
        metrics.update(zip(target_names, output["target_losses"].detach().tolist()))
        for key, loss in metrics.items():
            state["totals"][key] += loss * size
        state["samples"] += size
        state["optimizer_steps"] += int(updated)
        state["forwards"] += 2 if isinstance(batch["targets"], dict) else 1 + len(batch["targets"])
        group = state["regimes"].setdefault(regime, {})
        counts.update(samples=size, batches=1, data_wait_seconds=loaded - before, compute_seconds=perf_counter() - loaded)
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


def run_training(config, output_dir=None, resume=None, *, global_sampling=False, max_steps=None):
    """Train on configured files and keep one checkpoint plus an exported encoder."""
    options = {**config.get("training", {}), **(config["global_training"] if global_sampling else {})}
    validation_options = config.get("global_validation", {}) if global_sampling else {}
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    seed = options.get("seed", 42)
    seed_everything(seed)
    if "cpu_threads" in options:
        torch.set_num_threads(options["cpu_threads"])
    requested_device = options.get("device", "auto")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else torch.device(requested_device)
    precision = options.get("mixed_precision", False)
    if isinstance(precision, bool):
        precision = "fp16" if precision and device.type == "cuda" else "fp32"
    amp_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("FP16 JEPA training requires CUDA")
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
    target_names = tuple(f"target_{days}day_loss" for days in FUTURE_DAYS) if recurrent else ()
    destination = Path(output_dir or (Path(resume).parent if resume else
                       options.get("output_dir", "encoding/runs/environmental_jepa")))
    destination.mkdir(parents=True, exist_ok=True)
    batch_size = options.get("batch_size", 8)
    validation_sha256 = training_plan_sha256 = None
    scope = validation_options.get("scope", "full")
    if global_sampling:
        if not recurrent:
            raise ValueError("Global sampling requires the spatio-temporal JEPA architecture")
        plan = GlobalQueryPlan(registry, sampling, config["global_sampling"], target_source, validation_options)
        manifest_path = validation_options.get("manifest_path") or destination / VALIDATION_MANIFEST
        validation_batches, validation_sha256 = plan.freeze_validation(
            manifest_path, batch_sizes=validation_options.get("batch_sizes"), scope=scope)
        training_plan_sha256 = plan.fingerprint
    else:
        train_queries, validation_queries = split_queries(
            build_queries(config["queries"]), dataset_options.get("validation_fraction", 0.2), future_targets,
            history_days=gatherer.history_days if recurrent else None,
        )
        validation_batches = _local_batches(validation_queries, batch_size, homogeneous=recurrent)
    train_sampler = QueryBatchSampler()
    dataset = EnvironmentalJEPADataset(gatherer, (), future_targets, target_source=target_source)
    train_loader = query_loader(dataset, train_sampler, options, device, seed)
    eval_options = {**options, **validation_options}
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
    optimizer_class = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[
        options.get("optimizer", "adamw").lower()]
    optimizer = optimizer_class(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=options.get("learning_rate", 1e-3), weight_decay=options.get("weight_decay", 1e-4),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start_epoch, history, pass_state, step_base = 0, [], None, 0
    resume_options = {key: options.get(key) for key in ("seed", "batch_size", "optimizer", "learning_rate",
                                                       "weight_decay", "gradient_clip")}
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=True)
        if checkpoint.get("format_version", 1) not in (1, 2):
            raise ValueError("Unsupported JEPA training checkpoint version")
        saved = checkpoint["config"]
        if any(saved.get(key) != config.get(key)
               for key in ("registry", "sampling", "queries", "dataset", "model", "jepa")):
            raise ValueError("Resume requires the same data, targets, and model configuration")
        saved_precision = checkpoint.get("precision", "fp16" if checkpoint["scaler"] else "fp32")
        if (checkpoint.get("validation_sha256") != validation_sha256 or saved_precision != precision
                or checkpoint.get("training_plan_sha256") != training_plan_sha256
                or checkpoint.get("validation_scope", "full") != scope
                or checkpoint.get("resume_options", resume_options) != resume_options
                or ("resume_options" not in checkpoint and saved.get("training", {}).get("optimizer", "adamw").lower()
                    != options.get("optimizer", "adamw").lower())):
            raise ValueError("Resume requires the same sampling plan, optimizer, batch settings, and precision")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, history = checkpoint["epoch"], checkpoint["history"]
        pass_state = checkpoint.get("pass_state")
        step_base = checkpoint.get("step_base", sum(row["train"].get("optimizer_steps", 0) for row in history))
        if pass_state is not None:
            if (checkpoint["cuda_rng"] is not None) != (device.type == "cuda"):
                raise ValueError("Mid-epoch resume requires the same device type for the saved RNG state")
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
            if device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu(), device)
    checkpoint_path, encoder_path = destination / "last.pt", destination / "encoder.pt"
    log_path = destination / "train.log"

    def log(record):
        line = json.dumps({"time": datetime.now(timezone.utc).isoformat(), **record})
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def checkpoint_at(epoch, state, path=checkpoint_path):
        _save_checkpoint(path, {"format_version": 2, "epoch": epoch, "pass_state": state,
                         "step_base": step_base, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scaler": scaler.state_dict(), "config": config, "history": history, "precision": precision,
                         "validation_sha256": validation_sha256, "validation_scope": scope,
                         "training_plan_sha256": training_plan_sha256, "resume_options": resume_options,
                         "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})

    def validate(*, probe=False):
        loader = probe_loader if probe and global_sampling else validation_loader
        if loader is None:
            return None
        result = evaluate_jepa(model, loader, device, amp_dtype, target_names,
                               expected=probe_count if probe and global_sampling else validation_count,
                               grouped=global_sampling and not probe)
        if global_sampling and not probe and validation_options.get("dynamic_diagnostics", True):
            from .benchmark import diagnose_dynamics

            diagnostic_year = validation_options.get("diagnostic_year", 2023)
            with_history = datetime(diagnostic_year - 1, 7, 1) - timedelta(days=gatherer.history_days)
            diagnostic_end = datetime(diagnostic_year, 11, 1) + timedelta(days=60)
            lower, upper = plan.bounds["validation"]
            if lower <= with_history.toordinal() and diagnostic_end.toordinal() <= upper:
                result["dynamic_diagnostics"] = diagnose_dynamics(
                    model, make_gatherer(eval_options), device, year=diagnostic_year, target_source=target_source)
            else:
                result["dynamic_diagnostics"] = {"status": "Dates outside the configured validation partition"}
        return result

    try:
        log({"event": "startup", "device": str(device),
             "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
             "resume": str(resume) if resume else None, "completed_epochs": start_epoch,
             "epochs": options.get("epochs", 1), "batch_size": batch_size if not global_sampling else plan.sizes,
             "optimizer": options.get("optimizer", "adamw"),
             "learning_rate": optimizer.param_groups[0]["lr"], "seed": seed,
             "mixed_precision": precision,
             "validation_queries": validation_count, "validation_sha256": validation_sha256, "validation_scope": scope,
             "model": model.online_encoder.to_config(), "sampling": config.get("sampling", {}),
             "ema_momentum": model.ema_momentum, "variance_weight": model.variance_weight,
             "future_targets": list(FUTURE_DAYS) if recurrent else future_targets,
             "log_every_steps": options.get("log_every_steps", 0)})
        train_count = 0
        for epoch in range(start_epoch, options.get("epochs", 1)):
            optimizer_step = step_base + (pass_state or {}).get("optimizer_steps", 0)
            if max_steps is not None and optimizer_step >= max_steps:
                break
            if pass_state is None:
                seed_everything(seed + epoch)
                pass_state = _new_pass(target_names)
            if global_sampling:
                batches, children, alignments = plan.epoch(epoch)
                log({"event": "sampling", "epoch": epoch + 1, "valid_centers_sampled": len(children),
                     "aligned_centers": alignments, "planned_batches": len(batches), "planned_sequences": sum(map(len, batches))})
            else:
                batches = _local_batches(train_queries, batch_size, seed + epoch, homogeneous=recurrent)
            train_count = sum(map(len, batches))
            train_sampler.batches, train_sampler.cursor = batches, pass_state["batches"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            def on_step(state, metrics):
                step = step_base + state["optimizer_steps"]
                stop = max_steps is not None and step >= max_steps and state["batches"] < len(batches)
                progress = {"epoch": epoch + 1, "optimizer_step": step, "batch": state["batches"]}
                if (interval := options.get("log_every_steps", 0)) and step % interval == 0:
                    log({"event": "train_step", **progress, **metrics})
                if (interval := options.get("validate_every_steps", 0)) and step % interval == 0:
                    if (metrics := validate(probe=True)) is not None:
                        log({"event": "validation_probe" if global_sampling else "validation", **progress, **metrics})
                        model.train()
                if stop or ((interval := options.get("checkpoint_every_steps", 0)) and step % interval == 0):
                    checkpoint_at(epoch, state)
                return stop

            completed = _epoch(model, train_loader, device, pass_state, optimizer=optimizer, scaler=scaler,
                               amp_dtype=amp_dtype, gradient_clip=options.get("gradient_clip", 1.0),
                               on_step=on_step, target_names=target_names)
            if not completed:
                break
            train_metrics = _pass_metrics(pass_state)
            step_base += pass_state["optimizer_steps"]
            pass_state = None
            validation_metrics = validate()
            record = {"epoch": epoch + 1, "train": train_metrics, "validation": validation_metrics}
            history.append(record)
            log_record = {"event": "epoch", "optimizer_step": step_base, **record}
            if device.type == "cuda":
                log_record.update(cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                                  cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
            log(log_record)
            if validation_metrics is not None and validation_metrics["loss"] < min(
                    (row["validation"]["loss"] for row in history[:-1] if row["validation"] is not None), default=float("inf")):
                checkpoint_at(epoch + 1, None, destination / "best.pt")
            checkpoint_at(epoch + 1, None)
        model.save_encoder(encoder_path, sampling)
    finally:
        gatherer.close()
        eval_gatherer.close()
    return {"history": history, "encoder_path": str(encoder_path),
            "log_path": str(log_path),
            "checkpoint_path": str(checkpoint_path if checkpoint_path.exists() else resume),
            "train_queries": train_count, "validation_queries": sum(map(len, validation_batches)),
            "optimizer_steps": step_base + (pass_state or {}).get("optimizer_steps", 0)}
