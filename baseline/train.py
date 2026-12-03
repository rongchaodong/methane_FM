"""Prepare, cache, fit, and test independent temporal methane regressors."""

import argparse
from bisect import bisect_right
from contextlib import closing
from itertools import groupby
from pathlib import Path
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from encoding.dataset import EnvironmentalCollator
from encoding.model import build_encoder, weights_fingerprint
from encoding.sources import driver_inventory
from encoding.train_environmental_autoencoder import make_gatherer
from encoding.training import (TrainingLog, _save_checkpoint, check_run_directory, directory_lock, load_config,
                               restore_rng, rng_state, seed_everything, to_device)
from moe.cache import EmbeddingCache, _write_json, build_embedding_cache
from moe.data import ADAPTERS, DATA_QUERY_VERSION, MoEDatasetAdapter, ShardBatchSampler, cache_query_key

from .features import (EXPERIMENTS, GATHER_MODE, BaselineCachePreparation, EndToEndRegressor, MethaneMLP, RawDrivers,
                       environment_config, feature_source)
from .manifests import digest, label_statistics, load_manifest, partitions, prepare_manifests
from .physics import PHYSICS_DIM, physics_normalization
from .raw_ablation import (EMBEDDING_DIM, PHYSICS_AUTOENCODERS, RAW_ABLATIONS, RAW_AUTOENCODERS, RAW_DIM,
                           audit_raw_physics, cached_physics, fit_raw_autoencoder, load_raw_encoder, open_raw_cache,
                           parameter_matched_mlp, raw_encoder)


CHECKPOINT_FORMAT = "methane-baseline-v1"
CONFIG_PATH = Path(__file__).parent / "configs" / "temporal.yaml"
ROLES = ("train", "validation", "testing")


def _native_panel_ranks(segment, count):
    lengths = segment.shard_lengths
    if segment.grid.product == "tem_emission":
        years = sorted({row["tile"][0] for row in segment.shards})
        candidates = [i for i, row in enumerate(segment.shards) if row["tile"][0] == years[len(years) // 2]]
    else:
        candidates = list(range(len(lengths)))
    panels = min(count, 3, len(candidates))
    quotas = np.diff(np.linspace(0, count, panels + 1, dtype=int))
    used = set()
    result, selected = [], 0

    def contiguous(shard, quota, fraction):
        size = lengths[shard]
        quota = min(quota, size)
        edge = segment.ends[shard] - size
        start = edge + int((size - quota) * fraction)
        return range(start, start + quota)

    for fraction, need in zip((.2, .5, .8), quotas):
        candidate = candidates[min(len(candidates) - 1, int(fraction * len(candidates)))]
        if candidate not in used:
            result.append(contiguous(candidate, need, fraction))
            selected += len(result[-1])
            used.add(candidate)
    for shard in range(len(lengths)):
        if selected == count:
            break
        if shard not in used:
            result.append(contiguous(shard, count - selected, 0))
            selected += len(result[-1])
    if selected != count:
        result = []
        for shard in range(len(lengths)):
            group = contiguous(shard, count, 0)
            result.append(group)
            count -= len(group)
            if count == 0:
                break
    return result


class NativeBenchmarkPanel:
    """Visit bounded benchmark ranks through the same native reader as a full run."""

    def __init__(self, segment, size):
        self.segment = segment
        self.ranks = [rank for group in _native_panel_ranks(segment, min(size, len(segment))) for rank in group]

    def __len__(self):
        return len(self.ranks)

    def cache_batch(self, indices):
        ranks = (self.ranks[index] for index in indices)
        return [row for _, group in groupby(ranks, key=lambda rank: bisect_right(self.segment.ends, rank))
                for row in self.segment.cache_batch(list(group))]

    def __getitem__(self, index):
        return self.cache_batch([index])[0]

    def close(self):
        self.segment.close()


def panel_samples(segment, count):
    """Use fixed contiguous real panels at different points of the product's range."""
    count = min(count, len(segment))
    if not count:
        return []
    if isinstance(segment, list):
        rows = sorted(segment, key=lambda row: (row["query"].delta_lat, row["query"].delta_lon, row["site_id"],
                                                row["query"].start_time))
        if len(rows) <= count:
            return rows
        panels = min(count, 3)
        boundaries = np.linspace(0, len(rows), panels + 1, dtype=int)
        quotas = np.diff(np.linspace(0, count, panels + 1, dtype=int))
        result = []
        for left, right, need in zip(boundaries[:-1], boundaries[1:], quotas):
            start = left + (right - left - need) // 2
            result.extend(rows[start:start + need])
        return result

    result = [sample for group in _native_panel_ranks(segment, count) for sample in segment.cache_batch(list(group))]
    segment.close()
    return result


class RegressionDataset(MoEDatasetAdapter):
    def __getitems__(self, indices):
        return self.cache_batch(indices)


class RegressionCollator:
    def __init__(self, registry, sampling, options, *, raw=None, cache=None, physics=None):
        self.registry, self.sampling, self.options = registry, sampling, options
        self.raw, self.cache, self.physics = raw, cache, physics
        self.gatherer = None
        self.environment = EnvironmentalCollator(registry)

    def __call__(self, rows):
        if self.cache is not None:
            vectors = self.cache.read(rows)
            if any(vector is None for vector in vectors):
                raise ValueError("A baseline manifest member has an absent fixed feature")
            inputs = torch.stack(vectors)
            if self.physics is not None:
                split, normalization = self.physics
                physics, _ = split.read([key for _, key in self.cache.keys(rows)], normalization)
                inputs = torch.cat((inputs, physics), dim=-1)
        else:
            if self.gatherer is None:
                self.gatherer = make_gatherer(self.registry, self.sampling, self.options)
            contexts = self.gatherer.gather_sequences([row["query"] for row in rows])
            inputs = self.raw.extract(contexts) if self.raw is not None else self.environment.collate_contexts(contexts)
        targets = torch.tensor([row["target"] for row in rows], dtype=torch.float64)
        return {"inputs": inputs, "target": targets}

    def close(self):
        if self.gatherer is not None:
            self.gatherer.close()
        if self.cache is not None:
            self.cache.close()


def make_loader(part, collator, size, workers, seed, *, shuffle=False, offset=0, options=None):
    segments, provenance = part
    # Within a product the support stays fixed. Observation date order is retained within a site.
    segments = [sorted(segment, key=lambda row: (row["site_id"], row["query"].lat, row["query"].lon,
                                                 row["query"].start_time)) if isinstance(segment, list) else segment
                for segment in segments]
    dataset = RegressionDataset(segments, provenance)
    sampler = ShardBatchSampler(dataset.shard_lengths, size, shuffle=shuffle, seed=seed)
    sampler.set_progress(seed, offset)
    options = options or {}
    settings = {"prefetch_factor": options.get("prefetch_factor", 1)} if workers else {}
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collator, num_workers=workers,
                      pin_memory=options.get("pin_memory", False),
                      persistent_workers=bool(workers and options.get("persistent_workers", False)),
                      generator=torch.Generator().manual_seed(seed), **settings)


class RegressionMetrics:
    """Pool residual moments and target variance over the entire phase."""

    def __init__(self, device, stats, state=None):
        self.mean, self.scale = stats["mean"], stats["std"]
        self.count = 0 if state is None else state["count"]
        self.sums = (torch.zeros(5, dtype=torch.float64, device=device) if state is None
                     else state["sums"].to(device))

    @torch.no_grad()
    def update(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError("Expected a scalar regression prediction per manifest label")
        centered = target - self.mean
        difference = prediction.double() * self.scale - centered
        self.sums += torch.stack((difference.square().sum(), difference.abs().sum(), difference.sum(),
                                 centered.sum(), centered.square().sum()))
        self.count += len(target)

    def state(self):
        return {"count": self.count, "sums": self.sums.cpu()}

    def report(self):
        if not self.count:
            raise ValueError("Regression metrics require a nonempty split")
        sse, sae, bias, total, squares = self.sums.tolist()
        sst = squares - total**2 / self.count
        if not np.isfinite([sse, sae, bias, sst]).all():
            raise ValueError("Regression metrics are nonfinite")
        return {"samples": self.count, "loss": sse / (self.count * self.scale**2),
                "rmse": (sse / self.count)**.5, "mae": sae / self.count, "mean_bias": bias / self.count,
                "r2": 1 - sse / sst if sst > 0 else None}


class RegressionRun:
    def __init__(self, config, experiment, product, training_seed=None, encoder_seed=None, *, persist=True, device=None):
        self.config, self.experiment, self.product = config, experiment, product
        self.scope = config["scope"]
        if self.scope not in ("formal", "smoke"):
            raise ValueError("Baseline scope must be formal or smoke")
        if self.scope == "formal" and "smoke_rows_per_role" in config:
            raise ValueError("Formal runs require all manifest members")
        base = config["training"]
        mode_name = "end_to_end" if experiment == "end_to_end" else "frozen"
        overrides = config.get("product_overrides", {}).get(mode_name, {}).get(product, {})
        self.options = {**base, **config[mode_name], **overrides}
        self.seed = self.options["training_seed"] if training_seed is None else training_seed
        self.encoder_seed = config["encoder_seed"] if encoder_seed is None else encoder_seed
        self.device = torch.device(device or self.options["device"])
        self.precision = self.options["mixed_precision"]
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("Baseline precision must be fp32 or bf16")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable to the baseline process")
        torch.set_num_threads(self.options.get("cpu_threads", 2))
        seed_everything(self.seed)
        self.mode = "online" if experiment == "end_to_end" else self.options["features"]
        if experiment in RAW_ABLATIONS:
            self.mode = "cached"
        if self.mode not in ("online", "cached"):
            raise ValueError("Frozen features must use online or cached mode")
        manifest = load_manifest(config["manifest_dir"], product)
        self.manifest = manifest
        if self.scope == "formal" and manifest["products"]["tem_emission"]["spatial_sampling"]["sampling_ratio"] != .1:
            raise ValueError("Formal TEM Daily runs require the fixed 10 percent manifest")
        self.parts = dict(zip(ROLES, partitions(config["manifest_dir"], manifest, product)))
        self.registry, self.sampling, architecture = environment_config(config["environment_config"])
        self.stats = manifest["products"][product]["training_normalization"]

        if self.scope == "smoke":
            count = config["smoke_rows_per_role"]
            for role, (segments, provenance) in self.parts.items():
                rows = panel_samples(segments[0], count)
                self.parts[role] = ([rows], {**provenance, "split": role, "samples": len(rows),
                                            "smoke_members_sha256": digest([cache_query_key(row["query"]) for row in rows])})
            self.stats = label_statistics(self.parts["train"][0][0])
        self.counts = {role: sum(map(len, part[0])) for role, part in self.parts.items()}
        if self.stats["count"] != self.counts["train"]:
            raise ValueError("Target normalization and Training member count differ")
        self.feature = self.raw_cache = None
        self.physics_splits = {}
        if experiment == "end_to_end":
            with torch.random.fork_rng(devices=[]):
                encoder = build_encoder(self.registry, architecture)
            self.model = EndToEndRegressor(encoder)
            source = {"kind": "end_to_end", "init_seed": self.seed, "registry": self.registry.to_dict(),
                      "architecture": self.model.encoder.to_config(), "sampling": self.sampling,
                      "drivers": driver_inventory(self.registry, sample_large=True)}
        elif experiment in RAW_ABLATIONS:
            self.raw_cache = open_raw_cache(config, manifest, product, self.registry, self.sampling)
            source = {"kind": experiment, "raw_cache_sha256": self.raw_cache.identity}
            if experiment in RAW_AUTOENCODERS:
                with torch.random.fork_rng(devices=[]):
                    self.feature, selected = load_raw_encoder(config, product, self.seed, self.raw_cache.identity,
                                                              physics=experiment in PHYSICS_AUTOENCODERS)
                width = EMBEDDING_DIM + (RAW_DIM if experiment.startswith("raw_plus_") else 0)
                self.model = MethaneMLP(width)
                source.update(weights_sha256=selected["weights_sha256"], reconstruction_best=selected)
            elif experiment == "raw_plus_physics":
                physics = {role: self._physics_split(role) for role in ROLES[:2]}
                self.physics_scale = physics_normalization(physics["train"])
                self.model = MethaneMLP(RAW_DIM + PHYSICS_DIM)
                source["physics"] = {"definition": physics["train"].audit["definition"],
                                     "normalization": self.physics_scale,
                                     "feature_sha256": {role: split.audit["content_sha256"] for role, split in physics.items()}}
            elif experiment == "raw_deep_mlp":
                self.model = nn.Sequential(raw_encoder(), nn.GELU(), MethaneMLP(EMBEDDING_DIM))
            else:
                moe_config = load_config(config.get("parameter_match_moe_config", "moe/configs/moe.yaml"))
                self.model, match = parameter_matched_mlp(moe_config["moe"])
                source["parameter_match"] = match
        else:
            with torch.random.fork_rng(devices=[]):
                self.feature = feature_source(config, experiment, self.encoder_seed, persist=persist)
            self.model = MethaneMLP(self.feature.latent_dim)
            source = self.feature.provenance
            if experiment == "raw" and config.get("reuse_existing_raw_cache", False):
                self.raw_cache = open_raw_cache(config, manifest, product, self.registry, self.sampling)
                source = {**source, "raw_cache_sha256": self.raw_cache.identity}
        self.model.to(self.device)
        if self.feature is not None:
            self.feature.to(self.device)
        variant = f"encoder-{self.encoder_seed}" if experiment == "random" else source.get("weights_sha256", "trainable")
        variant = (variant or "native")[:64]
        self.destination = Path(config["output_dir"]) / experiment / product / variant / f"seed-{self.seed}"
        cache_identity = {"experiment": experiment, "product": product, "manifest_sha256": manifest["content_sha256"],
                          "role_members": {role: part[1].get("smoke_members_sha256") for role, part in self.parts.items()},
                          "grid": DATA_QUERY_VERSION, "scope": self.scope, "feature_definition": source.get("definition")}
        # Role membership and frozen Encoder seed belong to the cache, independent of the MLP seed.
        if self.raw_cache is not None:
            cache_path = self.raw_cache.path
        else:
            cache_variant = digest([cache_identity, source.get("weights_sha256"), source.get("preprocessing_version"),
                                    source.get("drivers"), config["cache"]["cache_dtype"],
                                    config["cache"]["cache_export"]["precision"]])[:24]
            cache_path = Path(config["cache_dir"]) / experiment / product / cache_variant
        self.cache_config = {**config["cache"], "gather_mode": GATHER_MODE,
                             "cache_path": str(cache_path),
                             "feature_identity": cache_identity}
        effective = {key: value for key, value in self.options.items() if key != "max_epochs"}
        self.identity = json.loads(json.dumps({
            "format": CHECKPOINT_FORMAT, "scope": self.scope, "experiment": experiment, "product": product,
            "training_seed": self.seed, "source": source, "data": cache_identity, "counts": self.counts,
            "target_normalization": self.stats, "options": effective, "device": str(self.device), "feature_mode": self.mode,
            "cache_inference_precision": self.cache_config["cache_export"]["precision"],
            "cache_storage_precision": self.cache_config["cache_dtype"], "flux_unit": manifest["flux_unit"],
            "evaluation_scope": manifest["evaluation_scope"], "previous_exploration": manifest["previous_exploration"]},
            sort_keys=True))
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        if self.feature is not None:
            total += sum(p.numel() for p in self.feature.parameters())
        self.parameters = {"trainable_parameters": trainable, "total_parameters": total}

    def _physics_split(self, role):
        if role not in self.physics_splits:
            split = self.manifest["products"][self.product]["splits"][role]
            self.physics_splits[role] = cached_physics(self.config, self.product, role, split, self.raw_cache,
                                                      self.registry, self.sampling)
        return self.physics_splits[role]

    def collator(self, role="train"):
        cache = self.raw_cache
        if cache is None and self.mode == "cached":
            cache = EmbeddingCache(self.cache_config, self.feature.provenance)
        raw = self.feature if isinstance(self.feature, RawDrivers) else None
        physics = (self._physics_split(role), self.physics_scale) if self.experiment == "raw_plus_physics" else None
        return RegressionCollator(self.registry, self.sampling, self.options, raw=raw, cache=cache, physics=physics)

    def loader(self, role, collator, epoch=0, offset=0, *, size=None, workers=None, part=None):
        size = size or self.options[{"train": "training_batch_size", "validation": "validation_batch_size",
                                    "testing": "testing_batch_size"}[role]]
        if workers is None:
            workers = self.options["num_workers"]
        if min(size, self.options["prefetch_factor"]) < 1 or workers < 0:
            raise ValueError("Batch sizes and prefetch must be positive with nonnegative workers")
        return make_loader(part or self.parts[role], collator, size, workers, self.seed + epoch,
                           shuffle=role == "train", offset=offset, options=self.options)

    def predict(self, batch):
        inputs = batch["inputs"]
        if self.experiment in RAW_AUTOENCODERS:
            embeddings = self.feature(inputs)
            inputs = torch.cat((inputs, embeddings), dim=-1) if self.experiment.startswith("raw_plus_") else embeddings
        elif self.mode == "online" and self.feature is not None and not isinstance(self.feature, RawDrivers):
            precision = self.cache_config["cache_export"]["precision"]
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                inputs = self.feature(inputs).float()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            return self.model(inputs).float()

    def cache(self, roles):
        if self.raw_cache is not None:
            raise ValueError("Raw ablations read the existing Raw Feature Cache")
        if self.feature is None:
            raise ValueError("End-to-end training requires live Encoder gradients and has no embedding cache")
        return build_embedding_cache(self.cache_config, [self.parts[role] for role in roles], self.feature, self.device,
                                     self.options["training_batch_size"], preparation_factory=BaselineCachePreparation)

    def epoch(self, loader, metrics, *, optimizer=None, on_batch=None):
        self.model.train(optimizer is not None)
        with torch.set_grad_enabled(optimizer is not None):
            for batch in loader:
                self.step(to_device(batch, self.device, non_blocking=loader.pin_memory), metrics, optimizer)
                if on_batch is not None and on_batch():
                    return False
        return True

    def step(self, batch, metrics, optimizer):
        target = batch["target"]
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        predicted = self.predict(batch)
        if optimizer is not None:
            scaled = ((target - self.stats["mean"]) / self.stats["std"]).float()
            if predicted.shape != scaled.shape:
                raise ValueError("Methane predictions and labels must have shape [B]")
            loss = F.mse_loss(predicted, scaled)
            loss.backward()
            clip = self.options.get("gradient_clip")
            if clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip, error_if_nonfinite=True)
            optimizer.step()
        if metrics is not None:
            metrics.update(predicted, target)


def _memory(device):
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}


def evaluate(run, role, *, progress=None):
    with closing(run.collator(role)) as collator:
        loader = run.loader(role, collator)
        metrics = RegressionMetrics(run.device, run.stats)
        started = perf_counter()
        run.epoch(loader, metrics, on_batch=progress and (lambda: progress(len(loader))))
        loader.dataset.close()
    if metrics.count != run.counts[role]:
        raise ValueError(f"{role} count differs from the frozen manifest")
    report = metrics.report()
    return {**report, "seconds": perf_counter() - started}


def fit(run, *, resume=False, stop_after_steps=None):
    destination = run.destination
    epochs = run.options["max_epochs"]
    patience = run.options["early_stopping_patience"]
    interval = run.options["checkpoint_interval"]
    if epochs < 1 or min(patience, interval) < 0:
        raise ValueError("Invalid baseline training budget")
    with directory_lock(destination, ".train.lock"):
        last = destination / "last.pt"
        check_run_directory(destination, last if resume else None)
        optimizer = torch.optim.AdamW(run.model.parameters(), lr=run.options["learning_rate"],
                                      weight_decay=run.options.get("weight_decay", .01))
        complete = steps = cursor = stale = 0
        history, selected = [], None
        train_seconds = 0.0
        stats = RegressionMetrics(run.device, run.stats)
        if resume:
            saved = torch.load(last, map_location="cpu", weights_only=True)
            if saved["identity"] != run.identity:
                raise ValueError("Resume requires the same model, fixed members, feature mode and training settings")
            run.model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            restore_rng(saved["rng"], run.device)
            complete, steps, cursor, stale = (saved[key] for key in ("epoch", "steps", "cursor", "stale"))
            history, selected = saved["history"], saved["selected_best"]
            stats = RegressionMetrics(run.device, run.stats, saved["metrics"])
            train_seconds = saved["training_seconds"]
        log = TrainingLog(destination)
        counts = " ".join(f"{role}={value:,}" for role, value in run.counts.items())
        experiment = run.feature.provenance["definition"]["kind"] if run.experiment == "jepa" else run.experiment
        log.summary(f"{experiment} {run.product} {run.scope} seed={run.seed} {run.mode} {counts}")
        log.summary(f"Device={run.device} precision={run.precision} epochs={epochs} lr={run.options['learning_rate']:g} "
                    f"batch={run.options['training_batch_size']}/{run.options['validation_batch_size']}/"
                    f"{run.options['testing_batch_size']} workers={run.options['num_workers']}")
        log.record({"event": "configuration", "identity": run.identity, "max_epochs": epochs,
                    "parameters": run.parameters})

        def checkpoint():
            return {"identity": run.identity, "epoch": complete, "steps": steps, "stale": stale,
                    "cursor": cursor, "metrics": stats.state(), "training_seconds": train_seconds,
                    "model": run.model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(run.device),
                    "history": history, "selected_best": selected}

        for epoch in range(complete + 1, epochs + 1):
            if patience and stale >= patience:
                break
            if run.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(run.device)
            with closing(run.collator()) as collator:
                loader = run.loader("train", collator, epoch, cursor)
                started = perf_counter()
                total_batches = len(loader) + cursor
                start_steps = steps - cursor

                def update():
                    nonlocal cursor, steps, train_seconds, started
                    cursor += 1
                    steps += 1
                    log.progress("training", epoch, epochs, cursor, total_batches)
                    stop = stop_after_steps is not None and steps >= stop_after_steps
                    if stop or (interval and steps % interval == 0):
                        train_seconds += perf_counter() - started
                        _save_checkpoint(last, checkpoint())
                        started = perf_counter()
                    return stop

                completed = run.epoch(loader, stats, optimizer=optimizer, on_batch=update)
                loader.dataset.close()
            if not completed:
                log.summary(f"Saved {last} at optimizer step {steps}")
                return
            train = stats.report()
            train_seconds += perf_counter() - started
            if train["samples"] != run.counts["train"] or cursor != total_batches:
                raise ValueError("Training did not traverse every fixed member exactly once")
            v_batches = 0

            def validation_progress(total):
                nonlocal v_batches
                v_batches += 1
                log.progress("validation", epoch, epochs, v_batches, total)

            val = evaluate(run, "validation", progress=validation_progress)
            is_best = selected is None or val["loss"] < selected["validation_loss"]
            stale = 0 if is_best else stale + 1
            if is_best:
                selected = {"epoch": epoch, "validation_loss": val["loss"], "weights_sha256": weights_fingerprint(run.model.state_dict())}
            history.append({"epoch": epoch, "train": train, "validation": val, "training_seconds": train_seconds,
                            "optimizer_updates": steps - start_steps, **_memory(run.device)})
            log.record({"event": "epoch", **history[-1], "selected_best": selected})
            log.summary(f"Epoch {epoch}/{epochs} train_mse={train['loss']:.6f} val_mse={val['loss']:.6f} "
                        f"best_epoch={selected['epoch']} train={train_seconds:.1f}s val={val['seconds']:.1f}s")
            complete, cursor, train_seconds = epoch, 0, 0.0
            stats = RegressionMetrics(run.device, run.stats)
            payload = checkpoint()
            _save_checkpoint(destination / f"epoch_{epoch:03}.pt", payload)
            if is_best:
                _save_checkpoint(destination / "best.pt", payload)
            _save_checkpoint(last, payload)
        return selected


def test(run):
    with directory_lock(run.destination, ".train.lock"):
        saved = torch.load(run.destination / "best.pt", map_location="cpu", weights_only=True)
        last = torch.load(run.destination / "last.pt", map_location="cpu", weights_only=True)
        selected = saved["selected_best"]
        if (saved["identity"] != run.identity or last["identity"] != run.identity
                or selected is None or last["selected_best"] != selected or saved["epoch"] != selected["epoch"]
                or selected["weights_sha256"] != weights_fingerprint(saved["model"])
                or selected["validation_loss"] != min(row["validation"]["loss"] for row in last["history"])):
            raise ValueError("Test requires the validation-selected best checkpoint from this exact run")
        run.model.load_state_dict(saved["model"])
        if run.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(run.device)
        testing = evaluate(run, "testing")
        best = saved["history"][-1]
        record = {"identity": run.identity, "selected_best": selected, "training": best["train"],
                  "validation": best["validation"], "testing": testing, "parameters": run.parameters,
                  "training_seconds_through_best": sum(row["training_seconds"] for row in saved["history"]),
                  "validation_seconds_through_best": sum(row["validation"]["seconds"] for row in saved["history"]),
                  "best_epoch_training_seconds": best["training_seconds"], "best_epoch_validation_seconds": best["validation"]["seconds"],
                  "best_epoch_peak_allocated_bytes": best["peak_allocated_bytes"],
                  "best_epoch_peak_reserved_bytes": best["peak_reserved_bytes"], **_memory(run.device)}
        if run.experiment in RAW_ABLATIONS:
            record.update(epochs_completed=last["epoch"],
                          training_seconds=sum(row["training_seconds"] for row in last["history"]),
                          validation_seconds=sum(row["validation"]["seconds"] for row in last["history"]))
        _write_json(run.destination / "testing.json", record)
        return record


def summarize(config, experiment, product, training_seeds, encoder_seeds, device=None):
    rows = []
    for encoder_seed in (encoder_seeds if experiment == "random" else [None]):
        for seed in training_seeds:
            run = RegressionRun(config, experiment, product, seed, encoder_seed, persist=False, device=device)
            record = json.loads((run.destination / "testing.json").read_text())
            if record["identity"] != run.identity:
                raise ValueError("Multi-seed result does not match the requested experiment identity")
            rows.append({"training_seed": seed, "encoder_seed": encoder_seed, **record["testing"]})
    stats = {}
    for name in ("rmse", "mae", "r2", "mean_bias"):
        values = np.asarray([row[name] for row in rows if row[name] is not None])
        stats[name] = {"mean": float(values.mean()), "population_std": float(values.std())} if len(values) else None
    return {"experiment": experiment, "product": product, "runs": rows, "equal_seed_summary": stats}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare", help="Verify and freeze the independent Task 6B temporal manifest")
    pretrain = commands.add_parser("pretrain-raw", help="Fit a raw autoencoder with existing Training and Validation features")
    pretrain.add_argument("--product", required=True, choices=tuple(ADAPTERS))
    pretrain.add_argument("--device")
    pretrain.add_argument("--training-seed", type=int)
    pretrain.add_argument("--epochs", type=int)
    pretrain.add_argument("--resume", action="store_true")
    pretrain.add_argument("--physics", action=argparse.BooleanOptionalAction, default=None,
                          help="Fit with a linear soil physics head and a masked auxiliary loss")
    audit = commands.add_parser("audit-physics", help="Verify Raw103D inversion and report masked physics targets")
    audit.add_argument("--product", required=True, choices=tuple(ADAPTERS))
    audit.add_argument("--split", choices=(*ROLES, "fit", "all"), default="fit")
    for name in ("cache", "train", "test", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("--experiment", required=True, choices=EXPERIMENTS if name == "cache" else EXPERIMENTS + RAW_ABLATIONS)
        command.add_argument("--product", required=True, choices=tuple(ADAPTERS))
        command.add_argument("--device")
        command.add_argument("--training-seed", type=int)
        command.add_argument("--encoder-seed", type=int)
        if name == "cache":
            command.add_argument("--split", choices=(*ROLES, "fit", "all"), default="fit")
        if name == "train":
            command.add_argument("--resume", action="store_true")
            command.add_argument("--epochs", type=int)
            command.add_argument("--stop-after-steps", type=int)
        if name == "summarize":
            command.add_argument("--training-seeds", type=int, nargs="+", required=True)
            command.add_argument("--encoder-seeds", type=int, nargs="+")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.action == "pretrain-raw":
        report = fit_raw_autoencoder(config, args.product, training_seed=args.training_seed, device=args.device,
                                    epochs=args.epochs, resume=args.resume, physics=args.physics)
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if args.action == "audit-physics":
        roles = ROLES if args.split == "all" else ROLES[:2] if args.split == "fit" else (args.split,)
        print(json.dumps(audit_raw_physics(config, args.product, roles), indent=2, allow_nan=False))
        return
    if args.action == "prepare":
        destination = Path(config["manifest_dir"])
        with directory_lock(destination, ".prepare.lock"):
            manifest = prepare_manifests(config["source_manifest_dir"], destination, seed=config["spatial_sampling_seed"])
        print(json.dumps({"manifest_sha256": manifest["content_sha256"],
                          "counts": {p: {role: row["stats"]["valid_labels"] for role, row in d["splits"].items()}
                                     for p, d in manifest["products"].items()}}, indent=2))
        return
    if args.action == "summarize":
        result = summarize(config, args.experiment, args.product, args.training_seeds,
                           args.encoder_seeds or [config["encoder_seed"]], device=args.device)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    run = RegressionRun(config, args.experiment, args.product, args.training_seed, args.encoder_seed,
                        device=args.device, persist=args.action != "test")
    if args.action == "cache":
        roles = ROLES if args.split == "all" else ROLES[:2] if args.split == "fit" else (args.split,)
        result = run.cache(roles)
        print(json.dumps({"cache_path": result["cache_path"], "splits": result["splits"],
                          "recovered_years": result["recovered_years"]}, indent=2))
    elif args.action == "train":
        if args.epochs is not None:
            run.options["max_epochs"] = args.epochs
        fit(run, resume=args.resume, stop_after_steps=args.stop_after_steps)
    else:
        result = test(run)
        summary = {"experiment": run.experiment, "product": run.product, "best": result["selected_best"],
                   "testing": result["testing"]}
        if run.experiment in RAW_ABLATIONS:
            summary.update({key: result[key] for key in ("parameters", "epochs_completed", "training_seconds", "validation_seconds")})
        print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
