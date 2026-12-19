"""Staged optimization, evaluation, and continual growth for methane MoE."""

import csv
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from inspect import signature
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler

from encoding.training import TrainingLog, check_run_directory, directory_lock, seed_everything, to_device

from .cache import INFERENCE_DTYPES, STORAGE_DTYPES, build_embedding_cache
from .checkpoint import load_checkpoint, restore_encoder, restore_model, restore_rng, save_checkpoint
from .data import (ADAPTERS, FLUX_UNIT, GATHER_MODES, GRID_PRODUCTS, MoEDatasetAdapter, ShardBatchSampler,
                   _collator, _site_key, build_loaders, product_names)
from .encoder import ENCODER_OPTIONS, load_environmental_encoder
from .global_features import GLOBAL_FEATURE, load_feature_provider
from .growth import GrowthManager
from .model import (
    TARGET_TYPES,
    ContinualMethaneMoE,
    MoELoss,
    physical_response_loss,
    supervision,
    task_mask,
)
from .observation_raw import build_observation_raw, load_observation_raw
from .splits import DEFAULT_SPLIT_DIR, audit_summary, loader_partitions, stage_manifests, training_label_statistics
from .simulation import (SAMPLES_PER_EPOCH, SIMULATION_DIRECTORY, SIMULATION_VERSION, require_rectangular_coverage,
                         SimulationEpochSampler, prepare_simulation, read_simulation, simulation_audit,
                         verify_simulation_members)


def _device_and_amp(options):
    requested = options["device"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError(f"Requested training device is unavailable: {device}")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    amp = options["mixed_precision"]
    if amp not in (False, True, "fp32", "fp16", "bf16", "float16", "bfloat16"):
        raise ValueError("mixed_precision must be false, true, fp32, fp16, or bf16")
    amp_dtype = {True: torch.float16, "fp16": torch.float16, "float16": torch.float16,
                 "bf16": torch.bfloat16, "bfloat16": torch.bfloat16}.get(amp)
    return device, amp_dtype


def _optimizer(model, criterion, options):
    optimizer = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD}[
        options.get("optimizer", "adamw").lower()
    ]
    learning_rate = options["learning_rate"]
    trainable = [parameter for module in (model, criterion) for parameter in module.parameters()
                 if parameter.requires_grad]
    return optimizer(trainable, lr=learning_rate, weight_decay=options.get("weight_decay", 1e-4))


def _scheduler(optimizer, options, epochs):
    kind = options.get("scheduler", "none").lower()
    if kind == "none":
        return None
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=options.get("scheduler_factor", 0.5),
            patience=options.get("scheduler_patience", 2),
        )
    raise ValueError("scheduler must be none, cosine, or plateau")


def _make_criterion(options, model, device, initial=None):
    criterion = MoELoss(
        kind=options.get("loss", "mse"),
        huber_delta=options.get("huber_delta", 1.0),
        source_weights=options.get("source_weights", {}),
        task_weights=options.get("task_weights"),
        calibration_sources=options.get("calibration_sources", ()),
        balance_weight=options.get("balance_weight", 0.0),
        sign_weight=options.get("sign_weight", 0.0),
        expert_weight=options.get("expert_weight", 0.0),
        min_utilization=options.get("min_utilization", 0.05),
        label_normalization=model.label_normalization,
        sample_equal=options.get("sample_equal_loss", False),
    ).to(device)
    if initial is not None:
        # A new source starts with identity calibration; inherited parameters must be loaded by name.
        current = criterion.state_dict()
        if initial.keys() - current.keys():
            raise ValueError("Include the inherited calibration_sources to retain all checkpoint parameters")
        criterion.load_state_dict(current | initial, strict=True)
    return criterion


class EpochMetrics:
    """Streaming metrics in physical and normalized units, with optional site pooling."""

    def __init__(self, criterion, *, sites=False):
        self.criterion = criterion
        self.site_metrics = sites
        self.groups = defaultdict(lambda: torch.zeros(8, dtype=torch.float64))
        self.sites = defaultdict(lambda: torch.zeros(6, dtype=torch.float64))
        self.routing = None
        self.batches = 0
        self.optimizer_steps = 0
        self.seconds = 0.0
        self.skipped_nonfinite_gradients = 0
        self.objective_steps = 0
        self.objectives = Counter()
        self.batch_tasks = Counter()
        self.optimizer_batch_tasks = Counter()
        self.optimizer_batch_products = Counter()
        self.replay_samples = Counter()
        self.gradients = Counter()
        self.gradient_counts = Counter()
        self.gradient_checks = 0

    def state_dict(self):
        return {name: dict(value) if isinstance(value, dict) else value
                for name, value in vars(self).items() if name not in {"criterion", "site_metrics"}}

    def load_state_dict(self, state):
        for name, value in state.items():
            current = getattr(self, name)
            if isinstance(current, dict):
                current.update(value)
            else:
                setattr(self, name, value)

    @torch.no_grad()
    def update(self, output, batch, objective, auxiliary, updated):
        criterion = self.criterion
        labels = supervision(batch, output["latent"].device)
        target, types, weights, valid = labels
        error = criterion.normalized_error(output, batch, labels)
        indices = types.clamp(0, len(TARGET_TYPES) - 1)
        normalized_squared = error.double().square()
        difference = error.double() * criterion.label_normalization.std[indices].double()
        target = target.double().masked_fill(~valid, 0)
        terms = torch.stack((valid, target, target.square(), difference.square(), difference.abs(),
                             normalized_squared, weights, weights * criterion.error_loss(error).double()), dim=-1).cpu()
        types = types.cpu().tolist()
        sources = criterion.sources(batch, len(terms))
        products = batch.get("product", sources)
        sites = batch.get("site_id", [None] * len(terms))
        present, present_products = set(), set()
        if criterion.sample_equal and not self.site_metrics:
            membership = defaultdict(list)
            for index, (task, source, product) in enumerate(zip(types, sources, products)):
                name = TARGET_TYPES[task]
                present.add(name)
                present_products.add(product)
                for key in (("task", name), ("source", source, name), ("product", product)):
                    membership[key].append(index)
            for key, indices in membership.items():
                self.groups[key] += terms[indices].sum(0)
        else:
            for row, task, source, product, site in zip(terms, types, sources, products, sites):
                if not row[0]:
                    continue
                name = TARGET_TYPES[task]
                self.groups["task", name] += row
                self.groups["source", source, name] += row
                self.groups["product", product] += row
                present.add(name)
                present_products.add(product)
                if self.site_metrics and site is not None and product not in GRID_PRODUCTS:
                    self.sites[source, name, product, _site_key(site)] += row[:6]
        if len(present) > 1:
            present.add("mixed")
        self.batch_tasks.update(present)
        if updated:
            self.optimizer_batch_tasks.update(present)
            self.optimizer_batch_products.update(present_products)

        routing = output["routing"].detach().double()
        mask = task_mask(batch, routing.device).ne(0)
        entropy = -(routing * routing.clamp_min(1e-15).log()).sum(dim=-1)
        winners = F.one_hot(routing.argmax(dim=-1), num_classes=routing.shape[-1])
        route_totals = torch.cat((routing, winners, entropy[..., None], torch.ones_like(mask)[..., None]), dim=-1)
        summary = route_totals.masked_fill(~mask[..., None], 0).sum(dim=0).cpu()
        if self.routing is not None and self.routing.shape[-1] != summary.shape[-1]:
            old_count = (self.routing.shape[-1] - 2) // 2
            new_count = routing.shape[-1]
            expanded = torch.zeros_like(summary)
            expanded[:, :old_count] = self.routing[:, :old_count]
            expanded[:, new_count:new_count + old_count] = self.routing[:, old_count:2 * old_count]
            expanded[:, -2:] = self.routing[:, -2:]
            self.routing = expanded
        self.routing = summary if self.routing is None else self.routing + summary

        names, values = zip(*{"objective": objective, **auxiliary}.items())
        self.objectives.update(dict(zip(names, torch.stack(values).detach().cpu().tolist())))
        self.objective_steps += 1

    def count_replay(self, pool, batch):
        _, types, _, valid = supervision(batch)
        for index, source in enumerate(self.criterion.sources(batch, len(types))):
            if valid[index]:
                self.replay_samples[pool, source, TARGET_TYPES[int(types[index])]] += 1

    @staticmethod
    def _scores(values, samples):
        count, sum_y, sum_y2, squared, absolute, norm_squared = values.tolist()
        variation = max(0.0, sum_y2 - sum_y**2 / count)
        return {"samples": samples, "rmse": math.sqrt(squared / count), "mae": absolute / count,
                "r2": 1.0 - squared / variation if variation else None, "normalized_mse": norm_squared / count}

    def result(self, num_experts):
        result = {"samples": 0, "flux_unit": FLUX_UNIT, "by_task": {}, "by_source": {}, "by_product": {},
                  "expert_count": num_experts, "expert_weights": {}, "expert_utilization": {},
                  "router_entropy": {}, "effective_experts": {}}
        selection, data_loss, mass = 0.0, 0.0, 0.0
        for (kind, name, *task), terms in self.groups.items():
            samples = int(terms[0])
            values = self._scores(terms[:6], samples)
            loss = float(terms[7] / terms[6])
            values["normalized_loss"] = loss
            if kind == "source":
                result["by_source"].setdefault(name, {})[task[0]] = values
                weight = self.criterion.source_weights.get(name, 1.0) * self.criterion.task_weights[task[0]]
                if self.criterion.sample_equal:
                    selection += float(terms[5])
                    mass += float(terms[6])
                    data_loss += float(terms[7])
                else:
                    selection += weight * values["normalized_mse"]
                    data_loss += weight * loss
            else:
                result[f"by_{kind}"][name] = values
                if kind == "task":
                    result["samples"] += samples
        result["data_loss"] = data_loss / (mass or 1) if result["samples"] else None
        result["weighted_normalized_mse"] = selection / (result["samples"] if mass else 1) if result["samples"] else None

        if self.sites:
            pooled = defaultdict(lambda: torch.zeros(6, dtype=torch.float64))
            counts = Counter()
            for (source, task, product, site), terms in self.sites.items():
                for key in (("task", task), ("source", source, task), ("product", product)):
                    pooled[key] += terms / terms[0]
                    counts[key] += int(terms[0])
            grouped = {"by_task": {}, "by_source": {}, "by_product": {}}
            score = 0.0
            for key, values in pooled.items():
                kind, name, *task = key
                metrics = self._scores(values, counts[key])
                metrics["sites"] = int(values[0])
                if kind == "source":
                    grouped["by_source"].setdefault(name, {})[task[0]] = metrics
                    score += (self.criterion.source_weights.get(name, 1.0) * self.criterion.task_weights[task[0]]
                              * metrics["normalized_mse"])
                else:
                    grouped[f"by_{kind}"][name] = metrics
            result["site_equal"] = {**grouped, "weighted_normalized_mse": score}

        if self.routing is not None:
            for task, row in zip(TARGET_TYPES, self.routing):
                mass = float(row[-1])
                if mass:
                    entropy = float(row[-2]) / mass
                    count = (len(row) - 2) // 2
                    padding = [0.] * (num_experts - count)
                    result["expert_weights"][task] = (row[:count] / mass).tolist() + padding
                    result["expert_utilization"][task] = (row[count:2 * count] / mass).tolist() + padding
                    result["router_entropy"][task] = entropy
                    result["effective_experts"][task] = math.exp(entropy)
        result.update(batches=self.batches, batches_by_task=dict(self.batch_tasks), optimizer_steps=self.optimizer_steps,
                      optimizer_steps_by_task=dict(self.optimizer_batch_tasks),
                      optimizer_steps_by_product=dict(self.optimizer_batch_products),
                      loss_weights={"task": dict(self.criterion.task_weights),
                                    "source": dict(self.criterion.source_weights)},
                      skipped_nonfinite_gradients=self.skipped_nonfinite_gradients, seconds=self.seconds,
                      samples_per_second=result["samples"] / self.seconds if self.seconds else None)
        if self.objective_steps:
            result.update({name: value / self.objective_steps for name, value in self.objectives.items()})
        if self.replay_samples:
            result["replay_samples"] = {}
            for (pool, source, task), count in self.replay_samples.items():
                result["replay_samples"].setdefault(pool, {}).setdefault(source, {})[task] = count
        if self.gradient_checks:
            result["gradient_diagnostics"] = {"steps": self.gradient_checks,
                                              **{key: value / self.gradient_counts[key]
                                                 for key, value in self.gradients.items()}}
        return result


class AnchorReservoir:
    """Select a uniform fixed reservoir over valid training latents for each task."""

    def __init__(self, count, seed, dataset_metadata, encoder_metadata):
        self.count = count
        self.generator = torch.Generator().manual_seed(seed)
        self.metadata = {"dataset": dataset_metadata, "encoder": encoder_metadata,
                         "selection": "first_training_epoch_uniform_without_replacement", "seed": seed}
        self.selected = {}

    @torch.no_grad()
    def update(self, latents, batch):
        finite = torch.isfinite(latents).all(dim=-1)
        masks = (task_mask(batch, latents.device).bool() & finite[:, None]).cpu()
        for task in range(2):
            indices = masks[:, task].nonzero().flatten()
            if not len(indices):
                continue
            incoming = torch.rand(len(indices), generator=self.generator)
            rows = indices.tolist()
            metadata = [{"query": str(batch["query"][row]), "source": batch["source"][row],
                         "site_id": batch["site_id"][row]} for row in rows]
            values = latents.detach()[indices.to(latents.device)].float().cpu()
            if task in self.selected:
                priorities, previous, prior_metadata = self.selected[task]
                incoming = torch.cat((priorities, incoming))
                values = torch.cat((previous, values))
                metadata = prior_metadata + metadata
            priorities, kept = incoming.topk(min(self.count, len(incoming)), sorted=True)
            self.selected[task] = (priorities, values[kept], [metadata[row] for row in kept.tolist()])

    def apply(self, model):
        for task, (_, latents, samples) in self.selected.items():
            model.signatures.set_anchors(task, latents, {**self.metadata, "samples": samples})


def _forward(model, encoder, batch, device, amp_dtype, *, response_supervision=False, profile=None):
    if "latent" in batch:
        if response_supervision:
            raise ValueError("Physical response supervision requires online raw drivers")
        latent = encoder.accept_cached(batch["latent"])
    else:
        environment = batch["environment"]
        if response_supervision:
            if not isinstance(environment, dict):
                raise ValueError("Physical response supervision requires differentiable native driver inputs")
            environment = {**environment, "values": environment["values"].detach().requires_grad_(True)}
            batch = {**batch, "environment": environment}
        attention = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                     if response_supervision else nullcontext())
        # Match the FP32 representation used by the offline encoder.
        with attention, torch.autocast(device.type, enabled=False):
            latent = encoder(environment)
    if profile:
        profile.mark("encoder")
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None and not response_supervision):
        output = model(latent)
    if profile:
        profile.mark("moe_forward")
    return {key: value.float() for key, value in output.items()}, batch


def _physical_loss(model, output, batch):
    references = batch.get("physical_response")
    if not references or references.keys() - set(TARGET_TYPES):
        raise ValueError("Physical response supervision requires trusted references keyed by emission or uptake")
    values = batch["environment"]["values"]
    mask = batch["environment"]["variable_mask"]
    losses = [
        physical_response_loss(output[task] * model.label_normalization.std[TARGET_TYPES.index(task)],
                               values, reference["reference"],
                               mask if "weights" not in reference else reference["weights"] * mask)
        for task, reference in references.items()
    ]
    return torch.stack(losses).sum()


def _distill(student, teacher, batch, criterion):
    _, types, weights, valid = supervision(batch, student["latent"].device)
    predicted = criterion.predicted_target(student, batch, apply_calibration=False, types=types)
    reference = criterion.predicted_target(teacher, batch, apply_calibration=False, types=types)
    losses = (predicted - reference).masked_fill(~valid, 0).square()
    objectives, _ = criterion.grouped_risk(losses, weights, types, batch)
    return sum(objectives)


def _usable(batch):
    return batch is not None and bool(supervision(batch)[-1].any())


class ObservationBatchSampler(Sampler):
    """Shuffle frozen member indices independently of DataLoader worker seeds."""

    def __init__(self, dataset, batch_size, seed):
        self.size, self.batch_size = len(dataset), batch_size
        self.total_batches = math.ceil(self.size / batch_size)
        self.members_sha256 = sha256(json.dumps(dataset.provenance, sort_keys=True).encode()).hexdigest()
        self.seed = None
        self.set_progress(seed)

    def set_progress(self, seed, offset=0):
        if seed != self.seed:
            order = torch.randperm(self.size, generator=torch.Generator().manual_seed(seed))
            self.order_sha256 = sha256(order.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
            self.order, self.seed = order.tolist(), seed
        if not 0 <= offset <= self.total_batches:
            raise ValueError("Invalid Observation Training batch cursor")
        self.offset = offset

    def __len__(self):
        return self.total_batches - self.offset

    def __iter__(self):
        for start in range(self.offset * self.batch_size, self.size, self.batch_size):
            yield self.order[start:start + self.batch_size]

    def progress(self, epoch, committed):
        return {"version": "observation_randperm_v1", "epoch": epoch, "seed": self.seed,
                "batch_size": self.batch_size, "committed_batches": committed,
                "members_sha256": self.members_sha256, "order_sha256": self.order_sha256}


def _verify_observation_sampling(loader, progress, seed, active_batches=None):
    sampler = loader.batch_sampler
    if not isinstance(sampler, ObservationBatchSampler):
        return
    saved = progress.get("observation_sampling")
    if saved is None and active_batches in (None, 0, sampler.total_batches):
        return  # An older checkpoint can resume at a completed pass boundary.
    epoch = progress["epoch"] if active_batches is not None else progress["epoch"] - 1
    committed = sampler.total_batches if active_batches is None else active_batches
    sampler.set_progress(seed + epoch, committed)
    if saved != sampler.progress(epoch, committed):
        raise ValueError("Observation checkpoint cannot verify its committed Training cursor and epoch order")


def _loader_seed(loader, seed):
    if loader.generator is not None:
        loader.generator.manual_seed(seed)


def _pass_batches(loader, seed, offset=0):
    _loader_seed(loader, seed)
    if hasattr(loader.batch_sampler, "set_progress"):
        loader.batch_sampler.set_progress(seed, offset)
        return iter(loader)
    return islice(loader, offset, None) if offset else iter(loader)


def _replay_batches(loader, seed, cursor):
    total = getattr(loader.batch_sampler, "total_batches", len(loader))
    if total == 0:
        raise ValueError("Historical Training replay has no batches")
    skipped = 0
    while True:
        for batch in _pass_batches(loader, seed + cursor["pass"], cursor["batch"]):
            cursor["batch"] += 1
            if _usable(batch):
                skipped = 0
                yield batch
            else:
                skipped += 1
                if skipped >= total:
                    raise RuntimeError("Historical Training replay has no batches with valid supervision")
        cursor.update({"pass": cursor["pass"] + 1, "batch": 0})


def _set_training_temperature(model, options, steps):
    schedule = options.get("temperature_schedule", {"kind": "fixed"})
    start = model.config["routing_temperature"]
    temperature = start
    if schedule["kind"] == "linear":
        fraction = min(steps / schedule["steps"], 1.0)
        temperature = start + fraction * (schedule["end"] - start)
    model.router.set_temperature(temperature)


def _shared_task_diagnostics(model, objectives, scaler, cosine):
    # The hidden layers of every expert are shared by both task outputs.
    shared = [parameter for mlp in (model.shared, *model.experts) if mlp is not None
              for parameter in mlp[:-1].parameters() if parameter.requires_grad]
    if not shared:
        return {}
    vectors = [
        torch.cat([gradient.detach().reshape(-1).float() for gradient in
                   torch.autograd.grad(scaler.scale(loss), shared, retain_graph=True)])
        for loss in objectives
    ]
    diagnostics = {f"shared_supervised_grad_norm_{task}": vector.norm() / scaler.get_scale()
                   for task, vector in zip(TARGET_TYPES, vectors)}
    if cosine and all(bool(torch.count_nonzero(vector)) for vector in vectors):
        diagnostics["task_gradient_cosine"] = F.cosine_similarity(*vectors, dim=0)
    return diagnostics


def _gradient_norm(parameters):
    norms = [parameter.grad.detach().float().norm() for parameter in parameters if parameter.grad is not None]
    return torch.stack(norms).norm() if norms else None


def run_epoch(
    model, encoder, criterion, loader, device, amp_dtype, *,
    optimizer=None, scaler=None, options=None, replay_loaders=None, replay_state=None,
    replay_seed=0, step_offset=0, teacher=None, anchors=None, candidate=None, max_steps=None,
    require_samples=True, stats=None, on_step=None, on_warning=None, strict_batches=False, profile=None,
):
    options = options or {}
    training = optimizer is not None
    encoder.eval()
    if candidate:
        candidate.enable_training_mode()
    else:
        model.train(training)
    criterion.train(training and candidate is None)
    if stats is None:
        stats = EpochMetrics(criterion, sites=not training and not criterion.sample_equal)
    distillation_weight = options.get("distillation_weight", 0.0) if training else 0.0
    physical_weight = options.get("physical_response_weight", 0.0) if training else 0.0
    interval = options.get("gradient_diagnostic_interval_steps", 0)
    if distillation_weight and teacher is None:
        raise ValueError("Distillation requires the frozen snapshot taken at stage entry")
    streams = {}
    if training:
        if replay_state is None:
            replay_state = {}
        streams = {
            name: _replay_batches(replay, replay_seed, replay_state.setdefault(name, {"pass": 0, "batch": 0}))
            for name, replay in (replay_loaders or {}).items()
        }
        scaler = scaler if scaler is not None else torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
        parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    before = perf_counter()
    for raw_batch in loader:
        stats.batches += 1
        if not _usable(raw_batch):
            if strict_batches:
                raise RuntimeError("A full simulation batch lost valid indexed supervision")
            stats.seconds += perf_counter() - before
            if on_step is not None:
                on_step(stats, False)
            before = perf_counter()
            continue
        if profile:
            profile.start(raw_batch, perf_counter() - before)
        batch = to_device(raw_batch, device, non_blocking=getattr(encoder, "kind", None) == GLOBAL_FEATURE)
        if profile:
            profile.mark("transfer")
        if training:
            _set_training_temperature(model, options, step_offset + stats.optimizer_steps)
            optimizer.zero_grad(set_to_none=True)
        updated = False
        with torch.set_grad_enabled(training):
            output, batch = _forward(model, encoder, batch, device, amp_dtype,
                                     response_supervision=bool(physical_weight), profile=profile)
            terms = criterion(output, batch)
            objective = terms["loss"]
            task_objectives = terms["task_objectives"]
            if training and criterion.sample_equal:
                fraction = len(batch["target"]) / options["batch_size"]
                objective = objective * fraction
                task_objectives = [value * fraction for value in task_objectives]
            auxiliary = {name: terms[name] for name in ("balance_loss", "sign_loss", "expert_loss")}
            replay_outputs = []
            for name, stream in streams.items():
                raw_replay = next(stream)
                stats.count_replay(name, raw_replay)
                replay_batch = to_device(raw_replay, device)
                replay_output, _ = _forward(model, encoder, replay_batch, device, amp_dtype)
                replay_terms = criterion(replay_output, replay_batch)
                replay_weight = options["replay"][name]["weight"]
                auxiliary[f"replay_{name}_loss"] = replay_terms["data_loss"]
                objective = objective + replay_weight * replay_terms["data_loss"]
                task_objectives = [active + replay_weight * historical
                                   for active, historical in zip(task_objectives, replay_terms["task_objectives"])]
                replay_outputs.append((replay_output, replay_batch))
            if distillation_weight:
                with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    old_output = teacher(output["latent"].detach())
                auxiliary["distillation_loss"] = _distill(output, old_output, batch, criterion)
                objective = objective + distillation_weight * auxiliary["distillation_loss"]
            if physical_weight:
                auxiliary["physical_response_loss"] = _physical_loss(model, output, batch)
                objective = objective + physical_weight * auxiliary["physical_response_loss"]
            if not bool(torch.isfinite(objective)):
                raise FloatingPointError(f"MoE loss is not finite at batch {stats.batches}")
            if profile:
                profile.mark("loss")
            if training:
                measure = interval and (step_offset + stats.optimizer_steps + 1) % interval == 0
                diagnostics = (_shared_task_diagnostics(model, task_objectives, scaler,
                                                        options.get("task_gradient_cosine", False))
                               if measure else {})
                previous_scale = scaler.get_scale()
                scaler.scale(objective).backward()
                scaler.unscale_(optimizer)
                if measure:
                    for task_index, task in enumerate(TARGET_TYPES):
                        norm = _gradient_norm(parameter for branch in model.router.branches
                                              for parameter in branch[task_index].parameters())
                        if norm is not None:
                            diagnostics[f"router_grad_norm_{task}"] = norm
                    for index, expert in enumerate(model.experts):
                        norm = _gradient_norm(expert.parameters())
                        if norm is not None:
                            diagnostics[f"expert_grad_norm_{index}"] = norm
                try:
                    torch.nn.utils.clip_grad_norm_(parameters, options.get("gradient_clip") or math.inf,
                                                   error_if_nonfinite=True)
                except RuntimeError as error:
                    if "non-finite" not in str(error):
                        raise
                    stats.skipped_nonfinite_gradients += 1
                else:
                    scaler.step(optimizer)
                    updated = True
                scaler.update()
                if updated and scaler.get_scale() < previous_scale:
                    updated = False
                    stats.skipped_nonfinite_gradients += 1
                if profile:
                    profile.mark("optimizer")
                if updated:
                    stats.optimizer_steps += 1
                    selected = [candidate.index] if candidate is not None and candidate.index is not None else None
                    for prediction, labels in [(output, batch), *replay_outputs]:
                        model.signatures.update(prediction["latent"], prediction["routing"],
                                                task_mask(labels, device), expert_indices=selected)
                    if anchors is not None:
                        anchors.update(output["latent"], batch)
                    if measure:
                        stats.gradient_checks += 1
                        values = {key: float(value) for key, value in diagnostics.items()}
                        finite = {key: value for key, value in values.items() if math.isfinite(value)}
                        stats.gradients.update(finite)
                        stats.gradient_counts.update(finite.keys())
                else:
                    optimizer.zero_grad(set_to_none=True)
                    if on_warning is not None:
                        on_warning(f"MoE skipped a non-finite gradient at batch {stats.batches}")
        stats.update(output, batch, objective, auxiliary, updated)
        stats.seconds += perf_counter() - before
        if on_step is not None:
            on_step(stats, updated)
        if max_steps is not None and stats.optimizer_steps >= max_steps:
            break
        before = perf_counter()
    metrics = stats.result(model.num_experts)
    if require_samples and not metrics["samples"]:
        raise RuntimeError("No valid methane supervision in this split")
    return metrics


def _export_metrics(output, history):
    columns = ("stage", "cohort", "epoch", "batch", "optimizer_steps", "event")

    def flatten(value, path=""):
        if isinstance(value, dict):
            for key, child in value.items():
                yield from flatten(child, f"{path}.{key}" if path else key)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                yield from flatten(child, f"{path}[{index}]")
        elif value is not None:
            yield path, value

    def write_json(stream):
        json.dump(history, stream, indent=2, allow_nan=False)
        stream.write("\n")

    def write_csv(stream):
        writer = csv.writer(stream)
        writer.writerow((*columns, "metric", "value"))
        for row in history:
            base = [row.get(key) for key in columns]
            writer.writerows((*base, metric, value) for key, entry in row.items()
                             if key not in columns
                             for metric, value in flatten(entry, key))

    for name, write in (("metrics.json", write_json), ("metrics.csv", write_csv)):
        temporary = output / f".{name}.tmp"
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            write(stream)
        temporary.replace(output / name)


def _checkpoint_progress(progress):
    return {**progress, "history": list(progress["history"])}


def _teacher_snapshot(model, state=None):
    snapshot = restore_model(state).to(next(model.parameters()).device) if state else deepcopy(model)
    if snapshot.label_normalization.statistics != model.label_normalization.statistics:
        raise ValueError("The stage teacher and student must use the same label normalization")
    return snapshot.eval().requires_grad_(False)


def _teacher_state(teacher):
    return {"model_config": teacher.metadata(), "model": teacher.state_dict()} if teacher is not None else None


def _diagnostics(model):
    model.refresh_fingerprints()
    return {"expert_ids": [record["expert_id"] for record in model.expert_records],
            **{key: value.detach().cpu().tolist() for key, value in model.signatures.diagnostics().items()}}


def _epoch_summary(log, record, epochs):
    def show(value):
        return f"{value:.5g}" if value is not None else "n/a"

    train, validation = record.get("train", {}), record["validation"]
    task_summary = " ".join(
        f"{task} {show(train.get('by_task', {}).get(task, {}).get('normalized_loss'))}/"
        f"{show(validation.get('by_task', {}).get(task, {}).get('normalized_loss'))}" for task in TARGET_TYPES)
    sampling = record.get("sampling")
    coverage = (f" | {train['samples']:,} samples | {sampling['cumulative_unique_samples']:,} visited "
                f"({sampling['pool_coverage']:.2%}) | {train['optimizer_steps']:,} steps" if sampling else "")
    loss = train.get("data_loss") if sampling else train.get("objective", train.get("data_loss"))
    log.summary(f"Epoch {record['epoch']}/{epochs} | loss train {show(loss)} "
                f"val {show(validation.get('data_loss'))} | tasks train/val {task_summary} | "
                f"LR {record['learning_rates'][0]:.3g} | train {train.get('seconds', 0):.1f}s "
                f"val {validation.get('seconds', 0):.1f}s | best {'yes' if record['best_checkpoint'] else 'no'}"
                f"{coverage}")
    if sampling:
        for role, metrics in (("Training", train), ("Validation", validation)):
            log.summary(f"{role} | {metrics['samples']:,} samples | {show(metrics['samples_per_second'])} samples/s")
            for group in ("by_product", "by_task"):
                for name, row in metrics[group].items():
                    log.summary(f"  {name} | n={row['samples']:,} | RMSE {show(row['rmse'])} "
                                f"MAE {show(row['mae'])} R2 {show(row['r2'])}")
            for task, weights in metrics["expert_weights"].items():
                utilization = [round(value, 4) for value in metrics["expert_utilization"][task]]
                log.summary(f"  {task} | router {[round(value, 4) for value in weights]} | "
                            f"utilization {utilization} | entropy {show(metrics['router_entropy'][task])}")
    if "early_stopping" in record:
        log.summary(f"Experts {record['expert_count']} | best epoch {record['best_epoch']} | "
                    f"early stopping {record['early_stopping']} | growth {record.get('growth_monitor', {})}")


def _observation_probe_batches(segments, batch_size, batches_per_product, seed):
    rng = np.random.default_rng(seed)
    batches, offset = [], 0
    for segment in segments:
        if not len(segment):
            continue
        sites = defaultdict(list)
        for index in range(len(segment)):
            sample = segment[index]
            sites[sample["site_id"]].append((sample["query"].start_time, sample["target"], offset + index))
        # The previous probe kept the final short batch whenever at least two batches were selected.
        selected_batches = min(math.ceil(len(segment) / batch_size), batches_per_product)
        budget = (len(segment) % batch_size or batch_size) + (selected_batches - 1) * batch_size
        if selected_batches == 1:
            budget = min(batch_size, len(segment))
        groups = list(sites.values())
        available = np.array([len(rows) - 1 for rows in groups])
        quotas = np.ones(len(groups), dtype=np.int64)
        if available.sum():
            shares = available * (max(budget, len(groups)) - len(groups)) / available.sum()
            whole = shares.astype(np.int64)
            quotas += whole
            remaining = max(budget, len(groups)) - int(quotas.sum())
            quotas[np.argsort(whole - shares, kind="stable")[:remaining]] += 1
        members = []
        for rows, quota in zip(groups, quotas):
            # Spread each site's draws across calendar periods and rank labels within each month.
            ordered = sorted(rows, key=lambda row: (row[0].year, row[0].month, row[1], row[0]))
            edges = np.arange(quota + 1) * len(rows) // quota
            members.extend(ordered[index][2] for index in rng.integers(edges[:-1], edges[1:]))
        rng.shuffle(members)
        batches.extend(members[start:start + batch_size] for start in range(0, len(members), batch_size))
        offset += len(segment)
    return batches


def _validation_probe(loader, batch_size, batches_per_product, *, seed=None, observation=False):
    if not batches_per_product:
        return None
    if observation:
        batches = _observation_probe_batches(loader.dataset.segments, batch_size, batches_per_product, seed)
    elif seed is not None:
        # Sample ranks directly from the frozen pool. A probe must never walk
        # or advance the live epoch sampler.
        count = min(len(loader.dataset), batch_size * batches_per_product * len(loader.dataset.segments))
        rng = np.random.default_rng(seed)
        ranks = rng.choice(len(loader.dataset), count, replace=False).astype(np.uint32)
        sampler = SimulationEpochSampler(loader.dataset, batch_size, training=False)
        batches = sampler.order_members(ranks, 0)
        batches = [batches[start:start + batch_size].tolist() for start in range(0, count, batch_size)]
    else:
        batches, offset = [], 0
        for segment in loader.dataset.segments:
            lengths = getattr(segment, "shard_lengths", [len(segment)])
            rows = np.cumsum([0, *lengths]).tolist()
            counts = np.cumsum([(length + batch_size - 1) // batch_size for length in lengths]).tolist()
            if counts and counts[-1]:
                for ordinal in np.linspace(0, counts[-1] - 1, min(counts[-1], batches_per_product), dtype=np.int64):
                    shard = bisect_right(counts, ordinal)
                    local = int(ordinal) - (counts[shard - 1] if shard else 0)
                    start = rows[shard] + local * batch_size
                    stop = min(start + batch_size, rows[shard + 1])
                    batches.append(list(range(start + offset, stop + offset)))
            offset += len(segment)
    return DataLoader(loader.dataset, batch_sampler=batches, collate_fn=loader.collate_fn,
                      num_workers=loader.num_workers, generator=torch.Generator(),
                      pin_memory=loader.pin_memory, prefetch_factor=loader.prefetch_factor)


def _validation_score(metrics, options):
    selected = metrics.get("site_equal", {}) if options.get("validation_weighting") == "site_equal" else metrics
    return selected.get("weighted_normalized_mse")


def _update_early_stopping(progress, score, options):
    previous = progress["best_epoch_score"]
    min_delta, patience = options.get("min_delta", 0.0), options.get("patience", 0)
    if previous is None or score < previous - min_delta:
        progress.update(best_epoch_score=score, stale_epochs=0)
    else:
        progress["stale_epochs"] += 1
    return {"patience": patience, "min_delta": min_delta, "stale_epochs": progress["stale_epochs"],
            "stopped": bool(patience and progress["stale_epochs"] >= patience)}


def _fit(
    model, encoder, criterion, loaders, replay, config, options, stage, resume, teacher,
    device, amp_dtype, output, history, provenance, log=None, *, stop_after_steps=None,
):
    output.mkdir(parents=True, exist_ok=True)
    log = log or TrainingLog(output)
    epochs = options["epochs"]
    optimizer = _optimizer(model, criterion, options)
    scheduler = _scheduler(optimizer, options, epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    train, validation = loaders
    simulation = isinstance(train.batch_sampler, SimulationEpochSampler)
    growth = evaluation = None
    if simulation and options["growth"]["mode"] in ("monitor", "evaluate"):
        growth = GrowthManager(max_experts=options["max_experts"],
                               **{key: value for key, value in options["growth"].items() if key != "mode"})
        if options["growth"]["mode"] == "evaluate":
            from .growth_run import GrowthEvaluation

            evaluation = GrowthEvaluation(growth, encoder, criterion, loaders, options, device, amp_dtype)
    progress = {"epoch": 0, "optimizer_steps": 0, "best_score": None, "best_epoch_score": None, "stale_epochs": 0}
    if resume:
        progress.update(resume["progress"])
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        if growth is not None:
            growth.load_state_dict(resume["growth"])
        restore_rng(resume["rng"], device)
        if simulation and "completed_train_pass" in progress:
            sampler = train.batch_sampler
            sampler.set_epoch(progress["epoch"])
            if sampler.progress(sampler.total_batches) != progress.get("simulation_sampling"):
                raise ValueError("Simulation checkpoint cursor or ordered epoch membership changed")
        if isinstance(train.batch_sampler, ObservationBatchSampler):
            scan_state = progress.get("data_scan", {})
            if scan_state.get("split") == "train" and scan_state["metrics"]["batches"] != scan_state["batches"]:
                raise ValueError("Observation checkpoint Training metrics differ from its committed batch cursor")
            committed = (train.batch_sampler.total_batches if "completed_train_pass" in progress else
                         scan_state["batches"] if scan_state.get("split") == "train" else None)
            _verify_observation_sampling(train, progress, options["training_seed"], committed)
    progress.update(history=history, data_provenance=provenance)
    if evaluation is not None:
        evaluation.restore_progress(progress)

    probe = _validation_probe(validation, options["batch_size"], options.get("validation_probe_batches_per_product", 0))
    seed = options["training_seed"]
    patience = options.get("patience", 0)
    checkpoint_interval = options.get("checkpoint_interval_steps", 10000)
    validation_interval = options.get("validation_interval_steps", 0)
    log_interval = options.get("log_interval_steps", 0)

    def persist(path, *, current=None):
        net, optim, schedule = current or (model, optimizer, scheduler)
        save_checkpoint(path, net, encoder, config, stage=stage, criterion=criterion, optimizer=optim,
                        scheduler=schedule, scaler=scaler, progress=_checkpoint_progress(progress),
                        teacher=_teacher_state(teacher), growth=growth)

    def consider(metrics, epoch):
        score = _validation_score(metrics, options)
        if score is None or not math.isfinite(score):
            raise FloatingPointError("Validation model-selection score is not finite")
        if progress["best_score"] is None or score < progress["best_score"]:
            progress.update(best_score=score, best_epoch=epoch, best_checkpoint=str((output / "best.pt").resolve()))
            persist(output / "best.pt")
            return score, True
        return score, False

    def evaluate_selection(epoch):
        batches = _pass_batches(probe if probe is not None else validation, seed + epoch)
        result = run_epoch(model, encoder, criterion, batches, device, amp_dtype, strict_batches=validation.dataset.streaming)
        if validation.dataset.streaming:
            expected = sum(map(len, probe.batch_sampler)) if probe is not None else len(validation.dataset)
            if result["samples"] != expected:
                raise RuntimeError(f"MoE selection scan consumed {result['samples']} of {expected} planned labels")
        return result

    def scan(loader, split, epoch, *, anchors=None):
        training = split == "train"
        saved = progress.get("data_scan", {})
        if saved.get("split") != split:
            saved = {}
        offset = saved.get("batches", 0)
        metrics = EpochMetrics(criterion, sites=not training and not simulation)
        replay_state = saved.get("replay_state", {})
        if saved:
            metrics.load_state_dict(saved["metrics"])
            if anchors is not None:
                anchors.selected = saved["anchor_samples"]
                anchors.generator.set_state(saved["anchor_rng"])
        sampler = loader.batch_sampler
        if simulation:
            sampler.set_epoch(epoch if training else 0, offset)
            if training and saved and sampler.progress(offset) != progress.get("simulation_sampling"):
                raise ValueError("Simulation checkpoint cursor or ordered epoch membership changed")
            batches = iter(loader)
            total = sampler.total_batches
            planned = len(sampler.order)
        else:
            batches = _pass_batches(loader, seed + epoch, offset)
            total = getattr(sampler, "total_batches", len(loader))
            planned = len(loader.dataset)
        base_steps = progress["optimizer_steps"] - metrics.optimizer_steps

        def on_step(stats, updated):
            log.progress(split, epoch + 1, epochs, stats.batches, total)
            if updated:
                progress["optimizer_steps"] += 1
            if simulation and training:
                progress["simulation_sampling"] = sampler.progress(stats.batches)
            if training and isinstance(sampler, ObservationBatchSampler):
                progress["observation_sampling"] = sampler.progress(epoch, stats.batches)
            steps = progress["optimizer_steps"]
            validate = updated and validation_interval and steps % validation_interval == 0
            interval = checkpoint_interval and (
                (updated and steps % checkpoint_interval == 0) or (not updated and stats.batches % checkpoint_interval == 0)
            )
            if training and stop_after_steps is not None and steps >= stop_after_steps:
                interval = True
            if interval or validate:
                progress["data_scan"] = {"split": split, "batches": stats.batches, "metrics": stats.state_dict(),
                                         "replay_state": replay_state}
                if anchors is not None:
                    progress["data_scan"].update(anchor_samples=anchors.selected, anchor_rng=anchors.generator.get_state())
            if updated and log_interval and steps % log_interval == 0:
                log.record({"stage": stage, "event": "optimizer_progress", "epoch": epoch + 1,
                            "batch": stats.batches, "optimizer_steps": steps,
                            "temperature": float(model.router.temperature), "train": stats.result(model.num_experts)})
            if validate:
                selection_metrics = evaluate_selection(epoch)
                score, best = consider(selection_metrics, epoch + 1)
                log.record({"stage": stage, "event": "validation_steps", "epoch": epoch + 1,
                            "batch": stats.batches, "optimizer_steps": steps, "score": score, "best_checkpoint": best,
                            "validation": selection_metrics, "temperature": float(model.router.temperature)})
                model.train()
                criterion.train()
            if interval or validate:
                persist(output / "last.pt")

        result = run_epoch(model, encoder, criterion, batches, device, amp_dtype, stats=metrics,
                           optimizer=optimizer if training else None, scaler=scaler, options=options,
                           replay_loaders=replay if training else None, replay_state=replay_state, replay_seed=seed + epoch,
                           step_offset=base_steps, teacher=teacher, anchors=anchors,
                           max_steps=stop_after_steps - base_steps if training and stop_after_steps is not None else None,
                           on_step=on_step, on_warning=log.failure, strict_batches=loader.dataset.streaming)
        stopped = training and stop_after_steps is not None and progress["optimizer_steps"] >= stop_after_steps
        if loader.dataset.streaming and result["samples"] != planned and not stopped:
            raise RuntimeError(f"MoE {split} consumed {result['samples']} of {planned} planned labels")
        return result

    for epoch in range(progress["epoch"], epochs):
        if patience and progress["stale_epochs"] >= patience:
            break
        if "data_scan" not in progress and "completed_train_pass" not in progress:
            seed_everything(seed + epoch)
        if "completed_train_pass" not in progress:
            count = min(options.get("anchor_count", 0), model.signatures.anchors.shape[1])
            anchors = (AnchorReservoir(count, seed, train.dataset.provenance, encoder.provenance)
                       if count > 0 and epoch == 0 and not bool(model.signatures.anchor_mask.any()) else None)
            train_metrics = scan(train, "train", epoch, anchors=anchors)
            if stop_after_steps is not None and progress["optimizer_steps"] >= stop_after_steps:
                return progress.get("best_checkpoint"), progress
            progress["completed_train_pass"] = train_metrics
            if anchors is not None:
                anchors.apply(model)
                model.refresh_fingerprints()
            progress.pop("data_scan", None)
            persist(output / "last.pt")
        train_metrics = progress["completed_train_pass"]
        if evaluation is not None:
            model, optimizer, scheduler = evaluation.check(
                (model, optimizer, scheduler), progress, persist, output, stage, epoch, log, replay, teacher)
        validation_metrics = scan(validation, "validation", epoch)
        selection = evaluate_selection(epoch) if probe is not None else validation_metrics
        if probe is not None:
            validation_metrics["seconds"] += selection["seconds"]
        score = _validation_score(selection, options)
        if score is None or not math.isfinite(score):
            raise FloatingPointError("Validation model-selection score is not finite")
        progress["epoch"] = epoch + 1
        progress.pop("completed_train_pass")
        progress.pop("data_scan", None)
        early = _update_early_stopping(progress, score, options)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(score)
        elif scheduler is not None:
            scheduler.step()
        is_best = progress["best_score"] is None or score < progress["best_score"]
        if is_best:
            progress["best_epoch"] = epoch + 1
        record = {"event": "epoch", "stage": stage, "epoch": epoch + 1, "epochs": epochs,
                  "best_checkpoint": is_best, "optimizer_steps": progress["optimizer_steps"],
                  "temperature": float(model.router.temperature), "score": score,
                  "learning_rates": [group["lr"] for group in optimizer.param_groups],
                  "train": train_metrics, "validation": validation_metrics, "signatures": _diagnostics(model)}
        if simulation:
            record.update(sampling=progress["simulation_sampling"], expert_count=model.num_experts,
                          best_epoch=progress["best_epoch"], early_stopping=early)
            if evaluation is not None:
                monitor = progress.pop("epoch_growth_monitor", None)
                if monitor is not None:
                    record["growth_monitor"] = monitor
                record["growth_cost_total"] = dict(progress.get("growth_cost", {}))
            elif growth is not None:
                record["growth_monitor"] = growth.monitor(progress["optimizer_steps"], score,
                                                         validation_metrics["samples"], model.num_experts)
        if probe is not None:
            record["validation_probe"] = selection
        history.append(record)
        consider(selection, epoch + 1)
        persist(output / "last.pt")
        _export_metrics(output, history)
        if simulation:
            from .analysis.history import plot_losses

            plot_losses(history, output)
        log.record(record)
        _epoch_summary(log, record, epochs)
    return progress.get("best_checkpoint"), progress


def _stage_loaders(data, partitions, options, encoder, gatherer, *, simulation=False, raw_rows=None, profile=False):
    online_global = getattr(encoder, "kind", None) == GLOBAL_FEATURE
    if simulation or online_global:
        collator = (encoder.make_collator(raw_rows=raw_rows, profile=profile) if online_global
                    else _collator(data, gatherer, encoder.provenance, encoder))
        result = []
        workers = options["num_workers"]
        for index, partition in enumerate(partitions):
            dataset = MoEDatasetAdapter(*partition)
            size, seed = options["batch_size"], options["training_seed"] + index
            common = {"collate_fn": collator, "num_workers": workers, "pin_memory": options.get("pin_memory", False),
                      "persistent_workers": bool(workers), "generator": torch.Generator().manual_seed(seed)}
            if workers:
                common["prefetch_factor"] = options.get("prefetch_factor", 1)
            if simulation:
                sampler = SimulationEpochSampler(dataset, size, training=index == 0,
                                                 samples_per_epoch=options.get("samples_per_epoch", SAMPLES_PER_EPOCH))
                if index:
                    sampler.set_epoch(0)
                dataset.provenance["traversal"] = sampler.provenance
                result.append(DataLoader(dataset, batch_sampler=sampler, **common))
            elif dataset.streaming:
                sampler = ShardBatchSampler(dataset.shard_lengths, size, shuffle=index == 0, seed=seed)
                result.append(DataLoader(dataset, batch_sampler=sampler, **common))
            elif index == 0:
                result.append(DataLoader(dataset, batch_sampler=ObservationBatchSampler(dataset, size, seed), **common))
            else:
                result.append(DataLoader(dataset, batch_size=size, **common))
        return tuple(result)
    size, seed = options["batch_size"], options["training_seed"]
    train, validation = build_loaders(data, partitions, batch_size=size, num_workers=options["num_workers"],
                                      training_seed=seed, gatherer=gatherer, encoder_metadata=encoder.provenance,
                                      feature_provider=encoder if getattr(encoder, "kind", None) else None)
    if not train.dataset.streaming:
        train = DataLoader(train.dataset, batch_sampler=ObservationBatchSampler(train.dataset, size, seed),
                           collate_fn=train.collate_fn, num_workers=train.num_workers, generator=train.generator)
    return train, validation


STAGE_SOURCES = {"pretrain": ["TEM", "MeMo"], "finetune": ["FLUXNET", "Chamber"],
                 "continual": ["FLUXNET", "Chamber"]}
TRAINING_DEFAULTS = {
    "device": "auto", "cpu_threads": None, "training_seed": 42, "batch_size": 16, "num_workers": 0, "epochs": 1,
    "learning_rate": 0.001, "weight_decay": 0.0001, "optimizer": "adamw", "scheduler": "none",
    "scheduler_factor": 0.5, "scheduler_patience": 2, "mixed_precision": "fp32", "gradient_clip": 1.0,
    "patience": 0, "min_delta": 0.0, "loss": "mse", "huber_delta": 1.0, "task_weights": {},
    "source_weights": {}, "balance_weight": 0.0, "min_utilization": 0.05, "sign_weight": 0.0,
    "expert_weight": 0.0, "physical_response_weight": 0.0, "calibration_sources": [], "anchor_count": 32,
    "output_dir": "moe/runs", "temperature_schedule": {"kind": "fixed"}, "validation_weighting": "sample_equal",
    "validation_interval_steps": 0, "validation_probe_batches_per_product": 0, "checkpoint_interval_steps": 10000,
    "log_interval_steps": 0, "gradient_diagnostic_interval_steps": 1000, "task_gradient_cosine": False,
    "replay": {}, "distillation_weight": 0.0, "products": None,
    "growth": {"mode": "fixed"}, "candidate_training": True, "max_experts": 32,
    "candidate_steps": 100, "candidate_max_batches": None, "candidate_learning_rate": 0.0001,
    "training_probe_batches_per_product": 4, "growth_validation_probe_batches_per_product": 16,
    "historical_probe_batches_per_product": 4, "max_growth_evaluations": 4,
}
CONTINUAL_DEFAULTS = {
    "growth_validation_sources": ["FLUXNET", "Chamber"],
    "growth_validation_data": {},
}
DATA_DEFAULTS = {
    "simulation_dir": "data/methane_data/simulations", "observations_dir": "data/methane_data/observations",
    "embedding_mode": "online", "gather_mode": "history", "cache_path": None, "cache_paths": None,
    "baseline_manifest_dir": None, "cache_dtype": "float32", "observation_raw_cache": None,
    "cache_chunk_rows": 4096, "cache_export": {}, "split_seed": 42, "split_manifest_dir": DEFAULT_SPLIT_DIR,
    "simulation_manifest_dir": SIMULATION_DIRECTORY, "simulation_daily_start": "1979-01-01",
    "simulation_spatial_block_degrees": 5,
    "observation_split_mode": "temporal", "observation_short_sites": "train_only",
    "observation_date_range": ["1980-01-01", "2026-01-01"], "observation_site_ids": None,
    "observation_cohort": None, "adapters": {},
}
CACHE_OPTIONS = {"embedding_mode", "cache_path", "cache_paths", "baseline_manifest_dir", "cache_dtype", "cache_export"}
SIMULATION_OPTIONS = {"samples_per_epoch": SAMPLES_PER_EPOCH, "prefetch_factor": 1, "pin_memory": True}
RETIRED_SIMULATION_DATA = {"simulation_mode", "simulation_split_mode", "simulation_date_range",
                           "simulation_tile_mib", "samples_per_simulation_source"}


def _check_keys(mapping, allowed, section):
    if unknown := mapping.keys() - allowed:
        raise ValueError(f"Unsupported {section} options: {sorted(unknown)}")


def _data_options(base, overrides):
    _check_keys(overrides, DATA_DEFAULTS.keys() | {"simulation_require_nc_coverage"}, "data")
    adapters, updates = base["adapters"], overrides.get("adapters", {})
    _check_keys(updates, ADAPTERS.keys(), "data.adapters")
    return {**base, **overrides, "adapters": {
        key: {**adapters.get(key, {}), **updates.get(key, {})} for key in adapters.keys() | updates.keys()
    }}


def _check_cache_options(data):
    if data["embedding_mode"] not in {"online", "cached"} or data["gather_mode"] not in GATHER_MODES:
        raise ValueError("Invalid embedding_mode or gather_mode")
    if data["cache_dtype"] not in STORAGE_DTYPES or data["cache_chunk_rows"] < 1:
        raise ValueError("Expected cache_dtype float32/float16 and positive cache_chunk_rows")
    export = data["cache_export"]
    _check_keys(export, {"batch_size", "batch_sizes", "block_rows", "block_rows_by_product", "num_workers",
                         "prefetch_factor", "pin_memory", "location_year", "precision", "source_cache"}, "data.cache_export")
    if export.get("precision", "fp32") not in INFERENCE_DTYPES:
        raise ValueError("Cache inference precision must be fp32 or bf16")
    sizes = [export.get("batch_size", 1), export.get("block_rows", 1), export.get("prefetch_factor", 1),
             *export.get("batch_sizes", {}).values(), *export.get("block_rows_by_product", {}).values()]
    if min(sizes) < 1 or export.get("num_workers", 0) < 0:
        raise ValueError("Cache export requires positive block and batch sizes and nonnegative workers")
    if data["embedding_mode"] == "cached" and not (data["cache_path"] or data["cache_paths"]):
        raise ValueError("Cached mode requires data.cache_path or data.cache_paths")
    if data["cache_path"] and data["cache_paths"]:
        raise ValueError("Use one cache_path or cache_paths mapping")
    if data["cache_paths"] and (not isinstance(data["cache_paths"], dict) or not data["baseline_manifest_dir"]):
        raise ValueError("cache_paths requires a product mapping and baseline_manifest_dir")


def _settings(config, stage):
    _check_keys(config, {"encoder", "feature", "data", "moe", "training"}, "MoE")
    encoder = config.get("encoder", {})
    _check_keys(encoder, ENCODER_OPTIONS, "encoder")
    model = config.get("moe", {})
    _check_keys(model, signature(ContinualMethaneMoE).parameters.keys() - {"label_normalization"}, "moe")
    training = config.get("training", {})
    _check_keys(training, STAGE_SOURCES.keys() | {"common"}, "training")
    common = training.get("common", {})
    _check_keys(common, TRAINING_DEFAULTS.keys(), "training.common")
    for name in STAGE_SOURCES:
        extra = {"continual": CONTINUAL_DEFAULTS.keys(), "pretrain": SIMULATION_OPTIONS.keys(),
                 "finetune": {"label_normalization_manifest"}}[name]
        _check_keys(training.get(name, {}), TRAINING_DEFAULTS.keys() | {"data", "sources"} | extra, f"training.{name}")

    overrides = training.get(stage, {})
    base_data, stage_data = config.get("data", {}), overrides.get("data", {})
    if stage != "pretrain":
        base_data, stage_data = ({key: value for key, value in table.items() if key not in RETIRED_SIMULATION_DATA}
                                 for table in (base_data, stage_data))
    data = _data_options(_data_options(DATA_DEFAULTS, base_data), stage_data)
    _check_cache_options(data)
    options = {**TRAINING_DEFAULTS, "sources": STAGE_SOURCES[stage], **common, **overrides}
    options.pop("data", None)
    available_products = product_names(options["sources"], grid=stage == "pretrain")
    if options["products"] is not None:
        if (not isinstance(options["products"], list) or not options["products"]
                or set(options["products"]) - set(available_products)
                or len(options["products"]) != len(set(options["products"]))):
            raise ValueError("training products must be a nonempty subset of the stage sources")
    else:
        options["products"] = available_products
    for key in ("source_weights", "task_weights"):
        defaults = ({adapter["source"]: 1.0 for adapter in ADAPTERS.values()} if key == "source_weights"
                    else dict.fromkeys(TARGET_TYPES, 1.0))
        requested = common.get(key, {}) | overrides.get(key, {})
        _check_keys(requested, defaults.keys(), key)
        options[key] = defaults | requested
    options["calibration_sources"] = sorted(set(options["calibration_sources"]))
    if set(options["calibration_sources"]) - options["source_weights"].keys():
        raise ValueError("calibration_sources must name supported data sources")
    options["optimizer"] = options["optimizer"].lower()
    options["scheduler"] = options["scheduler"].lower()
    if options["optimizer"] not in {"adam", "adamw", "sgd"} or options["scheduler"] not in {"none", "plateau", "cosine"}:
        raise ValueError("Invalid optimizer or scheduler")
    for key in ("epochs", "batch_size", "checkpoint_interval_steps"):
        if not isinstance(options[key], int) or options[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("validation_interval_steps", "validation_probe_batches_per_product", "log_interval_steps",
                "gradient_diagnostic_interval_steps", "num_workers", "training_seed", "anchor_count", "patience"):
        if not isinstance(options[key], int) or options[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("max_experts", "candidate_steps", "training_probe_batches_per_product",
                "growth_validation_probe_batches_per_product", "historical_probe_batches_per_product",
                "max_growth_evaluations"):
        if not isinstance(options[key], int) or options[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if options["candidate_max_batches"] is not None and (
        not isinstance(options["candidate_max_batches"], int) or options["candidate_max_batches"] < options["candidate_steps"]
    ):
        raise ValueError("candidate_max_batches must allow at least candidate_steps batches")
    if not math.isfinite(options["candidate_learning_rate"]) or options["candidate_learning_rate"] <= 0:
        raise ValueError("candidate_learning_rate must be finite and positive")
    for key in ("distillation_weight", "physical_response_weight", "balance_weight", "sign_weight", "expert_weight",
                "gradient_clip", "min_delta"):
        if not math.isfinite(options[key]) or options[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if options["physical_response_weight"] and data["embedding_mode"] == "cached":
        raise ValueError("Physical response supervision requires data.embedding_mode: online")
    if options["validation_weighting"] not in {"sample_equal", "site_equal"} or (
        stage == "pretrain" and options["validation_weighting"] == "site_equal"
    ):
        raise ValueError("Validation weighting must be sample_equal, or site_equal for observation stages")
    schedule = options["temperature_schedule"]
    if schedule.get("kind") == "fixed":
        _check_keys(schedule, {"kind"}, "fixed temperature schedule")
    elif schedule.get("kind") == "linear":
        _check_keys(schedule, {"kind", "end", "steps"}, "linear temperature schedule")
        if not math.isfinite(schedule.get("end", 0.0)) or schedule.get("end", 0.0) <= 0 or not (
            isinstance(schedule.get("steps"), int) and schedule["steps"] > 0
        ):
            raise ValueError("Linear temperature requires a positive end temperature and optimizer step count")
    else:
        raise ValueError("temperature_schedule.kind must be fixed or linear")
    options["replay"] = {}
    for section in (common, overrides):
        _check_keys(section.get("replay", {}), {"simulation", "observation"}, "replay")
    for group, sources in (("simulation", STAGE_SOURCES["pretrain"]), ("observation", STAGE_SOURCES["finetune"])):
        pool = {"weight": 0.0, "sources": sources, "data": {}}
        for section in (common, overrides):
            entry = section.get("replay", {}).get(group, {})
            _check_keys(entry, pool.keys(), f"replay.{group}")
            _check_keys(entry.get("data", {}), CACHE_OPTIONS, f"replay.{group}.data")
            pool = {**pool, **entry, "data": {**pool["data"], **entry.get("data", {})}}
        if not math.isfinite(pool["weight"]) or pool["weight"] < 0:
            raise ValueError(f"Replay {group} weight must be finite and nonnegative")
        product_names(pool["sources"], grid=group == "simulation")
        options["replay"][group] = pool
    defaults = {key: parameter.default for key, parameter in signature(GrowthManager).parameters.items()
                if key != "max_experts"}
    requested_growth = common.get("growth", {}) | overrides.get("growth", {})
    _check_keys(requested_growth, defaults.keys() | {"mode"}, "growth")
    options["growth"] = {"mode": "fixed", **defaults, **requested_growth}
    if options["growth"]["mode"] not in {"fixed", "monitor", "evaluate"}:
        raise ValueError("growth.mode must be fixed, monitor, or evaluate")
    options["growth"]["monitor_only"] = options["growth"]["mode"] != "evaluate"
    if options["growth"]["mode"] == "evaluate" and options["candidate_training"]:
        required = ("min_relative_improvement", "min_effect_size", "complexity_penalty",
                    "max_historical_degradation", "min_improved_fraction")
        missing = [key for key in required if options["growth"][key] is None]
        if missing:
            raise ValueError(f"growth.mode: evaluate requires explicit thresholds: {', '.join(missing)}")
    if stage == "continual":
        options = {**CONTINUAL_DEFAULTS, **options}
        _check_keys(options["growth_validation_data"], CACHE_OPTIONS, "growth_validation_data")
        if not options["candidate_training"] and (
            options["distillation_weight"] or any(pool["weight"] for pool in options["replay"].values())
        ):
            raise ValueError("Continual replay and distillation require candidate_training")
    if stage == "pretrain":
        options = {**SIMULATION_OPTIONS, **options, "sample_equal_loss": True}
        if (set(options["products"]) != set(GRID_PRODUCTS) or data["baseline_manifest_dir"]
                or data["embedding_mode"] != "online" or data["cache_path"] or data["cache_paths"]):
            raise ValueError("Simulation pretraining requires the three products on the new manifest and online features")
        if (options["samples_per_epoch"] != SAMPLES_PER_EPOCH or options["prefetch_factor"] < 1
                or options["validation_interval_steps"] or options["validation_probe_batches_per_product"]):
            raise ValueError("Simulation pretraining uses 2,000,000 samples per epoch and full epoch-end Validation")
        if (options["loss"] != "mse"
                or any(weight != 1. for key in ("source_weights", "task_weights") for weight in options[key].values())
                or options["calibration_sources"] or options["distillation_weight"]
                or any(pool["weight"] for pool in options["replay"].values())
                or any(options[f"{key}_weight"] for key in ("balance", "sign", "expert", "physical_response"))):
            raise ValueError("Simulation pretraining requires sample-equal MSE without replay or added losses")
    return encoder, model, data, options


def _serialize_config(config):
    return json.loads(json.dumps(config, default=str, allow_nan=False))


def _without_cache_runtime(data):
    saved = {key: value for key, value in data.items() if key != "cache_export"}
    if saved.get("observation_raw_cache") is None:
        saved.pop("observation_raw_cache", None)
    if data.get("embedding_mode") == "cached" and data.get("cache_export", {}).get("precision") == "bf16":
        saved["cache_export"] = {"precision": "bf16"}
    return saved


def run_training(config, stage, checkpoint=None, resume=None, output_dir=None, *, prepare_data=False, build_cache=False,
                 from_scratch=False, simulation_panel=None, simulation_panel_epoch_size=None, stop_after_steps=None):
    """Fit one stage, inspect its frozen partitions, or resume an offline embedding build."""
    if stage not in STAGE_SOURCES:
        raise ValueError(f"Unknown MoE training stage: {stage}")
    if (checkpoint and resume) or (prepare_data and build_cache):
        raise ValueError("Choose one checkpoint source and one execution mode")
    fitting = not (prepare_data or build_cache)
    if from_scratch and (stage != "finetune" or not fitting or checkpoint or resume):
        raise ValueError("--from-scratch is only for an independent finetune training run")
    if stage == "finetune" and fitting and not (checkpoint or resume or from_scratch):
        raise ValueError("Finetune requires --checkpoint or --resume. Use --from-scratch for an independent observation experiment")
    encoder_options, model_options, data, options = _settings(config, stage)
    label_manifest = options.pop("label_normalization_manifest", None)
    simulation = stage == "pretrain"
    feature_options = config.get("feature")
    global_features = bool(feature_options and feature_options.get("kind") == GLOBAL_FEATURE)
    if simulation_panel is not None and (not simulation or not fitting or output_dir is None):
        raise ValueError("Bounded Simulation diagnostics require explicit real member ranks and an isolated output directory")
    if simulation_panel_epoch_size is not None and (simulation_panel is None or simulation_panel_epoch_size < 1):
        raise ValueError("Diagnostic epoch sizes require an explicit Simulation panel")
    if stop_after_steps is not None and (not fitting or output_dir is None or stop_after_steps < 1
                                         or (simulation and simulation_panel is None)):
        raise ValueError("Step limits require an isolated diagnostic output and bounded Simulation members")
    raw_cache = data["observation_raw_cache"]
    if raw_cache and (not global_features or simulation):
        raise ValueError("The Raw103D cache is available for global environmental Observation features")
    if build_cache and (simulation or (global_features and not raw_cache)):
        raise ValueError("Global features support --build-cache with data.observation_raw_cache on Observation stages")
    if global_features and data["embedding_mode"] != "online":
        raise ValueError("Global Physics features require online mode")
    if simulation and prepare_data:
        active = prepare_simulation(data, batch_size=options["batch_size"], publish_report=True)
        return {"manifest": active[0], **simulation_audit(active[1], options["batch_size"])}
    stage_data = config.get("training", {}).get(stage, {}).get("data", {})
    explicit_window = "gather_mode" in (config.get("data", {}) | stage_data)
    source_checkpoint = resume or checkpoint
    payload = load_checkpoint(source_checkpoint) if source_checkpoint else None
    if global_features and payload and not feature_options.get("rectangle_index"):
        index = payload["encoder_provenance"].get("feature_config", {}).get("rectangle_index")
        if index:
            feature_options = {**feature_options, "rectangle_index": index}
    prior_stages = {"pretrain": (), "finetune": ("pretrain", "finetune", "continual"),
                    "continual": ("finetune", "continual")}[stage]
    if resume:
        if payload["stage"] != stage:
            raise ValueError(f"Resume checkpoint must be from the {stage} stage")
    elif (payload and payload["stage"] not in prior_stages) or (stage == "continual" and not payload):
        raise ValueError(f"{stage} expects prior checkpoint stages {prior_stages}")
    if (stage == "finetune" and checkpoint and payload["stage"] != "pretrain" and not data["observation_cohort"]):
        raise ValueError("Fine-tuning from an observation checkpoint requires a new data.observation_cohort")
    past_settings = payload["effective_config"] if payload else None
    saved_normalization = past_settings.get("label_normalization") if payload else None
    statistics_only = saved_normalization and saved_normalization.get("mode") == "simulation_training_statistics_only"
    if label_manifest and not (from_scratch or (resume and statistics_only)):
        raise ValueError("A separate Simulation label scale is only available for Observation from-scratch training")
    if payload and not explicit_window:
        data["gather_mode"] = past_settings["data"]["gather_mode"]
    if payload and any(data[key] != past_settings["data"][key] for key in ("gather_mode", "simulation_daily_start")):
        raise ValueError("MoE checkpoint lineage must retain gather_mode and simulation_daily_start")
    if options["distillation_weight"] and payload is None:
        raise ValueError("Distillation requires the model checkpoint from before this stage")
    replay_pools = {name: pool for name, pool in options["replay"].items() if pool["weight"]}
    historical_validation = (options["growth_validation_sources"]
                             if stage == "continual" and options["growth"]["mode"] == "evaluate" else [])
    replay_sources = sorted(set(historical_validation) | {source for pool in replay_pools.values() for source in pool["sources"]})
    past_data = payload["progress"].get("data_provenance", {}) if payload else None
    data_stage = "continual" if stage == "finetune" and data["observation_cohort"] else stage
    active, split_history, _, intersections = stage_manifests(
        data, options["sources"], data_stage, past_data, resume=bool(resume), replay_sources=replay_sources,
    )
    if prepare_data:
        return audit_summary(active, intersections, options["batch_size"])
    if build_cache and global_features:
        return build_observation_raw(raw_cache, feature_options, active[0]["path"],
                                     batch_size=options["batch_size"], num_workers=options["num_workers"])
    panel = simulation_panel is not None
    if simulation:
        if global_features and not panel:
            coverage_dir, _ = require_rectangular_coverage(active[0], feature_options["environment_nc"])
            index = coverage_dir / "rectangle-index.npz"
            if index.is_file() and not feature_options.get("rectangle_index"):
                feature_options = {**feature_options, "rectangle_index": str(index)}
        verify_simulation_members(active)
        train_samples = (sum(map(len, simulation_panel["train"].values())) if panel else
                         active[1]["ratios"]["train"]["total"])
        options["samples_per_epoch"] = simulation_panel_epoch_size or SAMPLES_PER_EPOCH
        options["epochs"] = math.ceil(train_samples / options["samples_per_epoch"])

    device, amp_dtype = _device_and_amp(options)
    if options["cpu_threads"] is not None:
        torch.set_num_threads(options["cpu_threads"])
    seed_everything(options["training_seed"])
    expected_provenance = payload["encoder_provenance"] if payload else None
    encoder = (load_feature_provider(feature_options, encoder_options, expected_provenance)
               if "feature" in config else load_environmental_encoder(encoder_options, expected_provenance)).to(device)
    if (encoder.recurrent or getattr(encoder, "kind", None) == "raw") and not explicit_window and not payload:
        data["gather_mode"] = "history_and_query_window"
    if getattr(encoder, "kind", None) == "custom" and data["embedding_mode"] != "cached":
        raise ValueError("A custom feature provider requires cached input")
    if (encoder.recurrent or getattr(encoder, "kind", None) == "raw") != (
        data["gather_mode"] == "history_and_query_window"
    ):
        raise ValueError("The recurrent JEPA requires data.gather_mode: history_and_query_window; "
                         "legacy JEPA requires history or query_window")
    if payload:
        restore_encoder(encoder, payload)
    if build_cache:
        if not data["cache_path"]:
            raise ValueError("Building embeddings requires data.cache_path")
        return build_embedding_cache(data, loader_partitions([active], options["products"]),
                                     encoder, device, options["batch_size"])

    label_reference = None
    if label_manifest or statistics_only:
        expected = saved_normalization["training_manifest"] if statistics_only else None
        label_reference = read_simulation(Path(label_manifest or expected["path"]), expected, check_members=False)
    if payload:
        model = restore_model(payload).to(device)
        if saved_normalization is None:
            raise ValueError("Prior checkpoint lacks its Training label normalization")
        for key, value in model_options.items():
            if key != "routing_temperature" and _serialize_config(value) != model.config[key]:
                raise ValueError(f"MoE checkpoint topology or behavior conflicts with moe.{key}")
        normalization_source = saved_normalization["training_manifest"]
        known_refs = [active[0], *(ref for ref, _ in split_history)]
        if label_reference:
            known_refs.append(label_reference[0])
            if training_label_statistics(label_reference) != saved_normalization["tasks"]:
                raise ValueError("Simulation Training label statistics differ from the checkpoint")
        if (normalization_source not in known_refs
                or model.label_normalization.statistics != saved_normalization["tasks"]):
            raise ValueError("Prior checkpoint label normalization does not match its frozen Training lineage")
    else:
        model_options = {"latent_dim": encoder.latent_dim, **model_options}
        statistics = (training_label_statistics(label_reference) if label_reference else
                      training_label_statistics(active, options["products"]))
        model = ContinualMethaneMoE(**model_options, label_normalization=statistics).to(device)
        normalization_source = (label_reference or active)[0]
    if model.latent_dim != encoder.latent_dim:
        raise ValueError("MoE and encoder latent dimensions differ")
    if resume and bool(payload["teacher"]) != bool(options["distillation_weight"]):
        raise ValueError("Resume must preserve the saved stage teacher and distillation configuration")
    teacher = _teacher_snapshot(model, payload["teacher"] if resume else None) if options["distillation_weight"] else None
    if not resume:
        configured_temperature = model_options.get("routing_temperature", float(model.router.temperature))
        model.config["routing_temperature"] = configured_temperature
        model.router.set_temperature(configured_temperature)
    elif "routing_temperature" in model_options and model_options["routing_temperature"] != model.config["routing_temperature"]:
        raise ValueError("Resume requires the saved moe.routing_temperature")

    data_by_pool = {name: {**data, **pool["data"]} for name, pool in replay_pools.items()}
    if options["growth"]["mode"] == "evaluate" and split_history:
        data_by_pool["growth_validation"] = {**data, **options.get("growth_validation_data", {})}
    for settings in data_by_pool.values():
        _check_cache_options(settings)
    all_data = [data, *data_by_pool.values()]
    gatherer = (encoder.make_gatherer()
                if not global_features and any(item["embedding_mode"] == "online" for item in all_data) else None)
    configured_output = config.get("training", {}).get(stage, {}).get("output_dir")
    if configured_output:
        default_output = Path(configured_output)
        if from_scratch:
            default_output = default_output.with_name(default_output.name + "-from-scratch")
    else:
        default_output = Path(options["output_dir"]) / ("finetune_from_scratch" if from_scratch else stage)
    output = Path(output_dir or (Path(resume).parent if resume else default_output))
    if resume:
        lineage = past_settings.get("lineage")
        if not lineage:
            raise ValueError("Resume requires the saved MoE model and normalization lineage")
    elif checkpoint:
        lineage = {"kind": "inherited", "parent": {"path": str(Path(checkpoint).resolve()),
                                                    "sha256": sha256(Path(checkpoint).read_bytes()).hexdigest(),
                                                    "stage": payload["stage"]}}
    else:
        lineage = {"kind": "observation_from_scratch" if from_scratch else "simulation_from_scratch"}
    replay_config = {name: pool | {"data": _without_cache_runtime(
                        {key: data_by_pool[name][key] for key in sorted(CACHE_OPTIONS)})}
                     if name in data_by_pool else pool for name, pool in options["replay"].items()}
    raw_rows, raw_info = load_observation_raw(raw_cache, feature_options) if raw_cache else (None, None)
    label_record = saved_normalization if payload else {"tasks": model.label_normalization.statistics,
                                                        "training_manifest": normalization_source,
                                                        "products": options["products"]}
    if label_reference and not payload:
        label_record.update(mode="simulation_training_statistics_only", products=list(label_reference[1]["products"]))
    effective = _serialize_config({
        "stage": stage,
        "lineage": lineage,
        "source_checkpoint": past_settings["source_checkpoint"] if resume else str(Path(checkpoint).resolve()) if checkpoint else None,
        "encoder": {**encoder.provenance, "frozen": True},
        **({"feature": {**encoder.provenance, "frozen": True}} if "feature" in config else {}),
        "moe": {**model.config, "routing_type": "dense"},
        "data": _without_cache_runtime(data),
        "training": {**options, "device": str(device), "output_dir": str(output.resolve()), "replay": replay_config,
                     "mixed_precision": str(amp_dtype).removeprefix("torch.") if amp_dtype is not None else "fp32",
                     "enabled_constraints": {key: bool(options[f"{key}_weight"])
                                             for key in ("balance", "sign", "expert", "physical_response")},
                     "calibration_trainable": bool(options["calibration_sources"]) and stage != "continual"},
        "label_normalization": label_record,
        **({"observation_raw_cache": {key: value for key, value in raw_info.items() if key != "read_seconds"}}
           if raw_info else {}),
        "best_validation": {"metric": "weighted_normalized_mse", "weighting": options["validation_weighting"],
                            "batches_per_product": (options["validation_probe_batches_per_product"]
                                                    if options["growth"]["mode"] == "fixed" else 0)},
        **({"simulation_scope": "mapped_diagnostic_panel" if panel else "full_pool"} if simulation else {}),
    })
    runtime_keys = {"output_dir", "log_interval_steps", "checkpoint_interval_steps"}
    resume_training = {key: value for key, value in effective["training"].items() if key not in runtime_keys}
    saved_training = {key: value for key, value in past_settings["training"].items() if key not in runtime_keys} if resume else {}
    if resume and "growth" in saved_training:
        saved_training["growth"] = {"proposal_screening": True, "parent_selection": "nearest",
                                    "hard_sample_training": False, "independent_child_signature": False,
                                    "require_live_improvement": False,
                                    **saved_training["growth"]}
    if resume and "shared_enabled" not in past_settings["moe"]:
        past_settings = {**past_settings, "moe": {**past_settings["moe"], "shared_enabled": True}}
    if resume and not simulation:
        past_data_config = {key: value for key, value in past_settings["data"].items() if key not in RETIRED_SIMULATION_DATA}
        past_data_config.setdefault("simulation_manifest_dir", effective["data"]["simulation_manifest_dir"])
        past_settings = {**past_settings, "data": past_data_config}
    comparable = effective | {"training": resume_training}
    if resume and raw_info and "observation_raw_cache" not in past_settings:
        # A verified FP32 cache is interchangeable with the original online extractor.
        comparable.pop("observation_raw_cache")
        comparable["data"] = {key: value for key, value in effective["data"].items() if key != "observation_raw_cache"}
    if resume and comparable != (past_settings | {"training": saved_training}):
        changed = [key for key in effective if key != "training" and effective[key] != past_settings.get(key)]
        changed.extend(f"training.{key}" for key, value in effective["training"].items()
                       if key not in runtime_keys and value != past_settings["training"].get(key))
        raise ValueError(f"Resume requires the saved effective configuration; changed: {', '.join(changed)}")
    history = list(payload["progress"].get("history", [])) if resume else []
    criterion = _make_criterion(options, model, device, payload["criterion"] if payload else None)
    opened = []

    def make_loaders(settings, partitions, *, coverage_epoch=False):
        pair = _stage_loaders(settings, partitions, options, encoder, gatherer, simulation=coverage_epoch, raw_rows=raw_rows)
        opened.extend(pair)
        return pair

    log = TrainingLog(output)
    try:
        loaders = make_loaders(data, loader_partitions([active], options["products"], simulation_panel=simulation_panel),
                               coverage_epoch=simulation)
        replay = {}
        provenance = {"active_manifest": active[0], "historical_manifests": [ref for ref, _ in split_history],
                      "intersections": intersections, "train": loaders[0].dataset.provenance,
                      "validation": loaders[1].dataset.provenance}
        for name, pool in replay_pools.items():
            partitions = loader_partitions(split_history, product_names(pool["sources"]))
            replay[name] = make_loaders(data_by_pool[name], partitions)[0]
            provenance.setdefault("replay_train", {})[name] = replay[name].dataset.provenance
        held_out = None
        historical_panels = {}
        if "growth_validation" in data_by_pool:
            for index, snapshot in enumerate(split_history):
                if snapshot[1].get("version") == SIMULATION_VERSION:
                    verify_simulation_members(snapshot, roles=("validation",))
                key = f"{index}:{snapshot[0]['id']}:{snapshot[0]['sha256']}"
                panel = make_loaders(data_by_pool["growth_validation"], loader_partitions([snapshot]))[1]
                historical_panels[key] = panel
            held_out = (next(iter(historical_panels.values())) if len(historical_panels) == 1 else
                        make_loaders(data_by_pool["growth_validation"], loader_partitions(split_history))[1])
            provenance["growth_validation"] = held_out.dataset.provenance
            provenance["growth_validation_stages"] = {
                key: loader.dataset.provenance for key, loader in historical_panels.items()}
        if resume and provenance != past_data:
            raise ValueError("Training data provenance changed since the checkpoint was saved")
        baseline_manifest = active[1].get("version") == "baseline-temporal-v1"
        data_mode = ("baseline_temporal_v1" if baseline_manifest else
                     SIMULATION_VERSION if simulation else "observation")
        expected_streaming = simulation
        with directory_lock(output, ".training.lock"):
            check_run_directory(output, resume)
            for role, loader in zip(("train", "validation"), loaders):
                identity = loader.dataset.provenance
                counts = [product["valid_labels"] for product in identity["products"].values()]
                if (identity["split"] != role or len(loader.dataset) != sum(counts)
                        or identity["manifests"] != [active[0]]
                        or identity["data_modes"] != {active[0]["sha256"]: data_mode}
                        or loader.dataset.streaming != expected_streaming):
                    raise ValueError(f"MoE {role} loader does not match the frozen manifest members, role, or mode")
                if stage != "continual" and (not counts or not all(counts)):
                    raise ValueError(f"Every active product requires valid labels in the {role} partition")
            temporary = output / ".effective_config.json.tmp"
            temporary.write_text(json.dumps(effective, indent=2) + "\n", encoding="utf-8")
            temporary.replace(output / "effective_config.json")
            log.record({"event": "startup", "effective_config": effective, "data_provenance": provenance,
                        "resume": str(resume) if resume else None,
                        **({"observation_raw_cache_read_seconds": raw_info["read_seconds"]} if raw_info else {})})
            log.summary(f"MoE {stage} | {options['epochs']} epochs | {lineage['kind']} | {device} "
                        f"{effective['training']['mixed_precision']} | {output.resolve()}")
            log.summary(f"Model {json.dumps(effective['moe'], sort_keys=True)}")
            log.summary(f"{data_mode.title()} manifest {active[0]['path']} | SHA-256 {active[0]['sha256']} | "
                        f"train {len(loaders[0].dataset):,} val {len(loaders[1].dataset):,}")
            log.summary(f"Encoder weights {encoder.provenance['weights_sha256']} | "
                        f"normalization Training manifest {normalization_source['sha256']}")
            if options["growth"]["mode"] != "fixed" and not simulation:
                from .growth_run import fit_with_growth

                return fit_with_growth(model, encoder, criterion, loaders, replay, held_out, effective, options,
                                       stage, payload if resume else None, teacher, device, amp_dtype,
                                       output, history, provenance, log, historical_panels=historical_panels,
                                       stop_after_steps=stop_after_steps)
            best, _ = _fit(model, encoder, criterion, loaders, replay, effective, options, stage,
                           payload if resume else None, teacher, device, amp_dtype, output, history, provenance, log,
                           stop_after_steps=stop_after_steps)
            return {"checkpoint": str(output / "last.pt"), "best_checkpoint": best, "history": history}
    except Exception as error:
        log.failure(f"MoE failed in {output}: {error}")
        raise
    finally:
        log.clear()
        for loader in opened:
            loader.dataset.close()
        for collator in {id(loader.collate_fn): loader.collate_fn for loader in opened}.values():
            cache = getattr(collator, "cache", None)
            if cache is not None:
                cache.close()
            if global_features:
                collator.close()
        if gatherer is not None:
            for source in gatherer.sources.values():
                source.close()
