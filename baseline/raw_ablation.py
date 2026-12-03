"""Fit a label-free autoencoder and regress methane from existing raw caches."""

from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from encoding.model import weights_fingerprint
from encoding.specs import QuerySpec
from encoding.training import TrainingLog, _save_checkpoint, check_run_directory, directory_lock, seed_everything
from encoding.validation import LatentMetrics
from moe.cache import EmbeddingCache, INFERENCE_DTYPES, _write_json
from moe.data import DATA_QUERY_VERSION, SPLITS
from moe.encoder import preprocessing_fingerprint
from moe.model import ContinualMethaneMoE

from . import features
from .manifests import load_manifest
from .physics import (PHYSICS_DIM, PHYSICS_TARGETS, load_or_build_physics, masked_physics_errors,
                      mean_physics_error, physics_normalization, query_from_raw_key)


PHYSICS_AUTOENCODERS = ("physics_autoencoder", "raw_plus_physics_autoencoder")
RAW_AUTOENCODERS = ("raw_autoencoder", "raw_plus_autoencoder", *PHYSICS_AUTOENCODERS)
RAW_ABLATIONS = (*RAW_AUTOENCODERS, "raw_plus_physics", "raw_deep_mlp", "parameter_matched_mlp")
RAW_DIM = 103
EMBEDDING_DIM = 64
RECONSTRUCTION_FORMAT = "methane-raw-autoencoder-v1"
PHYSICS_RECONSTRUCTION_FORMAT = "methane-physics-autoencoder-v1"
LEGACY_RAW_CACHE_VERSION = "4e0675fe15500fda3f40216a2939fb18f831983a2a707e788944ecd55e34e0fe"
LEGACY_RAW_REGISTRY_SHA256 = "f6715c72f11d404fa481465071a23ad5cc85e6fd9a8889970529d560fa0c17f3"
RECONSTRUCTION_GROUPS = {
    "daily": slice(0, 30), "static_continuous": slice(30, 37), "categorical": slice(37, 90),
    "annual": slice(90, 94), "metadata": slice(94, 103),
}


def raw_encoder():
    return nn.Sequential(nn.Linear(RAW_DIM, 128), nn.GELU(), nn.Linear(128, EMBEDDING_DIM))


def parameter_matched_mlp(moe_options, input_dim=RAW_DIM):
    """Match a dense model's trainable count to the configured initial MoE."""
    with torch.random.fork_rng(devices=[]):
        reference = ContinualMethaneMoE(latent_dim=input_dim, **moe_options)
    target = sum(parameter.numel() for parameter in reference.parameters())

    def count(width):
        # input -> width -> width -> 32 -> 1, including every bias.
        return width * width + (input_dim + 34) * width + 65

    estimate = (math.sqrt((input_dim + 34) ** 2 + 4 * max(target - 65, 0)) - (input_dim + 34)) / 2
    choices = (max(1, math.floor(estimate)), max(1, math.ceil(estimate)))
    width = min(choices, key=lambda value: abs(count(value) - target))
    model = nn.Sequential(nn.Linear(input_dim, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                          nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1), nn.Flatten(0))
    matched = sum(parameter.numel() for parameter in model.parameters())
    return model, {"reference_moe": moe_options, "reference_trainable_parameters": target,
                   "hidden_dims": [width, width, 32], "trainable_parameters": matched,
                   "relative_parameter_difference": (matched - target) / target}


class RawAutoencoder(nn.Module):
    def __init__(self, *, physics=False):
        super().__init__()
        self.encoder = raw_encoder()
        self.decoder = nn.Sequential(nn.Linear(EMBEDDING_DIM, 128), nn.GELU(), nn.Linear(128, RAW_DIM))
        self.physics_head = nn.Linear(EMBEDDING_DIM, PHYSICS_DIM) if physics else None

    def forward(self, inputs):
        latent = self.encoder(inputs)
        return self.decoder(latent), latent


def group_mse(predictions, inputs):
    squared = (predictions - inputs).square()
    return torch.stack([squared[:, columns].mean() for columns in RECONSTRUCTION_GROUPS.values()])


def open_raw_cache(config, manifest, product, registry, sampling):
    """Match the original raw extractor and cache identity without touching its source files."""
    raw = features.RawDrivers(registry, sampling)
    identity = {"experiment": "raw", "product": product, "manifest_sha256": manifest["content_sha256"],
                "role_members": dict.fromkeys(SPLITS), "grid": DATA_QUERY_VERSION, "scope": "formal",
                "feature_definition": {"kind": features.RAW_VERSION, "columns": list(raw.names)}}
    model = {"latent_dim": RAW_DIM}
    version = preprocessing_fingerprint(registry.to_dict(), model)
    # The original feature fingerprint includes the extractor module and the configured scales.
    version = sha256(version.encode() + Path(features.__file__).read_bytes()).hexdigest()
    options = config["cache"]
    expected = {"feature_identity": identity, "latent_dim": RAW_DIM, "model_config": model, "sampling": sampling,
                "weights_sha256": None, "preprocessing_version": version, "storage_dtype": options["cache_dtype"],
                "encoding_dtype": INFERENCE_DTYPES[options["cache_export"]["precision"]]}
    directory = Path(config["cache_dir"]) / "raw" / product
    matches = []
    for path in directory.glob("*/metadata.json"):
        stored = json.loads(path.read_text())
        same_definition = all(stored.get(key) == value for key, value in expected.items()
                              if key != "preprocessing_version")
        original_registry = sha256(json.dumps(registry.to_dict(), sort_keys=True).encode()).hexdigest()
        version = stored.get("preprocessing_version")
        version_matches = version == expected["preprocessing_version"] or (
            version == LEGACY_RAW_CACHE_VERSION and original_registry == LEGACY_RAW_REGISTRY_SHA256)
        if same_definition and version_matches:
            matches.append((path.parent, stored))
    if len(matches) != 1:
        raise ValueError(f"Expected one matching existing Raw Feature Cache in {directory}, found {len(matches)}")
    path, stored = matches[0]
    return EmbeddingCache({**options, "cache_path": str(path), "gather_mode": features.GATHER_MODE,
                           "feature_identity": identity}, stored)


def reconstruction_directory(config, product, seed, *, physics=False):
    experiment = "physics_autoencoder" if physics else "raw_autoencoder"
    return Path(config["output_dir"]) / experiment / product / "reconstruction" / f"seed-{seed}"


def load_raw_encoder(config, product, seed, cache_identity, *, physics=False):
    path = reconstruction_directory(config, product, seed, physics=physics) / "best.pt"
    if not path.is_file():
        command = "pretrain-raw --physics" if physics else "pretrain-raw --no-physics"
        raise FileNotFoundError(f"Autoencoder best checkpoint is missing: {path}. Run {command} first.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity, selection = saved["identity"], saved["selected_best"]
    checkpoint_format = PHYSICS_RECONSTRUCTION_FORMAT if physics else RECONSTRUCTION_FORMAT
    if ((identity["format"], identity["product"], identity["training_seed"], identity["raw_cache_sha256"])
            != (checkpoint_format, product, seed, cache_identity)
            or weights_fingerprint(saved["encoder"]) != selection["weights_sha256"]):
        raise ValueError("Reconstruction checkpoint does not match the requested product, raw cache, or seed")
    encoder = raw_encoder()
    encoder.load_state_dict(saved["encoder"])
    return encoder.requires_grad_(False).eval(), selection


def _observation_samples(product, split):
    return [{"product": product, "query": QuerySpec(*row["query"])} for row in split["members"]]


def _observation_features(cache, samples):
    vectors = cache.read(samples)
    if any(vector is None for vector in vectors):
        raise ValueError("An observation manifest member has an absent raw feature")
    return torch.stack(vectors)


def _raw_shard_batches(cache, year, count, batch_size, *, include_keys=False):
    connection = cache._connection(year)
    if connection is None:
        raise FileNotFoundError(f"Missing raw feature shard for {year} in {cache.path}")
    committed = connection.execute("SELECT identity, keys, absent FROM shard_state WHERE year = ?", (year,)).fetchone()
    if committed != (cache.identity, count, 0):
        raise ValueError(f"Raw feature shard {year} differs from its frozen simulation membership")
    columns = "query, latent" if include_keys else "latent"
    with closing(connection.execute(f"SELECT {columns} FROM embeddings ORDER BY query")) as rows:
        while batch := rows.fetchmany(batch_size):
            vectors = np.frombuffer(b"".join(row[-1] for row in batch), dtype=cache.dtype)
            keys = [row[0] for row in batch] if include_keys else None
            yield keys, torch.from_numpy(vectors.reshape(len(batch), RAW_DIM).astype(np.float32))


def _reconstruction_batches(cache, split, observations, batch_size, rng, physics=None, normalization=None):
    if observations is not None:
        if rng is not None:
            indices = rng.permutation(len(observations[0]))
            observations = tuple(array[indices] for array in observations)
        yield from zip(*(array.split(batch_size) for array in observations))
        return

    # Simulation roles occupy disjoint years. A raw shard contains one row per native query.
    years = [(int(year), count) for year, count in split["by_year"].items() if count]
    if rng is not None:
        rng.shuffle(years)
    for year, count in years:
        for keys, vectors in _raw_shard_batches(cache, year, count, batch_size, include_keys=physics is not None):
            yield (vectors, *physics.read(keys, normalization)) if physics is not None else (vectors,)


def cached_physics(config, product, role, split, cache, registry, sampling):
    options = config["cache"]["cache_export"]
    batch_size = options.get("batch_sizes", {}).get(product, options.get("batch_size", 256))

    def rows():
        if "members" in split:
            samples = _observation_samples(product, split)
            samples.sort(key=lambda row: (row["query"].lat, row["query"].lon, row["query"].delta_lat,
                                          row["query"].delta_lon, row["query"].start_time))
            for start in range(0, len(samples), batch_size):
                batch = samples[start:start + batch_size]
                keys = [key for _, key in cache.keys(batch)]
                yield keys, [row["query"] for row in batch], _observation_features(cache, batch)
        else:
            for year, count in split["by_year"].items():
                if count:
                    for keys, inputs in _raw_shard_batches(cache, int(year), count, batch_size, include_keys=True):
                        yield keys, [query_from_raw_key(key) for key in keys], inputs

    return load_or_build_physics(config, product, role, cache, split["stats"]["valid_labels"], rows, registry, sampling)


def audit_raw_physics(config, product, roles):
    manifest = load_manifest(config["manifest_dir"], product, verify_sources=False)
    splits = manifest["products"][product]["splits"]
    registry, sampling, _ = features.environment_config(config["environment_config"])
    with closing(open_raw_cache(config, manifest, product, registry, sampling)) as cache:
        return {role: cached_physics(config, product, role, splits[role], cache, registry, sampling).audit for role in roles}


def _encoder_gradient_norm(loss, encoder_parameters):
    gradients = torch.autograd.grad(loss, encoder_parameters, retain_graph=True)
    return torch.linalg.vector_norm(torch.stack([gradient.norm() for gradient in gradients])).item()


def _reconstruction_epoch(model, batches, device, count, optimizer=None, latents=None, *, gradient_log=None,
                          gradient_every=20):
    started = perf_counter()
    seen = 0
    totals = torch.zeros(len(RECONSTRUCTION_GROUPS), dtype=torch.float64, device=device)
    use_physics = model.physics_head is not None
    if use_physics:
        physics_totals = torch.zeros(PHYSICS_DIM, dtype=torch.float64, device=device)
        physics_counts = torch.zeros(PHYSICS_DIM, dtype=torch.long, device=device)
        batches_without_physics = 0
        encoder_parameters = tuple(model.encoder.parameters())
    model.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for step, (inputs, *physics_batch) in enumerate(batches, 1):
            inputs = inputs.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            predicted, latent = model(inputs)
            mse = group_mse(predicted, inputs)
            reconstruction = objective = mse.mean()
            if use_physics:
                targets, valid = physics_batch
                physics_loss = None
                if valid.any():
                    sums, counts = masked_physics_errors(model.physics_head(latent), targets.to(device), valid.to(device))
                    physics_loss = mean_physics_error(sums, counts)
                    objective = .5 * reconstruction + .5 * physics_loss
                    physics_totals += sums.detach().double()
                    physics_counts += counts
                else:
                    batches_without_physics += 1
                if gradient_log is not None and (step == 1 or step % gradient_every == 0):
                    reconstruction_norm = _encoder_gradient_norm(reconstruction, encoder_parameters)
                    physics_norm = None if physics_loss is None else _encoder_gradient_norm(physics_loss, encoder_parameters)
                    gradient_log({"batch": step, "reconstruction_gradient_norm": reconstruction_norm,
                                  "physics_gradient_norm": physics_norm})
            if optimizer is not None:
                objective.backward()
                optimizer.step()
            totals += mse.detach().double() * len(inputs)
            seen += len(inputs)
            if latents is not None:
                latents.update_embeddings(latent)
    if not seen or seen != count or not torch.isfinite(totals).all():
        raise ValueError("Reconstruction requires finite errors for every member of the frozen split")
    means = (totals / seen).tolist()
    reconstruction = sum(means) / len(means)
    result = {"samples": seen, "loss": reconstruction, "group_mse": dict(zip(RECONSTRUCTION_GROUPS, means)),
              "seconds": perf_counter() - started}
    if use_physics:
        if not torch.isfinite(physics_totals).all():
            raise ValueError("Physics requires finite errors for each valid target")
        physics = mean_physics_error(physics_totals, physics_counts).item() if physics_counts.any() else None
        weighted = reconstruction if physics is None else .5 * reconstruction + .5 * physics
        result.update(loss=weighted, weighted_loss=weighted, reconstruction_loss=reconstruction, physics_loss=physics,
                      physics_valid_counts=dict(zip(PHYSICS_TARGETS, physics_counts.tolist())),
                      batches_without_physics=batches_without_physics)
    return result


def fit_raw_autoencoder(config, product, *, training_seed=None, device=None, epochs=None, resume=False, physics=None):
    overrides = config.get("product_overrides", {}).get("frozen", {}).get(product, {})
    options = {**config["training"], **config["frozen"], **overrides, **config.get("raw_reconstruction", {})}
    seed = options["training_seed"] if training_seed is None else training_seed
    epochs = options["max_epochs"] if epochs is None else epochs
    patience = options["early_stopping_patience"]
    physics_options = config.get("raw_physics", {})
    physics = physics_options.get("enabled", False) if physics is None else physics
    gradient_every = physics_options.get("gradient_every_batches", 20)
    if epochs < 1 or patience < 0:
        raise ValueError("Invalid raw reconstruction training budget")
    if physics and (type(gradient_every) is not int or gradient_every < 1):
        raise ValueError("Physics gradient logging interval must be a positive batch count")
    device = torch.device(device or options["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the baseline process")
    torch.set_num_threads(options.get("cpu_threads", 2))
    seed_everything(seed)
    manifest = load_manifest(config["manifest_dir"], product, verify_sources=False)
    splits = manifest["products"][product]["splits"]
    fits = {role: splits[role] for role in ("train", "validation")}
    if "members" not in fits["train"]:
        years = [set(split["years"]) for split in splits.values()]
        if len(set.union(*years)) != sum(map(len, years)):
            raise ValueError("Raw simulation reconstruction requires disjoint split years")
    counts = {role: split["stats"]["valid_labels"] for role, split in fits.items()}
    registry, sampling, _ = features.environment_config(config["environment_config"])
    model = RawAutoencoder(physics=physics).to(device)
    lr, decay = options["learning_rate"], options.get("weight_decay", .01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    sizes = {role: options[f"{prefix}_batch_size"] for role, prefix in (("train", "training"), ("validation", "validation"))}
    destination = reconstruction_directory(config, product, seed, physics=physics)
    with directory_lock(destination, ".train.lock"), closing(open_raw_cache(config, manifest, product, registry, sampling)) as cache:
        last = destination / "last.pt"
        check_run_directory(destination, last if resume else None)
        identity = {"format": PHYSICS_RECONSTRUCTION_FORMAT if physics else RECONSTRUCTION_FORMAT,
                    "product": product, "training_seed": seed,
                    "raw_cache_sha256": cache.identity, "manifest_sha256": manifest["content_sha256"], "counts": counts,
                    "normalization": "fixed_raw_cache_scales", "device": str(device), "precision": "fp32",
                    "batch_sizes": sizes, "learning_rate": lr, "weight_decay": decay, "early_stopping_patience": patience}
        load_started = perf_counter()
        physics_data, normalization = {}, None
        if physics:
            physics_data = {role: cached_physics(config, product, role, split, cache, registry, sampling)
                            for role, split in fits.items()}
            normalization = physics_normalization(physics_data["train"])
            identity["physics"] = {"definition": physics_data["train"].audit["definition"], "normalization": normalization,
                                   "feature_sha256": {role: data.audit["content_sha256"] for role, data in physics_data.items()},
                                   "loss_weights": {"reconstruction": .5, "physics": .5},
                                   "gradient_every_batches": gradient_every}
        completed, selected, best_model = 0, None, None
        train_seconds = validation_seconds = 0.0
        if resume:
            saved = torch.load(last, map_location="cpu", weights_only=True)
            if saved["identity"] != identity:
                raise ValueError("Resume requires the same raw cache, product, and reconstruction settings")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            completed, selected, best_model = saved["epoch"], saved["selected_best"], saved["best_model"]
            train_seconds, validation_seconds = saved["training_seconds"], saved["validation_seconds"]
        log = TrainingLog(destination)
        parameters = sum(p.numel() for p in model.parameters())
        log.record({"event": "configuration", "identity": identity, "max_epochs": epochs, "parameters": parameters})
        for role, data in physics_data.items():
            log.record({"event": "physics_audit", "role": role, **data.audit})
        log.summary(f"{'Physics' if physics else 'Raw'} reconstruction {product} seed={seed} device={device} fp32 "
                    f"train={counts['train']:,} validation={counts['validation']:,}")
        observed = {}
        for role, split in fits.items():
            if "members" in split:
                samples = _observation_samples(product, split)
                vectors = _observation_features(cache, samples)
                observed[role] = (vectors,)
                if physics:
                    keys = [key for _, key in cache.keys(samples)]
                    observed[role] = (vectors, *physics_data[role].read(keys, normalization))
        load_seconds = perf_counter() - load_started

        def run_phase(role, *, rng=None, optimizer=None, latents=None, gradient_log=None):
            batches = _reconstruction_batches(cache, fits[role], observed.get(role), sizes[role], rng,
                                              physics_data.get(role), normalization)
            return _reconstruction_epoch(model, batches, device, counts[role], optimizer, latents,
                                         gradient_log=gradient_log, gradient_every=gradient_every)

        for epoch in range(completed + 1, epochs + 1):
            if patience and selected is not None and completed - selected["epoch"] >= patience:
                break
            def log_gradients(norms):
                log.record({"event": "encoder_gradients", "epoch": epoch, **norms})

            train = run_phase("train", rng=np.random.default_rng(seed + epoch), optimizer=optimizer,
                              gradient_log=log_gradients if physics else None)
            validation = run_phase("validation")
            train_seconds += train["seconds"]
            validation_seconds += validation["seconds"]
            if selected is None or validation["loss"] < selected["validation_loss"]:
                selected = {"epoch": epoch, "validation_loss": validation["loss"],
                            "weights_sha256": weights_fingerprint(model.encoder.state_dict())}
                best_model = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            completed = epoch
            _save_checkpoint(last, {"identity": identity, "epoch": epoch, "selected_best": selected,
                                    "best_model": best_model, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                    "training_seconds": train_seconds, "validation_seconds": validation_seconds})
            log.record({"event": "epoch", "epoch": epoch, "train": train, "validation": validation, "selected_best": selected})
            log.summary(f"Epoch {epoch}/{epochs} train_mse={train['loss']:.6f} val_mse={validation['loss']:.6f} "
                        f"best_epoch={selected['epoch']} train={train['seconds']:.2f}s val={validation['seconds']:.2f}s")

        model.load_state_dict(best_model)
        latents = LatentMetrics(())
        validation = run_phase("validation", latents=latents)
        report = {"identity": identity, "selected_best": selected, "epochs_completed": completed, "parameters": parameters,
                  "feature_load_seconds": load_seconds, "training_seconds": train_seconds,
                  "validation_seconds": validation_seconds, "validation": validation, "embedding": latents.report()["context"]}
        _write_json(destination / "reconstruction.json", report)
        _save_checkpoint(destination / "best.pt", {"identity": identity, "selected_best": selected,
                                                   "encoder": model.encoder.state_dict()})
        return report
