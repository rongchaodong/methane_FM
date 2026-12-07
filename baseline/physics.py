"""Five soil physics proxies and their aligned Raw103D validity masks."""

from contextlib import closing
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from encoding.specs import EPOCH, DriverRegistry, QuerySpec
from encoding.train_environmental_autoencoder import make_gatherer
from encoding.training import directory_lock
from moe.cache import QUERY_KEY

from .features import RawDrivers
from .manifests import digest


PHYSICS_COLUMNS = {"Bd": 30, "Clay": 31, "Sand": 34, "Silt": 35, "SM": 24}
PHYSICS_TARGETS = ("porosity", "air_filled_porosity", "wfps", "coarse_pore_factor", "gas_diffusivity_factor")
PHYSICS_DIM = len(PHYSICS_TARGETS)
PHYSICS_VERSION = "raw-soil-physics-v1"
KEY_DTYPE = np.dtype(f"V{QUERY_KEY.size}")


def physics_definition(config, cache):
    tolerance = config.get("raw_physics", {}).get("sm_negative_tolerance", .001)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("SM negative noise tolerance must be finite and nonnegative")
    return {"version": PHYSICS_VERSION, "raw_cache_sha256": cache.identity, "columns": PHYSICS_COLUMNS,
            "targets": list(PHYSICS_TARGETS), "sm_negative_tolerance": float(tolerance),
            "aggregation": "native_spatial_mean_then_current_daily_mean_then_physics"}


def physics_targets(drivers, present, sm_negative_tolerance=.001):
    """Evaluate only each target's physical domain, leaving masked values at zero."""
    return daily_physics_targets(drivers[..., :4], present[..., :4], drivers[..., 4], present[..., 4],
                                 sm_negative_tolerance)


def daily_physics_targets(soil, soil_present, sm, sm_present, sm_negative_tolerance=.001, *, dtype=np.float64):
    """Broadcast static soil state over a broadcast-compatible daily moisture array."""
    bd_raw, clay_raw, sand_raw, silt_raw = np.moveaxis(soil, -1, 0)
    bd, clay, sand, silt = bd_raw / 100, clay_raw / 1000, sand_raw / 1000, silt_raw / 1000
    has_bd, has_clay, has_sand, has_silt = np.moveaxis(soil_present & np.isfinite(soil), -1, 0)
    has_sm = sm_present & np.isfinite(sm)
    valid_bd = has_bd & (bd > 0) & (bd < 2.65)
    valid_clay = has_clay & (clay >= 0) & (clay <= 1)
    valid_sand = has_sand & (sand >= 0) & (sand <= 1)
    valid_silt = has_silt & (silt >= 0) & (silt <= 1)
    negative = has_sm & (sm < -sm_negative_tolerance)
    small_negative = has_sm & (sm < 0) & ~negative
    porosity = 1 - bd / 2.65
    above_porosity = valid_bd & has_sm & (sm > porosity)
    water = valid_bd & has_sm & ~negative & ~above_porosity
    texture = valid_clay & valid_sand & valid_silt
    diffusion = water & valid_clay
    shape = water.shape
    valid = np.stack((np.broadcast_to(valid_bd, shape), water, water, np.broadcast_to(texture, shape), diffusion), axis=-1)
    effective_sm = np.maximum(sm, 0)
    values = np.zeros(valid.shape, dtype=dtype)
    values[..., 0] = np.where(valid_bd, porosity, 0)
    coarse = np.zeros(texture.shape, dtype=bd.dtype)
    coarse[texture] = .45 * sand[texture] + .20 * silt[texture] + .14 * clay[texture]
    values[..., 3] = coarse
    porosity = np.broadcast_to(porosity, shape)
    effective_sm = np.broadcast_to(effective_sm, shape)
    values[..., 1][water] = porosity[water] - effective_sm[water]
    values[..., 2][water] = effective_sm[water] / porosity[water]
    b = 15.9 * np.broadcast_to(clay, shape)[diffusion] + 2.91
    values[..., 4][diffusion] = (porosity[diffusion] ** (4 / 3)
                                 * (values[..., 1][diffusion] / porosity[diffusion]) ** (1.5 + 3 / b))
    bad_texture = (has_clay & ~valid_clay) | (has_sand & ~valid_sand) | (has_silt & ~valid_silt)
    anomalies = {"bd_outside_range": np.broadcast_to(has_bd & ~valid_bd, shape),
                 "texture_outside_range": np.broadcast_to(bad_texture, shape),
                 "sm_negative_noise_clipped": np.broadcast_to(small_negative, shape),
                 "sm_below_negative_tolerance": np.broadcast_to(negative, shape),
                 "sm_above_porosity": above_porosity}
    return values, valid, anomalies


def masked_physics_errors(predicted, targets, valid):
    squared = torch.where(valid, predicted - targets, 0).square()
    return squared.sum(dim=0), valid.sum(dim=0)


def mean_physics_error(sums, counts):
    return (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


def physics_normalization(training):
    """Use only valid Train members. A constant target has unit scale."""
    stats = training.audit["targets"]
    return {"count": [stats[name]["valid_count"] for name in PHYSICS_TARGETS],
            "mean": [stats[name]["mean"] or 0. for name in PHYSICS_TARGETS],
            "std": [stats[name]["std"] or 1. for name in PHYSICS_TARGETS]}


def standardize_physics(values, valid, normalization):
    valid = valid & (np.asarray(normalization["count"]) > 0)
    scaled = np.where(valid, (values - normalization["mean"]) / normalization["std"], 0)
    return torch.from_numpy(scaled.astype(np.float32)), torch.from_numpy(valid)


def query_from_raw_key(key):
    lat, lon, dy, dx, start, end, _ = QUERY_KEY.unpack(key)
    return QuerySpec(lat, lon, EPOCH + timedelta(microseconds=start), EPOCH + timedelta(microseconds=end), dy, dx)


def _gathered_means(gatherer, queries):
    contexts = gatherer.gather_sequences(queries, history_days=0)
    shared, drivers = {}, np.full((len(contexts), len(PHYSICS_COLUMNS)), np.nan)
    for row, context in zip(drivers, contexts):
        key = id(context.storage)
        if key not in shared:
            soil, days, sm = {}, np.empty(0), np.empty(0)
            for block in context.storage:
                if "SM" in block.driver_names:
                    days, sm = RawDrivers._daily_means(block)["SM"]
                else:
                    for index, name in enumerate(block.driver_names):
                        values = block.values[block.variable_mask[:, index], index]
                        if len(values):
                            soil[name] = values.mean(dtype=np.float64)
            shared[key] = soil, days, sm
        soil, days, sm = shared[key]
        start, end = ((date - EPOCH).days for date in (context.query.start_time, context.query.end_time))
        left, right = days.searchsorted((start, end))
        current = sm[left:right]
        current = current[np.isfinite(current)]
        row[:] = [soil.get(name, np.nan) for name in PHYSICS_COLUMNS]
        if len(current):
            row[-1] = current.mean()
    return drivers


def _verified_drivers(gatherer, queries, normalized, means, scales, cache_dtype):
    gathered = _gathered_means(gatherer, queries)
    present = np.isfinite(gathered)
    # Match the Raw extractor's FP32 output before the existing cache storage cast.
    expected = np.where(present, (gathered - means) / scales, 0).astype(np.float32).astype(cache_dtype)
    if (different := normalized != expected).any():
        row, col = np.argwhere(different)[0]
        name = list(PHYSICS_COLUMNS)[col]
        raise ValueError(f"Raw cache and Gather disagree for {name} at {queries[row]}: "
                         f"cached={normalized[row, col]}, expected={expected[row, col]}")
    inverted = normalized.astype(np.float64) * scales + means
    return inverted, present, gathered


def _target_audit(keys, values, valid):
    stats = {}
    quantiles = (1, 5, 25, 50, 75, 95, 99)
    for name, target, mask in zip(PHYSICS_TARGETS, values.T, valid.T):
        observed = target[mask].astype(np.float64)
        stats[name] = {"valid_count": len(observed), "valid_fraction": float(mask.mean()),
                       "min": float(observed.min()) if len(observed) else None,
                       "max": float(observed.max()) if len(observed) else None,
                       "mean": float(observed.mean()) if len(observed) else None,
                       "std": float(observed.std()) if len(observed) else None,
                       "quantiles": dict(zip((f"p{p:02}" for p in quantiles), np.percentile(observed, quantiles).tolist()))
                       if len(observed) else None}
    wfps = values[:, 2]
    examples = {}
    for name, low, high, typical in (("dry", 0, .35, .20), ("wet", .60, .90, .75), ("near_saturation", .90, 1, .97)):
        candidates = np.flatnonzero(valid.all(axis=1) & (wfps >= low) & (wfps <= high))
        examples[name] = None
        if len(candidates):
            index = candidates[np.argmin(np.abs(wfps[candidates] - typical))]
            query = query_from_raw_key(keys[index].tobytes())
            examples[name] = {"lat": query.lat, "lon": query.lon, "start": query.start_time.isoformat(),
                              "end": query.end_time.isoformat(), "sm_after_clipping": float(values[index, 0] * wfps[index]),
                              **dict(zip(PHYSICS_TARGETS, values[index].tolist()))}
    return stats, examples


@dataclass
class PhysicsSplit:
    keys: np.ndarray
    values: np.ndarray
    valid: np.ndarray
    audit: dict

    def read(self, keys, normalization):
        keys = np.asarray(keys, dtype=KEY_DTYPE)
        indices = self.keys.searchsorted(keys)
        if (indices == len(self.keys)).any() or (self.keys[indices] != keys).any():
            raise ValueError("A frozen query is absent from the physics feature cache")
        return standardize_physics(self.values[indices], self.valid[indices], normalization)


def _build_physics(rows, count, registry, sampling, options, cache_dtype, tolerance):
    names = tuple(PHYSICS_COLUMNS)
    drivers = [registry.drivers[name] for name in names]
    sources = [source for source in registry.sources.values() if any(driver.source == source.name for driver in drivers)]
    subset = DriverRegistry(drivers, sources)
    means, scales = np.array([(driver.mean, driver.std) for driver in drivers]).T
    columns = list(PHYSICS_COLUMNS.values())
    raw = RawDrivers(registry, sampling)
    if [raw.names[column] for column in columns] != [f"{name}.spatial_mean" for name in names[:-1]] + ["SM.current.mean"]:
        raise ValueError("Physics requires the specified Raw103D columns")
    keys = np.empty(count, dtype=KEY_DTYPE)
    values = np.empty((count, PHYSICS_DIM), dtype=np.float32)
    valid = np.empty(values.shape, dtype=bool)
    missing, real_zero = np.zeros((2, len(names)), dtype=np.int64)
    max_error = np.zeros(len(names))
    abnormal = {}
    offset = 0
    with closing(make_gatherer(subset, sampling, options)) as gatherer:
        for batch_keys, queries, inputs in rows:
            normalized = inputs[:, columns].numpy()
            inverted, present, gathered = _verified_drivers(gatherer, queries, normalized, means, scales, cache_dtype)
            targets, mask, flags = physics_targets(inverted, present, tolerance)
            exact, exact_mask, exact_flags = physics_targets(gathered, present, tolerance)
            # Preserve the Gather domain when a cache rounding step crosses a physical boundary.
            crossed = (mask != exact_mask).any(axis=1)
            for name, flag in exact_flags.items():
                crossed |= flag != flags[name]
            targets[crossed], mask[crossed] = exact[crossed], exact_mask[crossed]
            end = offset + len(queries)
            keys[offset:end], values[offset:end], valid[offset:end] = batch_keys, targets, mask
            offset = end
            missing += (~present).sum(axis=0)
            real_zero += (present & (normalized == 0)).sum(axis=0)
            error = np.where(present, np.abs(inverted - gathered), 0)
            max_error = np.maximum(max_error, error.max(axis=0))
            exact_flags.update(any_missing_driver=~present.all(axis=1), any_invalid_target=~mask.all(axis=1),
                               no_valid_target=~mask.any(axis=1), cache_boundary_crossing=crossed,
                               any_physical_anomaly=np.logical_or.reduce(list(exact_flags.values())))
            for name, flag in exact_flags.items():
                abnormal[name] = abnormal.get(name, 0) + int(flag.sum())
    if not count or offset != count:
        raise ValueError("Physics feature build must cover every member of the frozen split")
    order = keys.argsort()
    keys, values, valid = keys[order], values[order], valid[order]
    targets, examples = _target_audit(keys, values, valid)
    audit = {"samples": count, "targets": targets, "examples": examples,
             "anomalies": {name: {"count": hits, "fraction": hits / count} for name, hits in abnormal.items()},
             "raw_gather_check": {name: {"matched_cast": count, "missing": int(missing[i]),
                                        "valid_normalized_zero": int(real_zero[i]),
                                        "max_absolute_inverse_error": float(max_error[i])} for i, name in enumerate(names)}}
    return PhysicsSplit(keys, values, valid, audit)


def load_or_build_physics(config, product, role, cache, count, rows, registry, sampling):
    definition = physics_definition(config, cache)
    directory = Path(config["cache_dir"]) / "physics" / product / digest(definition)[:24]
    path = directory / f"{role}.npz"
    with directory_lock(directory, f".{role}.lock"):
        if not path.is_file():
            split = _build_physics(rows(), count, registry, sampling, config["cache"]["cache_export"], cache.dtype,
                                   definition["sm_negative_tolerance"])
            content = sha256()
            for array in (split.keys, split.values, split.valid):
                content.update(memoryview(array).cast("B"))
            split.audit.update(definition=definition, content_sha256=content.hexdigest())
            with NamedTemporaryFile(dir=directory, prefix=f".{role}.", delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    np.savez(stream, keys=split.keys, values=split.values, valid=split.valid, audit=json.dumps(split.audit))
                    stream.close()
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            return split
        with np.load(path, allow_pickle=False) as stored:
            split = PhysicsSplit(stored["keys"], stored["values"], stored["valid"], json.loads(stored["audit"].item()))
        if len(split.keys) != count or split.audit["definition"] != definition:
            raise ValueError(f"Physics cache and frozen split differ: {path}")
        return split
