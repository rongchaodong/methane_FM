"""Build and read the FP32 RawDrivers rows for frozen Observation queries."""

from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from torch.utils.data import DataLoader

from baseline.features import GATHER_MODE, RAW_VERSION, RawDrivers, environment_config
from encoding.environment import Environment
from encoding.global_ae_data import dataset_identity
from encoding.model import coordinate_features
from encoding.sources import driver_inventory
from encoding.specs import QUERY_VERSION

from .cache import EmbeddingCache
from .global_features import BatchWeather, GlobalPhysicsCollator
from .splits import _read_snapshot, loader_partitions


def _metadata(feature):
    registry, sampling, _ = environment_config(feature["environment_config"])
    raw = RawDrivers(registry, sampling)
    with Environment(feature["environment_nc"]) as environment:
        environment_id = dataset_identity(environment)
    implementation = sha256()
    root = Path(__file__).parents[1] / "encoding"
    for name in ("gather.py", "sources.py", "projected.py", "specs.py"):
        implementation.update((root / name).read_bytes())
    for component in (RawDrivers, BatchWeather, coordinate_features, GlobalPhysicsCollator._open_native_raw):
        implementation.update(getsource(component).encode())
    return raw, {
        "weights_sha256": None, "query_version": QUERY_VERSION, "preprocessing_version": implementation.hexdigest(),
        "sampling": sampling, "drivers": {"native": driver_inventory(registry, sample_large=True),
                                           "environment_nc": environment_id},
        "model_config": {"latent_dim": raw.latent_dim},
        "feature_provider": RAW_VERSION,
        "feature_definition_sha256": sha256("\n".join(raw.names).encode()).hexdigest(),
        "normalization_sha256": sha256(json.dumps(registry.to_dict(), sort_keys=True).encode()).hexdigest(),
    }


def _query_identity(keys):
    # The packed key includes all spatial bounds and both UTC time endpoints.
    ordered = sorted(keys)
    return {"scope": "observation_raw103d", "queries": len(ordered),
            "queries_sha256": sha256(b"".join(key for _, key in ordered)).hexdigest()}


def _cache_options(path, identity=None):
    options = {"cache_path": str(path), "cache_dtype": "float32", "gather_mode": GATHER_MODE}
    if identity is not None:
        options["feature_identity"] = identity
    return options


def load_observation_raw(path, feature):
    started = perf_counter()
    _, metadata = _metadata(feature)
    rows, info = _load_rows(path, metadata)
    return rows, {**info, "read_seconds": perf_counter() - started}


def _load_rows(path, metadata, expected=None):
    started = perf_counter()
    cache = EmbeddingCache(_cache_options(path, expected), metadata)
    try:
        reports, errors = cache.inspect_shards()
        if errors:
            raise ValueError(f"Invalid Observation Raw103D shards at {path}: {errors}")
        rows = {(year, key): np.frombuffer(value, dtype=cache.dtype)
                for year in reports for key, value in cache._connection(year).execute(
                    "SELECT query, latent FROM embeddings") if value is not None}
        identity = _query_identity(rows)
        if json.loads((cache.path / "metadata.json").read_text()).get("feature_identity") != identity:
            raise ValueError(f"Observation Raw103D cache Query membership differs at {path}")
        content = sha256(json.dumps(reports, sort_keys=True).encode()).hexdigest()
        return rows, {**identity, "cache_sha256": cache.identity, "content_sha256": content,
                      "read_seconds": perf_counter() - started}
    finally:
        cache.close()


def build_observation_raw(path, feature, snapshot, *, batch_size=512, num_workers=4):
    started = perf_counter()
    path = Path(path)
    raw, metadata = _metadata(feature)
    ref, manifest = _read_snapshot(Path(snapshot))
    if manifest["settings"]["kind"] not in {"initial_observation", "continual_observation"}:
        raise ValueError("Raw103D cache requires an Observation snapshot")
    partitions = loader_partitions([(ref, manifest)], roles=("train", "validation", "testing"))
    samples = [sample for segments, _ in partitions for segment in segments for sample in segment]
    if any(not sample["query"].is_point for sample in samples):
        raise ValueError("The Observation Raw103D cache uses direct native Point reads")
    unique = dict(zip(EmbeddingCache.keys(samples), samples))
    identity = _query_identity(unique)
    reused = path.exists()
    if not reused:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Adjacent dates at the same location can share the production gatherer's native read.
        ordered = sorted(unique.values(), key=lambda sample: (sample["query"].lat, sample["query"].lon,
                                                               sample["query"].start_time, sample["query"].end_time))
        collator = GlobalPhysicsCollator(raw, feature["environment_nc"], None, None, 1, False, mode="raw")
        try:
            with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as temporary:
                destination = Path(temporary) / "cache"
                cache = EmbeddingCache(_cache_options(destination, identity), metadata, create=True,
                                       producer={"mode": "online_raw_drivers_fp32"})
                try:
                    loader = DataLoader(ordered, batch_size=batch_size, num_workers=num_workers, collate_fn=collator)
                    for batch in loader:
                        keys = EmbeddingCache.keys([{"query": query, "product": product}
                                                    for query, product in zip(batch["query"], batch["product"])])
                        cache.write(dict(zip(keys, batch["environment"]["raw"])))
                finally:
                    cache.close()
                _, summary = _load_rows(destination, metadata, identity)
                destination.rename(path)
        finally:
            collator.close()
    else:
        _, summary = _load_rows(path, metadata, identity)
    return {**summary, "path": str(path.resolve()), "label_rows": len(samples), "reused": reused,
            "bytes": sum(file.stat().st_size for file in path.iterdir()), "build_seconds": perf_counter() - started}
