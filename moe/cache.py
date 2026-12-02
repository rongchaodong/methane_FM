"""Versioned, label-independent embeddings in bounded, disk-backed shards."""

from collections import OrderedDict, defaultdict
from contextlib import closing
from datetime import timedelta
import hashlib
from itertools import islice
import json
from math import isfinite
import os
from pathlib import Path
import sqlite3
import struct
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, time_ns

import numpy as np
import torch
from torch.utils.data import DataLoader

from encoding.gather import MultiResolutionGatherer
from encoding.sources import build_data_sources
from encoding.specs import EPOCH, MAX_QUERY_WIDTH_DEGREES, as_datetime
from encoding.training import directory_lock, source_cache_options, to_device

from .data import DATA_QUERY_VERSION, GATHER_MODES, GRID_PRODUCTS, MoECollator, MoEDatasetAdapter, ShardBatchSampler
from .encoder import EMBEDDING_VERSION_KEYS, EnvironmentalEmbedding, driver_inventory, runtime_versions, weights_fingerprint


CACHE_FORMAT = 4
STORAGE_DTYPES = {"float32": "<f4", "float16": "<f2"}
INFERENCE_DTYPES = {"fp32": "float32", "bf16": "bfloat16"}
QUERY_KEY = struct.Struct("<ddddqq?")
HASH_MODULUS = 2**256


def _write_json(path, value, *, create=False):
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
            if create:
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass
            else:
                os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _key(query, simulation):
    def micros(time):
        elapsed = time - EPOCH
        return (elapsed.days * 86400 + elapsed.seconds) * 1000000 + elapsed.microseconds

    return query.start_time.year, QUERY_KEY.pack(
        query.lat, query.lon, query.delta_lat, query.delta_lon,
        micros(query.start_time), micros(query.end_time), simulation,
    )


def _row_hash(key, value):
    return int.from_bytes(hashlib.sha256(key + (value if value is not None else b"")).digest(), "big")


class EmbeddingCache:
    def __init__(self, config, encoder_metadata, *, create=False, producer=None):
        self.path = Path(config["cache_path"])
        metadata_path = self.path / "metadata.json"
        if self.path.is_file() or (not metadata_path.is_file() and not create):
            raise ValueError(f"Missing or incompatible embedding cache at {self.path}. Build a versioned cache directory.")
        self.latent_dim = encoder_metadata["model_config"]["latent_dim"]
        dtype = config.get("cache_dtype", "float32")
        self.dtype = np.dtype(STORAGE_DTYPES[dtype])
        gather_mode = config.get("gather_mode", "history")
        if gather_mode not in GATHER_MODES:
            raise ValueError(f"Invalid embedding cache gather_mode; expected one of {sorted(GATHER_MODES)}")
        metadata = {key: encoder_metadata[key] for key in EMBEDDING_VERSION_KEYS}
        for key in ("feature_provider", "feature_definition_sha256", "normalization_sha256",
                    "input_dimension", "feature_sha256"):
            if key in encoder_metadata:
                metadata[key] = encoder_metadata[key]
        encoding_dtype = INFERENCE_DTYPES[config.get("cache_export", {}).get("precision", "fp32")]
        metadata.update(format_version=CACHE_FORMAT, data_query_version=DATA_QUERY_VERSION,
                        gather_mode=gather_mode, simulation_daily_start=as_datetime(
                            config.get("simulation_daily_start", "1979-01-01")).isoformat(),
                        latent_dim=self.latent_dim, encoding_dtype=encoding_dtype, storage_dtype=dtype,
                        software={**runtime_versions(), "sqlite": sqlite3.sqlite_version})
        if "feature_identity" in config:
            metadata["feature_identity"] = config["feature_identity"]
        if create:
            metadata["producer"] = producer or {"mode": "provided_embeddings"}
        if create and not metadata_path.is_file():
            self.path.mkdir(parents=True, exist_ok=True)
            if any(self.path.glob("*.sqlite3")):
                raise ValueError(f"Unversioned embedding shards in {self.path}. Build in a new directory.")
            _write_json(metadata_path, metadata, create=True)
        stored = json.loads(metadata_path.read_text())
        for key, value in metadata.items():
            if stored.get(key) != value:
                raise ValueError(f"Embedding cache version differs in {key} at {self.path}. Build in a new directory.")
        self.identity = hashlib.sha256(json.dumps(stored, sort_keys=True).encode()).hexdigest()
        self.writable = create
        self.pid = None
        self.connections = OrderedDict()

    @staticmethod
    def keys(samples):
        return [_key(sample["query"], sample["product"] in GRID_PRODUCTS) for sample in samples]

    def _connection(self, year, *, create_shard=False):
        pid = os.getpid()
        if self.pid != pid:
            self.close()
            self.pid = pid
        if year not in self.connections:
            path = (self.path / f"{year}.sqlite3").resolve()
            new = not path.exists()
            if new and not create_shard:
                return None
            mode = "rwc" if new else "rw" if self.writable else "ro"
            uri = f"{path.as_uri()}?mode={mode}"
            connection = sqlite3.connect(uri, uri=True, timeout=60)
            connection.execute("PRAGMA cache_size = -4096")
            if new:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute("CREATE TABLE embeddings (query BLOB PRIMARY KEY, latent BLOB) WITHOUT ROWID")
                    connection.execute("CREATE TABLE shard_state (year INTEGER PRIMARY KEY, identity TEXT NOT NULL, "
                                       "keys INTEGER NOT NULL, absent INTEGER NOT NULL, checksum TEXT NOT NULL)")
                    connection.execute("INSERT INTO shard_state VALUES (?, ?, 0, 0, ?)", (year, self.identity, "0" * 64))
            self.connections[year] = connection
            if len(self.connections) > 4:
                self.connections.popitem(last=False)[1].close()
        self.connections.move_to_end(year)
        return self.connections[year]

    def lookup(self, keys):
        groups, found = defaultdict(set), {}
        for year, key in keys:
            groups[year].add(key)
        for year, queries in groups.items():
            connection = self._connection(year)
            if connection is None:
                continue
            queries = list(queries)
            for start in range(0, len(queries), 500):
                chunk = queries[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                found.update(((year, key), value) for key, value in connection.execute(
                    f"SELECT query, latent FROM embeddings WHERE query IN ({placeholders})", chunk))
        return found

    def read(self, samples):
        keys = self.keys(samples)
        found = self.lookup(keys)
        result = []
        for sample, key in zip(samples, keys):
            if key not in found:
                raise KeyError(f"Missing cached embedding for {sample['query']} in {self.path}. Resume the cache build.")
            raw = found[key]
            if raw is None:
                result.append(None)
                continue
            value = np.frombuffer(raw, dtype=self.dtype)
            if value.size != self.latent_dim or not np.isfinite(value).all():
                raise ValueError(f"Invalid cached embedding for {sample['query']} in {self.path}")
            result.append(torch.from_numpy(value.astype(np.float32)))
        return result

    def write(self, rows):
        groups = defaultdict(list)
        for (year, key), latent in rows.items():
            value = None
            if latent is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    array = latent.detach().float().cpu().numpy().astype(self.dtype, copy=False)
                if array.shape != (self.latent_dim,) or not np.isfinite(array).all():
                    raise ValueError("Cannot store an embedding with the requested shape or precision")
                value = array.tobytes()
            groups[year].append((key, value))
        for year, items in groups.items():
            connection = self._connection(year, create_shard=True)
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                count = absent = checksum = 0
                for key, value in items:
                    inserted = connection.execute("INSERT OR IGNORE INTO embeddings VALUES (?, ?)", (key, value)).rowcount
                    if inserted:
                        count += 1
                        absent += value is None
                        checksum += _row_hash(key, value)
                if count:
                    (previous,) = connection.execute("SELECT checksum FROM shard_state WHERE year = ?", (year,)).fetchone()
                    combined = (int(previous, 16) + checksum) % HASH_MODULUS
                    connection.execute("UPDATE shard_state SET keys = keys + ?, absent = absent + ?, checksum = ? WHERE year = ?",
                                       (count, absent, f"{combined:064x}", year))

    def inspect_shards(self, years=None):
        """Verify SQLite pages and the contents committed in each year's transaction."""
        self.close()
        if years is None:
            years = {int(path.stem) for path in self.path.glob("*.sqlite3")}
        reports, errors = {}, {}
        for year in sorted(years):
            path = (self.path / f"{year}.sqlite3").resolve()
            try:
                if not path.is_file():
                    raise FileNotFoundError(path)
                with closing(sqlite3.connect(f"{path.as_uri()}?mode={'rw' if self.writable else 'ro'}", uri=True)) as db:
                    if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                        raise ValueError("SQLite quick_check failed")
                    saved = db.execute("SELECT year, identity, keys, absent, checksum FROM shard_state").fetchall()
                    count = absent = checksum = 0
                    for key, value in db.execute("SELECT query, latent FROM embeddings"):
                        lat, lon, dy, dx, start, end, _ = QUERY_KEY.unpack(key)
                        if (key[-1] not in (0, 1) or not isfinite(lat) or not isfinite(lon)
                                or not -90 <= lat <= 90 or not -180 <= lon < 180
                                or not (0 <= dy <= MAX_QUERY_WIDTH_DEGREES and 0 <= dx <= MAX_QUERY_WIDTH_DEGREES)
                                or start >= end or (EPOCH + timedelta(microseconds=start)).year != year):
                            raise ValueError("Invalid embedding key")
                        if value is not None and (len(value) != self.latent_dim * self.dtype.itemsize
                                                  or not np.isfinite(np.frombuffer(value, dtype=self.dtype)).all()):
                            raise ValueError("Invalid embedding payload")
                        count += 1
                        absent += value is None
                        checksum += _row_hash(key, value)
                    checksum_hex = f"{checksum % HASH_MODULUS:064x}"
                    if saved != [(year, self.identity, count, absent, checksum_hex)]:
                        raise ValueError("Embedding shard identity, count or checksum mismatch")
                    reports[year] = {"keys": count, "embeddings": count - absent, "absent": absent,
                                     "content_checksum": checksum_hex}
            except (sqlite3.DatabaseError, ValueError, FileNotFoundError, struct.error, OverflowError, TypeError) as error:
                errors[year] = str(error)
        return reports, errors

    def close(self):
        for connection in self.connections.values():
            connection.close()
        self.connections.clear()

    def committed_shards(self, years):
        result = {}
        for year in years:
            connection = self._connection(year)
            if connection is None:
                raise FileNotFoundError(self.path / f"{year}.sqlite3")
            count, checksum = connection.execute("SELECT keys, checksum FROM shard_state WHERE year = ?", (year,)).fetchone()
            result[str(year)] = {"keys": count, "content_checksum": checksum}
        return result


class ProductFeatureCache:
    """Read product-specific baseline caches from one frozen manifest."""

    def __init__(self, config, provider):
        if provider is None or not config.get("baseline_manifest_dir"):
            raise ValueError("Product caches require a feature provider and baseline_manifest_dir")
        from baseline.features import GATHER_MODE
        from baseline.manifests import load_manifest
        from baseline.raw_ablation import open_raw_cache

        manifest = load_manifest(config["baseline_manifest_dir"], verify_sources=False)
        self.manifest_sha256 = manifest["content_sha256"]
        self.caches = {}
        for product, requested in config["cache_paths"].items():
            if product not in manifest["products"]:
                raise ValueError(f"Product {product} is absent from the selected baseline manifest")
            requested = Path(requested).resolve()
            if provider.kind == "raw":
                baseline_config = {"cache_dir": str(requested.parents[2]),
                                   "cache": {"cache_dtype": config["cache_dtype"],
                                             "cache_export": config.get("cache_export", {})}}
                cache = open_raw_cache(baseline_config, manifest, product, provider.registry, provider.sampling)
                if cache.path.resolve() != requested:
                    cache.close()
                    raise ValueError(f"Raw cache path differs from the verified baseline cache for {product}")
            else:
                stored = json.loads((requested / "metadata.json").read_text())
                identity = stored.get("feature_identity", {})
                expected = provider.provenance
                if (identity.get("manifest_sha256") != self.manifest_sha256
                        or identity.get("product") != product
                        or identity.get("experiment") != provider.kind
                        or identity.get("feature_definition") != expected["feature_definition"]
                        or stored.get("latent_dim") != provider.latent_dim
                        or any(stored.get(key) != expected.get(key) for key in
                               ("weights_sha256", "query_version", "sampling", "drivers", "model_config",
                                "preprocessing_version"))
                        or stored.get("gather_mode") != GATHER_MODE):
                    raise ValueError(f"Baseline feature cache is incompatible for {product}")
                cache = EmbeddingCache({"cache_path": requested, "cache_dtype": stored["storage_dtype"],
                                        "gather_mode": GATHER_MODE, "feature_identity": identity,
                                        "cache_export": {"precision": "fp32" if stored["encoding_dtype"] == "float32" else "bf16"}},
                                       stored)
            self.caches[product] = cache
        self.identity = {product: cache.identity for product, cache in self.caches.items()}

    def validate_partition(self, provenance):
        if not any(ref.get("sha256") == self.manifest_sha256 for ref in provenance.get("manifests", [])):
            raise ValueError("Baseline feature cache requires the matching baseline Training and Validation manifest")

    def read(self, samples):
        result = [None] * len(samples)
        grouped = defaultdict(list)
        for index, sample in enumerate(samples):
            grouped[sample["product"]].append((index, sample))
        for product, rows in grouped.items():
            if product not in self.caches:
                raise ValueError(f"No feature cache is configured for product {product}")
            for (index, _), value in zip(rows, self.caches[product].read([sample for _, sample in rows])):
                result[index] = value
        return result

    def close(self):
        for cache in self.caches.values():
            cache.close()


def save_embeddings(path, entries, encoder_metadata, *, simulation=False, dtype="float32", gather_mode="history",
                    simulation_daily_start="1979-01-01"):
    config = {"cache_path": path, "cache_dtype": dtype, "gather_mode": gather_mode,
              "simulation_daily_start": simulation_daily_start}
    with directory_lock(Path(path), ".cache.lock"), closing(EmbeddingCache(config, encoder_metadata, create=True)) as cache:
        rows = {}
        for query, latent in entries:
            rows[_key(query, simulation)] = latent
            if len(rows) >= 4096:
                cache.write(rows)
                rows.clear()
        cache.write(rows)
    return Path(path)


class CachePreparation:
    """Read and collate one bounded native time block in its assigned process."""

    def __init__(self, config, encoder, *, profile=False):
        self.config, self.encoder, self.registry = config, encoder, encoder.registry
        self.sampling = getattr(encoder, "sampling", None)
        self.make_gatherer = encoder.make_gatherer if self.sampling is None else None
        self.profile = profile
        self.gatherer = self.collator = None
        self.reads = []

    def _open(self):
        if self.make_gatherer is not None:
            self.gatherer = self.make_gatherer()
        else:
            options = source_cache_options(self.sampling, self.config.get("cache_export", {}))
            self.gatherer = MultiResolutionGatherer(self.registry, build_data_sources(self.registry, options), options)
        self.collator = MoECollator(gatherer=self.gatherer, gather_mode=self.config.get("gather_mode", "history"),
                                    simulation_daily_start=self.config.get("simulation_daily_start", "1979-01-01"),
                                    feature_provider=self.encoder)
        if self.profile:
            for source in self.gatherer.sources.values():
                if source.spec.frequency == "daily":
                    source._read = self._count_reads(source._read)

    def _count_reads(self, read):
        def counted(entry, driver, positions, starts, lat_indices, lon_indices, allow_missing_dates=False):
            self.reads.append((driver.name, starts[positions[0]].toordinal(), len(positions),
                               tuple(map(int, lat_indices)), tuple(map(int, lon_indices))))
            return read(entry, driver, positions, starts, lat_indices, lon_indices, allow_missing_dates)
        return counted

    def gather_contexts(self, samples):
        return self.collator.gather_contexts(samples)

    def collate_contexts(self, contexts):
        if getattr(self.encoder, "kind", None) == "raw":
            return self.encoder.extract(contexts)
        return self.collator.environmental_collator.collate_contexts(contexts)

    def __getitem__(self, request):
        scanned, years, missing = request
        if self.collator is None:
            self._open()
        started = perf_counter()
        self.reads = []
        keys, contexts, absent = [], [], []
        for key, context in zip(missing, self.gather_contexts(list(missing.values()))):
            if context is None:
                absent.append(key)
            else:
                keys.append(key)
                contexts.append(context)
        loaded = perf_counter()
        inputs = self.collate_contexts(contexts) if contexts else None
        return {"scanned": scanned, "years": years, "keys": keys, "absent": absent, "inputs": inputs,
                "native_read_seconds": loaded - started, "collate_seconds": perf_counter() - loaded,
                "native_reads": self.reads}

    def close(self):
        if self.gatherer is not None:
            for source in self.gatherer.sources.values():
                source.close()


def _identity(item):
    return item


def cache_block_loader(preparation, requests, options, device):
    workers = options.get("num_workers", 0)
    prefetch = {"prefetch_factor": options.get("prefetch_factor", 1)} if workers else {}
    return DataLoader(preparation, batch_size=None, sampler=requests, collate_fn=_identity,
                      num_workers=workers, pin_memory=options.get("pin_memory", device.type == "cuda"), **prefetch)


@torch.inference_mode()
def encode_cache_block(encoder, inputs, device, batch_size, precision="fp32", *, timer=None, non_blocking=False):
    """Reuse the block's daily embeddings while resetting every GRU window."""
    run = timer or (lambda _, function, *args: function(*args))
    batch = run("transfer", lambda: to_device(inputs, device, non_blocking=non_blocking))
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        if not getattr(encoder, "recurrent", False):
            return run("encode", lambda: encoder(batch).float().cpu())
        model = encoder.source.encoder if getattr(encoder, "kind", None) in {"jepa", "random", "autoencoder"} else encoder.encoder
        daily = run("spatial", model.encode_daily, batch)
        days = batch["sequence_days"]
        lengths = batch["lengths"]
        output = []
        for start in range(0, len(days), batch_size):
            span = slice(start, start + batch_size)
            windows = {"query": batch["query"][span], "sequence_days": days[span], "lengths": lengths[span],
                       "day_query": batch["day_query"], "values": batch["values"]}
            states = run("gru", model.encode_history, windows, daily)
            output.append(run("readout", model.readout, windows, states))
        return run("download", lambda: torch.cat(output).float().cpu())


def _rows_for_cache(segment, block_rows, skipped, location_year):
    if location_year and hasattr(segment, "cache_blocks"):
        yield from segment.cache_blocks(block_rows, skipped)
        return
    if location_year and isinstance(segment, list):
        def location(row):
            q = row["query"]
            return q.start_time.year, q.lat, q.lon, q.delta_lat, q.delta_lon, q.start_time
        segment = sorted(segment, key=location)
    dataset = MoEDatasetAdapter([segment], {})
    sampler = ShardBatchSampler(dataset.shard_lengths, block_rows, shuffle=False, seed=0)
    sampler.set_progress(0, skipped)
    yield from (dataset.cache_batch(indices) for indices in sampler)


def _new_cursor():
    return {"batches": 0, "encoded": 0, "scanned": 0, "shards": {}}


def _recover_shards(cache):
    cursors = {path: json.loads(path.read_text()) for path in cache.path.glob("build-*.json")}
    expected_years = {int(year) for state in cursors.values() for year in state["shards"]}
    years = expected_years | {int(path.stem) for path in cache.path.glob("*.sqlite3")}
    healthy, errors = cache.inspect_shards(years)
    for state in cursors.values():
        for label, expected in state["shards"].items():
            year = int(label)
            actual = healthy.get(year)
            if actual is not None and (actual["keys"] < expected["keys"] or (
                    actual["keys"] == expected["keys"] and actual["content_checksum"] != expected["content_checksum"])):
                errors[year] = "Shard contents predate or differ from a committed cursor"
    repair = set(errors)
    for year, error in errors.items():
        print(f"Repairing cache shard {year}: {error}", file=sys.stderr, flush=True)
        prefix = cache.path / f"{year}.sqlite3"
        for suffix in ("", "-journal", "-wal", "-shm"):
            path = prefix.with_name(prefix.name + suffix)
            if path.exists():
                path.rename(path.with_name(f"{path.name}.damaged-{time_ns()}"))
        healthy.pop(year, None)
    for path, state in cursors.items():
        if repair.intersection(map(int, state["shards"])):
            _write_json(path, _new_cursor())
    return healthy, sorted(repair)


@torch.inference_mode()
def build_embedding_cache(config, partitions, encoder, device, batch_size, *, preparation_factory=CachePreparation):
    if getattr(encoder, "kind", None) == "custom":
        raise ValueError("A custom cached feature provider requires an externally prepared feature cache")
    source = encoder.source if getattr(encoder, "kind", None) in {"jepa", "random", "autoencoder"} else encoder
    if isinstance(source, EnvironmentalEmbedding):
        if weights_fingerprint(source.encoder.state_dict()) != encoder.provenance["weights_sha256"]:
            raise ValueError("Frozen Encoder weights differ from the Cache provenance")
        if driver_inventory(encoder.registry, sample_large=True) != encoder.provenance["drivers"]:
            raise ValueError("Environmental driver files differ from the Cache provenance")
    expected = {name: [{key: value for key, value in file.items() if key not in {"sha256", "sample_sha256"}} for file in files]
                for name, files in encoder.provenance["drivers"].items()}
    chunk_rows = config.get("cache_chunk_rows", 4096)
    options = config.get("cache_export", {})
    precision = options.get("precision", "fp32")
    reader_keys = {"num_workers", "prefetch_factor", "pin_memory", "source_cache"}
    encoder.eval()
    totals = {}
    producer = {"mode": "batched_encoder", "device_type": device.type,
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "cuda": torch.version.cuda if device.type == "cuda" else None,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "default_batch_size": options.get("batch_size", batch_size),
                "cache_export": {key: value for key, value in options.items() if key not in reader_keys}}
    with directory_lock(Path(config["cache_path"]), ".cache.lock"), closing(
            EmbeddingCache(config, encoder.provenance, create=True, producer=producer)) as cache:
        if driver_inventory(encoder.registry, hash_small=False) != expected:
            raise ValueError("Environmental driver files changed before the cache build")
        reports, recovered = _recover_shards(cache)
        updated_years = set()
        for segments, provenance in partitions:
            split = provenance["split"]
            totals[split] = {"batches": 0, "encoded": 0, "scanned": 0}
            for index, segment in enumerate(segments):
                product = segment.grid.product if hasattr(segment, "grid") else segment[0]["product"] if len(segment) else None
                if product is None:
                    continue
                batch = options.get("batch_sizes", {}).get(product, options.get("batch_size", batch_size))
                block_rows = options.get("block_rows_by_product", {}).get(product, options.get("block_rows", batch))
                if not getattr(encoder, "recurrent", False):
                    block_rows = min(block_rows, batch)
                location_year = options.get("location_year", False)
                with closing(preparation_factory(config, encoder)) as preparation:
                    traversal = json.dumps(["location_year_v2", provenance, index, len(segment), block_rows, location_year],
                                           sort_keys=True).encode()
                    cursor = cache.path / f"build-{hashlib.sha256(traversal).hexdigest()[:24]}.json"
                    state = json.loads(cursor.read_text()) if cursor.is_file() else _new_cursor()
                    if not 0 <= state["scanned"] <= len(segment) or bool(state["scanned"]) != bool(state["shards"]):
                        raise ValueError(f"Invalid cache cursor membership: {cursor}")
                    rows, processed = {}, 0
                    pending_years = set()

                    def commit():
                        if driver_inventory(encoder.registry, hash_small=False) != expected:
                            raise ValueError("Environmental driver files changed during the cache build")
                        cache.write(rows)
                        updated_years.update(year for year, _ in rows)
                        state["shards"].update(cache.committed_shards(pending_years))
                        _write_json(cursor, state)
                        rows.clear()
                        pending_years.clear()

                    def requests():
                        for samples in _rows_for_cache(segment, block_rows, state["batches"], location_year):
                            keys = cache.keys(samples)
                            found = cache.lookup(keys)
                            yield len(samples), sorted({year for year, _ in keys}), {
                                key: sample for key, sample in zip(keys, samples) if key not in found and key not in rows}

                    cache.close()
                    loader = cache_block_loader(preparation, requests(), options, device) if state["scanned"] < len(segment) else ()
                    for payload in loader:
                        if payload["inputs"] is not None:
                            latents = encode_cache_block(encoder, payload["inputs"], device, batch, precision,
                                                         non_blocking=loader.pin_memory)
                            for key, latent in zip(payload["keys"], latents):
                                rows.setdefault(key, latent)
                            state["encoded"] += len(latents)
                        for key in payload["absent"]:
                            rows.setdefault(key, None)
                        state["batches"] += 1
                        state["scanned"] += payload["scanned"]
                        pending_years.update(payload["years"])
                        processed += payload["scanned"]
                        if processed >= chunk_rows:
                            commit()
                            processed = 0
                    if processed:
                        commit()
                    if state["scanned"] != len(segment):
                        raise ValueError("Cache traversal does not match the frozen split size")
                    for name in totals[split]:
                        totals[split][name] += state[name]
                if hasattr(segment, "close"):
                    segment.close()
        changed, errors = cache.inspect_shards(updated_years)
        if errors:
            raise ValueError(f"Committed embedding shards failed verification: {errors}")
        reports.update(changed)
    return {"cache_path": str(config["cache_path"]), "splits": totals, "shards": reports,
            "recovered_years": [year for year in recovered if year in reports],
            "recovery_pending_years": [year for year in recovered if year not in reports]}
