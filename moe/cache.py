"""Versioned, label-independent embeddings in bounded, disk-backed shards."""

from collections import OrderedDict, defaultdict
from contextlib import closing
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import sqlite3
import struct
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from encoding.gather import MultiResolutionGatherer
from encoding.sources import build_data_sources
from encoding.specs import EPOCH, as_datetime
from encoding.training import source_cache_options, to_device

from .data import DATA_QUERY_VERSION, GATHER_MODES, GRID_PRODUCTS, MoECollator, MoEDatasetAdapter, ShardBatchSampler
from .encoder import EMBEDDING_VERSION_KEYS, driver_inventory


CACHE_FORMAT = 3
STORAGE_DTYPES = {"float32": "<f4", "float16": "<f2"}
INFERENCE_DTYPES = {"fp32": "float32", "bf16": "bfloat16"}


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

    return query.start_time.year, struct.pack(
        "<ddddqq?", query.lat, query.lon, query.delta_lat, query.delta_lon,
        micros(query.start_time), micros(query.end_time), simulation,
    )


class EmbeddingCache:
    def __init__(self, config, encoder_metadata, *, create=False):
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
        encoding_dtype = INFERENCE_DTYPES[config.get("cache_export", {}).get("precision", "fp32")]
        metadata.update(format_version=CACHE_FORMAT, data_query_version=DATA_QUERY_VERSION,
                        gather_mode=gather_mode, simulation_daily_start=as_datetime(
                            config.get("simulation_daily_start", "1979-01-01")).isoformat(),
                        latent_dim=self.latent_dim, encoding_dtype=encoding_dtype, storage_dtype=dtype)
        if create and not metadata_path.is_file():
            self.path.mkdir(parents=True, exist_ok=True)
            if any(self.path.glob("*.sqlite3")):
                raise ValueError(f"Unversioned embedding shards in {self.path}. Build in a new directory.")
            _write_json(metadata_path, metadata, create=True)
        stored = json.loads(metadata_path.read_text())
        for key, value in metadata.items():
            if stored.get(key) != value:
                raise ValueError(f"Embedding cache version differs in {key} at {self.path}. Build in a new directory.")
        self.writable = create
        self.pid = None
        self.connections = OrderedDict()

    @staticmethod
    def keys(samples):
        return [_key(sample["query"], sample["product"] in GRID_PRODUCTS) for sample in samples]

    def _connection(self, year):
        pid = os.getpid()
        if self.pid != pid:
            self.close()
            self.pid = pid
        if year not in self.connections:
            path = (self.path / f"{year}.sqlite3").resolve()
            if not self.writable and not path.exists():
                return None
            uri = f"{path.as_uri()}?mode={'rwc' if self.writable else 'ro'}"
            connection = sqlite3.connect(uri, uri=True, timeout=60)
            connection.execute("PRAGMA cache_size = -4096")
            if self.writable:
                connection.execute("CREATE TABLE IF NOT EXISTS embeddings (query BLOB PRIMARY KEY, latent BLOB) WITHOUT ROWID")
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
            connection = self._connection(year)
            with connection:
                connection.executemany("INSERT OR IGNORE INTO embeddings VALUES (?, ?)", items)

    def close(self):
        for connection in self.connections.values():
            connection.close()
        self.connections.clear()


def save_embeddings(path, entries, encoder_metadata, *, simulation=False, dtype="float32", gather_mode="history",
                    simulation_daily_start="1979-01-01"):
    config = {"cache_path": path, "cache_dtype": dtype, "gather_mode": gather_mode,
              "simulation_daily_start": simulation_daily_start}
    with closing(EmbeddingCache(config, encoder_metadata, create=True)) as cache:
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
        self.config, self.registry = config, encoder.registry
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
                                    simulation_daily_start=self.config.get("simulation_daily_start", "1979-01-01"))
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

    def __getitem__(self, request):
        scanned, missing = request
        if self.collator is None:
            self._open()
        started = perf_counter()
        self.reads = []
        keys, contexts, absent = [], [], []
        for key, context in zip(missing, self.collator.gather_contexts(list(missing.values()))):
            if context is None:
                absent.append(key)
            else:
                keys.append(key)
                contexts.append(context)
        loaded = perf_counter()
        inputs = self.collator.environmental_collator.collate_contexts(contexts) if contexts else None
        return {"scanned": scanned, "keys": keys, "absent": absent, "inputs": inputs,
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
        model = encoder.encoder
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


@torch.inference_mode()
def build_embedding_cache(config, partitions, encoder, device, batch_size):
    expected = {name: [{key: value for key, value in file.items() if key != "sha256"} for file in files]
                for name, files in encoder.provenance["drivers"].items()}
    chunk_rows = config.get("cache_chunk_rows", 4096)
    options = config.get("cache_export", {})
    precision = options.get("precision", "fp32")
    encoder.eval()
    totals = {}
    with closing(EmbeddingCache(config, encoder.provenance, create=True)) as cache:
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
                with closing(CachePreparation(config, encoder)) as preparation:
                    traversal = json.dumps(["location_year_v1", provenance, index, block_rows, location_year],
                                           sort_keys=True).encode()
                    cursor = cache.path / f"build-{hashlib.sha256(traversal).hexdigest()[:24]}.json"
                    state = json.loads(cursor.read_text()) if cursor.is_file() else {"batches": 0, "encoded": 0, "scanned": 0}
                    rows, processed = {}, 0

                    def commit():
                        if driver_inventory(encoder.registry, hash_small=False) != expected:
                            raise ValueError("Environmental driver files changed during the cache build")
                        cache.write(rows)
                        _write_json(cursor, state)
                        print(json.dumps({"event": "cache_progress", "split": split, "segment": index,
                                          "product": product, "segment_labels": len(segment), **state}), flush=True)
                        rows.clear()

                    def requests():
                        for samples in _rows_for_cache(segment, block_rows, state["batches"], location_year):
                            keys = cache.keys(samples)
                            found = cache.lookup(keys)
                            yield len(samples), {key: sample for key, sample in zip(keys, samples)
                                                 if key not in found and key not in rows}

                    cache.close()
                    loader = cache_block_loader(preparation, requests(), options, device)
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
                        processed += payload["scanned"]
                        if processed >= chunk_rows:
                            commit()
                            processed = 0
                    if processed:
                        commit()
                    if state["scanned"] != len(segment):
                        raise ValueError("Cache traversal does not match the frozen split size")
                    for name, value in state.items():
                        totals[split][name] += value
                if hasattr(segment, "close"):
                    segment.close()
    return {"cache_path": str(config["cache_path"]), "splits": totals}
