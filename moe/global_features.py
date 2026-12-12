"""Raw103D and online frozen global environmental embeddings for identical queries."""

from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
import io
import json
from datetime import datetime, time, timedelta
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from baseline.features import RAW_VERSION, RawDrivers, environment_config, feature_source
from encoding.environment import Environment
from encoding.global_ae import INPUT_VERSION, load_frozen_encoder, masked_mean
from encoding.global_ae_data import dataset_identity
from encoding.global_ae_fallback import NativePointFallback
from encoding.global_ae_pool import DRIVER_KEYS, EMBEDDING_DIM, SoilGrid, _observed
from encoding.gather import MultiResolutionGatherer
from encoding.model import weights_fingerprint
from encoding.sources import NetCDFDataSource, _axis_indices, build_data_sources
from encoding.specs import QUERY_VERSION

from .cache import EmbeddingCache
from .data import TARGET_TYPES
from .encoder import FrozenFeatureProvider, load_feature_provider as load_existing_provider
from .rectangular_raw import RectangularRaw


GLOBAL_FEATURE = "raw_global_temporal_physics"
# v1 hashed the whole provider module. These are the published implementations
# before the Observation cache and additional encoders were added. The temporal
# computation and the v1 column layout are preserved for their checkpoints.
LEGACY_PREPROCESSING = {
    "40350d3a650128079caa05a7542a860462211317786fc732eb94d31df9e445dc": (True, True),
    "f24e2a380df2d383b80b5371d928c79acb847f98c2807979f4092d793ac469a4": (True, False),
    "ffb40a16d7202995457eb256331569011d82c2bed7d2246184f93343c61a60eb": (False, True),
    "d1e94712a22e28b173e1419b5a1ccfaeae55c94bd56667847660622f8c583633": (False, False),
}


def rectangle_index_identity(environment):
    encoding = Path(__file__).parents[1] / "encoding"
    digest = sha256()
    for filename in ("projected.py", "global_ae_pool.py"):
        digest.update((encoding / filename).read_bytes())
    return {"environment": environment, "geometry_sha256": digest.hexdigest()}


class GlobalPhysicsProvider(FrozenFeatureProvider):
    def make_collator(self, **options):
        return self.source.make_collator(**options)


def load_feature_provider(config, encoder_options=None, expected_provenance=None):
    if not config or config.get("kind") != GLOBAL_FEATURE:
        return load_existing_provider(config, encoder_options, expected_provenance)
    with torch.random.fork_rng(devices=[]):
        source = GlobalPhysicsFeatures(config, expected_provenance)
    provider = GlobalPhysicsProvider(source, GLOBAL_FEATURE, source.definition, source.normalization)
    if expected_provenance is not None and any(provider.provenance[key] != expected_provenance.get(key)
                                               for key in ("feature_sha256", "checkpoint_sha256", "pixel_batch_size")):
        raise ValueError("Global feature or frozen Encoder identity differs from the checkpoint")
    return provider


class GlobalPhysicsFeatures(nn.Module):
    recurrent = True

    def __init__(self, config, expected=None):
        super().__init__()
        unknown = config.keys() - {"kind", "environment_config", "environment_nc", "checkpoint",
                                   "point_fallback_dir", "pixel_batch_size", "rectangle_index",
                                   "preaggregated_environment"}
        if unknown:
            raise ValueError(f"Unsupported Global Physics feature options: {sorted(unknown)}")
        self.environment_path = Path(config["environment_nc"]).resolve()
        with Environment(self.environment_path) as environment:
            identity = dataset_identity(environment)
        self.aggregate = None
        if config.get("preaggregated_environment"):
            registry, sampling, _ = environment_config(config["environment_config"])
            self.raw = RawDrivers(registry, sampling)
            self.aggregate = RectangularRaw(registry, sampling, config["preaggregated_environment"], identity)
            raw_definition = {"kind": RAW_VERSION, "columns": list(self.raw.names)}
            raw_version = sha256((Path(__file__).parents[1] / "baseline" / "features.py").read_bytes()).hexdigest()
            source_inventory = self.aggregate.inventory
        else:
            self.raw = feature_source(config, "raw", 42)
            raw_definition = self.raw.provenance["definition"]
            raw_version = self.raw.provenance["preprocessing_version"]
            source_inventory = self.raw.provenance["drivers"]
        self.registry, self.sampling = self.raw.registry, self.raw.sampling
        checkpoint = Path(config["checkpoint"]).resolve()
        blob = checkpoint.read_bytes()
        artifact = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        if artifact.get("format") != INPUT_VERSION or self.raw.latent_dim != 103:
            raise ValueError("Expected Raw103D and a frozen Global Environment encoder export")
        self.encoder = load_frozen_encoder(io.BytesIO(blob))
        self.embedding_dim = artifact["architecture"]["embedding_dim"]
        self.latent_dim = self.raw.latent_dim + self.embedding_dim
        self.export_provenance = artifact.get("provenance")
        self.fallback_path = config.get("point_fallback_dir")
        self.rectangle_index = Path(config["rectangle_index"]).resolve() if config.get("rectangle_index") else None
        self.pixel_batch_size = int(config.get("pixel_batch_size", 1024))
        if self.pixel_batch_size < 1:
            raise ValueError("pixel_batch_size must be positive")
        if any(artifact["data_identity"][key] != identity[key] for key in ("schema", "build", "spatial", "size")):
            raise ValueError("The frozen checkpoint and Global Environment NC identities differ")
        architecture = artifact["architecture"]
        temporal_definition = "January 1 causal prefix, query-day mean, then projection"
        self.definition = {"raw": raw_definition, "embedding": "temporal" if self.encoder.temporal else "point",
                           "concat": ["raw103d", f"embedding{self.embedding_dim}d"], "dtype": "float32",
                           "temporal": temporal_definition if self.encoder.temporal else "Mean of observed query-day encodings",
                           "spatial": "Equal-weight mean of mapped, intersecting and observed 5 km pixels",
                           "point_fallback": "NativePointFallback", "rectangle_without_mapping": "fail"}
        self.normalization = {"raw": self.registry.to_dict(), "embedding": artifact["statistics"]}
        implementation = [Path(__file__), Path(__file__).parents[1] / "encoding" / "global_ae_pool.py",
                          Path(__file__).parents[1] / "encoding" / "global_ae.py",
                          Path(__file__).parents[1] / "encoding" / "environment.py"]
        if self.aggregate is not None:
            implementation.append(Path(__file__).with_name("rectangular_raw.py"))
        digest = sha256(raw_version.encode())
        for path in implementation:
            digest.update(path.read_bytes())
        rectangle_sha = None
        if self.rectangle_index is not None:
            with self.rectangle_index.open("rb") as stream:
                rectangle_sha = file_digest(stream, "sha256").hexdigest()
            digest.update(rectangle_sha.encode())
        preprocessing_version = digest.hexdigest()
        legacy = (expected or {}).get("preprocessing_version")
        if legacy in LEGACY_PREPROCESSING:
            if (not self.encoder.temporal or self.embedding_dim != EMBEDDING_DIM
                    or LEGACY_PREPROCESSING[legacy] != (self.aggregate is not None, rectangle_sha is not None)
                    or rectangle_sha != expected.get("rectangle_index_sha256")):
                raise ValueError("Global feature configuration differs from the legacy checkpoint")
            self.definition["embedding"] = "temporal_physics"
            preprocessing_version = legacy
        drivers = {"native_registry": source_inventory, "environment_nc": identity}
        if self.aggregate is not None:
            drivers["rectangular_environment"] = self.aggregate.products
        self.provenance = {"registry": self.registry.to_dict(), "sampling": self.sampling, "query_version": QUERY_VERSION,
                           "model_config": {"latent_dim": self.latent_dim, "encoder": architecture},
                           "drivers": drivers,
                           "preprocessing_version": preprocessing_version,
                           "weights_sha256": weights_fingerprint(self.encoder.state_dict()),
                           "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(blob).hexdigest(),
                           "pixel_batch_size": self.pixel_batch_size,
                           "feature_config": {**config, "checkpoint": str(checkpoint),
                                              "environment_nc": str(self.environment_path),
                                              "environment_config": str(Path(config["environment_config"]).resolve())}}
        if self.rectangle_index is not None:
            self.provenance["rectangle_index_sha256"] = rectangle_sha
            self.provenance["feature_config"]["rectangle_index"] = str(self.rectangle_index)
        if self.aggregate is not None:
            self.provenance["feature_config"]["preaggregated_environment"] = str(self.aggregate.root)

    def make_collator(self, *, profile=False, mode="both", optimize=True, raw_rows=None):
        # The collator retains only CPU readers and RawDrivers. The frozen
        # network stays in the training process and is never used by a worker.
        return GlobalPhysicsCollator(self.raw, self.environment_path, self.fallback_path,
                                     self.provenance["drivers"]["environment_nc"], self.pixel_batch_size, profile,
                                     mode=mode, optimize=optimize, rectangle_index=self.rectangle_index,
                                     aggregate=self.aggregate, raw_rows=raw_rows)

    def _sum_point_days(self, sequence, rows, days, mask, owners, sums, counts):
        observed = _observed(sequence)
        windows, offsets = torch.nonzero(mask & observed[rows[:, None], days], as_tuple=True)
        if not len(windows):
            return
        seq, day = rows[windows], days[windows, offsets]
        inputs = {key: sequence[key][seq] if key.startswith("static_") else sequence[key][seq, day]
                  for key in (*DRIVER_KEYS, "time_valid")}
        sums.index_add_(0, owners[windows], self.encoder.encode_point(inputs).double())
        counts.index_add_(0, owners[windows], torch.ones_like(windows))

    @torch.no_grad()
    def forward(self, batch):
        if "counts" not in batch:
            return batch["raw"]
        counts = batch["counts"]
        embedding = torch.zeros((len(counts), self.embedding_dim), device=counts.device)
        encoder = self.encoder
        if "nc" in batch:
            prepared = batch["nc"]
            sums = embedding.new_zeros((len(prepared["owners"]), self.embedding_dim), dtype=torch.float64)
            durations = prepared["duration"] if encoder.temporal else torch.zeros_like(prepared["duration"])
            for micro in prepared["micro"]:
                start, stop, prefix, width = micro["limits"]
                soil = prepared["soil"][start:stop]
                era = prepared["era"][start:stop]
                year = prepared["year"][start:stop]
                valid = torch.arange(prefix, device=counts.device)[None, :] < prepared["lengths"][start:stop, None]
                sequence = {key: field[soil] for key, field in prepared["static"].items()}
                for name, lookup in (("dynamic", era), ("annual", year)):
                    for key in (name, f"{name}_valid"):
                        field = prepared[key]
                        sequence[key] = (field[lookup, :prefix] if name == "dynamic"
                                         else field[lookup, None].expand(-1, prefix, -1))
                sequence["time_valid"] = valid
                offset = torch.arange(width, device=counts.device)[None, :]
                days = (micro["start"][:, None] + offset).clamp_max(prefix - 1)
                mask = offset < micro["length"][:, None]
                if encoder.temporal:
                    hidden = encoder.hidden(encoder.inputs.normalize(sequence))
                    vectors = encoder.projection(masked_mean(hidden[micro["sequence"][:, None], days], mask))
                    sums.index_add_(0, micro["pixel"], vectors.double() * micro["length"][:, None])
                else:
                    self._sum_point_days(sequence, micro["sequence"], days, mask, micro["pixel"], sums, durations)
            include = prepared["observed"]
            pixels = (sums / durations[:, None].clamp_min(1)).masked_fill(~include[:, None], 0.)
            totals = embedding.new_zeros(embedding.shape, dtype=torch.float64)
            totals.index_add_(0, prepared["owners"], pixels)
            embedding = (totals / batch["counts"][:, None].clamp_min(1)).float()
        if "point" in batch:
            totals = embedding.new_zeros(embedding.shape, dtype=torch.float64)
            day_counts = torch.zeros_like(counts)
            for point in batch["point"]:
                if encoder.temporal:
                    latent = encoder.encode_temporal_query(point["raw"], point["starts"], point["ends"])
                    totals.index_add_(0, point["owners"], latent.double() * point["duration"][:, None])
                else:
                    rows, width = point["raw"]["time_valid"].shape
                    indices = torch.arange(rows, device=counts.device)
                    days = torch.arange(width, device=counts.device).expand(rows, -1)
                    valid = (point["starts"][:, None] <= days) & (days < point["ends"][:, None])
                    self._sum_point_days(point["raw"], indices, days, valid, point["owners"], totals, day_counts)
            owners = batch["point_owners"]
            duration = batch["point_duration"] if encoder.temporal else day_counts[owners]
            embedding.index_copy_(0, owners, (totals[owners] / duration[:, None]).float())
        return torch.cat((batch["raw"], embedding), dim=-1) if "raw" in batch else embedding


class BatchWeather(NetCDFDataSource):
    """Serve the original RawDrivers gather with coalesced native ERA5 reads."""

    def __init__(self, registry, environment, sampling):
        super().__init__(registry.sources["era5_daily"], registry, sampling)
        self.environment = environment
        file = environment._open()
        self.shape = tuple(file.era5_native_shape)
        native = np.asarray(file["era5_native_id"][:])
        self.native_lat = np.asarray(file["era5_lat"][:])
        self.native_lon = np.asarray(file["era5_lon"][:])
        self.compact = np.full(np.prod(self.shape), -1, np.int32)
        self.compact[native] = np.arange(len(native))
        self.geometry = None
        self.missing_pairs = 0
        self.batch = None
        self.read_profile = None

    def _read(self, entry, driver, positions, starts, lat_indices, lon_indices, allow_missing_dates=False):
        profile = self.read_profile
        before = perf_counter() if profile is not None else None
        value = super()._read(entry, driver, positions, starts, lat_indices, lon_indices, allow_missing_dates)
        if profile is not None:
            profile["native_weather_read_seconds"] += perf_counter() - before
            profile["native_weather_read_calls"] += 1
            profile["native_weather_returned_bytes"] += value.nbytes
            dataset = entry["dataset"]
            var = dataset[driver.variable or driver.name]
            chunks = var.chunking()
            if isinstance(chunks, (list, tuple)):
                dates = [entry["time_lookup"][starts[i]] for i in positions if starts[i] in entry["time_lookup"]]
                indices = dict(zip((dataset[name].dimensions[0] for name in self.spec.coordinates),
                                   (lat_indices, lon_indices, dates)))
                blocks = [len(np.unique(np.asarray(indices[axis]) // width))
                          for axis, width in zip(var.dimensions, chunks)]
                profile["native_weather_chunk_payload_bytes"] += int(np.prod(blocks) * np.prod(chunks) * var.dtype.itemsize)
        return value

    def prepare(self, queries, begins, encoder=None):
        before = perf_counter()
        env = self.environment
        self.missing_pairs = 0
        edges = env._year_edges
        anchor = datetime(int(env.years[0]), 1, 1)
        if self.geometry is None:
            entry = self._open(self.drivers[0].path.format(year=anchor.year))
            if (len(entry["lat"]), len(entry["lon"])) != self.shape:
                raise ValueError("Native and compact ERA5 grids have different shapes")
            native = np.flatnonzero(self.compact >= 0)
            row, col = np.divmod(native, self.shape[1])
            if not (np.allclose(entry["lat"][row], self.native_lat) and np.allclose(entry["lon"][col], self.native_lon)):
                raise ValueError("Native and compact ERA5 coordinates differ")
            self.geometry = {key: entry[key] for key in ("lat", "lon", "lat_bounds", "lon_bounds")}
        starts, stops = env._day_ids(begins), env._day_ids([q.end_time for q in queries])
        spans = []
        for query, first, last in zip(queries, starts, stops):
            rows = _axis_indices(self.geometry["lat"], self.geometry["lat_bounds"], query.lat, query.delta_lat,
                                 self.spec.resolution[0], "intersects")
            cols = _axis_indices(self.geometry["lon"], self.geometry["lon_bounds"], query.lon, query.delta_lon,
                                 self.spec.resolution[1], "intersects", longitude=True)
            cells = (rows[:, None] * self.shape[1] + cols).ravel()
            year = edges.searchsorted(first, side="right") - 1
            while len(cells) and first < last:
                right = min(last, edges[year + 1])
                spans.append(np.column_stack((cells * len(env.years) + year, np.full(len(cells), first),
                                              np.full(len(cells), right))))
                first, year = right, year + 1
        if not spans:
            return
        codes, starts, stops = np.concatenate(spans).T
        keys, inverse = np.unique(codes, return_inverse=True)
        first, last = np.full(len(keys), len(env.time), np.int64), np.zeros(len(keys), np.int64)
        np.minimum.at(first, inverse, starts)
        np.maximum.at(last, inverse, stops)
        cell, year = np.divmod(keys, len(env.years))
        rows = self.compact[cell]
        present = rows >= 0
        values = np.full((len(keys), int((last - first).max()), len(self.drivers)), np.nan, np.float32)
        encoder_arrays = None
        if encoder is not None:
            era_year, start, stop = encoder
            num_years = len(env.years)
            raw_codes = rows[present].astype(np.int64) * num_years + year[present]
            encoded_codes = era_year[:, 0].astype(np.int64) * num_years + era_year[:, 1]
            codes, inverse = np.unique(np.r_[raw_codes, encoded_codes], return_inverse=True)
            raw_ids, encoded_ids = np.split(inverse, [len(raw_codes)])
            left, right = np.full(len(codes), len(env.time), np.int64), np.zeros(len(codes), np.int64)
            np.minimum.at(left, inverse, np.r_[first[present], start])
            np.maximum.at(right, inverse, np.r_[last[present], stop])
            dynamic, valid = env._dynamic(codes // num_years, left, right)
            raw, raw_valid = self._select_days(dynamic, valid, left, raw_ids, first[present], last[present])
            values[present, :raw.shape[1]] = np.where(raw_valid, raw, np.nan)
            encoder_arrays = self._select_days(dynamic, valid, left, encoded_ids, start, stop)
            if self.read_profile is not None:
                self.read_profile["shared_era5_cell_years"] += len(inverse) - len(codes)
                self.read_profile["raw_compact_era5_cell_years"] += len(raw_ids)
                self.read_profile["joint_compact_era5_cell_years"] += len(codes)
        elif present.any():
            observed, valid = env._dynamic(rows[present], first[present], last[present])
            values[present, :observed.shape[1]] = np.where(valid, observed, np.nan)
        self.missing_pairs = int((~present).sum())
        if self.missing_pairs:
            if self.read_profile is not None:
                self.read_profile["native_weather_needed_bytes"] += int((last[~present] - first[~present]).sum()) * len(self.drivers) * 4
            self._read_missing(cell, year, first, last, values, ~present, anchor)
        self.batch = keys, first, values, anchor
        if self.read_profile is not None and encoder is not None:
            self.read_profile["joint_weather_prepare_seconds"] += perf_counter() - before
        return encoder_arrays

    @staticmethod
    def _select_days(values, valid, origin, rows, start, stop):
        width = stop - start
        days = np.arange(width.max(initial=0))
        inside = days[None, :] < width[:, None]
        offsets = (start - origin[rows])[:, None] + np.where(inside, days, 0)
        data = values[rows[:, None], offsets]
        data[~inside] = np.nan
        return data, valid[rows[:, None], offsets] & inside[:, :, None]

    def _open(self, path):
        # In a prepared batch read_window only needs the verified native grid
        # descriptors. _read_daily supplies the already assembled values.
        if self.batch is not None:
            return self.geometry
        if self.read_profile is not None and path not in self._files:
            self.read_profile["native_weather_file_opens"] += 1
        return super()._open(path)

    def _read_missing(self, cells, years, first, last, output, missing, anchor):
        lat, lon = np.divmod(cells, self.shape[1])
        by_year = sorted(np.flatnonzero(missing), key=years.__getitem__)
        for year, group in groupby(by_year, key=years.__getitem__):
            indices = list(group)
            calendar_year = int(self.environment.years[year])
            entry = self._open(self.drivers[0].path.format(year=calendar_year))
            dataset = entry["dataset"]
            variable = dataset[self.drivers[0].variable or self.drivers[0].name]
            chunks = variable.chunking()
            # The native products share these on-disk axes. Coalescing inside
            # a spatial chunk avoids decompressing it for every coastal query.
            tile = dict(zip(variable.dimensions, chunks)) if isinstance(chunks, (list, tuple)) else {}
            lat_chunk, lon_chunk = [tile.get(dataset[axis].dimensions[0], 8) for axis in self.spec.coordinates[:2]]
            block = (lat // lat_chunk) * self.shape[1] + lon // lon_chunk
            for _, positions in groupby(sorted(indices, key=block.__getitem__), key=block.__getitem__):
                positions = np.fromiter(positions, dtype=np.int64)
                left, right = first[positions], last[positions]
                low_lat, low_lon = lat[positions].min(), lon[positions].min()
                first_day = left.min()
                days = [anchor + timedelta(days=int(day)) for day in range(first_day, right.max())]
                block_values = self._read_columns(days, np.arange(low_lat, lat[positions].max() + 1),
                                                  np.arange(low_lon, lon[positions].max() + 1), True)
                for i in positions:
                    span = slice(first[i] - first_day, last[i] - first_day)
                    output[i, :last[i] - first[i]] = block_values[span, lat[i] - low_lat, lon[i] - low_lon]

    def _read_daily(self, starts, lat_indices, lon_indices):
        if self.batch is None:
            return super()._read_daily(starts, lat_indices, lon_indices)
        keys, first, values, anchor = self.batch
        cells = (lat_indices[:, None] * self.shape[1] + lon_indices).ravel()
        days = np.fromiter(((date - anchor).days for date in starts), dtype=np.int64)
        years = self.environment._year_edges.searchsorted(days, side="right") - 1
        requested = cells[None, :] * len(self.environment.years) + years[:, None]
        rows = keys.searchsorted(requested)
        if (rows >= len(keys)).any() or not np.array_equal(keys[rows], requested):
            raise ValueError("Batch ERA5 reads do not cover the native RawDrivers window")
        result = values[rows, days[:, None] - first[rows]]
        return result.reshape(len(days), len(lat_indices), len(lon_indices), len(self.drivers))


class GlobalPhysicsCollator:
    def __init__(self, raw, environment_path, fallback_path, identity, pixel_batch_size, profile, *, mode="both",
                 optimize=True, rectangle_index=None, aggregate=None, raw_rows=None):
        self.raw = raw
        self.aggregate = aggregate
        self.raw_rows = raw_rows
        self.weather = self.gatherer = None
        self.environment = Environment(environment_path)
        env = self.environment
        # Share the small immutable static tables with forked readers. Dynamic
        # values are read on demand and assembled only once per ERA5 cell-year.
        for key in ("soil_continuous", "soil_continuous_valid", "era5_index", "coarse_index",
                    "coarse_continuous", "coarse_continuous_valid", "static_categorical", "static_categorical_valid"):
            env._static[key] = env._take(key, slice(None))
        self.members = lru_cache(maxsize=4096)(SoilGrid(env).members)
        self.rectangles = {}
        if optimize and rectangle_index is not None:
            with np.load(rectangle_index, allow_pickle=False) as index:
                if json.loads(index["identity"].item()) != rectangle_index_identity(identity):
                    raise ValueError("Rectangle index differs from the Global Environment or geometry implementation")
                ids, offsets = index["ids"], index["offsets"]
                self.rectangles = {tuple(bounds): ids[left:right]
                                   for bounds, left, right in zip(index["coordinates"], offsets[:-1], offsets[1:])}
        self.fallback = None
        self.fallback_options = (fallback_path, identity)
        self.pixel_batch_size = pixel_batch_size
        self.profile = profile
        self.mode = mode
        self.optimize = optimize
        self.source_profile = Counter()
        env.close()

    def _open_native_raw(self):
        if self.gatherer is not None:
            return
        raw = self.raw
        sources = build_data_sources(raw.registry, raw.sampling)
        self.weather = BatchWeather(raw.registry, self.environment, raw.sampling)
        sources["era5_daily"] = self.weather
        self.gatherer = MultiResolutionGatherer(raw.registry, sources, raw.sampling)
        if self.profile:
            for name, source in sources.items():
                if name != "era5_daily":
                    original = source.read_window

                    def timed(*args, read=original, key=name, **kwargs):
                        started = perf_counter()
                        result = read(*args, **kwargs)
                        self.source_profile[f"{key}_prepare_seconds"] += perf_counter() - started
                        self.source_profile[f"{key}_window_requests"] += 1
                        return result

                    source.read_window = timed

    def close(self):
        if self.gatherer is not None:
            self.gatherer.close()
        if self.aggregate is not None:
            self.aggregate.close()
        self.environment.close()
        if self.fallback is not None:
            self.fallback.close()

    def _nc(self, ids, owners, starts, stops, n_queries, weather=None):
        env = self.environment
        edges = env._year_edges
        unique, pixel_ids = np.unique(ids, return_inverse=True)
        static = env._locations(env._soil_rows(unique), metadata=not self.optimize)
        left, stops = starts[owners].copy(), stops[owners]
        pieces = []
        while (active := np.flatnonzero(left < stops)).size:
            years = np.searchsorted(edges, left[active], side="right") - 1
            january, right = edges[years], np.minimum(stops[active], edges[years + 1])
            pieces.append(np.column_stack((active, years, left[active] - january, right - january)))
            left[active] = right
        pixel, year, begin, end = np.concatenate(pieces).T
        sequences, inverse = np.unique(np.column_stack((pixel_ids[pixel], year)), axis=0, return_inverse=True)
        lengths = np.zeros(len(sequences), np.int64)
        np.maximum.at(lengths, inverse, end)
        order = lengths.argsort(kind="stable")
        remap = np.empty_like(order)
        remap[order] = np.arange(len(order))
        sequences, lengths, inverse = sequences[order], lengths[order], remap[inverse]
        pixels, years = sequences.T
        era_year, era = np.unique(np.column_stack((static["era5_index"][pixels], years)), axis=0, return_inverse=True)
        last = np.zeros(len(era_year), np.int64)
        np.maximum.at(last, era, lengths)
        january = edges[era_year[:, 1]]
        if weather is None:
            dynamic, dynamic_valid = env._dynamic(era_year[:, 0], january, january + last)
        else:
            dynamic, dynamic_valid = self.weather.prepare(*weather, encoder=(era_year, january, january + last))
        # Fixed length buckets keep cuDNN workspace reuse bounded while
        # retaining the true per-pixel prefix and query masks.
        prefix_lengths = np.minimum(((lengths + 31) // 32) * 32, 366)
        padding = int(prefix_lengths[-1]) - dynamic.shape[1]
        if padding:
            dynamic = np.pad(dynamic, ((0, 0), (0, padding), (0, 0)), constant_values=np.nan)
            dynamic_valid = np.pad(dynamic_valid, ((0, 0), (0, padding), (0, 0)))
        annual_rows = env._annual_row[edges[:-1]]
        static = {key: value for key, value in static.items() if key.startswith("static_")}
        # Prefix counts let us test the interval's own driver validity without
        # expanding a history for every repeated pixel/query occurrence.
        observed_daily = np.pad(dynamic_valid.any(-1).cumsum(axis=1, dtype=np.int16), ((0, 0), (1, 0)))
        observed = np.zeros(len(ids), bool)
        seq_era = era[inverse]
        selected = pixels[inverse]
        data_valid = (static["static_continuous_valid"][selected].any(-1)
                      | static["static_categorical_valid"][selected].any(-1)
                      | env._annual_valid[annual_rows[year]].any(-1)
                      | (observed_daily[seq_era, end] > observed_daily[seq_era, begin]))
        np.logical_or.at(observed, pixel, data_valid)
        counts = np.bincount(owners[observed], minlength=n_queries)
        by_sequence = inverse.argsort(kind="stable")
        ordered_index = inverse[by_sequence]
        micro = []
        for first in range(0, len(sequences), self.pixel_batch_size):
            stop = min(first + self.pixel_batch_size, len(sequences))
            lo, hi = ordered_index.searchsorted((first, stop))
            positions = by_sequence[lo:hi]
            width = end[positions] - begin[positions]
            micro.append({"limits": [first, stop, int(prefix_lengths[stop - 1]), int(width.max())],
                          "sequence": torch.from_numpy(inverse[positions] - first),
                          "start": torch.from_numpy(begin[positions]), "length": torch.from_numpy(width),
                          "pixel": torch.from_numpy(pixel[positions])})
        arrays = {"owners": owners, "observed": observed, "duration": stops - starts[owners],
                  "soil": pixels.copy(), "era": era, "year": years.copy(), "lengths": lengths, "dynamic": dynamic,
                  "dynamic_valid": dynamic_valid, "annual": env._annual[annual_rows],
                  "annual_valid": env._annual_valid[annual_rows]}
        prepared = {key: torch.from_numpy(value) for key, value in arrays.items()}
        prepared["static"] = {key: torch.from_numpy(value) for key, value in static.items()}
        prepared["micro"] = micro
        reuse = {"pixel_query_years": len(pixel), "unique_pixel_years": len(sequences),
                 "unique_era5_years": len(era_year), "era5_read_bytes": env.read_bytes, "era5_read_calls": env.read_calls,
                 "encoder_gru_steps_padded": sum((stop - start) * prefix
                                                 for part in micro for start, stop, prefix, _ in [part["limits"]])}
        return prepared, counts, reuse

    def _embedding_inputs(self, queries, samples, weather=None):
        if any(q.start_time.time() != time.min or q.end_time.time() != time.min for q in queries):
            raise ValueError("Global queries require UTC midnight boundaries")
        starts = self.environment._day_ids([q.start_time for q in queries])
        stops = self.environment._day_ids([q.end_time for q in queries])
        if (starts < 0).any() or (stops > len(self.environment.time)).any() or (stops <= starts).any():
            raise ValueError("Global query lies outside the available calendar")
        started = perf_counter()
        members = []
        index_hits = 0
        for q in queries:
            bounds = q.lat, q.lon, q.delta_lat, q.delta_lon
            if bounds in self.rectangles:
                members.append(self.rectangles[bounds])
                index_hits += 1
            else:
                members.append(self.members(*bounds))
        mapping_seconds = perf_counter() - started
        lengths = np.array([len(row) for row in members])
        missing = np.flatnonzero(lengths == 0)
        rectangles = [i for i in missing if not queries[i].is_point]
        if rectangles:
            examples = [(samples[i]["product"], queries[i]) for i in rectangles[:5]]
            raise ValueError(f"No mapped 5 km pixels for {len(rectangles)}/{len(queries)} labeled rectangles: {examples}")
        prepared, counts, reuse = {}, np.zeros(len(queries), dtype=np.int64), {}
        if lengths.sum():
            self.environment.read_bytes = self.environment.read_calls = 0
            owners = np.repeat(np.arange(len(queries)), lengths)
            prepared["nc"], counts, reuse = self._nc(np.concatenate(members), owners, starts, stops, len(queries), weather)
        if len(missing):
            directory, identity = self.fallback_options
            if directory is None:
                raise ValueError("Missing native Point coverage requires point_fallback_dir")
            if self.fallback is None:
                self.fallback = NativePointFallback(
                    self.environment, self.raw.registry, self.raw.sampling, directory, identity, persist=False)
            prepared["point"] = []
            edges = self.environment._year_edges
            next_start = starts.copy()
            active = missing
            while len(active):
                years = edges.searchsorted(next_start[active], side="right") - 1
                january, right = edges[years], np.minimum(edges[years + 1], stops[active])
                coordinates = [(queries[i].lat, queries[i].lon) for i in active]
                raw = self.fallback.get_sequences(coordinates, january, right)
                left, end = next_start[active] - january, right - january
                observed = _observed(raw) & (np.arange(raw["time_valid"].shape[1]) >= left[:, None])
                counts[active] |= observed.any(1)
                prepared["point"].append({
                    "raw": {key: torch.from_numpy(raw[key]) for key in (*DRIVER_KEYS, "time_valid")},
                    "starts": torch.from_numpy(left), "ends": torch.from_numpy(end),
                    "owners": torch.from_numpy(active), "duration": torch.from_numpy(end - left),
                })
                next_start[active] = right
                active = active[right < stops[active]]
            prepared["point_owners"] = torch.from_numpy(missing)
            prepared["point_duration"] = torch.from_numpy(stops[missing] - starts[missing])
        if (counts == 0).any():
            raise ValueError(f"No observed environment for labeled queries: {[queries[i] for i in np.flatnonzero(counts == 0)[:5]]}")
        return prepared | {"counts": torch.from_numpy(counts)}, reuse | {"mapping_seconds": mapping_seconds,
                                                                        "rectangle_index_hits": index_hits}

    def __call__(self, samples):
        begin = perf_counter()
        queries = [sample["query"] for sample in samples]
        if not all(sample["quality_mask"] for sample in samples):
            raise ValueError("An indexed batch contains an invalid label")
        env = self.environment
        rectangles = all(not q.is_point for q in queries)
        cached = None
        lookup_seconds = 0.
        raw_queries = queries
        if self.raw_rows is not None and not rectangles and self.mode != "ae":
            started = perf_counter()
            cached = [self.raw_rows.get(key) for key in EmbeddingCache.keys(samples)]
            missing = [i for i, row in enumerate(cached) if row is None]
            hits = [i for i, row in enumerate(cached) if row is not None]
            raw_queries = [queries[i] for i in missing]
            lookup_seconds = perf_counter() - started
        aggregate = self.aggregate if self.mode != "ae" and rectangles else None
        native_raw = self.mode != "ae" and aggregate is None and bool(raw_queries)
        if native_raw:
            self._open_native_raw()
        if self.profile:
            self.source_profile.clear()
            env.read_profile = Counter()
            if native_raw:
                self.weather.read_profile = Counter()
        prepared, reuse = {}, {}
        weather = None
        if native_raw and rectangles:
            weather = queries, [self.gatherer.sequence_start(q, None, None) for q in queries]
        shared_weather = self.optimize and self.mode == "both" and weather is not None
        before_nc = perf_counter()
        fallback_reads = self.fallback.source_reads if self.fallback is not None else 0
        if self.mode != "raw":
            prepared, reuse = self._embedding_inputs(queries, samples, weather if shared_weather else None)
        after_nc = perf_counter()
        if self.profile:
            reuse.update({f"encoder_nc_{key}": value for key, value in env.read_profile.items()})
            env.read_profile.clear()
            env.read_bytes = env.read_calls = 0
        if aggregate is not None:
            after_weather = after_nc
            contexts = aggregate.contexts(queries)
            after_read = perf_counter()
            prepared["raw"] = aggregate.extract(contexts)
            reuse["raw_preaggregated_queries"] = len(queries)
        elif native_raw:
            if weather is not None:
                if not shared_weather:
                    self.weather.prepare(*weather)
                reuse["raw_era5_source_fallback_pairs"] = self.weather.missing_pairs
            after_weather = perf_counter()
            try:
                contexts = self.gatherer.gather_sequences(raw_queries)
            finally:
                self.weather.batch = None
            after_read = perf_counter()
            prepared["raw"] = self.raw.extract(contexts)
        else:
            after_weather = after_read = after_nc
        if cached is not None:
            started = perf_counter()
            rows = torch.empty((len(samples), self.raw.latent_dim), dtype=torch.float32)
            if hits:
                rows[hits] = torch.from_numpy(np.stack([cached[i] for i in hits]))
            if missing:
                rows[missing] = prepared["raw"]
            prepared["raw"] = rows
            lookup_seconds += perf_counter() - started
        end = perf_counter()
        batch = {key: [sample[key] for sample in samples]
                 for key in ("query", "product", "source", "site_id", "spatial_support", "temporal_support")}
        batch.update(target=torch.tensor([sample["target"] for sample in samples], dtype=torch.float32),
                     target_type=torch.tensor([TARGET_TYPES[sample["target_type"]] for sample in samples]),
                     quality_mask=torch.ones(len(samples), dtype=torch.bool),
                     sample_weight=torch.tensor([sample["sample_weight"] for sample in samples], dtype=torch.float32))
        batch["environment"] = prepared
        if self.profile:
            batch["profile"] = {"environment_read_seconds": after_read - begin, "nc_prepare_seconds": after_nc - before_nc,
                                "raw_read_seconds": after_read - after_nc, "raw_extract_seconds": end - after_read,
                                "raw_cache_seconds": lookup_seconds, "raw_cache_hits": len(hits) if cached is not None else 0,
                                "fallback_source_reads": (self.fallback.source_reads - fallback_reads
                                                          if self.fallback is not None else 0),
                                "raw_weather_prepare_seconds": after_weather - after_nc,
                                "raw_gather_seconds": after_read - after_weather,
                                "label_read_seconds": samples[0].get("label_read_seconds", 0.),
                                "raw_nc_read_calls": env.read_calls, "raw_nc_read_bytes": env.read_bytes,
                                **{f"raw_nc_{key}": value for key, value in env.read_profile.items()},
                                **reuse, **self.source_profile, **(self.weather.read_profile if native_raw else {})}
        return batch
