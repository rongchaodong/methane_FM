"""Read and cache native site-year inputs for points outside the Task 1 soil index."""

from datetime import datetime
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .environment import ANNUAL, CATEGORY_FILL, DYNAMIC, FEATURES, STATIC_CATEGORICAL, STATIC_CONTINUOUS
from .sources import build_data_sources, driver_inventory
from .specs import QuerySpec


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class NativePointFallback:
    """Use the source readers at the observation coordinate, with Task 1 calendar semantics."""

    def __init__(self, environment, registry, sampling, directory, data_identity, *, persist=True):
        self.environment, self.registry, self.sampling = environment, registry, sampling
        self.sources = None
        self.persist = persist
        self.source_reads = self.disk_hits = 0
        self.fingerprint = _digest({"version": "native-point-year-v1", "environment": data_identity,
                                    "registry": registry.to_dict(),
                                    "source_files": driver_inventory(registry, hash_small=False)})
        self.directory = Path(directory) / self.fingerprint
        self._year = lru_cache(maxsize=128)(self._cached_year)
        self._static = lru_cache(maxsize=1024)(self._read_static)
        for group, names in FEATURES.items():
            for name, expected in zip(names, environment.units[group]):
                units = "1" if name in STATIC_CATEGORICAL else registry.drivers[name].units
                if units and units != expected:
                    raise ValueError(f"{name}: source units {units!r} differ from Task 1 units {expected!r}")

    def close(self):
        if self.sources is not None:
            for source in self.sources.values():
                source.close()
            self.sources = None
        self._year.cache_clear()
        self._static.cache_clear()

    def _source(self, name):
        if self.sources is None:
            self.sources = build_data_sources(self.registry, self.sampling)
        return self.sources[self.registry.drivers[name].source]

    def _read_static(self, lat, lon):
        year = int(self.environment.years[0])
        start, stop = datetime(year, 1, 1), datetime(year, 1, 2)
        query = QuerySpec(lat, lon, start, stop)
        observed = {}
        for name in ("Bd", "clelev"):
            block = self._source(name).read_window(query, start, stop)
            if len(block) > 1:
                raise ValueError("A native point returned more than one static cell")
            if len(block):
                observed.update(zip(block.driver_names, zip(block.values[0], block.variable_mask[0])))
        soil = [observed.get(name, (np.nan, False)) for name in STATIC_CONTINUOUS]
        raw_ids, valid_ids = zip(*(observed.get(name, (np.nan, False)) for name in STATIC_CATEGORICAL))
        raw_ids = np.asarray(raw_ids)
        ids = np.where(np.isfinite(raw_ids), raw_ids, CATEGORY_FILL).astype(np.int16)
        return {"static_continuous": np.array([item[0] for item in soil], np.float32),
                "static_continuous_valid": np.array([item[1] for item in soil], bool),
                "static_categorical": ids, "static_categorical_valid": np.asarray(valid_ids, bool)}

    def _read_year(self, lat, lon, index):
        environment = self.environment
        year = int(environment.years[index])
        first, stop = environment._year_edges[index:index + 2]
        start, end = datetime(year, 1, 1), datetime(year + 1, 1, 1)
        query = QuerySpec(lat, lon, start, end)
        block = self._source(DYNAMIC[0]).read_window(query, start, end, allow_missing_dates=True)
        days = stop - first
        dynamic = np.full((days, len(DYNAMIC)), np.nan, np.float32)
        dynamic_valid = np.zeros(dynamic.shape, bool)
        if len(block):
            if not np.array_equal(block.metadata[:, 4], environment.time[first:stop]):
                raise ValueError(f"Native daily calendar differs from Task 1 for {lat}, {lon}, {year}")
            columns = [block.driver_names.index(name) for name in DYNAMIC]
            dynamic, dynamic_valid = block.values[:, columns], block.variable_mask[:, columns]
        # The NC calendar determines visibility. Read the values independently
        # from the original annual tables, including the initial masked year.
        source = self._source(ANNUAL[0])
        tables = {driver.name: table for driver, table in zip(source.drivers, source.tables)}
        visible = int(environment._annual_row[first])
        annual = (np.full(len(ANNUAL), np.nan, np.float32) if visible < 0 else
                  np.array([tables[name].get(int(environment.years[visible]), np.nan) for name in ANNUAL], np.float32))
        return {**self._static(lat, lon), "dynamic": dynamic, "dynamic_valid": dynamic_valid,
                "annual": annual, "annual_valid": np.isfinite(annual)}

    def _cached_year(self, lat, lon, index):
        path = self.directory / f"{_digest([lat, lon, int(self.environment.years[index])])}.npz"
        if not path.is_file():
            if not self.persist:
                self.source_reads += 1
                return self._read_year(lat, lon, index)
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / ".write.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.is_file():
                    data = self._read_year(lat, lon, index)
                    with NamedTemporaryFile(dir=self.directory, prefix=".site-year-", delete=False) as stream:
                        stage = Path(stream.name)
                        try:
                            np.savez(stream, **data)
                            stream.flush()
                            os.fsync(stream.fileno())
                            stage.replace(path)
                        finally:
                            stage.unlink(missing_ok=True)
                    self.source_reads += 1
                    return data
        with np.load(path, allow_pickle=False) as stored:
            data = dict(stored)
        self.disk_hits += 1
        return data

    def get_sequences(self, coordinates, starts, stops):
        """Assemble the Task 2 model fields and Task 1 day IDs for batched intervals."""
        dates = self.environment.dates
        edges = self.environment._year_edges
        coordinates = np.atleast_2d(coordinates)
        starts, stops, _ = np.broadcast_arrays(self.environment._day_ids(starts), self.environment._day_ids(stops),
                                              np.empty(len(coordinates)))
        if starts.ndim != 1 or len(starts) != len(coordinates) or not len(starts):
            raise ValueError("A fallback batch requires one or more coordinates and matching time windows")
        if np.any(starts < 0) or np.any(stops > len(dates)) or np.any(stops <= starts):
            raise IndexError("Fallback window is outside the Task 1 calendar or has nonpositive length")
        day_ids = starts[:, None] + np.arange(int((stops - starts).max()))
        time_valid = day_ids < stops[:, None]
        day_ids = np.where(time_valid, day_ids, -1).astype(np.int32)
        result = {"day_id": day_ids, "date": np.where(time_valid, dates[day_ids], np.datetime64("NaT", "D")),
                  "time_valid": time_valid}
        for name, drivers in FEATURES.items():
            shape = (len(starts),) if name.startswith("static_") else day_ids.shape
            categorical = name == "static_categorical"
            result[name] = np.full((*shape, len(drivers)), CATEGORY_FILL if categorical else np.nan,
                                   np.int16 if categorical else np.float32)
            result[f"{name}_valid"] = np.zeros(result[name].shape, bool)
        for i, ((lat, lon), first, stop) in enumerate(zip(coordinates, starts, stops)):
            year = int(edges.searchsorted(first, side="right") - 1)
            begin = first
            while begin < stop:
                end = min(stop, edges[year + 1])
                year_data = self._year(float(lat), float(lon), year)
                target = slice(begin - first, end - first)
                origin = slice(begin - edges[year], end - edges[year])
                for key, values in year_data.items():
                    if key.startswith("static_"):
                        result[key][i] = values
                    else:
                        result[key][i, target] = values[origin] if key.startswith("dynamic") else values
                begin, year = end, year + 1
        return result

    def get_points(self, coordinates, days):
        days = self.environment._day_ids(days)
        raw = self.get_sequences(coordinates, days, days + 1)
        return {key: value if key.startswith("static_") else value[:, 0] for key, value in raw.items()}
