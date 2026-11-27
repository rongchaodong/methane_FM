"""Gather native environmental windows without interpolation or spatial subsampling."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from .specs import DEFAULT_MAX_TOKENS, EPOCH, QuerySpec, TokenBlock, as_datetime


@dataclass
class GatheredContext:
    query: QuerySpec
    blocks: list[TokenBlock]


@dataclass
class GatheredSequence:
    query: QuerySpec
    start_time: datetime
    storage: list[TokenBlock]

    @property
    def history_length(self):
        return max(0, (self.query.start_time - self.start_time).days)

    @property
    def blocks(self):
        """Expose only this sample's observations from the shared native window."""
        start, end = (self.start_time - EPOCH).days, (self.query.end_time - EPOCH).days
        latest = {block.source: block for block in self.storage if not block.static_mask[0]
                  and block.metadata[0, 5] - block.metadata[0, 4] > 1 and block.metadata[0, 5] <= start}
        blocks = []
        for block in self.storage:
            if block.static_mask[0]:
                blocks.append(block)
            elif block.metadata[0, 5] - block.metadata[0, 4] == 1:
                keep = (block.metadata[:, 4] >= start) & (block.metadata[:, 5] <= end)
                if keep.all():
                    blocks.append(block)
                elif keep.any():
                    blocks.append(block.select(np.flatnonzero(keep)))
            elif block.metadata[0, 5] < end and (block.metadata[0, 5] > start or latest.get(block.source) is block):
                blocks.append(block)
        return blocks


class MultiResolutionGatherer:
    def __init__(self, registry, sources, sampling=None):
        self.registry, self.sources = registry, sources
        sampling = sampling or {}
        self.history_days = sampling.get("history_days", 90)
        self.max_tokens = int(sampling.get("max_tokens", DEFAULT_MAX_TOKENS))
        self.max_daily_tokens = int(sampling.get("max_daily_tokens", DEFAULT_MAX_TOKENS))
        self.daily_start = as_datetime(sampling["daily_start"]) if sampling.get("daily_start") else None
        self.spatial_selection = sampling.get("spatial_selection", "intersects")
        self._static = OrderedDict()
        self._static_cache_entries = int(sampling.get("static_cache_entries", 256))
        if self.history_days <= 0 or min(self.max_tokens, self.max_daily_tokens) < 1:
            raise ValueError("history_days and token budgets must be positive")
        if self.daily_start and self.daily_start.time() != datetime.min.time():
            raise ValueError("daily_start must be a UTC midnight")
        if self.spatial_selection not in {"centers", "intersects"}:
            raise ValueError("spatial_selection must be centers or intersects")
        if set(registry.sources) - set(sources):
            raise ValueError("A data source implementation is required for each registered source")

    def gather(self, query, *, start_time=None, end_time=None, include_static=True, daily_start=None):
        """Default to history ending at query.start_time; targets pass an explicit window.

        Global annual tables are slow context covariates. Like static grids, they are
        excluded when include_static=False, so future targets cannot read them.
        """
        start = as_datetime(start_time) if start_time is not None else query.start_time - timedelta(days=self.history_days)
        end = as_datetime(end_time) if end_time is not None else query.start_time
        if end <= start:
            raise ValueError("Gather requires start_time < end_time")
        daily_start = as_datetime(daily_start) if daily_start is not None else None
        blocks, count = [], 0
        for name, source in self.sources.items():
            spec = self.registry.sources[name]
            global_annual = spec.frequency == "annual" and not spec.coordinates
            if not include_static and (spec.frequency == "static" or global_annual):
                continue
            source_start = max(start, daily_start) if daily_start is not None and spec.frequency == "daily" else start
            if source_start >= end:
                continue
            block = source.read_window(query, source_start, end, self.spatial_selection,
                                       max_tokens=self.max_tokens - count)
            if spec.frequency != "static" and len(block):
                start_day, end_day = ((value - EPOCH).total_seconds() / 86400 for value in (start, end))
                outside = ((block.metadata[:, 4] >= end_day) | (block.metadata[:, 5] > end_day)
                           | (block.metadata[:, 5] <= block.metadata[:, 4]))
                if not global_annual:
                    outside |= block.metadata[:, 4] < start_day
                if outside.any():
                    raise ValueError(f"{name}: dynamic token support lies outside the requested causal window")
            valid = block.variable_mask & np.isfinite(block.values)
            block.variable_mask = valid
            block = block.select(np.flatnonzero(valid.any(axis=1)))
            count += len(block)
            if count > self.max_tokens:
                raise ValueError("Native query exceeds max_tokens; increase the budget or reduce the query window")
            if len(block):
                blocks.append(block)
        return GatheredContext(query, blocks)

    def sequence_start(self, query, history_days, daily_start):
        history_days = self.history_days if history_days is None else history_days
        if history_days < 0 or any(date.time() != datetime.min.time() for date in (query.start_time, query.end_time)):
            raise ValueError("Daily sequences require nonnegative history and UTC midnight query boundaries")
        start = query.start_time - timedelta(days=history_days)
        for cutoff in filter(None, (self.daily_start, daily_start)):
            cutoff = as_datetime(cutoff)
            if cutoff.time() != datetime.min.time():
                raise ValueError("daily_start must be a UTC midnight")
            start = max(start, cutoff)
        if start >= query.end_time:
            raise ValueError("Query ends before the available daily environment")
        return start

    def gather_sequence(self, query, *, history_days=None, daily_start=None, target_source=None):
        """Read native days up to the query end and carry only completed annual observations."""
        start = self.sequence_start(query, history_days, daily_start)
        return GatheredSequence(query, start, self._read_sequence(query, start, query.end_time, target_source))

    def gather_sequences(self, queries, *, history_days=None, daily_start=None, target_source=None):
        """Share raw windows within a batch of overlapping queries at the same location and support."""
        groups = defaultdict(list)
        for index, query in enumerate(queries):
            key = (query.lat, query.lon, query.delta_lat, query.delta_lon)
            groups[key].append((self.sequence_start(query, history_days, daily_start), index, query))
        result = [None] * len(queries)
        for requests in groups.values():
            requests.sort(key=lambda item: item[0])
            start, end = requests[0][0], requests[0][2].end_time
            offset = 0
            for right, (begin, _, query) in enumerate(requests):
                if begin > end:
                    self._share_sequence(requests[offset:right], start, end, target_source, result)
                    offset, start, end = right, begin, query.end_time
                else:
                    end = max(end, query.end_time)
            self._share_sequence(requests[offset:], start, end, target_source, result)
        return result

    def _share_sequence(self, requests, start, end, target_source, result):
        storage = self._read_sequence(requests[0][2], start, end, target_source)
        for begin, index, query in requests:
            result[index] = GatheredSequence(query, begin, storage)

    def _read_sequence(self, query, start, end, target_source):
        if target_source is not None and self.registry.sources[target_source].frequency != "daily":
            raise ValueError("The JEPA target source must be daily")
        days = (end - start).days
        blocks = []
        for name, source in self.sources.items():
            if target_source is not None and name != target_source:
                continue
            spec = self.registry.sources[name]
            if spec.frequency == "daily":
                windows = [source.read_window(query, start, end, self.spatial_selection,
                                              max_tokens=days * self.max_daily_tokens,
                                              allow_missing_dates=True)]
            elif spec.frequency == "annual":
                # At midnight of each day, use the most recent completed calendar year.
                years = range(start.year, (end - timedelta(days=1)).year + 1)
                windows = [source.read_window(query, datetime(year - 1, 1, 1), datetime(year, 1, 1),
                                              self.spatial_selection, max_tokens=self.max_daily_tokens)
                           for year in years]
            else:
                key = (name, query.lat, query.lon, query.delta_lat, query.delta_lon)
                if key not in self._static:
                    block = source.read_window(query, start, end, self.spatial_selection, max_tokens=self.max_daily_tokens)
                    valid = block.variable_mask & np.isfinite(block.values)
                    rows = np.flatnonzero(valid.any(axis=1))
                    block = block.select(rows)
                    block.variable_mask = valid[rows]
                    self._static[key] = block
                    if len(self._static) > self._static_cache_entries:
                        self._static.popitem(last=False)
                else:
                    self._static.move_to_end(key)
                    block = self._static[key]
                if len(block):
                    blocks.append(block)
                continue
            last_annual_end = None
            for block in windows:
                if not len(block):
                    continue
                if spec.frequency == "daily":
                    start_day, end_day = (date - EPOCH for date in (start, end))
                    if np.any((block.metadata[:, 4] < start_day.days) | (block.metadata[:, 5] > end_day.days)
                              | (block.metadata[:, 5] != block.metadata[:, 4] + 1)):
                        raise ValueError(f"{name}: daily token lies outside the requested window")
                elif spec.frequency == "annual":
                    available_at = block.metadata[:, 5].max()
                    if available_at == last_annual_end:
                        continue
                    last_annual_end = available_at
                valid = block.variable_mask & np.isfinite(block.values)
                valid_rows = np.flatnonzero(valid.any(axis=1))
                if len(valid_rows):
                    block = block.select(valid_rows)
                    block.variable_mask = valid[valid_rows]
                    blocks.append(block)
        return blocks

    def close(self):
        self._static.clear()
        for source in self.sources.values():
            source.close()

    __call__ = gather
