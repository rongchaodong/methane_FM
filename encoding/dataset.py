"""Build historical contexts and future targets at configurable resolutions."""

from datetime import timedelta

import numpy as np
import torch
from torch.utils.data import Dataset

from .gather import GatheredSequence
from .specs import EPOCH, QuerySpec, as_datetime, time_metadata


FUTURE_DAYS = (1, 30)


def build_queries(config):
    """Build anchors from explicit queries or from locations and a date range."""
    if isinstance(config, list):
        return [QuerySpec(**item) for item in config]
    start, stop = as_datetime(config["start_time"]), as_datetime(config["end_time"])
    stride = timedelta(days=config.get("stride_days", 1))
    durations = [timedelta(days=days) for days in config.get("context_days", [config.get("query_days", 1)])]
    if not durations or min(stride, *durations) <= timedelta(0):
        raise ValueError("Query stride and duration must be positive.")
    queries = []
    while start + min(durations) <= stop:
        queries.extend(QuerySpec(**location, start_time=start, end_time=start + duration)
                       for duration in durations if start + duration <= stop for location in config["locations"])
        start += stride
    return queries


def _next_month(start):
    return start.replace(year=start.year + (start.month == 12), month=start.month % 12 + 1)


def future_query(anchor, target):
    """Use the requested lead time, then align monthly targets to calendar months."""
    horizon = target.get("horizon_days", 1)
    if horizon < 0:
        raise ValueError("Target horizon_days must be nonnegative.")
    start = anchor.start_time + timedelta(days=horizon)
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    period = target.get("period", "day")
    if period == "month":
        month_start = midnight.replace(day=1)
        start = month_start if start == month_start else _next_month(month_start)
        end = _next_month(start)
    elif period == "day":
        start = midnight + timedelta(days=int(start != midnight))
        end = start + timedelta(days=target.get("duration_days", 1))
    else:
        raise ValueError(f"Unknown target period: {period!r}. Use 'day' or 'month'.")
    delta_lat, delta_lon = target.get("spatial_support", (anchor.delta_lat, anchor.delta_lon))
    return QuerySpec(anchor.lat, anchor.lon, start, end, delta_lat, delta_lon)


def future_window(query, days):
    return QuerySpec(query.lat, query.lon, query.end_time, query.end_time + timedelta(days=days),
                     query.delta_lat, query.delta_lon)


class EnvironmentalJEPADataset(Dataset):
    def __init__(self, gatherer, queries, future_targets=(), *, target_source=None):
        if not future_targets and target_source is None:
            raise ValueError("At least one future target is required.")
        self.gatherer = gatherer
        self.queries = queries
        self.future_targets = future_targets
        self.target_source = target_source
        if target_source is not None and gatherer.registry.sources[target_source].frequency != "daily":
            raise ValueError("The JEPA target source must be daily")

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        queries = [index if isinstance(index, QuerySpec) else self.queries[index] for index in indices]
        if self.target_source is None:
            return [self._legacy_sample(query) for query in queries]
        contexts = self.gatherer.gather_sequences(queries)
        targets = self.gatherer.gather_sequences([future_window(query, max(FUTURE_DAYS)) for query in queries],
                                                 history_days=0, target_source=self.target_source)
        samples = []
        for query, context, target in zip(queries, contexts, targets):
            short = GatheredSequence(future_window(query, min(FUTURE_DAYS)), target.start_time, target.storage)
            has_daily = any(self.gatherer.registry.sources[block.source].frequency == "daily" for block in context.blocks)
            samples.append({"context": context, "targets": [short, target]} if has_daily and short.blocks else None)
        return samples

    def _legacy_sample(self, query):
        context = self.gatherer.gather(query)
        if not any(
            self.gatherer.registry.sources[block.source].frequency == "daily"
            for block in context.blocks
        ):
            return None
        targets = []
        for spec in self.future_targets:
            future = future_query(query, spec)
            target = self.gatherer.gather(future, start_time=future.start_time,
                                          end_time=future.end_time, include_static=False)
            if not any(
                self.gatherer.registry.sources[block.source].frequency == "daily"
                for block in target.blocks
            ):
                return None
            targets.append(target)
        return {"context": context, "targets": targets}


class EnvironmentalCollator:
    """Pad variable-length context and target batches for attention."""

    def __init__(self, registry):
        self.driver_ids = {name: index for index, name in enumerate(registry.drivers)}
        self.source_ids = {name: index for index, name in enumerate(registry.sources)}
        self.frequencies = {name: source.frequency for name, source in registry.sources.items()}

    def collate_contexts(self, contexts):
        if isinstance(contexts[0], GatheredSequence):
            return self.collate_sequences(contexts)
        batch_size = len(contexts)
        token_count = max(sum(map(len, item.blocks)) for item in contexts)
        if any(not item.blocks for item in contexts):
            raise ValueError("A query returned no valid environmental observations.")
        values = torch.zeros(batch_size, token_count, len(self.driver_ids))
        valid = torch.zeros_like(values, dtype=torch.bool)
        metadata = torch.zeros(batch_size, token_count, 9)
        static = torch.zeros(batch_size, token_count, dtype=torch.bool)
        sources = torch.zeros(batch_size, token_count, dtype=torch.long)
        for row, context in enumerate(contexts):
            offset = 0
            for block in context.blocks:
                span = slice(offset, offset + len(block))
                ids = [self.driver_ids[name] for name in block.driver_names]
                values[row, span, ids] = torch.from_numpy(block.values)
                valid[row, span, ids] = torch.from_numpy(block.variable_mask)
                metadata[row, span] = torch.from_numpy(block.metadata)
                static[row, span] = torch.from_numpy(block.static_mask)
                sources[row, span] = self.source_ids[block.source]
                offset += len(block)
        return {
            "query": torch.from_numpy(np.stack([item.query.metadata() for item in contexts])),
            "values": values,
            "variable_mask": valid,
            "metadata": metadata,
            "static_mask": static,
            "source_ids": sources,
            "token_mask": valid.any(dim=-1),
        }

    def collate_sequences(self, contexts):
        """Store native rows once and index them by daily query and sequence step."""
        lengths = [(item.query.end_time - item.start_time).days for item in contexts]
        sequence_days = np.full((len(contexts), max(lengths)), -1, dtype=np.int64)
        day_queries, day_tokens, token_blocks = [], [], []
        token_offset = 0
        groups = {}
        for row, item in enumerate(contexts):
            q = item.query
            location = (q.lat, q.lon, q.delta_lat, q.delta_lon)
            groups.setdefault((location, id(item.storage)), []).append(row)

        for (location, _), rows in groups.items():
            start = min(contexts[row].start_time for row in rows)
            end = max(contexts[row].query.end_time for row in rows)
            starts = [start + timedelta(days=step) for step in range((end - start).days)]
            temporal = time_metadata(starts, starts[1:] + [end])
            day_offset = sum(len(group) for group in day_queries)
            day_queries.append(np.column_stack((np.broadcast_to(location, (len(starts), 4)), temporal)))
            for row in rows:
                first = day_offset + (contexts[row].start_time - start).days
                sequence_days[row, :lengths[row]] = np.arange(first, first + lengths[row])

            static, annual, daily = [], {}, {}
            start_day = (start - EPOCH).days
            for block in contexts[rows[0]].storage:
                token_blocks.append((location, block))
                indices = np.arange(token_offset, token_offset + len(block))
                token_offset += len(block)
                frequency = self.frequencies[block.source]
                if frequency == "static":
                    static.append(indices)
                else:
                    column = 5 if frequency == "annual" else 4
                    days = block.metadata[:, column].astype(int) - start_day
                    by_day = annual.setdefault(block.source, {}) if frequency == "annual" else daily
                    breaks = np.r_[0, np.flatnonzero(np.diff(days)) + 1, len(days)]
                    for first, last in zip(breaks[:-1], breaks[1:]):
                        by_day.setdefault(days[first], []).append(indices[first:last])

            latest = {name: None for name in annual}
            for name, observations in annual.items():
                if past := [day for day in observations if day <= 0]:
                    latest[name] = observations[max(past)]
            for day in range(len(starts)):
                for name, observations in annual.items():
                    if day in observations:
                        latest[name] = observations[day]
                parts = static + daily.get(day, [])
                parts += [indices for observation in latest.values() if observation for indices in observation]
                day_tokens.append(np.concatenate(parts) if parts else np.empty(0, dtype=np.int64))

        day_ids = np.full((len(day_tokens), max(1, max(map(len, day_tokens)))), -1, dtype=np.int64)
        for row, indices in enumerate(day_tokens):
            day_ids[row, :len(indices)] = indices
        shape = (token_offset, len(self.driver_ids))
        values, valid = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=bool)
        metadata = np.empty((token_offset, 9), dtype=np.float32)
        spatial_offset = np.empty((token_offset, 2), dtype=np.float32)
        sources, static, dynamic = np.empty(token_offset, dtype=np.int64), np.empty(token_offset, bool), np.empty(token_offset, bool)
        offset = 0
        for location, block in token_blocks:
            span = slice(offset, offset + len(block))
            ids = [self.driver_ids[name] for name in block.driver_names]
            values[span, ids], valid[span, ids] = block.values, block.variable_mask
            metadata[span], static[span] = block.metadata, block.static_mask
            sources[span] = self.source_ids[block.source]
            dynamic[span] = self.frequencies[block.source] == "daily"
            spatial_offset[span, 0] = block.metadata[:, 0] - location[0]
            spatial_offset[span, 1] = (block.metadata[:, 1] - location[1] + 180) % 360 - 180
            spatial_offset[span][block.metadata[:, 3] == 360] = 0
            offset += len(block)
        day_query = np.concatenate(day_queries).astype(np.float32)
        observed = np.r_[dynamic & valid.any(axis=1), False][day_ids].any(axis=1)
        history = np.asarray([item.history_length for item in contexts])
        observed_history = (np.r_[observed, False][sequence_days] & (np.arange(max(lengths)) < history[:, None])).sum(1)
        return {
            "query": torch.from_numpy(np.stack([item.query.metadata() for item in contexts])),
            "values": torch.from_numpy(values), "variable_mask": torch.from_numpy(valid),
            "metadata": torch.from_numpy(metadata), "spatial_offset": torch.from_numpy(spatial_offset),
            "static_mask": torch.from_numpy(static), "source_ids": torch.from_numpy(sources),
            "dynamic_tokens": torch.from_numpy(dynamic), "day_query": torch.from_numpy(day_query),
            "day_tokens": torch.from_numpy(day_ids), "daily_dynamic_mask": torch.from_numpy(observed),
            "sequence_days": torch.from_numpy(sequence_days), "lengths": lengths,
            "history_lengths": torch.from_numpy(history), "observed_history_days": torch.from_numpy(observed_history),
        }

    def __call__(self, samples):
        samples = [sample for sample in samples if sample is not None]
        if not samples:
            return None
        context = self.collate_contexts([sample["context"] for sample in samples])
        groups = list(zip(*(sample["targets"] for sample in samples)))
        if "sequence_days" in context:
            targets = self.collate_contexts([target for group in groups for target in group])
        else:
            targets = [self.collate_contexts(group) for group in groups]
        return {"context": context, "targets": targets}
