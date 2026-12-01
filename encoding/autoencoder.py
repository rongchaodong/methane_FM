"""Reconstruct sampled native environmental observations from one query embedding."""

from collections import defaultdict
from hashlib import blake2b
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import EnvironmentalCollator
from .specs import EPOCH


GROUPS = ("static", "annual", "dynamic", "change")
TIME_BANDS = ("current", "history_1_7", "history_8_30", "history_31_60", "history_61_90")
CHANGE_BANDS = ("change_1_7", "change_31_90")
STRATA = ("static", "annual", *TIME_BANDS, *CHANGE_BANDS)
METADATA_FIELDS = ("relative_lat", "relative_lon", "relative_days_over_90", "log_native_dy", "log_native_dx",
                   "query_dy", "query_dx", "query_days_over_30")
TARGET_VERSION = "native-reconstruction-v1"


class ReconstructionSampler:
    """Sample only from the native rows visible to this individual GRU window."""

    def __init__(self, registry, *, static_per_variable=4, dynamic_per_band=2, change_pairs_per_band=1, seed=456):
        self.driver_ids = {name: i for i, name in enumerate(registry.drivers)}
        self.source_ids = {name: i for i, name in enumerate(registry.sources)}
        self.frequencies = {name: source.frequency for name, source in registry.sources.items()}
        self.budgets = static_per_variable, dynamic_per_band, change_pairs_per_band
        self.seed = seed
        if min(self.budgets) < 1:
            raise ValueError("Each reconstruction stratum needs a positive target budget")

    @staticmethod
    def _choose(rows, pixels, limit, rng):
        if len(rows) <= limit:
            return rows
        sizes = np.bincount(pixels[rows])
        weights = 1 / sizes[pixels[rows]]
        return rng.choice(rows, limit, replace=False, p=weights / weights.sum())

    def _pairs(self, rows, pixels, days, stride, rng):
        keys = pixels[rows] * stride + days[rows]
        order = keys.argsort()
        rows, keys = rows[order], keys[order]
        for band, (low, high) in enumerate(((1, 7), (31, 90))):
            first = np.searchsorted(keys, keys + low)
            last = np.searchsorted(keys, keys + high, side="right")
            starts = self._choose(np.flatnonzero(first < last), pixels[rows], self.budgets[2], rng)
            ends = rng.integers(first[starts], last[starts])
            yield band, rows[starts], rows[ends]

    def sample(self, context, epoch=0):
        query = context.query
        begin = (context.start_time - EPOCH).days
        anchor, stop = ((date - EPOCH).days for date in (query.start_time, query.end_time))
        key = struct.pack("<4d4q", query.lat, query.lon, query.delta_lat, query.delta_lon,
                          anchor, stop, self.seed, epoch)
        rng = np.random.default_rng(int.from_bytes(blake2b(key, digest_size=8).digest(), "little"))
        metadata, sources, drivers, values, strata, pairs, pair_bands = [], [], [], [], [], [], []
        seen_annual = set()
        for block in context.blocks:
            frequency = self.frequencies[block.source]
            native = block.metadata
            relatives = native[:, 4].astype(np.int64) - anchor
            if frequency == "daily":
                _, pixels = np.unique(native[:, :2], axis=0, return_inverse=True)
                days = native[:, 4].astype(np.int64) - begin
                stride = stop - begin + 91
                time_band = np.digitize(-relatives, [1, 8, 31, 61]) + 2
            position = native[:, :2] - [query.lat, query.lon]
            position[:, 1] = (position[:, 1] + 180) % 360 - 180
            if frequency == "annual":
                relatives = np.maximum(native[:, 5], begin) - anchor
                position[native[:, 3] == 360] = 0
            elif frequency == "static":
                relatives.fill(0)
            features = np.column_stack((position, relatives / 90, np.log1p(native[:, 2:4]),
                                        np.broadcast_to([query.delta_lat, query.delta_lon, (stop - anchor) / 30],
                                                        (len(block), 3))))

            for col, name in enumerate(block.driver_names):
                rows = np.flatnonzero(block.variable_mask[:, col])
                driver = self.driver_ids[name]
                indices = {}

                def add(row, band=-1):
                    if row in indices:
                        return indices[row]
                    indices[row] = len(values)
                    metadata.append(features[row])
                    drivers.append(driver)
                    sources.append(self.source_ids[block.source])
                    values.append(block.values[row, col])
                    strata.append(band)
                    return indices[row]

                if frequency == "static":
                    for row in rng.choice(rows, min(len(rows), self.budgets[0]), replace=False):
                        add(row, 0)
                elif frequency == "annual":
                    for row in rows:
                        record = (driver, *native[row, :6])
                        if record not in seen_annual:
                            add(row, 1)
                            seen_annual.add(record)
                else:
                    for band in range(2, 7):
                        for row in self._choose(rows[time_band[rows] == band], pixels, self.budgets[1], rng):
                            add(row, band)
                    for band, starts, ends in self._pairs(rows, pixels, days, stride, rng):
                        for first, last in zip(starts, ends):
                            pairs.append((add(first), add(last)))
                            pair_bands.append(band + 7)
        return {
            "metadata": np.asarray(metadata, dtype=np.float32).reshape(-1, len(METADATA_FIELDS)),
            "driver": np.asarray(drivers, dtype=np.int64), "source": np.asarray(sources, dtype=np.int64),
            "value": np.asarray(values, dtype=np.float32), "stratum": np.asarray(strata, dtype=np.int64),
            "pairs": np.asarray(pairs, dtype=np.int64).reshape(-1, 2), "pair_stratum": np.asarray(pair_bands, dtype=np.int64),
        }


class AutoencoderDataset:
    def __init__(self, gatherer, sampler, *, epoch=0):
        self.gatherer, self.sampler, self.epoch = gatherer, sampler, epoch

    def __getitems__(self, queries):
        contexts = self.gatherer.gather_sequences(queries)
        return [(context, self.sampler.sample(context, self.epoch)) for context in contexts]

    def __getitem__(self, query):
        return self.__getitems__([query])[0]


class ReconstructionCollator:
    def __init__(self, registry):
        self.environment = EnvironmentalCollator(registry)
        self.categories = {i: driver.categories for i, driver in enumerate(registry.drivers.values()) if driver.categories}

    def __call__(self, items):
        contexts, targets = zip(*items)
        return {"context": self.environment.collate_contexts(contexts), "targets": self.collate_targets(targets)}

    def collate_targets(self, targets):
        sizes = [len(row["value"]) for row in targets]
        offsets = np.cumsum([0, *sizes[:-1]])
        data = {key: np.concatenate([row[key] for row in targets]) for key in targets[0] if key != "pairs"}
        if not len(data["value"]):
            raise ValueError("A reconstruction batch has no valid native targets")
        categories = {i: torch.from_numpy(np.flatnonzero(data["driver"] == i)) for i in self.categories}
        data["pairs"] = np.concatenate([row["pairs"] + offset for row, offset in zip(targets, offsets)])
        data["query_row"] = np.repeat(np.arange(len(targets)), sizes)
        data["absolute"] = np.flatnonzero(data["stratum"] >= 0)
        return {**{key: torch.from_numpy(value) for key, value in data.items()}, "category_rows": categories}


class QueryConditionedDecoder(nn.Module):
    def __init__(self, registry, embedding_dim=64, hidden_dim=128):
        super().__init__()
        self.variable_embedding = nn.Embedding(len(registry.drivers), 16)
        self.source_embedding = nn.Embedding(len(registry.sources), 8)
        self.metadata = nn.Linear(len(METADATA_FIELDS), 32)
        self.shared = nn.Sequential(nn.Linear(embedding_dim + 56, hidden_dim), nn.GELU(),
                                    nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.continuous = nn.Linear(hidden_dim, 1)
        self.categorical = nn.ModuleDict({str(i): nn.Linear(hidden_dim, driver.categories)
                                          for i, driver in enumerate(registry.drivers.values()) if driver.categories})

    def forward(self, z, query_row, metadata, driver, source, category_rows):
        condition = torch.cat((z[query_row], self.metadata(metadata),
                               self.variable_embedding(driver), self.source_embedding(source)), dim=-1)
        hidden = self.shared(condition)
        categories = {i: self.categorical[str(i)](hidden[rows]) for i, rows in category_rows.items()}
        return self.continuous(hidden).squeeze(-1), categories


def decoder_query(targets):
    return {key: targets[key] for key in ("query_row", "metadata", "driver", "source", "category_rows")}


class EnvironmentalAutoencoder(nn.Module):
    def __init__(self, encoder, hidden_dim=128):
        super().__init__()
        self.encoder = encoder
        self.decoder = QueryConditionedDecoder(encoder.registry, encoder.latent_dim, hidden_dim)

    def forward(self, context, reconstruction_query):
        z = self.encoder(context)
        return z, self.decoder(z, **reconstruction_query)


class ReconstructionLoss(nn.Module):
    def __init__(self, registry, statistics, weights):
        super().__init__()
        drivers = list(registry.drivers.values())
        self.names = [driver.name for driver in drivers]
        self.categories = [driver.categories for driver in drivers]
        group_ids = [GROUPS.index("dynamic" if registry.sources[d.source].frequency == "daily"
                                  else registry.sources[d.source].frequency) for d in drivers]
        self.register_buffer("groups", F.one_hot(torch.tensor(group_ids), len(GROUPS)).T.float())
        self.register_buffer("mean", torch.tensor([statistics[name]["mean"] for name in self.names], dtype=torch.float32))
        self.register_buffer("std", torch.tensor([statistics[name]["std"] for name in self.names], dtype=torch.float32))
        if set(weights) != set(GROUPS) or min(weights.values()) < 0 or not any(weights.values()):
            raise ValueError("Reconstruction loss weights require the four groups and at least one positive weight")
        self.register_buffer("weights", torch.tensor([weights[name] for name in GROUPS], dtype=torch.float32))

    def errors(self, output, targets):
        predictions, logits = output
        driver, value = targets["driver"], targets["value"]
        normal = (value - self.mean[driver]) / self.std[driver]
        residual = predictions.float() - normal
        squared = residual.square()
        correct = squared.new_zeros(len(squared))
        for i, rows in targets["category_rows"].items():
            labels = value[rows].long()
            squared = squared.index_copy(0, rows, F.cross_entropy(logits[i].float(), labels, reduction="none"))
            correct[rows] = (logits[i].argmax(-1) == labels).float()
        first, last = targets["pairs"].unbind(-1)
        absolute = targets["absolute"]
        errors = torch.cat((squared[absolute], (residual[last] - residual[first]).square()))
        strata = torch.cat((targets["stratum"][absolute], targets["pair_stratum"]))
        return errors, torch.cat((driver[absolute], driver[first])), strata, correct[absolute]

    def totals(self, errors, drivers, strata, *, dtype=torch.float32):
        index = drivers + (strata >= 7).long() * len(self.names)
        shape = (2, len(self.names))
        sums = torch.zeros(shape, device=errors.device, dtype=dtype)
        counts = torch.zeros_like(sums, dtype=torch.long)
        sums.flatten().scatter_add_(0, index, errors.to(dtype))
        counts.flatten().scatter_add_(0, index, torch.ones_like(index))
        return sums, counts

    def reduce(self, sums, counts):
        averages = sums / counts.clamp_min(1)
        groups = torch.cat((self.groups[:3] @ averages[0], averages[1].sum().unsqueeze(0)))
        active = (counts > 0).to(self.groups.dtype)
        sizes = torch.cat((self.groups[:3] @ active[0], active[1].sum().unsqueeze(0)))
        return groups / sizes.clamp_min(1)

    def forward(self, output, targets):
        errors, drivers, strata, _ = self.errors(output, targets)
        scores = self.reduce(*self.totals(errors, drivers, strata))
        return (scores * self.weights).sum()


class ReconstructionMetrics:
    """Form variable-balanced losses after merging all valid targets of a pass."""

    def __init__(self, criterion, *, detailed=False):
        self.criterion = criterion
        self.detailed = detailed
        self.data = torch.zeros(2, len(criterion.names), dtype=torch.float64)
        self.counts = torch.zeros_like(self.data, dtype=torch.long)
        self.correct = np.zeros(len(criterion.names), dtype=np.float64)
        shape = (len(STRATA), len(criterion.names))
        self.strata_data, self.strata_counts = np.zeros(shape), np.zeros(shape, dtype=np.int64)
        self.support = {}

    @torch.no_grad()
    def update(self, output, targets, support=None):
        errors, drivers, strata, correct = self.criterion.errors(output, targets)
        totals, counts = self.criterion.totals(errors, drivers, strata, dtype=torch.float64)
        totals, counts = totals.cpu(), counts.cpu()
        self.data += totals
        self.counts += counts
        if self.detailed:
            size = len(self.criterion.names)
            indices = (strata * size + drivers).cpu().numpy()
            sums = np.bincount(indices, weights=errors.cpu().numpy(), minlength=len(STRATA) * size)
            self.strata_data += sums.reshape(self.strata_data.shape)
            self.strata_counts += np.bincount(indices, minlength=len(STRATA) * size).reshape(self.strata_counts.shape)
            self.correct += np.bincount(drivers[:len(correct)].cpu().numpy(), weights=correct.cpu().numpy(), minlength=size)
            if support is not None:
                row = self.support.setdefault(support, (torch.zeros_like(totals), torch.zeros_like(counts)))
                row[0].add_(totals)
                row[1].add_(counts)

    @staticmethod
    def _balanced(sums, counts):
        active = counts > 0
        return float((sums[active] / counts[active]).mean()) if active.any() else None

    def report(self):
        criterion = self.criterion
        group_masks = criterion.groups[:3].bool().cpu().numpy()
        weights = criterion.weights.cpu().tolist()
        scales = criterion.std.cpu().tolist()

        def components(data, counts):
            data, counts = data.numpy(), counts.numpy()
            group_loss = [self._balanced(data[0, mask], counts[0, mask]) for mask in group_masks]
            group_loss.append(self._balanced(data[1], counts[1]))
            weighted = [(value or 0) * weight for value, weight in zip(group_loss, weights)]
            return {"loss": sum(weighted), "components": dict(zip(GROUPS, group_loss)),
                    "weighted_contributions": dict(zip(GROUPS, weighted)),
                    "target_counts": dict(zip(GROUPS, [int(counts[0, mask].sum()) for mask in group_masks]
                                              + [int(counts[1].sum())]))}

        result = components(self.data, self.counts)
        if self.detailed:
            variables = {}
            for i, (name, scale, categories) in enumerate(zip(criterion.names, scales, criterion.categories)):
                count = int(self.counts[0, i])
                if not count:
                    variables[name] = {"count": 0}
                    continue
                error = float(self.data[0, i] / count)
                variables[name] = {"count": count, **({"cross_entropy": error, "accuracy": self.correct[i] / count}
                                  if categories else {"standardized_rmse": error**.5, "physical_rmse": error**.5 * scale})}
            result["variables"] = variables
            result["by_support"] = {name: components(data, count) for name, (data, count) in self.support.items()}
            result["by_time"] = {name: {"loss": self._balanced(sums, counts), "targets": int(counts.sum())}
                                 for name, sums, counts in zip(STRATA, self.strata_data, self.strata_counts)}
            result["dynamic_current_history"] = {
                "current": result["by_time"]["current"]["loss"],
                "history": self._balanced(self.strata_data[3:7].sum(0), self.strata_counts[3:7].sum(0))}
        return result
