"""Read the frozen Task 6B temporal baselines and their archived provenance."""

from bisect import bisect_right
from hashlib import sha256
import json
import os
from pathlib import Path

from netCDF4 import Dataset as NetCDF
import numpy as np

from encoding.sampling import publish_manifest
from moe.data import DATA_QUERY_VERSION, GRID_PRODUCTS, SPLITS, _file_metadata
from moe.simulation import SimulationSplit, open_grid, verify_bitmap
from moe.splits import loader_partitions


VERSION = "baseline-temporal-v1"
FILENAME = VERSION + ".json"


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def freeze_json(path, value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if publish_manifest(path, data) != data:
        raise ValueError(f"A different artifact already exists at {path}")


def moments(count, total, squares):
    if not count:
        raise ValueError("Label normalization requires Training members")
    mean = total / count
    std = float(np.sqrt(max(squares / count - mean**2, 0)))
    return {"count": count, "mean": mean, "std": std or 1.0, "constant": std == 0}


def label_statistics(samples):
    data = np.array([sample["target"] for sample in samples], dtype=np.float64)
    return moments(len(data), float(data.sum()), float(data @ data))


def load_manifest(directory, product=None, *, verify_sources=True):
    directory = Path(directory)
    manifest = json.loads((directory / FILENAME).read_text())
    identity = manifest.pop("content_sha256")
    if (manifest["version"], manifest["grid_geometry_version"], digest(manifest)) != (VERSION, DATA_QUERY_VERSION, identity):
        raise ValueError("Baseline manifest version, geometry, or content hash differs")
    manifest["content_sha256"] = identity
    for name, data in manifest["products"].items():
        if product is not None and name != product:
            continue
        if verify_sources:
            for file in manifest["inputs"][name]["files"]:
                if _file_metadata(Path(file["path"]), hash_content="sha256" in file) != file:
                    raise ValueError(f"Frozen baseline source changed for {name}")
        if data.get("bitmap"):
            bitmap = data["bitmap"]
            shards = [shard for part in data["splits"].values() for shard in part["shards"]]
            verify_bitmap(directory / "indices" / bitmap["file"], bitmap, shards)
        if data.get("spatial_sampling"):
            spatial = data["spatial_sampling"]
            saved = json.loads((directory / spatial["file"]).read_text())
            if spatial["content_sha256"] != digest(saved):
                raise ValueError("TEM Daily spatial manifest changed")
    return manifest


class MonthlyPanels(SimulationSplit):
    """Read one native calendar year in location-then-month order for overlapping history."""

    def __init__(self, grid, bitmap, part):
        super().__init__(grid, bitmap, part["shards"])
        self.years = {int(year): [] for year, count in part["by_year"].items() if count}
        for shard in self.shards:
            periods, first, size = grid.tile_layout(shard["tile"])
            for row, period in enumerate(periods[periods >= 0]):
                year = int(grid.period_years[period])
                if year in self.years:
                    self.years[year].append((int(period), shard, row, first, size))
        self.year_order = sorted(self.years)
        for rows in self.years.values():
            rows.sort(key=lambda row: grid.dates[row[0]][0])
        self.shard_lengths = [part["by_year"][str(year)] for year in self.year_order]
        self.ends = np.cumsum(self.shard_lengths, dtype=np.int64).tolist()
        self.panel = None

    def _year(self, index):
        if self.pid != os.getpid():
            self.close()
            self.index_stream = self.bitmap.open("rb")
            self.pid = os.getpid()
        if self.panel is not None and self.panel[0] == index:
            return self.panel[1:]
        rows = self.years[self.year_order[index]]
        periods, masks, values = [], [], []
        with NetCDF(self.grid.files[None]) as file:
            variable = file[self.grid.options["variable"]]
            for period, shard, row, first, size in rows:
                native = self.grid.dates[period][2][-1]
                periods.append(period)
                masks.append(self._bitmap_span(self.index_stream, shard["offset"], row * size, size))
                values.append(self.grid.read_tile(variable, (None, shard["tile"][1], native, native + 1))[0])
        offsets = np.flatnonzero(np.asarray(masks).T)
        if len(offsets) != self.shard_lengths[index]:
            raise ValueError("Monthly calendar panel has an unexpected member count")
        self.panel = (index, periods, offsets, np.stack(values), first)
        return self.panel[1:]

    def cache_batch(self, indices):
        panel = bisect_right(self.ends, indices[0])
        start = self.ends[panel - 1] if panel else 0
        periods, offsets, values, first = self._year(panel)
        xs, ts = np.divmod(offsets[np.asarray(indices) - start], len(periods))
        result = [self.grid.sample_value(periods[t], first + x, values[t, x]) for x, t in zip(xs, ts)]
        if not all(sample["quality_mask"] for sample in result):
            raise ValueError("Indexed monthly label is now invalid")
        return result

    def __getitem__(self, index):
        return self.cache_batch([index])[0]

    def close(self):
        super().close()
        self.panel = None


def partitions(directory, manifest, product, roles=SPLITS):
    """Return the same frozen members for every experiment and every seed."""
    data = manifest["products"][product]
    ref = {"id": VERSION, "path": str((Path(directory) / FILENAME).resolve()), "sha256": manifest["content_sha256"]}
    if product not in GRID_PRODUCTS:
        return loader_partitions([(ref, {"products": {product: data}, "settings": {"simulation_mode": None}})],
                                 roles=roles)
    bitmap = Path(directory) / "indices" / data["bitmap"]["file"]
    grid = open_grid(product, manifest["inputs"][product])
    result = []
    for role in roles:
        part = data["splits"][role]
        segment = (SimulationSplit(grid, bitmap, part["shards"]) if product == "tem_emission"
                   else MonthlyPanels(grid, bitmap, part))
        result.append(([segment], {"manifests": [ref], "split": role, "product": product, "samples": len(segment)}))
    return result
