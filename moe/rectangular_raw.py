"""Assemble the existing RawDrivers features from reusable spatial aggregates."""

from datetime import datetime, time, timedelta
import mmap
from pathlib import Path

import numpy as np

from baseline.features import RawDrivers
from encoding.environment import ANNUAL, DYNAMIC, DYNAMIC_BITS
from encoding.gather import GatheredSequence
from encoding.specs import EPOCH, TokenBlock, as_datetime, time_metadata
from preprocessing.rectangular_environment import DIRECTORIES, read_metadata, static_columns


class RectangularRaw(RawDrivers):
    """Re-use RawDrivers temporal reductions on already reduced native spatial inputs."""

    def __init__(self, registry, sampling, root, environment):
        super().__init__(registry, sampling)
        self.root = Path(root).resolve()
        self.products, self.arrays = {}, {}
        self.static_slices = {}
        index = 0
        for name, driver in registry.drivers.items():
            if registry.sources[driver.source].frequency == "static":
                width = driver.categories or 1
                self.static_slices[name] = slice(index, index + width)
                index += width
        self.history = timedelta(days=sampling["history_days"])
        self.daily_start = as_datetime(sampling["daily_start"])
        for width, directory in DIRECTORIES.items():
            folder = self.root / directory
            report = read_metadata(folder)
            wanted = {"dynamic": list(DYNAMIC), "static": static_columns(registry), "annual": list(ANNUAL)}
            if (report["resolution"] != width or report["features"] != wanted
                    or report["definition"]["environment"] != environment
                    or report["definition"]["registry"] != registry.to_dict()):
                raise ValueError(f"Incompatible RawDrivers registry, dimensions, or NC for {folder}")
            self.products[width] = {"path": str(folder), "identity": report["identity"],
                                    "shape": report["dynamic_shape"], "files": report["files"]}
            self.inventory = report["definition"]["inputs"]
        if len({row["identity"] for row in self.products.values()}) != 1:
            raise ValueError("The two rectangular resolutions come from different builds")

    def _open(self, width):
        if width not in self.arrays:
            folder = Path(self.products[width]["path"])
            files = {name: np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                     for name in ("dynamic", "dynamic_valid", "grid_index", "locations", "dates",
                                  "static", "static_valid", "annual", "annual_valid", "annual_years")}
            if hasattr(mmap, "MADV_RANDOM"):
                # Training requests short time windows scattered across locations.
                for name in ("dynamic", "dynamic_valid"):
                    files[name]._mmap.madvise(mmap.MADV_RANDOM)
            files["start"] = as_datetime(files["dates"][0])
            name = self.registry.drivers[ANNUAL[0]].source
            blocks = {}
            for year, values, mask in zip(files["annual_years"], files["annual"], files["annual_valid"]):
                year = int(year)
                if mask.any():
                    timing = time_metadata([datetime(year, 1, 1)], [datetime(year + 1, 1, 1)])
                    metadata = np.column_stack(([[0, 0, 180, 360]], timing)).astype(np.float32)
                    blocks[year] = TokenBlock(name, ANNUAL, values[None], mask[None], metadata, np.zeros(1, bool))
            files["annual_lookup"] = blocks
            self.arrays[width] = files
        return self.arrays[width]

    def close(self):
        self.arrays.clear()

    @staticmethod
    def _storage_features(storage):
        # GatheredSequence exposes the same spatially reduced inputs that
        # RawDrivers would have obtained from native TokenBlocks.
        return storage

    def contexts(self, queries):
        contexts = []
        for q in queries:
            width = q.delta_lat
            if width not in self.products or q.delta_lon != width:
                raise ValueError("Rectangular environment reads require a native 0.5° or 1° square Query")
            arrays = self._open(width)
            y, x = int((q.lat + 90) / width), int((q.lon + 180) / width)
            iy, ix = arrays["grid_index"].shape
            row = int(arrays["grid_index"][y, x]) if 0 <= y < iy and 0 <= x < ix else -1
            if row < 0 or tuple(arrays["locations"][row]) != (q.lat, q.lon):
                raise ValueError(f"No preaggregated environment row for the native Query at {(q.lat, q.lon, width)}")
            if q.start_time.time() != time.min or q.end_time.time() != time.min:
                raise ValueError("RawDrivers environment windows require UTC midnight boundaries")
            start = max(q.start_time - self.history, self.daily_start)
            first, last = ((date - arrays["start"]).days for date in (start, q.end_time))
            if not 0 <= first < last <= len(arrays["dates"]):
                raise ValueError("RawDrivers history or query is outside the rectangular environment calendar")
            days = np.arange((start - EPOCH).days, (q.end_time - EPOCH).days)
            flags = arrays["dynamic_valid"][row, first:last]
            values = arrays["dynamic"][row, first:last].astype(np.float64)
            values[(flags[:, None] & DYNAMIC_BITS) == 0] = np.nan
            daily = {name: (days, values[:, i]) for i, name in enumerate(DYNAMIC)}
            values, mask = arrays["static"][row], arrays["static_valid"][row]
            static = {}
            for name, span in self.static_slices.items():
                driver = self.registry.drivers[name]
                if driver.categories is None:
                    static[name] = ((float(values[span][0]) - driver.mean) / driver.std if mask[span][0] else 0.,)
                else:
                    static[name] = values[span]
            available = arrays["annual_years"]
            calendar_years = np.arange(start.year, (q.end_time - timedelta(days=1)).year + 1)
            visible = np.unique(available.searchsorted(calendar_years) - 1)
            blocks = arrays["annual_lookup"]
            annual = [blocks[available[i]] for i in visible if i >= 0 and available[i] in blocks]
            contexts.append(GatheredSequence(q, start, (daily, static, annual)))
        return contexts
