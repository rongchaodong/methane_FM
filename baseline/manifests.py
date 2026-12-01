"""Freeze the temporal baselines from the Task 6A native labels and bitmaps."""

from bisect import bisect_right
from calendar import monthrange
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

from netCDF4 import Dataset as NetCDF
import numpy as np

from encoding.sampling import publish_manifest, query_region
from moe.data import DATA_QUERY_VERSION, FLUX_UNIT, GRID_PRODUCTS, SPLITS, _file_metadata, label_factor
from moe.simulation import SimulationSplit, _raw_masks, open_grid, verify_bitmap
from moe.splits import _label_key, _read_snapshot, loader_partitions


VERSION = "baseline-temporal-v1"
FILENAME = VERSION + ".json"
YEARS = {
    "tem_emission": ((1979, 2010), (2011, 2014), (2015, 2018)),
    "tem_uptake": ((1979, 2012), (2013, 2016), (2017, 2020)),
    "memo_uptake": ((1990, 2005), (2006, 2007), (2008, 2009)),
}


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


def _locations(latitudes, longitudes):
    return np.asarray([query_region(lat, lon) for lat, lon in zip(latitudes, longitudes)])


def _coverage(regions, counts):
    """Count occupied cells and labels by 30-degree latitude and 30x60-degree region."""
    occupied = counts > 0
    by_region, latitude = {}, {}
    for region in sorted(set(regions[occupied])):
        subset = occupied & (regions == region)
        row = {"grids": int(subset.sum()), "labels": int(counts[subset].sum())}
        by_region[region] = row
        band = region.split("/")[0]
        total = latitude.setdefault(band, {"grids": 0, "labels": 0})
        for name, value in row.items():
            total[name] += value
    return {"grids": int(occupied.sum()), "by_region": by_region, "by_latitude_band": latitude}


def _source_mask(stream, grid, tile, shards):
    periods, first, size = grid.tile_layout(tile)
    periods = periods[periods >= 0]
    mask = np.zeros((len(periods), size), dtype=bool)
    for shard in shards:
        part = SimulationSplit._bitmap_span(stream, shard["offset"], 0, mask.size).view(bool).reshape(mask.shape)
        if part.sum() != shard["labels"] or np.any(mask & part):
            raise ValueError(f"{grid.product}: overlapping or incomplete source bitmap tiles")
        mask |= part
    return periods, first, mask


def _daily_selection(grid, stream, source, seed, ratio):
    candidates = np.zeros(len(grid.lat) * len(grid.lon), dtype=bool)
    for shard in source["splits"]["train"]["shards"]:
        _, first, valid = _source_mask(stream, grid, shard["tile"], [shard])
        candidates[first:first + valid.shape[1]] |= valid.any(axis=0)
    available = np.flatnonzero(candidates)
    if not 0 < ratio <= 1 or not len(available):
        raise ValueError("Spatial selection requires a positive ratio and Training candidates")
    selected = np.sort(np.random.default_rng(seed).choice(available, max(1, round(len(available) * ratio)), replace=False))
    keep = np.zeros_like(candidates)
    keep[selected] = True
    return candidates, keep


def _year_roles(product, actual):
    ranges = {role: list(range(low, high + 1)) for role, (low, high) in zip(SPLITS, YEARS[product])}
    if set(actual) != set(year for years in ranges.values() for year in years):
        raise ValueError(f"{product}: native calendar differs from the complete baseline years")
    return ranges


def _grid_manifest(directory, parent_dir, product, source, inputs, seed, ratio, source_sha):
    grid = open_grid(product, inputs)
    years = _year_roles(product, grid.period_years)
    source_path = parent_dir / "indices" / source["bitmap"]["file"]
    geometry = np.flatnonzero(np.repeat(grid.physical_lat, len(grid.lon)))
    regions = np.empty(len(grid.lat) * len(grid.lon), dtype="U8")
    y, x = np.divmod(geometry, len(grid.lon))
    regions[geometry] = _locations(grid.lat[y], grid.lon[x])
    partitions = {role: {"shards": [], "years": years[role], "by_year": dict.fromkeys(years[role], 0)}
                  for role in SPLITS}
    locations = {role: np.zeros(len(regions), dtype=np.int64) for role in SPLITS}
    shards = sorted((shard for part in source["splits"].values() for shard in part["shards"]),
                    key=lambda row: row["offset"])
    tiles = {}
    for shard in shards:
        tiles.setdefault(tuple(shard["tile"]), []).append(shard)

    index_dir = directory / "indices"
    index_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    total = squares = 0.0
    bitmap_hash = sha256()
    with source_path.open("rb") as stream, NamedTemporaryFile(dir=index_dir, delete=False) as output:
        temporary = Path(output.name)
        try:
            candidates = keep = None
            if product == "tem_emission":
                if source["years"]["train"] != years["train"]:
                    raise ValueError("TEM Daily candidates must come from exactly the baseline Training years")
                candidates, keep = _daily_selection(grid, stream, source, seed, ratio)
            original_count = selected_count = 0
            for file_year, group in groupby(tiles, key=lambda tile: tile[0]):
                needs_training = file_year is None or file_year in years["train"]
                file = NetCDF(grid.files[file_year]) if needs_training else None
                try:
                    for tile in group:
                        periods, first, valid = _source_mask(stream, grid, tile, tiles[tile])
                        original_count += int(valid.sum())
                        if keep is not None:
                            valid &= keep[first:first + valid.shape[1]]
                        selected_count += int(valid.sum())
                        dates = grid.period_years[periods]
                        for role, part in partitions.items():
                            year_mask = np.isin(dates, years[role])
                            if not year_mask.any():
                                continue
                            mask = valid & year_mask[:, None]
                            per_date = mask.sum(axis=1)
                            n = int(per_date.sum())
                            if not n:
                                continue
                            locations[role][first:first + mask.shape[1]] += mask.sum(axis=0)
                            for year in np.unique(dates[year_mask]):
                                part["by_year"][int(year)] += int(per_date[dates == year].sum())
                            part["shards"].append({"tile": list(tile), "offset": output.tell(), "labels": n})
                            packed = np.packbits(mask, bitorder="little").tobytes()
                            output.write(packed)
                            bitmap_hash.update(packed)
                            if role == "train":
                                data = grid.read_tile(file[grid.options["variable"]], tile)
                                _, legal = _raw_masks(grid, data)
                                expected = legal & year_mask[:, None]
                                if keep is not None:
                                    expected &= keep[first:first + valid.shape[1]]
                                if not np.array_equal(expected, mask):
                                    raise ValueError(f"{product}: Training bitmap differs from native label legality")
                                row = data[mask].astype(np.float64)
                                days = 1
                                if grid.options["input_unit"] == "mg_ch4_m2_month":
                                    days = np.repeat([monthrange(grid.dates[i][0].year, grid.dates[i][0].month)[1]
                                                      for i in periods], per_date)
                                row *= label_factor(grid.options, days)
                                count += n
                                total += float(row.sum())
                                squares += float(np.square(row).sum())
                finally:
                    if file is not None:
                        file.close()
                if file_year is not None and file_year % 8 == 0:
                    print(f"Indexed {product} through {file_year}", flush=True)
            expected_count = source["input_stats"]["valid_labels"]
            if original_count != expected_count or (keep is None and selected_count != expected_count):
                raise ValueError(f"{product}: incomplete coverage of the source bitmap")
            for role, part in partitions.items():
                n = sum(part["by_year"].values())
                if n != int(locations[role].sum()) or n != sum(shard["labels"] for shard in part["shards"]):
                    raise ValueError(f"{product}/{role}: label count mismatch")
                part["stats"] = {"valid_labels": n, **_coverage(regions, locations[role])}
            if selected_count != sum(part["stats"]["valid_labels"] for part in partitions.values()):
                raise ValueError(f"{product}: the baseline years do not partition all selected native labels")
            output.flush()
            os.fsync(output.fileno())
            bitmap = {"bytes": output.tell(), "sha256": bitmap_hash.hexdigest()}
            bitmap["file"] = f"{product}-{bitmap['sha256']}.bits"
            final = index_dir / bitmap["file"]
            try:
                os.link(temporary, final)
            except FileExistsError:
                verify_bitmap(final, bitmap)
        finally:
            temporary.unlink()

    spatial = None
    if keep is not None:
        indices = np.flatnonzero(keep)
        y, x = np.divmod(indices, len(grid.lon))
        spatial = {
            "version": VERSION, "grid_geometry_version": DATA_QUERY_VERSION, "source_bitmap_sha256": source["bitmap"]["sha256"],
            "source_manifest_sha256": source_sha, "source_data_identity": inputs,
            "candidate_grid_count": int(candidates.sum()), "selected_grid_count": len(indices),
            "sampling_ratio": ratio, "realized_ratio": len(indices) / int(candidates.sum()), "spatial_sampling_seed": seed,
            "selected_indices_sha256": sha256(indices.astype("<i8").tobytes()).hexdigest(),
            "fields": ["latitude_index", "longitude_index", "flat_index", "latitude_center", "longitude_center"],
            "selected": [[int(a), int(b), int(i), float(grid.lat[a]), float(grid.lon[b])] for a, b, i in zip(y, x, indices)],
            "candidate_geography": _coverage(regions, candidates.astype(np.int64)),
            "selected_geography": _coverage(regions, keep.astype(np.int64)),
            "split_geography": {role: part["stats"] for role, part in partitions.items()},
        }
        freeze_json(directory / "tem_daily_spatial_v1.json", spatial)
        spatial = {"file": "tem_daily_spatial_v1.json", "content_sha256": digest(spatial),
                   "candidate_grid_count": spatial["candidate_grid_count"], "selected_grid_count": len(indices),
                   "sampling_ratio": ratio, "spatial_sampling_seed": seed, "selected_indices_sha256": spatial["selected_indices_sha256"]}
    return {"source": grid.options["source"], "task": grid.options["target_type"], "bitmap": bitmap,
            "splits": partitions, "training_normalization": moments(count, total, squares), "spatial_sampling": spatial}


def _observations(product, source):
    parts = source["splits"]
    keys = {role: {_label_key(product, row) for row in part["members"]} for role, part in parts.items()}
    for index, role in enumerate(SPLITS):
        if any(keys[role] & keys[other] for other in SPLITS[index + 1:]):
            raise ValueError(f"{product}: an observation label is shared across baseline roles")
    splits = {}
    for role in SPLITS:
        rows = parts[role]["members"]
        coords = np.array([row["query"][:2] for row in rows])
        regions = _locations(*coords.T)
        coords = list(map(tuple, coords))
        by_region = {}
        for region in sorted(set(regions)):
            indices = np.flatnonzero(regions == region)
            by_region[region] = {"grids": len({coords[i] for i in indices}), "labels": len(indices)}
        by_latitude = {}
        for band in sorted({region.split("/")[0] for region in by_region}):
            indices = [i for i, region in enumerate(regions) if region.startswith(band + "/")]
            by_latitude[band] = {"grids": len({coords[i] for i in indices}), "labels": len(indices)}
        date = Counter(int(row["query"][2][:4]) for row in rows)
        splits[role] = {"members": rows, "years": sorted(date), "by_year": dict(date),
                        "stats": {"valid_labels": len(rows), "grids": len(set(coords)),
                                  "sites": len({row["site_id"] for row in rows}), "by_region": by_region,
                                  "by_latitude_band": by_latitude}}
    return {"source": source["source"], "task": source["task"], "splits": splits,
            "training_normalization": label_statistics(parts["train"]["members"])}


def prepare_manifests(source_directory, directory, *, seed=42, ratio=.10):
    directory, parent = Path(directory), Path(source_directory)
    sim_ref, simulation = _read_snapshot(parent / "simulation.json")
    obs_ref, observations = _read_snapshot(parent / "initial_observation.json")
    if (simulation["settings"]["simulation_mode"] != "full"
            or simulation["settings"]["simulation_split_mode"] != "temporal"
            or observations["settings"]["observation_split_mode"] != "temporal"):
        raise ValueError("Baseline preparation requires the full Task 6A temporal manifests")
    path = directory / FILENAME
    if path.exists():
        manifest = load_manifest(directory)
        sample = manifest["products"]["tem_emission"]["spatial_sampling"]
        if (manifest["source_manifests"] != [sim_ref, obs_ref] or sample["spatial_sampling_seed"] != seed
                or sample["sampling_ratio"] != ratio):
            raise ValueError("Baseline manifest identity differs. Use a separate output directory.")
        return manifest
    sources = {**simulation["settings"]["inputs"], **observations["settings"]["inputs"]}
    products = {
        name: _grid_manifest(directory, parent, name, simulation["products"][name], sources[name], seed, ratio, sim_ref["sha256"])
        for name in GRID_PRODUCTS
    }
    products.update({product: _observations(product, data) for product, data in observations["products"].items()})
    manifest = {"version": VERSION, "grid_geometry_version": DATA_QUERY_VERSION, "flux_unit": FLUX_UNIT,
                "source_manifests": [sim_ref, obs_ref], "inputs": sources, "products": products,
                "evaluation_scope": "retrospective estimation",
                "previous_exploration": "Astra audited small panels in some simulation holdout years"}
    freeze_json(path, {**manifest, "content_sha256": digest(manifest)})
    return load_manifest(directory)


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
