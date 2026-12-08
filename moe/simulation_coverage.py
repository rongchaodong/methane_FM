"""Independent spatial checks and selection-impact reports for Simulation labels."""

from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
from math import ceil, floor, sqrt
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import netCDF4
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import transform

from encoding.environment import STATIC_CONTINUOUS

from .simulation import (FIT_SPLITS, SimulationMembers, _raw_masks, fit_statistics, open_grid, prepare_simulation,
                         read_simulation, simulation_epoch_budget)


SOIL = STATIC_CONTINUOUS[:-1]
GEOGRAPHY_VERSION = "Natural Earth 1:50m, v5.1.2"
GEOGRAPHY_URL = "https://www.naturalearthdata.com/downloads/50m-physical-vectors/"
REASONS = ("mapped", "outside_native_raster", "all_six_missing", "some_variables_absent",
           "all_six_present_without_common_pixel", "joint_soil_without_nc_mapping",
           "projection_or_mapping_disagreement")
EXAMPLES = {
    "Kansas, US": (40.25, -99.75, .5, .5),
    "Nicaragua, west": (13.25, -86.25, .5, .5),
    "Nicaragua, east": (13.25, -85.75, .5, .5),
    "Nicaragua, neighboring mapped cell": (13.25, -85.25, .5, .5),
    "Northern Greenland": (83.25, -43.75, .5, .5),
    "Kerguelen": (-49.25, 69.25, .5, .5),
    "East antimeridian TEM": (65.25, 179.75, .5, .5),
    "West antimeridian TEM": (65.25, -179.75, .5, .5),
    "Kansas MeMo": (40.5, -99.5, 1., 1.),
}


def _rasterized_ids(grid, bounds, steps):
    """Rasterize densely projected WGS84 boundaries using GDAL's scan conversion."""
    lat, lon, dy, dx = bounds
    south, north, west, east = lat - dy / 2, lat + dy / 2, lon - dx / 2, lon + dx / 2
    # These native product cells never cross the antimeridian. Split on the
    # other interruptions in PROJ's land-view Homolosine before projecting.
    pieces = []
    for bottom, top, cuts in ((south, min(north, 0), (-100, -20, 80)),
                              (max(south, 0), north, (-40,))):
        if bottom >= top:
            continue
        edges = [west, *(cut for cut in cuts if west < cut < east), east]
        for left, right in zip(edges[:-1], edges[1:]):
            xx = np.linspace(left + 1e-9, right - 1e-9, steps)
            yy = np.linspace(bottom + 1e-9, top - 1e-9, steps)
            x, y = transform("EPSG:4326", grid.crs,
                             np.r_[xx, np.full(steps, xx[-1]), xx[::-1], np.full(steps, xx[0])],
                             np.r_[np.full(steps, yy[0]), yy, np.full(steps, yy[-1]), yy[::-1]])
            ring = list(zip(x, y))
            a = grid.transform
            c0, c1 = max(0, floor((min(x) - a.c) / a.a)), min(grid.width, ceil((max(x) - a.c) / a.a))
            r0, r1 = max(0, floor((max(y) - a.f) / a.e)), min(grid.height, ceil((min(y) - a.f) / a.e))
            if c0 < c1 and r0 < r1:
                mask = rasterize([{"type": "Polygon", "coordinates": [ring]}], out_shape=(r1-r0, c1-c0),
                                 transform=a * Affine.translation(c0, r0), all_touched=True)
                row, col = np.nonzero(mask)
                pieces.append((row + r0) * grid.width + col + c0)
    return np.unique(np.concatenate(pieces)) if pieces else np.empty(0, dtype=np.int64)


def projected_edge_ids(grid, bounds):
    """Check positive-area edge pixels with direct PROJ transforms at native row edges."""
    lat, lon, dy, dx = bounds
    a = grid.transform
    south, north, west, east = lat - dy / 2, lat + dy / 2, lon - dx / 2, lon + dx / 2
    hemispheres = ((south, min(north, 0), (-180, -100, -20, 80, 180), (-160, -60, 20, 140)),
                   (max(south, 0), north, (-180, -40, 180), (-100, 30)))
    found = []
    for low, high, boundaries, meridians in hemispheres:
        if low >= high:
            continue
        for left, right, central in zip(boundaries[:-1], boundaries[1:], meridians):
            w, e = max(left, west), min(right, east)
            if w >= e:
                continue
            x0 = transform("EPSG:4326", grid.crs, [central], [0])[0][0]
            bottom, top = transform("EPSG:4326", grid.crs, [central, central], [low + 1e-9, high - 1e-9])[1]
            rows = np.arange(max(0, floor((top - a.f) / a.e)), min(grid.height, ceil((bottom - a.f) / a.e)))
            if not len(rows):
                continue
            upper = np.minimum(a.f + rows * a.e, top)
            lower = np.maximum(a.f + (rows + 1) * a.e, bottom)
            latitudes = transform(grid.crs, "EPSG:4326", np.full(2 * len(rows), x0), np.r_[lower, upper])[1]
            x_west = np.asarray(transform("EPSG:4326", grid.crs, np.full(2*len(rows), w + 1e-9), latitudes)[0])
            x_east = np.asarray(transform("EPSG:4326", grid.crs, np.full(2*len(rows), e - 1e-9), latitudes)[0])
            x_min = np.minimum(*x_west.reshape(2, -1))
            x_max = np.maximum(*x_east.reshape(2, -1))
            for row, first, stop in zip(rows, np.floor((x_min - a.c + 1e-5) / a.a).astype(int),
                                        np.ceil((x_max - a.c - 1e-5) / a.a).astype(int)):
                columns = np.arange(max(0, first), min(grid.width, stop))
                found.extend(row * grid.width + columns)
    return np.unique(np.asarray(found, dtype=np.int64))


def audit_site(bounds):
    soil, soil_bits, land, lakes = audit_site.inputs
    lat, lon, dy, dx = bounds
    pixels = soil.rectangle_pixels(*bounds)
    combined = soil_bits[pixels]
    variables = int(np.bitwise_or.reduce(combined, initial=np.uint8(0))).bit_count()
    mapped = soil.matched_pixels(pixels, mapped_only=True)
    independent = _rasterized_ids(soil.raster, bounds, 33)
    independent_mapped = soil.matched_pixels(independent, mapped_only=True)
    boundary_difference = len(np.setxor1d(pixels, independent, assume_unique=True))
    boundary_mapped_difference = len(np.setxor1d(mapped, independent_mapped, assume_unique=True))
    checked = projected_edge_ids(soil.raster, bounds) if boundary_difference else independent
    checked_mapped = soil.matched_pixels(checked, mapped_only=True)
    if bool(len(checked_mapped)) != bool(len(mapped)) or bool(len(checked)) != bool(len(pixels)):
        reason = REASONS[6]
    elif len(mapped):
        reason = REASONS[0]
    elif not len(pixels):
        reason = REASONS[1]
    elif not variables:
        reason = REASONS[2]
    elif variables < 6:
        reason = REASONS[3]
    elif not np.any(combined == 63):
        reason = REASONS[4]
    else:
        reason = REASONS[5]
    domain = {}
    if land is not None:
        south, north = round((90 - lat - dy / 2) * 20), round((90 - lat + dy / 2) * 20)
        west, east = round((180 + lon - dx / 2) * 20), round((180 + lon + dx / 2) * 20)
        local = land[south:north, west:east]
        domain = {"land_fraction": float(local.mean()), "large_lake_fraction": float(lakes[south:north, west:east].mean())}
    return {"reason": reason, "native_raster_pixels": len(pixels), "mapped_pixels": len(mapped),
            "joint_soil_pixels": int(np.count_nonzero(combined == 63)),
            "independent_raster_pixels": len(independent), "independent_mapped_pixels": len(independent_mapped),
            "raster_pixel_difference_count": boundary_difference, "mapped_pixel_difference_count": boundary_mapped_difference,
            "adjudicated_raster_pixel_difference_count": len(np.setxor1d(pixels, checked, assume_unique=True)),
            "adjudicated_mapped_pixel_difference_count": len(np.setxor1d(mapped, checked_mapped, assume_unique=True)),
            "mapped_ids_example": mapped[:8].tolist(), "mapped_ids": mapped.astype(np.int32),
            "native_variables": variables,
            **{f"native_{name}_valid_pixels": int(np.count_nonzero(combined & (1 << i))) for i, name in enumerate(SOIL)},
            **domain}


def geography(directory):
    if directory is None:
        return None, None, {}
    transform_ = Affine(.05, 0, -180, 0, -.05, 90)
    arrays, identities = [], {}
    for field in ("land", "lakes"):
        filename = directory / f"ne_50m_{field}.geojson"
        geometries = json.loads(filename.read_text())["features"]
        arrays.append(rasterize((item["geometry"] for item in geometries), out_shape=(3600, 7200), transform=transform_))
        with filename.open("rb") as stream:
            identities[field] = file_digest(stream, "sha256").hexdigest()
    return *arrays, {"source": GEOGRAPHY_VERSION, "url": GEOGRAPHY_URL, "sha256": identities,
                     "subpixel_resolution_degrees": .05}


def native_registration(grids, registry):
    rows = {}
    for name, grid in grids.items():
        path = next(iter(grid.files.values()))
        with netCDF4.Dataset(path) as src:
            axes = [src[grid.options[f"{axis}_axis"]] for axis in ("latitude", "longitude")]
            meta = [{key: str(getattr(axis, key)) for key in axis.ncattrs()} for axis in axes]
        shift = .25 if name.startswith("tem_") else 0.
        physical = grid.physical_lat
        assert np.array_equal(grid.lat[physical], grid.raw_lat[physical] + shift)
        assert np.array_equal(grid.lon, ((grid.raw_lon + shift + 180) % 360) - 180)
        dy, dx = grid.support
        rows[name] = {"source": str(path.resolve()), "native_coordinate_attributes": meta,
                      "shape": [len(grid.lat), len(grid.lon)], "orientation": ["ascending" if grid.lat[1] > grid.lat[0]
                                                                             else "descending", "ascending"],
                      "raw_lat": grid.raw_lat[[0, -1]].tolist(), "raw_lon": grid.raw_lon[[0, -1]].tolist(),
                      "offset_degrees": [shift, shift], "width_degrees": [dy, dx],
                      "latitude_center_range": [float(grid.lat[physical].min()), float(grid.lat[physical].max())],
                      "polar_padding_rows": np.flatnonzero(~physical).tolist(),
                      "longitude_center_range": [float(grid.lon.min()), float(grid.lon.max())],
                      "latitude_edge_range": [float(grid.lat[physical].min() - dy/2), float(grid.lat[physical].max() + dy/2)],
                      "longitude_edge_range": [float(grid.lon.min() - dx/2), float(grid.lon.max() + dx/2)]}
    daily, monthly = grids["tem_emission"], grids["tem_uptake"]
    monthly_rows = np.flatnonzero(monthly.physical_lat)
    daily_rows = daily.raw_lat.searchsorted(monthly.raw_lat[monthly_rows])
    assert np.array_equal(daily.raw_lat[daily_rows], monthly.raw_lat[monthly_rows])
    assert np.array_equal(monthly.raw_lon, daily.raw_lon)
    with netCDF4.Dataset(registry.drivers["clelev"].path) as src:
        field = src["clelev"]
        values = field[:]
        coarse = np.isfinite(np.ma.asarray(values).filled(np.nan))
        if field.dimensions == ("lon", "lat"):
            coarse = coarse.T
        y = np.argsort(src["lat"][:])
        x = np.argsort(((np.asarray(src["lon"][:]) + 180) % 360) - 180)
        coarse = coarse[np.ix_(y, x)]
    masks = []
    with netCDF4.Dataset(monthly.files[None]) as month_nc:
        var = month_nc[monthly.options["variable"]]
        for year, month in ((1979, 1), (1980, 7), (1996, 2), (2001, 10), (2018, 12)):
            with netCDF4.Dataset(daily.files[year]) as day_nc:
                values = day_nc[daily.options["variable"]][:, :, month - 1, 0]
                normal = np.isfinite(np.ma.asarray(values).filled(np.nan))
            iy = int(np.flatnonzero(month_nc["year"][:] == year)[0])
            monthly_valid = np.isfinite(np.ma.asarray(var[month - 1, iy]).filled(np.nan)).T
            assert not monthly_valid[~monthly.physical_lat].any()
            same = np.zeros_like(normal)
            same[daily_rows] = monthly_valid[monthly_rows]
            previous = np.vstack((same[1:], np.zeros_like(same[:1])))
            masks.append({"month": f"{year}-{month:02d}", "daily_finite": int(normal.sum()),
                          "monthly_finite": int(same.sum()), "aligned_xor": int(np.count_nonzero(normal ^ same)),
                          "old_monthly_offset_xor": int(np.count_nonzero(normal ^ previous)),
                          "daily_vs_coarse_elevation_xor": int(np.count_nonzero(normal ^ coarse))})
    return {"products": rows, "native_mask_comparison": masks,
            "daily_latitudes_absent_from_monthly": np.setdiff1d(daily.raw_lat, monthly.raw_lat[monthly_rows]).tolist()}


def label_stats(values, tail):
    if not len(values):
        return {"count": 0, "positive": 0, "negative": 0, "zero": 0}
    total = float(values.sum(dtype=np.float64))
    squares = float(np.dot(values, values))
    mean = total / len(values)
    positive, negative = values > 0, values < 0
    quantiles = (0., .01, .05, .25, .5, .75, .9, .95, .99, .999, 1.)
    return {"count": len(values), "mean": mean, "std": sqrt(max(0., squares / len(values) - mean**2)),
            "sum": total, "sum_sq": squares,
            "positive": int(positive.sum()), "negative": int(negative.sum()),
            "zero": int(len(values) - positive.sum() - negative.sum()),
            "positive_fraction": float(positive.mean()), "nonzero_fraction": float((positive | negative).mean()),
            "positive_sum": float(values[positive].sum()), "negative_abs_sum": float(-values[negative].sum()),
            "beyond_original_tail_count": int(np.count_nonzero(values > tail[1] if tail[0] == "upper" else values < tail[1])),
            "quantiles": dict(zip(map(str, quantiles), np.quantile(values, quantiles).tolist()))}


def distribution(dataset, mask, locations, product, role, original):
    rows = dataset.rows
    selected = mask[rows["cell"]]
    values = np.ascontiguousarray(rows["label"])
    upper = product == "tem_emission"
    tail = "upper" if upper else "lower", float(np.quantile(values, .95 if upper else .05))
    full = label_stats(values, tail)
    kept = full if selected.all() else label_stats(values[selected], tail)
    unmapped = label_stats(values[~selected], tail)
    years = dataset.grid.period_years[rows["period"]]
    def annual(condition):
        counts = np.bincount(years[condition], minlength=int(years.max())+1)
        return {year: int(counts[int(year)]) for year in original["by_year"]}

    _sum = "positive_sum" if upper else "negative_abs_sum"
    locations = int(mask[locations].sum())
    cell = int(rows[0]["cell"])
    first = dataset.grid.query(int(rows["period"].min()), cell)
    last = dataset.grid.query(int(rows["period"].max()), cell)
    return {"split": role, "unit": original.get("output_unit", "mg_ch4_m2_day"), "full": full,
            "eligible_if_excluded": kept, "unmapped": unmapped, "reference_tail": tail,
            "calendar_start_stop": [str(first.start_time.date()), str(last.end_time.date())],
            "unmapped_share_of_intensity_sum": unmapped.get(_sum, 0.) / full[_sum] if full[_sum] else 0.,
            "locations_if_excluded": locations,
            "coverage_of_valid_locations_if_excluded": locations / original["locations"],
            "coverage_of_physical_grid_if_excluded": original["coverage_of_physical_grid"] * locations / original["locations"],
            "original_legal_pool": original["available_valid_labels"],
            "share_of_original_legal_pool_if_excluded": kept["count"] / original["available_valid_labels"],
            "unmapped_by_year": annual(~selected), "eligible_by_year_if_excluded": annual(selected)}


def summarize_candidate(products, batch_size, epoch_size):
    sizes, normalization = {}, {}
    for split in FIT_SPLITS:
        counts = {name: row[split]["selection_effect"]["eligible_if_excluded"]["count"] for name, row in products.items()}
        total = sum(counts.values())
        tasks = {"emission": counts["tem_emission"], "uptake": counts["tem_uptake"] + counts["memo_uptake"]}
        sizes[split] = {"total": total, "product_counts": counts, "task_counts": tasks,
                        "product_fractions": {key: count / total for key, count in counts.items()},
                        "task_fractions": {key: count / total for key, count in tasks.items()}}
    for task, names in (("emission", ("tem_emission",)), ("uptake", ("tem_uptake", "memo_uptake"))):
        rows = [products[name]["train"]["selection_effect"]["eligible_if_excluded"] for name in names]
        count = sum(row["count"] for row in rows)
        mean = sum(row["sum"] for row in rows) / count
        std = sqrt(max(0, sum(row["sum_sq"] for row in rows) / count - mean**2))
        normalization[task] = {"count": count, "mean": mean, "std": std}
    epochs = simulation_epoch_budget(sizes["train"]["total"], batch_size, epoch_size)
    return {"status": "audit_only", "ratios": sizes, "train_only_label_normalization": normalization,
            "max_epochs": len(epochs), "optimizer_steps": sum(epoch["optimizer_steps"] for epoch in epochs),
            "epochs": epochs, "batch_size": batch_size}


def geographic_group(site):
    if "land_fraction" not in site:
        return ()
    land, lake = site["land_fraction"], site["large_lake_fraction"]
    groups = (("lake_overlap", lake > 0), ("coast_crossing", 0 < land < 1),
              ("entirely_land", land >= 1), ("no_land_in_basemap", land == 0))
    return tuple(key for key, flag in groups if flag)


def selection_examples(records, spatial):
    from collections import defaultdict

    examples = defaultdict(dict)
    for (name, role), (dataset, labels, positive, positions, bounds) in records.items():
        grid = dataset.grid
        by_bounds = dict(zip(bounds, positions))
        named = dict(EXAMPLES)
        for reason in REASONS:
            example = next((site for site in bounds if spatial[site]["reason"] == reason), None)
            if example is not None and example not in named.values():
                named[f"First {reason}"] = example
        for label, coordinates in named.items():
            if coordinates not in by_bounds:
                continue
            cell = by_bounds[coordinates]
            yi, xi = divmod(cell, len(grid.lon))
            key = (name, role, label)
            index = int(np.argmax(dataset.rows["cell"] == cell))
            member = dataset[index]
            query = member["query"]
            raw_lat, raw_lon = float(grid.raw_lat[yi]), float(grid.raw_lon[xi])
            submitted = (float(query.lat), float(query.lon), query.delta_lat, query.delta_lon)
            if submitted != coordinates:
                raise AssertionError(f"Native manifest ID and Query disagree: {key}")
            lat, lon, dy, dx = submitted
            expected = (raw_lat, raw_lat + dy, raw_lon, raw_lon + dx) if name.startswith("tem_") else (
                        raw_lat - dy / 2, raw_lat + dy / 2, raw_lon - dx / 2, raw_lon + dx / 2)
            assert (*query.latitude_bounds, lon - dx/2, lon + dx/2) == expected
            assert query.start_time.hour == query.end_time.hour == 0
            period = int(dataset.rows[index]["period"])
            with netCDF4.Dataset(grid.files[grid.dates[period][1]]) as source:
                raw = grid.sample(period, cell, source[grid.options["variable"]])
            assert raw["quality_mask"] and raw["query"] == query and raw["target"] == member["target"]
            examples[name, label][role] = {"native_cell": int(cell), "raw_lat": raw_lat, "raw_lon": raw_lon,
                                          "center": [lat, lon], "widths": [dy, dx], "bounds_s_n_w_e": expected,
                                          "support_example": [str(x) for x in member["temporal_support"]],
                                          "source_label_mg_ch4_m2_day": member["target"],
                                          "labels": int(labels[cell]), "positive_labels": int(positive[cell]),
                                          **spatial[coordinates]}
    return {f"{product} / {label}": roles for (product, label), roles in examples.items()}


def plot_coverage(output, footprints, land, lakes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    palette = ListedColormap(("#ddeaf0", "#f3f1e8", "#9ac3d8"))
    water_land = land + lakes * (2 - land)
    names = {"tem_emission": "TEM Daily emission", "tem_uptake": "TEM Monthly uptake", "memo_uptake": "MeMo Monthly uptake"}
    points = {}
    for product, sites in footprints.items():
        data = np.asarray([(loc[1], loc[0], valid) for loc, valid in sites.items()])
        points[product] = data[data[:,2] == 1, :2], data[data[:,2] == 0, :2]

    def panel(axis, product, extent, size):
        west, east, south, north = extent
        x0, x1 = (int(round((value + 180) * 20)) for value in (west, east))
        y0, y1 = (int(round((90 - value) * 20)) for value in (north, south))
        axis.imshow(water_land[y0:y1, x0:x1], extent=extent, interpolation="nearest", origin="upper",
                    cmap=palette, vmin=0, vmax=2, zorder=0)
        for xy, color, s, alpha in zip(points[product], ("#287288", "#b72338"), (size, size * 2.2), (.55, .9)):
            view = xy[(xy[:, 0] >= west) & (xy[:, 0] <= east) & (xy[:, 1] >= south) & (xy[:, 1] <= north)]
            axis.scatter(*view.T, s=s, c=color, alpha=alpha, edgecolors="none", rasterized=True, zorder=3)
        axis.set(xlim=(west, east), ylim=(south, north), aspect="equal")
        axis.grid(alpha=.22, linewidth=.4)
        axis.tick_params(length=2, labelsize=8)
        for physical, orient in ((axis.xaxis, "EW"), (axis.yaxis, "NS")):
            physical.set_major_formatter(FuncFormatter(lambda n, _, d=orient: f"{abs(n):g}°{d[int(n < 0)]}"
                                                       if n else "0°"))

    legend = [Line2D([0], [0], marker="o", color="white", markerfacecolor=shade, markersize=7, label=label)
              for shade, label in (("#287288", "Mapped label location"), ("#b72338", "No mapped 5 km pixel"))]
    figure, axes = plt.subplots(3, 1, figsize=(13, 13), layout="constrained")
    for axis, product in zip(axes, names):
        panel(axis, product, (-180, 180, -86, 88), .75)
        valid, missing = map(len, points[product])
        axis.set_title(f"{names[product]}  ·  {valid+missing:,} labeled locations  ·  {missing:,} unmapped", fontsize=11)
    figure.legend(handles=legend, ncol=2, loc="outside lower center", frameon=False)
    figure.supxlabel(f"Union of training and validation locations. Basemap {GEOGRAPHY_VERSION}.", fontsize=9)
    figure.savefig(output / "coverage-global.png", dpi=175)
    plt.close(figure)

    zones = (("Greenland and Canadian Arctic", (-100, -8, 58, 87)),
             ("Svalbard and Barents Sea", (0, 82, 66, 85)),
             ("Eastern Canada and lakes", (-96, -48, 44, 65)),
             ("Nicaragua", (-88, -82, 10, 16)), ("Kerguelen", (66, 74, -53, -46)),
             ("Caspian Sea", (46, 56, 37, 49)))
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for axis, (name, extent) in zip(axes.flat, zones):
        panel(axis, "tem_uptake", extent, 9)
        axis.set_title(name, fontsize=11)
    figure.suptitle("TEM Monthly locations in selected regions", fontsize=14)
    figure.legend(handles=legend, ncol=2, loc="outside lower center", frameon=False)
    figure.savefig(output / "coverage-regions.png", dpi=175)
    plt.close(figure)


def _file_record(path):
    with path.open("rb") as stream:
        return {"path": str(path.resolve()), "sha256": file_digest(stream, "sha256").hexdigest(),
                "bytes": path.stat().st_size}


def _unselected_exclusions(grid, product, records):
    """Count original legal labels at audited exclusions before date sampling."""
    counts = {role: len(records[role]) for role in FIT_SPLITS}
    sampled = FIT_SPLITS if grid.product == "tem_emission" else ("validation",)
    cells = {role: np.unique(records[role]["cell"]) for role in sampled if len(records[role])}
    if not cells:
        return counts
    counts.update({role: 0 for role in cells})
    with ExitStack() as stack:
        files = {}
        for tile in grid.tiles(32 * 2**20):
            year, _, _, _ = tile
            periods, offset, size = grid.tile_layout(tile)
            years = grid.period_years[periods[periods >= 0]]
            selection = {}
            for role, excluded in cells.items():
                first, last = product["years"][role]
                indices = excluded[np.searchsorted(excluded, offset):np.searchsorted(excluded, offset + size)] - offset
                time = (years >= first) & (years <= last)
                if len(indices) and time.any():
                    selection[role] = (time, indices)
            if not selection:
                continue
            if year not in files:
                files[year] = stack.enter_context(netCDF4.Dataset(grid.files[year]))[grid.options["variable"]]
            values = grid.read_tile(files[year], tile)
            for role, (time, indexes) in selection.items():
                _, valid = _raw_masks(grid, values[time][:, indexes])
                counts[role] += int(valid.sum())
    return counts


def _copy_covered_members(dataset, mask, removed, target, available):
    grid, original = dataset.grid, dataset.descriptor
    old_hash, new_hash = sha256(), sha256()
    locations, years = set(), Counter()
    count = cursor = positive = negative = 0
    total = squares = 0.
    with target.open("wb") as stream:
        for start in range(0, len(dataset), 1_000_000):
            data = dataset.rows[start:start + 1_000_000]
            old_hash.update(memoryview(data).cast("B"))
            keep = mask[data["cell"]]
            excluded = data[~keep]
            if not np.array_equal(excluded, removed[cursor:cursor + len(excluded)]):
                raise ValueError(f"Audited excluded member records differ from {dataset.path}")
            cursor += len(excluded)
            data = data[keep]
            data.tofile(stream)
            new_hash.update(memoryview(data).cast("B"))
            labels = data["label"]
            count += len(labels)
            positive += int((labels > 0).sum())
            negative += int((labels < 0).sum())
            total += float(labels.sum(dtype=np.float64))
            squares += float(np.square(labels).sum(dtype=np.float64))
            locations.update(np.unique(data["cell"]).tolist())
            years.update({int(year): int(num) for year, num in zip(*np.unique(
                grid.period_years[data["period"]], return_counts=True))})
    if old_hash.hexdigest() != original["sha256"] or cursor != len(removed):
        raise ValueError(f"Source or audited exclusions changed for {dataset.path}")
    mean = total / count
    return {**original, "file": target.name, "bytes": target.stat().st_size, "sha256": new_hash.hexdigest(),
            "valid_labels": count, "available_valid_labels": available, "valid_locations": len(locations),
            "locations": len(locations), "coverage_of_valid_locations": 1.,
            "coverage_of_physical_grid": len(locations) / (int(grid.physical_lat.sum()) * len(grid.lon)),
            "sampled_fraction": count / available, "by_year": {year: years[int(year)] for year in original["by_year"]},
            "distribution": {"mean": mean, "std": sqrt(max(0., squares / count - mean**2)),
                             "sum": total, "sum_sq": squares, "positive": positive, "negative": negative,
                             "zero": count - positive - negative},
            "original_valid_locations": original["valid_locations"], "original_valid_labels": original["valid_labels"],
            "original_available_valid_labels": original["available_valid_labels"],
            "retained_fraction_of_original_legal_locations": len(locations) / original["valid_locations"],
            "excluded_labels": cursor, "excluded_locations": len(np.unique(removed["cell"]))}


def publish_covered_simulation(config, audit_dir, output):
    """Publish an exact subsequence of a frozen manifest using the approved coverage audit."""
    from encoding.environment import Environment
    from encoding.global_ae_data import dataset_identity
    from .global_features import rectangle_index_identity

    source, manifest = prepare_simulation(config["data"])
    audit = json.loads((audit_dir / "coverage.json").read_text())
    with Environment(config["feature"]["environment_nc"]) as env:
        environment = dataset_identity(env)
    if ("coverage_filter" in manifest or audit["manifest"] != source or audit["environment"] != environment
            or audit["geometry_comparison"]["coverage_disagreements"]):
        raise ValueError("Publication requires the independently verified audit of the original members")
    with np.load(audit_dir / "rectangle-index.npz", allow_pickle=False) as index:
        if json.loads(index["identity"].item()) != rectangle_index_identity(environment):
            raise ValueError("Audited rectangle index identity changed")
        indexed = {tuple(bounds): bool(size) for bounds, size in zip(index["coordinates"], np.diff(index["offsets"]))}
    if output.exists():
        raise FileExistsError(f"Covered Simulation publication directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".simulation-nc-covered-", dir=output.parent) as work, \
            np.load(audit_dir / "coverage-locations.npz", allow_pickle=False) as masks, \
            np.load(audit_dir / "audit-unmapped-labels.npz", allow_pickle=False) as exclusions:
        staging = Path(work) / "manifest"
        covered = staging / "coverage"
        covered.mkdir(parents=True)
        records = staging / "exclusions"
        records.mkdir()
        for name in ("audit-unmapped-labels.npz", "audit-unmapped-locations.csv"):
            copyfile(audit_dir / name, records / name)
        for name in ("coverage-locations.npz", "rectangle-index.npz"):
            copyfile(audit_dir / name, covered / name)
        products, counts = {}, {}
        for name, product in manifest["products"].items():
            grid = open_grid(name, manifest["settings"]["inputs"][name])
            removed = {role: exclusions[f"{name}_{role}"] for role in FIT_SPLITS}
            raw_removed = _unselected_exclusions(grid, product, removed)
            products[name] = {**product, "splits": {}}
            counts[name] = {}
            for role, original in product["splits"].items():
                mask = masks[f"{name}_{role}"]
                if len(np.unique(removed[role]["cell"])) != audit["products"][name][role]["locations"].get("unmapped", 0):
                    raise ValueError(f"Audited exclusion count changed for {name}/{role}")
                locations = np.r_[np.flatnonzero(mask), np.unique(removed[role]["cell"])]
                for cell in locations:
                    y, x = divmod(cell, len(grid.lon))
                    bounds = (float(grid.lat[y]), float(grid.lon[x]), *grid.support)
                    if indexed[bounds] != mask[cell]:
                        raise ValueError(f"Spatial audit and index disagree for {name} cell {cell}")
                dataset = SimulationMembers(grid, Path(source["path"]).parent / original["file"], original)
                available = original["available_valid_labels"] - raw_removed[role]
                result = _copy_covered_members(dataset, mask, removed[role], staging / original["file"], available)
                dataset.close()
                if result["valid_labels"] != audit["products"][name][role]["samples"]["mapped"]:
                    raise ValueError(f"Published member count differs from the audit for {name}/{role}")
                products[name]["splits"][role] = result
                counts[name][role] = {"samples": {"total": result["valid_labels"], "mapped": result["valid_labels"]},
                                      "locations": {"total": result["locations"], "mapped": result["locations"]}}
                print(f"{name}/{role}: {result['valid_labels']:,} members at {result['locations']:,} mapped locations", flush=True)
        norm, ratios = fit_statistics(products)
        coverage_filter = {"rule": "Keep original member order and retain exactly the NC-mapped rectangles.",
                           "original_manifest": source, "coverage_audit": _file_record(audit_dir / "coverage.json"),
                           "exclusion_records": {path.name: {"sha256": _file_record(path)["sha256"],
                                                            "file": f"exclusions/{path.name}"}
                                                 for path in records.iterdir()}}
        published = {**manifest, "products": products, "label_normalization": norm, "ratios": ratios,
                     "coverage_filter": coverage_filter}
        (staging / "simulation.json").write_text(json.dumps(published, sort_keys=True, indent=2, allow_nan=False) + "\n")
        ref, _ = read_simulation(staging / "simulation.json")
        ref["path"] = str((output / "simulation.json").resolve())
        summary = {"manifest": ref, "environment": environment, "products": counts,
                   "original_coverage_audit": coverage_filter["coverage_audit"]}
        (covered / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
        staging.rename(output)
    return prepare_simulation({**config["data"], "simulation_manifest_dir": str(output),
                               "simulation_require_nc_coverage": True},
                              batch_size=config["training"]["pretrain"]["batch_size"], publish_report=True)
