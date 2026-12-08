"""Apply a frozen global encoder to Task 1 point and rectangular queries."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from rasterio.coords import BoundingBox
from rasterio.crs import CRS
from rasterio.transform import Affine, array_bounds
from rasterio.warp import transform

from .environment import FEATURES, STATIC_CONTINUOUS
from .projected import WGS84, covered_windows, snap_pixel_edges
from .specs import as_datetime, normalize_longitude


VALID, NO_SPATIAL_MAPPING, OUTSIDE_CALENDAR, NO_ENVIRONMENT = range(4)
STATUS_NAMES = ("valid", "no_spatial_mapping", "outside_calendar", "no_environment")
EMBEDDING_DIM = 32
SOIL_DIM = len(STATIC_CONTINUOUS) - 1
DRIVER_KEYS = tuple(key for group in FEATURES for key in (group, f"{group}_valid"))


class SoilGrid:
    """Resolve native 5 km IDs from the CRS, affine and mappings in the NC."""

    def __init__(self, environment):
        file = environment._open()
        height, width = map(int, file.soil_raster_shape)
        affine = Affine(*file.soil_affine)
        crs = CRS.from_wkt(file["soil_crs"].crs_wkt)
        self.raster = SimpleNamespace(width=width, height=height, transform=affine, crs=crs,
                                      bounds=BoundingBox(*array_bounds(height, width, affine)))
        self.ids = environment.soil_ids
        self.mapped = (environment._take("projection_valid", slice(None)).astype(bool)
                       & (environment._take("era5_index", slice(None)) >= 0))

    def rectangle_pixels(self, lat, lon, delta_lat, delta_lon):
        grid = self.raster
        region = SimpleNamespace(lon=lon, delta_lon=delta_lon,
                                 latitude_bounds=(max(-90, lat - delta_lat / 2), min(90, lat + delta_lat / 2)))
        pieces = []
        for window, mask in covered_windows(grid, region, grid.width * grid.height):
            row, col = np.nonzero(mask)
            pieces.append((row + int(window.row_off)) * grid.width + col + int(window.col_off))
        return np.unique(np.concatenate(pieces)) if pieces else self.ids[:0]

    def members(self, lat, lon, delta_lat=0., delta_lon=0.):
        """Return the containing NC ID or mapped IDs intersecting a rectangle."""
        if (not np.isfinite([lat, lon, delta_lat, delta_lon]).all() or not -90 <= lat <= 90
                or not 0 <= delta_lat <= 180 or not 0 <= delta_lon <= 360 or bool(delta_lat) != bool(delta_lon)):
            raise ValueError("Expected a geographic point or a rectangle with positive geographic widths")
        lon = float(normalize_longitude(lon))
        grid = self.raster
        if delta_lat == 0:
            x, y = transform(WGS84, grid.crs, [lon], [lat])
            if not np.isfinite([x[0], y[0]]).all():
                return self.ids[:0]
            a = grid.transform
            col, row = np.floor(snap_pixel_edges([(x[0] - a.c) / a.a, (y[0] - a.f) / a.e])).astype(np.int64)
            if not (0 <= row < grid.height and 0 <= col < grid.width):
                return self.ids[:0]
            candidates = np.array([row * grid.width + col])
        else:
            candidates = self.rectangle_pixels(lat, lon, delta_lat, delta_lon)
        return self.matched_pixels(candidates, mapped_only=bool(delta_lat))

    def matched_pixels(self, candidates, *, mapped_only=False):
        rows = np.searchsorted(self.ids, candidates)
        inside = rows < len(self.ids)
        rows, candidates = rows[inside], candidates[inside]
        matched = self.ids[rows] == candidates
        if mapped_only:
            matched &= self.mapped[rows]
        return self.ids[rows[matched]]


def _observed(raw):
    static = raw["static_continuous_valid"].any(-1) | raw["static_categorical_valid"].any(-1)
    if raw["time_valid"].ndim == 2:
        static = static[:, None]
    return raw["time_valid"] & (static | raw["dynamic_valid"].any(-1) | raw["annual_valid"].any(-1))


class FrozenQueryEncoder:
    """Pool temporal windows per pixel, then pool equally over mapped pixels."""

    def __init__(self, environment, encoder, *, fallback=None, batch_size=128):
        if batch_size < 1:
            raise ValueError("Encoder batch size must be positive")
        self.environment = environment
        self.fallback = fallback
        self.encoder = encoder.eval().requires_grad_(False)
        self.batch_size = batch_size
        self.members = lru_cache(maxsize=1024)(SoilGrid(environment).members)

    def _point(self, reader, locations, starts, stops):
        if np.all(stops - starts == 1):
            raw = reader.get_points(locations, starts)
            valid = _observed(raw)
            vectors = np.full((len(locations), EMBEDDING_DIM), np.nan, np.float32)
            if valid.any():
                vectors[valid] = self.encoder.encode_point({key: raw[key][valid] for key in (*DRIVER_KEYS, "time_valid")}).cpu().numpy()
            return vectors, valid, raw["static_continuous_valid"][:, :SOIL_DIM].sum(1)
        raw = reader.get_sequences(locations, starts, stops)
        rows, days = np.nonzero(_observed(raw))
        counts = np.bincount(rows, minlength=len(locations))
        totals = np.zeros((len(locations), EMBEDDING_DIM), np.float64)
        if len(rows):
            point = {key: raw[key][rows] if key.startswith("static_") else raw[key][rows, days]
                     for key in (*DRIVER_KEYS, "time_valid")}
            np.add.at(totals, rows, self.encoder.encode_point(point).cpu().numpy())
        return totals / np.maximum(counts, 1)[:, None], counts > 0, raw["static_continuous_valid"][:, :SOIL_DIM].sum(1)

    def _temporal(self, reader, locations, starts, stops):
        edges = self.environment._year_edges
        left = starts.copy()
        valid = np.zeros(len(locations), bool)
        soil = np.zeros(len(locations), np.int8)
        totals = np.zeros((len(locations), EMBEDDING_DIM), np.float64)
        # Reset at each January 1. The shared affine projection commutes with
        # a day-weighted mean when a query intersects more than one year.
        while (active := np.flatnonzero(left < stops)).size:
            years = np.searchsorted(edges, left[active], side="right") - 1
            january = edges[years]
            right = np.minimum(stops[active], edges[years + 1])
            raw = reader.get_sequences(locations[active], january, right)
            start, end = left[active] - january, right - january
            observed = _observed(raw) & (np.arange(raw["time_valid"].shape[1]) >= start[:, None])
            valid[active] |= observed.any(1)
            soil[active] = raw["static_continuous_valid"][:, :SOIL_DIM].sum(1)
            vectors = self.encoder.encode_temporal_query(raw, start, end).cpu().numpy()
            totals[active] += vectors * (right - left[active])[:, None]
            left[active] = right
        return totals / (stops - starts)[:, None], valid, soil

    @torch.inference_mode()
    def encode(self, queries):
        """Return order-preserving embeddings, validity and native-source coverage."""
        queries = list(queries)
        vectors = np.full((len(queries), EMBEDDING_DIM), np.nan, dtype=np.float32)
        status = np.full(len(queries), OUTSIDE_CALENDAR, np.uint8)
        pixels = np.zeros(len(queries), np.int32)
        fallback = np.zeros(len(queries), bool)
        soil_variables = np.full(len(queries), -1, np.int8)
        if not queries:
            return {"vectors": vectors, "valid": status == VALID, "status": status, "soil_pixels": pixels,
                    "fallback": fallback, "soil_variables": soil_variables}
        if any(q.start_time != q.start_time.replace(hour=0, minute=0, second=0, microsecond=0)
               or q.end_time != q.end_time.replace(hour=0, minute=0, second=0, microsecond=0) for q in queries):
            raise ValueError("Global queries require UTC midnight boundaries")
        starts = self.environment._day_ids([q.start_time for q in queries])
        stops = self.environment._day_ids([q.end_time for q in queries])
        if (stops <= starts).any():
            raise ValueError("Global queries require a positive interval")
        bounds = lambda q: (q.lat, q.lon, q.delta_lat, q.delta_lon)
        eligible = sorted(np.flatnonzero((starts >= 0) & (stops <= len(self.environment.time))),
                          key=lambda i: (*bounds(queries[i]), starts[i], stops[i]))
        encode_windows = self._temporal if self.encoder.temporal else self._point
        for begin in range(0, len(eligible), self.batch_size):
            indices = np.array(eligible[begin:begin + self.batch_size])
            members = [self.members(*bounds(queries[i])) for i in indices]
            soil_ids = np.concatenate(members)
            spatial_counts = np.array([len(part) for part in members])
            owner = np.repeat(np.arange(len(indices)), spatial_counts)
            paths = [(self.environment, soil_ids, owner)]
            if self.fallback is not None:
                points = np.flatnonzero((spatial_counts == 0) &
                                        [queries[i].delta_lat == queries[i].delta_lon == 0 for i in indices])
                fallback[indices[points]] = True
                spatial_counts[points] = 1
                coordinates = np.asarray([(queries[i].lat, queries[i].lon) for i in indices[points]])
                paths.append((self.fallback, coordinates, points))
            counts = np.zeros(len(indices), np.int32)
            soil = np.full(len(indices), SOIL_DIM, np.int8)
            sums = np.zeros((len(indices), EMBEDDING_DIM), np.float64)
            for reader, locations, owners in paths:
                for start in range(0, len(locations), self.batch_size):
                    span = slice(start, start + self.batch_size)
                    query_rows = indices[owners[span]]
                    latent, valid, observed_soil = encode_windows(reader, locations[span], starts[query_rows], stops[query_rows])
                    if not np.isfinite(latent[valid]).all():
                        raise ValueError("An available query produced a nonfinite embedding")
                    kept = owners[span][valid]
                    np.add.at(sums, kept, latent[valid])
                    np.add.at(counts, kept, 1)
                    np.minimum.at(soil, kept, observed_soil[valid])
            valid = counts > 0
            status[indices] = np.where(valid, VALID, np.where(spatial_counts, NO_ENVIRONMENT, NO_SPATIAL_MAPPING))
            pixels[indices] = counts
            soil_variables[indices[valid]] = soil[valid]
            vectors[indices[valid]] = sums[valid] / counts[valid, None]
        return {"vectors": vectors, "valid": status == VALID, "status": status, "soil_pixels": pixels,
                "fallback": fallback, "soil_variables": soil_variables}

    def encode_region(self, lat, lon, start, end, *, delta_lat=0., delta_lon=0.):
        """Encode one rectangle with full widths in degrees and a half-open date window."""
        query = SimpleNamespace(lat=lat, lon=lon, delta_lat=delta_lat, delta_lon=delta_lon,
                                start_time=as_datetime(start), end_time=as_datetime(end))
        result = self.encode([query])
        return {key: value[0] for key, value in result.items()}
