"""Model-independent access to native data indexed by a 5 km SoilGrids pixel."""

import os
from pathlib import Path
from time import perf_counter

import netCDF4
import numpy as np


SCHEMA_VERSION = "global-environment-5km-v1"
STATIC_CONTINUOUS = ("Bd", "Clay", "Ph", "SOC", "Sand", "Silt", "clelev")
STATIC_CATEGORICAL = ("climatetype", "cltveg", "vegetation_type_11")
DYNAMIC = ("TAIR", "VAPR", "PREC", "SOLR", "SM")
ANNUAL = ("CH4_concentration", "CO2_concentration")
FEATURES = dict(static_continuous=STATIC_CONTINUOUS, static_categorical=STATIC_CATEGORICAL,
                dynamic=DYNAMIC, annual=ANNUAL)
SOIL_METADATA = ("soil_id", "soil_row", "soil_col", "soil_x", "soil_y", "lat", "lon", "projection_valid",
                 "era5_index", "era5_mapping_status", "coarse_index", "coarse_mapping_status")
CATEGORY_FILL = -32768
TIME_ORIGIN = np.datetime64("1970-01-01", "D")
TIME_UNITS = "days since 1970-01-01 00:00:00"
DYNAMIC_BITS = np.left_shift(np.uint8(1), np.arange(len(DYNAMIC), dtype=np.uint8))


class Environment:
    """Read original physical values and explicit validity masks.

    Integer day IDs are zero-based file offsets. Date strings and datetime64
    days are also accepted. All sequence windows are left-closed, right-open.
    """

    def __init__(self, path, *, cache_static=False, chunk_cache_mib=32):
        self.path = Path(path)
        self.chunk_cache_mib = chunk_cache_mib
        self._file = self._pid = None
        self._static = {}
        self.read_bytes = 0
        self.read_calls = 0
        self.read_profile = None
        with netCDF4.Dataset(self.path) as file:
            file.set_auto_mask(False)
            if file.schema_version != SCHEMA_VERSION:
                raise ValueError(f"Unsupported environment schema: {file.schema_version}")
            self.features = {name: tuple(file[f"{name}_name"][:]) for name in FEATURES}
            if self.features != FEATURES:
                raise ValueError("Unexpected environment feature order")
            self.units = {name: tuple(file[f"{name}_unit"][:]) for name in FEATURES}
            self.soil_ids = file["soil_id"][:]
            self.time = file["time"][:]
            self.dates = TIME_ORIGIN + self.time.astype("timedelta64[D]")
            self.years = file["year"][:]
            self._annual_row = file["visible_annual_index"][:]
            self._annual = np.concatenate((file["annual"][:], np.full((1, len(ANNUAL)), np.nan, np.float32)))
            self._annual_valid = np.concatenate((file["annual_valid"][:].astype(bool),
                                                np.zeros((1, len(ANNUAL)), bool)))
            calendar_years = self.dates.astype("datetime64[Y]")
            self._year_edges = np.r_[0, np.flatnonzero(calendar_years[1:] != calendar_years[:-1]) + 1, len(self.time)]
            self.chunk_shape = file["dynamic"].chunking()
            cell_chunk, day_chunk = (1, 366) if self.chunk_shape == "contiguous" else self.chunk_shape[:2]
            self.block_shape = cell_chunk, day_chunk
            self._time_blocks = (len(self.time) + day_chunk - 1) // day_chunk
            if cache_static:
                for name in (*SOIL_METADATA, "soil_continuous", "soil_continuous_valid", "coarse_continuous",
                             "coarse_continuous_valid", "static_categorical", "static_categorical_valid"):
                    if name == "soil_id":
                        continue
                    self._static[name] = file[name][:]
                    self._static[name].flags.writeable = False
        self.soil_ids.flags.writeable = False

    def _open(self):
        pid = os.getpid()
        if self._pid != pid or self._file is None:
            self.close()
            self._file = netCDF4.Dataset(self.path)
            self._pid = pid
            self._file.set_auto_mask(False)
            for name in ("dynamic", "dynamic_valid"):
                var = self._file[name]
                if var.chunking() != "contiguous":
                    size = int(self.chunk_cache_mib * 1024**2)
                    var.set_var_chunk_cache(size, 10007, .75)
        return self._file

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __getstate__(self):
        return {**self.__dict__, "_file": None, "_pid": None}

    def _soil_rows(self, soil_ids):
        ids = np.asarray(soil_ids)
        if ids.dtype.kind not in "iu":
            raise ValueError("Soil IDs must be integers")
        rows = np.searchsorted(self.soil_ids, ids)
        if np.any(rows >= len(self.soil_ids)) or np.any(self.soil_ids[rows] != ids):
            raise KeyError("Unknown soil_id")
        return rows

    def _day_ids(self, days):
        days = np.asarray(days)
        if days.dtype.kind in "iu":
            return days.astype(np.int64)
        if days.dtype.kind not in "MOSU":
            raise ValueError("Days must be integer file offsets or calendar dates")
        return (days.astype("datetime64[D]") - self.dates[0]).astype(np.int64)

    def _take(self, name, sorted_rows):
        if name == "soil_id":
            return self.soil_ids[sorted_rows]
        if name in self._static:
            return self._static[name][sorted_rows]
        if self.read_profile is None:
            return self._open()[name][sorted_rows]
        started = perf_counter()
        values = self._open()[name][sorted_rows]
        self.read_profile["metadata_seconds"] += perf_counter() - started
        self.read_profile["metadata_calls"] += 1
        self.read_profile["metadata_values"] += values.size
        self.read_profile["metadata_returned_bytes"] += values.nbytes
        return values

    def _locations(self, rows, *, metadata=True):
        unique, inverse = np.unique(rows, return_inverse=True)
        names = SOIL_METADATA if metadata else ("era5_index", "coarse_index")
        result = {name: self._take(name, unique) for name in names}
        soil = self._take("soil_continuous", unique)
        soil_valid = self._take("soil_continuous_valid", unique).astype(bool)
        coarse = result["coarse_index"]
        matched = coarse >= 0
        coarse_rows, lookup = np.unique(coarse[matched], return_inverse=True)
        for name, stored, width, dtype, fill in (
            ("static_continuous", "coarse_continuous", 1, np.float32, np.nan),
            ("static_categorical", "static_categorical", len(STATIC_CATEGORICAL), np.int16, CATEGORY_FILL),
        ):
            values = np.full((len(unique), width), fill, dtype)
            valid = np.zeros(values.shape, bool)
            if len(coarse_rows):
                values[matched] = self._take(stored, coarse_rows)[lookup]
                valid[matched] = self._take(f"{stored}_valid", coarse_rows)[lookup]
            if name == "static_continuous":
                values = np.concatenate((soil, values), axis=1)
                valid = np.concatenate((soil_valid, valid), axis=1)
            result[name], result[f"{name}_valid"] = values, valid
        return {name: values[inverse] for name, values in result.items()}

    def _dynamic(self, cells, starts, ends):
        """Merge intersecting or adjacent native chunks, keeping input order and multiplicity."""
        n_days = ends - starts
        values = np.full((len(cells), n_days.max(), len(DYNAMIC)), np.nan, np.float32)
        flags = np.zeros(values.shape[:2], np.uint8)
        requests = np.flatnonzero(cells >= 0)
        if len(requests):
            cell_chunk, day_chunk = self.block_shape
            first, last = starts[requests] // day_chunk, (ends[requests] - 1) // day_chunk
            counts = last - first + 1
            chunks = np.repeat(first - (counts.cumsum() - counts), counts) + np.arange(counts.sum())
            requests = np.repeat(requests, counts)
            keys = (cells[requests].astype(np.int64) // cell_chunk) * self._time_blocks + chunks
            order = keys.argsort(kind="stable")
            keys, chunks, requests = keys[order], chunks[order], requests[order]
            gaps = (np.diff(keys) > 1) | (np.diff(keys // self._time_blocks) != 0)
            boundaries = np.r_[0, np.flatnonzero(gaps) + 1, len(keys)]
            profile = self.read_profile
            if profile is not None:
                profile["dynamic_chunk_payload_bytes"] += (1 + np.count_nonzero(np.diff(keys))) * (
                    cell_chunk * day_chunk * (len(DYNAMIC) * np.dtype(np.float32).itemsize + 1))
                profile["dynamic_requested_bytes"] += int(n_days[cells >= 0].sum()) * (len(DYNAMIC) * 4 + 1)
            file = self._open()
            field, mask = file["dynamic"], file["dynamic_valid"]
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                # A request can occur in several touched time chunks of this run.
                ids = np.unique(requests[left:right])
                begin = np.maximum(starts[ids], chunks[left] * day_chunk)
                stop = np.minimum(ends[ids], (chunks[right - 1] + 1) * day_chunk)
                rows = cells[ids]
                x, y = int(rows.min()), int(begin.min())
                rectangle = (slice(x, int(rows.max()) + 1), slice(y, int(stop.max())))
                start = perf_counter() if profile is not None else None
                block, bits = field[rectangle], mask[rectangle]
                if profile is not None:
                    profile["dynamic_read_seconds"] += perf_counter() - start
                self.read_bytes += block.nbytes + bits.nbytes
                self.read_calls += 2
                offsets = np.arange((stop - begin).max())
                row, offset = np.nonzero(offsets < (stop - begin)[:, None])
                sample = ids[row]
                day = begin[row] + offset
                source = rows[row] - x, day - y
                target = sample, day - starts[sample]
                values[target], flags[target] = block[source], bits[source]
        return values, (flags[..., None] & DYNAMIC_BITS) != 0

    def _read(self, soil_ids, start_days, end_days, *, annual_read=False):
        rows, starts, ends = np.broadcast_arrays(self._soil_rows(soil_ids), self._day_ids(start_days),
                                                 self._day_ids(end_days))
        if rows.ndim != 1 or not len(rows):
            raise ValueError("A batch must contain one or more soil IDs and day windows")
        if np.any(starts < 0) or np.any(ends > len(self.time)) or np.any(ends <= starts):
            raise IndexError("A day window is outside the file or has nonpositive length")
        result = self._locations(rows)
        cells = result["era5_index"]
        if annual_read:
            edge = self._year_edges.searchsorted(starts, side="right") - 1
            pairs, lookup = np.unique(np.column_stack((cells, edge)), axis=0, return_inverse=True)
            left, right = self._year_edges[pairs[:, 1]], self._year_edges[pairs[:, 1] + 1]
            values, valid = self._dynamic(pairs[:, 0], left, right)
            offset = starts - left[lookup]
            values, valid = values[lookup, offset][:, None], valid[lookup, offset][:, None]
        else:
            values, valid = self._dynamic(cells, starts, ends)
        days = starts[:, None] + np.arange(values.shape[1])
        observed = days < ends[:, None]
        days = np.where(observed, days, -1).astype(np.int32)
        dates = np.where(observed, self.dates[days], np.datetime64("NaT", "D"))
        annual_rows = np.where(observed, self._annual_row[days], -1)
        return dict(result, dynamic=values, dynamic_valid=valid, annual=self._annual[annual_rows],
                    annual_valid=self._annual_valid[annual_rows], day_id=days, date=dates, time_valid=observed)

    def get_sequences(self, soil_ids, start_days, end_days):
        """Read windows as one batch; unequal lengths are padded with time_valid=False."""
        return self._read(np.atleast_1d(soil_ids), start_days, end_days)

    def get_sequence(self, soil_id, start_day, end_day):
        return {name: values[0] for name, values in self.get_sequences([soil_id], start_day, end_day).items()}

    def get_points(self, soil_ids, day_ids, *, annual_read=False):
        days = self._day_ids(day_ids)
        batch = self._read(np.atleast_1d(soil_ids), days, days + 1, annual_read=annual_read)
        for name in ("dynamic", "dynamic_valid", "annual", "annual_valid", "day_id", "date", "time_valid"):
            batch[name] = batch[name][:, 0]
        return batch

    def get_point(self, soil_id, day_id):
        return {name: values[0] for name, values in self.get_points([soil_id], day_id).items()}

    def native_blocks(self, start, stop, *, cells_per_block=4096, values=True, validity=True):
        """Stream native rectangles in file chunk order for weighted dataset statistics."""
        file = self._open()
        spatial, temporal = self.block_shape
        cells_per_block = max(spatial, cells_per_block // spatial * spatial)
        for first in range(start // temporal * temporal, stop, temporal):
            days = slice(max(start, first), min(stop, first + temporal))
            for cell in range(0, len(file.dimensions['era5_cell']), cells_per_block):
                rows = slice(cell, min(cell + cells_per_block, len(file.dimensions['era5_cell'])))
                yield (rows, days, file['dynamic'][rows, days, :] if values else None,
                       file['dynamic_valid'][rows, days] if validity else None)


def physics_for_environment(sample, sm_negative_tolerance=.001, *, dtype=np.float64):
    """Apply the audited baseline formulas to a point or every day of a sequence."""
    from baseline.physics import daily_physics_targets

    soil_columns = [STATIC_CONTINUOUS.index(name) for name in ("Bd", "Clay", "Sand", "Silt")]
    sm_column = DYNAMIC.index("SM")
    soil = np.asarray(sample["static_continuous"])[..., soil_columns]
    soil_valid = np.asarray(sample["static_continuous_valid"], dtype=bool)[..., soil_columns]
    sm = np.asarray(sample["dynamic"])[..., sm_column]
    sm_valid = np.asarray(sample["dynamic_valid"], dtype=bool)[..., sm_column]
    extra_axes = (1,) * (sm.ndim + 1 - soil.ndim)
    shape = (*soil.shape[:-1], *extra_axes, soil.shape[-1])
    values, valid, anomalies = daily_physics_targets(soil.reshape(shape), soil_valid.reshape(shape), sm, sm_valid,
                                                     sm_negative_tolerance, dtype=dtype)
    if "time_valid" in sample:
        observed = np.asarray(sample["time_valid"], dtype=bool)
        valid &= observed[..., None]
        values[~valid] = 0
        anomalies = {name: flags & observed for name, flags in anomalies.items()}
    return values, valid, anomalies
