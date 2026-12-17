"""Shared reference anchors, expert fingerprints and raw-driver sensitivity."""

from collections import defaultdict
from hashlib import sha256
import heapq
import json

import numpy as np

from encoding.sampling import query_region, query_season
from encoding.specs import DriverRegistry, QuerySpec, as_datetime

from ..data import GRID_PRODUCTS, cache_query_key
from ..model import TARGET_TYPES
from .inference import infer_experts
from .inputs import arrays, batch_features, require_same_features, write_csv, write_json, write_npz


DRIVERS = {
    "TAIR": "Temperature", "PREC": "Precipitation", "SM": "Soil moisture",
    "SOLR": "Solar radiation", "VAPR": "Vapor pressure", "SOC": "Soil organic carbon", "Ph": "pH",
}
RESPONSE_FIELDS = (
    "base_physical", "residual_normalized", "residual_physical", "routing_weights",
    "contribution_physical", "prediction_physical",
)


def feature_columns(provenance, dimension):
    """Resolve saved column names against their Registry scales and units."""
    definition = provenance.get("feature_definition", {})
    names = definition.get("columns") if definition.get("kind") == "raw-native-drivers-v1" else None
    if names is None:
        return [{"column": f"feature_{index:03d}", "driver": "", "group": "encoder_features",
                 "offset": 0., "scale": 1., "unit": "1"} for index in range(dimension)]
    if len(names) != dimension:
        raise ValueError("Raw feature definition does not match checkpoint dimension")
    registry = DriverRegistry.from_dict(provenance["normalization"]["registry"])
    columns = []
    for name in names:
        driver_name, _, suffix = name.partition(".")
        driver = registry.drivers.get(driver_name)
        if driver is None:
            columns.append({"column": name, "driver": "", "group": "query_metadata",
                            "offset": 0., "scale": 1., "unit": "1"})
            continue
        frequency = registry.sources[driver.source].frequency
        group = {"daily": "dynamic_drivers", "annual": "annual_drivers"}.get(frequency, "continuous_static_drivers")
        scale, offset, unit = driver.std, driver.mean, driver.units or "native"
        if driver.categories is not None:
            group, scale, offset, unit = "categorical_static_drivers", 1., 0., "fraction"
        elif suffix.endswith(".std"):
            offset = 0.
        factor, display_unit = {"pH*10": (.1, "pH"), "dg/kg": (.1, "g/kg"),
                                "cg/cm3": (.01, "g/cm3")}.get(unit, (1., unit))
        columns.append({"column": name, "driver": driver_name, "group": group,
                        "offset": offset * factor, "scale": scale * factor, "unit": display_unit})
    return columns


def driver_positions(columns):
    positions = defaultdict(list)
    for index, row in enumerate(columns):
        if row["driver"] in DRIVERS:
            positions[row["driver"]].append(index)
    return positions


def select_anchors(loader, provider, device, count, seed):
    """Keep bounded, reproducibly ranked reservoirs per region and season."""
    if count < 1:
        raise ValueError("Reference anchor count must be positive")
    pools = defaultdict(list)
    retained = set()
    for batch in loader:
        if batch is None:
            continue
        features = batch_features(provider, batch, device).float().cpu().numpy()
        for x, query, product in zip(features, batch["query"], batch["product"]):
            if not np.isfinite(x).all():
                continue
            key = cache_query_key(query)
            anchor_id = sha256(f"{product in GRID_PRODUCTS}:{key}".encode()).hexdigest()
            if anchor_id in retained:
                continue
            rank = int.from_bytes(sha256(f"{seed}:{anchor_id}".encode()).digest()[:8], "big")
            region, season = query_region(query.lat, query.lon), query_season(query.start_time.month)
            pool = pools[region, season]
            entry = (-rank, anchor_id, (key, product, region, season, x.copy()))
            if len(pool) < count:
                heapq.heappush(pool, entry)
            elif entry > pool[0]:
                retained.remove(heapq.heapreplace(pool, entry)[1])
            else:
                continue
            retained.add(anchor_id)
    if not retained:
        raise ValueError("No valid environmental samples for reference anchors")

    ranked = [sorted(pool, reverse=True) for _, pool in sorted(pools.items())]
    ordered = [pool[i] for i in range(max(map(len, ranked))) for pool in ranked if i < len(pool)]
    # Preserve geographic/seasonal breadth, then reserve up to a third of the
    # slots for ranks across the observed range of each named raw driver.
    selected = {row[1]: row for row in ordered[:max(1, count * 2 // 3)]}
    columns = feature_columns(provider.provenance, provider.latent_dim)
    candidates = []
    for positions in driver_positions(columns).values():
        position = positions[0]
        values = sorted(ordered, key=lambda row: (row[2][-1][position], row[0], row[1]))
        candidates.append([values[round((len(values) - 1) * quantile)] for quantile in (.1, .5, .9)])
    for row in [item for rank in range(3) for group in candidates for item in group[rank:rank + 1]] + ordered:
        if len(selected) == count:
            break
        selected[row[1]] = row
    entries = list(selected.values())
    query, product, region, season, features = zip(*(row[2] for row in entries))
    return {"features": np.stack(features), "anchor_id": np.asarray([row[1] for row in entries]),
            "query": np.asarray(query), "product": np.asarray(product),
            "region": np.asarray(region), "season": np.asarray(season)}


def read_anchors(path, provenance):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata"].item())
        require_same_features(provenance, metadata["feature_provenance"])
        data = {key: saved[key] for key in ("features", "anchor_id", "query", "product", "region", "season")}
    features, ids = data["features"], data["anchor_id"]
    if (features.ndim != 2 or not len(features) or not np.isfinite(features).all()
            or len(set(ids.tolist())) != len(features) or any(len(row) != len(features) for row in data.values())):
        raise ValueError("Invalid reference anchor arrays")
    return data, metadata


def response_batches(model, features, batch_size, precision, fields=RESPONSE_FIELDS):
    collected = defaultdict(list)
    for start in range(0, len(features), batch_size):
        result = infer_experts(model, features[start:start + batch_size], precision=precision, include_signature=False)
        for name, value in arrays(result, *fields).items():
            collected[name].append(value)
    return {name: np.concatenate(values) for name, values in collected.items()}


def _cosine(matrix):
    matrix = matrix.astype(np.float64)
    scale = np.linalg.norm(matrix, axis=-1, keepdims=True)
    directions = np.divide(matrix, scale, out=np.full_like(matrix, np.nan), where=scale > 0)
    return np.clip(directions @ directions.swapaxes(-1, -2), -1., 1.)


def response_comparison(response):
    residual = response["residual_normalized"].transpose(1, 2, 0).astype(np.float64)
    physical = response["residual_physical"].transpose(1, 2, 0).astype(np.float64)
    difference = residual[:, :, None, :] - residual[:, None, :, :]
    physical_difference = physical[:, :, None, :] - physical[:, None, :, :]
    return {
        "response_distance": np.sqrt(np.mean(difference ** 2, axis=-1)),
        "response_distance_physical": np.sqrt(np.mean(physical_difference ** 2, axis=-1)),
        "response_correlation": _cosine(residual - residual.mean(axis=-1, keepdims=True)),
        "routing_similarity": _cosine(response["routing_weights"].transpose(1, 2, 0)),
        "contribution_similarity": _cosine(response["contribution_physical"].transpose(1, 2, 0)),
    }


def save_fingerprint(output, model, anchors, metadata, batch_size, precision):
    from .plots import matrix_plot

    ids = [row["expert_id"] for row in model.expert_records]
    response = response_batches(model, anchors["features"], batch_size, precision)
    comparison = response_comparison(response)
    write_npz(output / "fingerprints.npz", metadata, anchor_id=anchors["anchor_id"],
              expert_id=np.asarray(ids), task=np.asarray(TARGET_TYPES), **response, **comparison)
    rows = [{"task": task, "expert_id": left, "other_expert_id": right,
             **{name: data[q, i, j] if np.isfinite(data[q, i, j]) else None for name, data in comparison.items()}}
            for q, task in enumerate(TARGET_TYPES) for i, left in enumerate(ids) for j, right in enumerate(ids)]
    write_csv(output / "response_similarity.csv", rows, rows[0].keys())
    quantity = "flux" if model.shared is None else "residual"
    for q, task in enumerate(TARGET_TYPES):
        matrix_plot(output / f"fingerprint_{task}", response["residual_normalized"][:, q].T, ids,
                    f"{task.title()} expert responses", xlabel="Shared anchor order", unit=f"Normalized {quantity}",
                    diverging=True)


def driver_sensitivity(output, model, anchors, provenance, metadata, batch_size, precision):
    """Replace a driver's full observed profile on matching anchor supports."""
    x = anchors["features"]
    columns = feature_columns(provenance, x.shape[1])
    positions = driver_positions(columns)
    queries = [QuerySpec(*json.loads(value)) for value in anchors["query"]]
    sampling = provenance.get("sampling", {})
    cutoff = as_datetime(sampling["daily_start"]) if sampling.get("daily_start") else None
    history_days = sampling.get("history_days", 90)
    supports = defaultdict(list)
    for i, query in enumerate(queries):
        history = history_days if cutoff is None else min(history_days, max(0, (query.start_time - cutoff).days))
        latitude_band = query_region(query.lat, query.lon).split("/")[0]
        supports[query.end_time - query.start_time, query.delta_lat, query.delta_lon, history,
                 anchors["product"][i] in GRID_PRODUCTS, latitude_band, query_season(query.start_time.month)].append(i)
    rows, reports = [], {}
    for name, label in DRIVERS.items():
        indices = positions.get(name)
        if not indices:
            reports[name] = {"status": "skipped", "reason": "No named raw feature columns in this provider"}
            continue
        profile = x[:, indices]
        definition = [columns[i] for i in indices]
        dynamic = definition[0]["group"] == "dynamic_drivers"
        if dynamic:
            # Raw missing windows are represented by a zero mean/SD pair.
            available = np.ones(len(x), dtype=bool)
            for window in {row["column"].rsplit(".", 1)[0] for row in definition}:
                span = [j for j, row in enumerate(definition) if row["column"].rsplit(".", 1)[0] == window]
                available &= (profile[:, span] != 0).any(axis=1)
        else:
            available = profile[:, 0] != 0
        physical = profile * np.asarray([row["scale"] for row in definition]) + [row["offset"] for row in definition]
        lower, upper = {"SM": (0., 1.), "Ph": (0., 14.), "TAIR": (-np.inf, np.inf)}.get(name, (0., np.inf))
        means = [j for j, row in enumerate(definition) if not row["column"].endswith(".std")]
        available &= ((physical[:, means] >= lower - 1e-6) & (physical[:, means] <= upper + 1e-6)).all(axis=1)
        available &= (physical[:, [j for j in range(len(indices)) if j not in means]] >= 0).all(axis=1)
        # A "current" index comes from the definition, including when columns are reordered.
        main = next((j for j, row in enumerate(definition) if row["column"].endswith(".current.mean")), means[0])
        groups = []
        for members in supports.values():
            members = [i for i in members if available[i]]
            order = sorted(members, key=lambda i: (profile[i, main], anchors["anchor_id"][i]))
            if len(order) > 1 and profile[order[0], main] != profile[order[-1], main]:
                groups.append(order)
        if not groups:
            reports[name] = {"status": "skipped", "reason": "No varying legal donor profiles on matching supports"}
            continue
        members = np.concatenate(groups)
        reports[name] = {"status": "analyzed", "anchors": len(members), "total_anchors": len(x),
                         "support_groups": len(groups), "changed_columns": [row["column"] for row in definition],
                         "observed_control_column": definition[main]["column"]}
        donor_records = {}
        quantiles = (.1, .25, .5, .75, .9)
        for quantile in (None, *quantiles):
            perturbed = x[members].copy()
            driver_values = physical[members, main]
            if quantile is not None:
                donors = np.concatenate([np.repeat(group[round(quantile * (len(group) - 1))], len(group))
                                         for group in groups])
                perturbed[:, indices] = profile[donors]
                driver_values = physical[donors, main]
                donor_records[str(quantile)] = anchors["anchor_id"][donors].tolist()
            response = response_batches(model, perturbed, batch_size, precision)
            for q, task in enumerate(TARGET_TYPES):
                for k, expert in enumerate(model.expert_records):
                    rows.append({
                        "driver": name, "label": label, "task": task, "expert_id": expert["expert_id"],
                        "donor_quantile": quantile, "anchor_count": len(members),
                        "mean_driver_value": float(driver_values.mean()), "driver_unit": definition[main]["unit"],
                        **{key: float(value[:, q, k].mean(dtype=np.float64) if value.ndim == 3
                                      else value[:, q].mean(dtype=np.float64)) for key, value in response.items()},
                    })
        reports[name]["anchor_ids"] = anchors["anchor_id"][members].tolist()
        reports[name]["donor_ids_by_quantile"] = donor_records
    if rows:
        write_csv(output / "driver_response.csv", rows, rows[0].keys())
    write_json(output / "driver_response.json", {
        **metadata, "interpretation": "Model sensitivity to a single driver's observed profile on fixed anchors. "
        "Donors match duration, spatial support, available history, latitude band and season. "
        "Cross-driver combinations are controlled perturbations. Cached zero-coded ambiguous windows are excluded.",
        "drivers": reports,
    })
