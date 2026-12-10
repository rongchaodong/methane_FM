"""Batch contrastive objectives for the Global Temporal Physics AE."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from baseline.physics import PHYSICS_TARGETS


DEFAULTS = {
    "global": dict(enabled=False, weight=0.2, temperature=0.1, positives=2, negatives=32),
    "local": dict(enabled=False, weight=0.2, temperature=0.1, max_positives=2, max_negatives=8),
}
TARGETS = tuple(PHYSICS_TARGETS.index(name) for name in ("gas_diffusivity_factor", "coarse_pore_factor"))
STAT_COUNT = 8


def contrastive_config(options):
    """Resolve defaults for current configurations and checkpoints predating CL."""
    options = {} if options is None else options
    if not isinstance(options, dict) or options.keys() - DEFAULTS.keys():
        raise ValueError("Contrastive configuration supports global and local sections")
    resolved = {}
    for name, defaults in DEFAULTS.items():
        overrides = options.get(name, {})
        if not isinstance(overrides, dict) or overrides.keys() - defaults.keys():
            raise ValueError(f"Invalid contrastive {name} settings")
        spec = {**defaults, **overrides}
        if type(spec["enabled"]) is not bool:
            raise ValueError(f"Contrastive {name} enabled must be a boolean")
        for key in ("weight", "temperature"):
            value = spec[key]
            minimum = torch.finfo(torch.float32).tiny if key == "temperature" else 0
            if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
                raise ValueError(f"Invalid contrastive {name} {key}")
        for key in defaults.keys() - {"enabled", "weight", "temperature"}:
            if type(spec[key]) is not int or spec[key] < 1:
                raise ValueError(f"Contrastive {name} {key} must be a positive integer")
        resolved[name] = spec
    return resolved


def query_physics(target):
    valid = target["physics_valid"][..., TARGETS]
    values = target["physics"][..., TARGETS].float()
    count = valid.sum(dim=1)
    mean = torch.where(valid, values, 0).sum(dim=1) / count.clamp_min(1)
    return mean, (count > 0).all(dim=1)


def _physics_distance2(left, right):
    distance = (left[..., 0] - right[..., 0]).square_()
    return distance.add_((left[..., 1] - right[..., 1]).square_())


def _local_geometry(coordinates, neighbors):
    lat, lon, radius = coordinates.unbind(dim=1)
    lat, lon = lat.deg2rad(), lon.deg2rad()
    cos_lat = lat.cos()
    haversine = ((lat[:, None] - lat[neighbors]) * 0.5).sin().square_()
    haversine.add_(((lon[:, None] - lon[neighbors]) * 0.5).sin().square_() *
                   cos_lat[:, None] * cos_lat[neighbors])
    distance_km = haversine.clamp_(0, 1).sqrt_().asin_().mul_(2 * 6371.0088)
    return (distance_km / radius[:, None]).square_()


@torch.no_grad()
def select_pairs(distance, eligible, positives, negatives, *, dynamic=False, pixel_slots=None):
    """Rank squared distances and use each 5 km pixel at most once per anchor."""
    width = distance.size(1)
    # Nonnegative FP32 distances have ordered bit patterns. Include the column
    # so exact ties have a deterministic order on both CPU and CUDA.
    rank = distance.contiguous().view(torch.int32).to(torch.int64).mul_(width)
    rank.add_(torch.arange(width, device=rank.device))
    largest = torch.iinfo(rank.dtype).max
    rank.masked_fill_(~eligible, largest)
    if pixel_slots is None:
        nearest = rank
        available = eligible.sum(1, keepdim=True, dtype=torch.int32)
    else:
        nearest = torch.full_like(rank, largest).scatter_reduce_(1, pixel_slots, rank, reduce="amin")
        available = (nearest != largest).sum(1, keepdim=True, dtype=torch.int32)
    if dynamic:
        p = (available - 1).clamp(0, positives)
        n = torch.where(p > 0, (available - p).clamp_max(negatives), 0)
    else:
        enough = available >= positives + negatives
        p, n = enough * positives, enough * negatives

    near, near_slot = nearest.topk(min(positives, width), dim=1, largest=False)
    pos_mask = torch.arange(near.size(1), device=rank.device) < p
    rank.masked_fill_(~eligible, -1)
    farthest = rank
    if pixel_slots is not None:
        farthest = torch.full_like(rank, -1).scatter_reduce_(1, pixel_slots, rank, reduce="amax")
    # A duplicate pixel can have different observations for ranking in each
    # direction. Remove the entire selected pixel before choosing negatives.
    farthest.scatter_(1, near_slot, torch.where(pos_mask, -1, farthest.gather(1, near_slot)))
    far = farthest.topk(min(negatives, width), dim=1).values
    neg_mask = torch.arange(far.size(1), device=rank.device) < n
    return (near.remainder(width), pos_mask), (far.remainder(width), neg_mask)


def info_nce(pos, neg, pos_mask, neg_mask, temperature):
    """Return the sum of per-anchor means and the number of active anchors."""
    pos_count = pos_mask.sum(dim=1)
    active = pos_count > 0
    neg_logits = (neg / temperature).masked_fill(~neg_mask, -torch.inf)
    # All-masked rows use finite logits before logsumexp, then contribute zero.
    neg_logits = torch.where(active[:, None], neg_logits, 0)
    negative_lse = neg_logits.logsumexp(dim=1, keepdim=True)
    terms = F.softplus(negative_lse - pos / temperature)
    anchor_loss = torch.where(pos_mask, terms, 0).sum(dim=1) / pos_count.clamp_min(1)
    return anchor_loss.sum(), active.sum()


def _branch_loss(z, distance, eligible, spec, *, neighbors=None, pixel_slots=None):
    local = neighbors is not None
    pos, neg = select_pairs(distance, eligible, spec["max_positives" if local else "positives"],
                            spec["max_negatives" if local else "negatives"], dynamic=local, pixel_slots=pixel_slots)
    (pos_cols, pos_mask), (neg_cols, neg_mask) = pos, neg
    columns = torch.cat((pos_cols, neg_cols), dim=1)
    indices = neighbors.gather(1, columns) if local else columns
    cosine = torch.bmm(z[indices], z.unsqueeze(-1)).squeeze(-1)
    split = (pos_cols.size(1), neg_cols.size(1))
    p_cos, n_cos = cosine.split(split, dim=1)
    loss, anchors = info_nce(p_cos, n_cos, pos_mask, neg_mask, spec["temperature"])
    with torch.no_grad():
        p_dist, n_dist = distance.gather(1, columns).sqrt_().split(split, dim=1)
        stats = torch.stack((loss.detach(), anchors, pos_mask.sum(), neg_mask.sum(),
                             torch.where(pos_mask, p_dist, 0).sum(), torch.where(neg_mask, n_dist, 0).sum(),
                             torch.where(pos_mask, p_cos, 0).sum(), torch.where(neg_mask, n_cos, 0).sum()))
    return loss / anchors.clamp_min(1), stats


def contrastive_summary(stats, anchors):
    loss, used, positives, negatives, p_dist, n_dist, p_cos, n_cos = stats.tolist()
    return {"loss": loss / max(used, 1), "valid_anchors": int(used), "anchors": anchors,
            "anchor_coverage": used / max(anchors, 1),
            "positives": {"pairs": int(positives), "per_valid_anchor": positives / max(used, 1),
                          "mean_distance": p_dist / positives if positives else None,
                          "mean_cosine_similarity": p_cos / positives if positives else None},
            "negatives": {"pairs": int(negatives), "per_valid_anchor": negatives / max(used, 1),
                          "mean_distance": n_dist / negatives if negatives else None,
                          "mean_cosine_similarity": n_cos / negatives if negatives else None}}


class ContrastiveObjective:
    def __init__(self, options, environment):
        self.options = options
        self.environment = environment
        if "local" in options:
            center_latitude = environment._take("coarse_lat", slice(None))
            # The final entry is a placeholder for the unmapped grid ID (-1).
            self.radii = np.r_[27.8 * np.sqrt(1 + np.cos(np.deg2rad(center_latitude)) ** 2), 1.]

    @torch.no_grad()
    def _batch_metadata(self, soil_ids, device):
        env = self.environment
        rows = env._soil_rows(soil_ids.numpy())
        grids = env._take("coarse_index", rows)
        _, first, pixel = np.unique(rows, return_index=True, return_inverse=True)
        grid, pixel_ids = torch.from_numpy(np.column_stack((grids, pixel))).to(device, non_blocking=True).T
        duplicates = len(first) != len(rows)
        global_slots = pixel_ids.expand(len(rows), -1) if duplicates else None
        local = None
        if "local" in self.options:
            # Compact neighborhoods are ordered by batch row within each grid.
            groups = np.where(grids >= 0, grids, -np.arange(1, len(rows) + 1))
            order = groups.argsort(kind="stable")
            _, group, sizes = np.unique(groups, return_inverse=True, return_counts=True)
            starts = np.r_[0, sizes.cumsum()[:-1]][group]
            table = np.column_stack((order, starts, sizes[group]))
            order_on_device, start, count = torch.from_numpy(table).to(device, non_blocking=True).T
            slots = torch.arange(int(sizes.max()), device=device)
            neighbors = order_on_device[(start[:, None] + slots).clamp_max(len(rows) - 1)]
            within = (slots < count[:, None]) & (pixel_ids[:, None] != pixel_ids[neighbors])
            local_slots = None
            if duplicates:
                position = np.empty_like(order)
                position[order] = np.arange(len(order))
                first_slot = np.where(grids >= 0, position[first[pixel]] - starts, 0)
                local_slots = torch.from_numpy(first_slot).to(device, non_blocking=True)[neighbors]
            coord = np.column_stack((env._take("lat", rows), env._take("lon", rows),
                                     self.radii[grids])).astype(np.float32)
            geometry = _local_geometry(torch.from_numpy(coord).to(device, non_blocking=True), neighbors)
            local = neighbors, within, geometry, local_slots
        return grid, global_slots, local

    def __call__(self, z, pairs, soil_ids):
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self._compute(z, pairs, soil_ids)

    def _compute(self, z, pairs, soil_ids):
        grid, global_slots, local = self._batch_metadata(soil_ids, z.device)
        cross_grid = grid[:, None] != grid if "global" in self.options else None
        normalized = F.normalize(z.float(), dim=-1)
        losses = {name: [] for name in self.options}
        stats = {name: [] for name in self.options}
        for query, (_, target) in enumerate(pairs):
            with torch.no_grad():
                values, valid = query_physics(target)
                valid &= grid >= 0
                distance = _physics_distance2(values[:, None], values) if cross_grid is not None else None
            vectors = normalized[:, query]
            if cross_grid is not None:
                eligible = cross_grid & valid[:, None] & valid
                loss, summary = _branch_loss(vectors, distance, eligible, self.options["global"],
                                             pixel_slots=global_slots)
                losses["global"].append(loss)
                stats["global"].append(summary)
            if local is not None:
                neighbors, within, geometry, local_slots = local
                eligible = within & valid[:, None] & valid[neighbors]
                if distance is None:
                    local_distance = _physics_distance2(values[:, None], values[neighbors])
                else:
                    local_distance = distance.gather(1, neighbors)
                loss, summary = _branch_loss(vectors, local_distance.add_(geometry), eligible, self.options["local"],
                                             neighbors=neighbors, pixel_slots=local_slots)
                losses["local"].append(loss)
                stats["local"].append(summary)
            del distance
        stats = torch.stack([torch.stack(stats[name]) for name in self.options])
        populated = stats[..., 1] > 0
        branch_losses = torch.stack([torch.stack(losses[name]) for name in self.options])
        branch_means = branch_losses.sum(dim=1) / populated.sum(dim=1).clamp_min(1)
        weights = branch_means.new_tensor([spec["weight"] for spec in self.options.values()])
        return (branch_means * weights).sum(), stats
