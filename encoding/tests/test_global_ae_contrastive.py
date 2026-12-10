import math

import numpy as np
import pytest
import torch

from encoding.environment import Environment
from encoding.global_ae_contrastive import ContrastiveObjective, contrastive_config, info_nce, query_physics, select_pairs


def test_query_physics_uses_each_targets_own_valid_days():
    values = torch.full((3, 4, 5), torch.nan)
    values[:, :, 4] = torch.tensor([[1., 3., 0., 0.], [2., 4., 6., 8.], [0., 0., 0., 0.]])
    values[:, :, 3] = torch.tensor([[0., 0., 10., 20.], [0., 0., 0., 0.], [3., 0., 5., 0.]])
    valid = values.isfinite() & (values != 0)
    values[~valid] = torch.nan
    means, eligible = query_physics({"physics": values, "physics_valid": valid})
    torch.testing.assert_close(means, torch.tensor([[2., 15.], [5., 0.], [0., 4.]]))
    assert eligible.tolist() == [True, False, False]


@pytest.mark.parametrize("dynamic", [False, True])
def test_pair_counts_ranking_and_ties(dynamic):
    counts = torch.tensor([0, 1, 2, 3, 5, 6, 10, 33, 34, 41])
    distance = torch.ones(len(counts), 41)
    eligible = torch.arange(distance.size(1)) < counts[:, None]
    limit = 8 if dynamic else 32
    (pos, pm), (neg, nm) = select_pairs(distance, eligible, 2, limit, dynamic=dynamic)
    for row, count in enumerate(counts.tolist()):
        if dynamic and count >= 2:
            p = min(2, count - 1)
            n = min(limit, count - p)
        elif not dynamic and count >= 34:
            p, n = 2, 32
        else:
            p, n = 0, 0
        assert pos[row, pm[row]].tolist() == list(range(p))
        assert neg[row, nm[row]].tolist() == sorted(range(count - n, count), reverse=True)


def test_multi_positive_info_nce_stability_and_empty_rows():
    pos = torch.tensor([[-.8, .25], [.2, -1.], [0., 0.]], requires_grad=True)
    neg = torch.tensor([[.9, .6, -1.], [-.7, .1, .99], [0., 0., 0.]], requires_grad=True)
    pm = torch.tensor([[True, True], [True, False], [False, False]])
    nm = torch.tensor([[True, False, True], [True, True, False], [False, False, False]])
    temperature = 0.001
    result, active = info_nce(pos, neg, pm, nm, temperature)
    expected = 0.
    for row in range(2):
        losses = []
        for p in pos[row, pm[row]].detach().double():
            logits = torch.cat((p[None], neg[row, nm[row]].detach().double())) / temperature
            losses.append((logits.logsumexp(0) - logits[0]).item())
        expected += np.mean(losses)
    assert active.item() == 2
    assert result.item() == pytest.approx(expected, rel=1e-6)
    result.backward()
    assert torch.isfinite(pos.grad).all() and torch.isfinite(neg.grad).all()
    assert pos.grad[~pm].count_nonzero() == neg.grad[~nm].count_nonzero() == 0
    empty, count = info_nce(pos[-1:], neg[-1:], pm[-1:], nm[-1:], temperature)
    assert empty.item() == count.item() == 0
    for delta in torch.autograd.grad(empty, (pos, neg)):
        assert delta.count_nonzero() == 0


def _reference_stats(environment, soil, embedding, targets, options):
    grid, lat, lon = (environment._take(key, soil) for key in ("coarse_index", "lat", "lon"))
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    centers = np.deg2rad(environment._take("coarse_lat", slice(None)))
    z = embedding.detach().cpu().numpy().astype(np.float64)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    stats = np.zeros((len(options), len(targets), 8))
    for q, (_, target) in enumerate(targets):
        daily = target["physics"].cpu().numpy()[..., [4, 3]]
        masks = target["physics_valid"].cpu().numpy()[..., [4, 3]]
        means = np.where(masks, daily, 0).sum(1) / masks.sum(1).clip(min=1)
        valid = masks.any(1).all(1) & (grid >= 0)
        for column, (branch, spec) in enumerate(options.items()):
            for i in np.flatnonzero(valid):
                candidates = []
                for j in np.flatnonzero(valid):
                    same_grid = grid[i] == grid[j]
                    if soil[i] == soil[j] or same_grid != (branch == "local"):
                        continue
                    squared = ((means[i] - means[j]) ** 2).sum()
                    if same_grid:
                        a = (math.sin((lat[i] - lat[j]) / 2) ** 2 +
                             math.cos(lat[i]) * math.cos(lat[j]) * math.sin((lon[i] - lon[j]) / 2) ** 2)
                        geo = 2 * 6371.0088 * math.asin(math.sqrt(a))
                        radius = 27.8 * math.sqrt(1 + math.cos(centers[grid[i]]) ** 2)
                        squared += (geo / radius) ** 2
                    candidates.append((squared, j))
                count = len({soil[j] for _, j in candidates})
                if branch == "global":
                    p, n = spec["positives"], spec["negatives"]
                    if count < p + n:
                        continue
                else:
                    if count < 2:
                        continue
                    p = min(spec["max_positives"], count - 1)
                    n = min(spec["max_negatives"], count - p)

                used = set()
                selected = []
                for k, order in ((p, sorted(candidates)), (n, sorted(candidates, reverse=True))):
                    distances, cosines = [], []
                    for squared, j in order:
                        if soil[j] in used:
                            continue
                        used.add(soil[j])
                        distances.append(math.sqrt(squared))
                        cosines.append(z[i, q] @ z[j, q])
                        if len(cosines) == k:
                            break
                    selected.append((distances, cosines))
                (pd, pc), (nd, nc) = selected
                t = spec["temperature"]
                loss = sum(np.logaddexp.reduce([0., *((c - similarity) / t for c in nc)]) for similarity in pc) / p
                stats[column, q] += [loss, 1, p, n, sum(pd), sum(nd), sum(pc), sum(nc)]
    return stats


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_contrastive_matches_reference_with_duplicate_pixels_and_missing_targets(device):
    environment = object.__new__(Environment)
    environment.soil_ids = np.arange(9)
    environment._static = {
        "coarse_index": np.array([0, 0, 0, 0, 1, 1, 1, 1, -1]),
        "coarse_lat": np.array([60.25, 5.25]),
        "lat": np.array([60.2, 60.15, 60.1, 60.4, 5.2, 5.24, 5.233, 5.37, np.nan]),
        "lon": np.array([-179.99, 179.99, 179.82, 179.73, 0.2, 0.1, 0.05, 0.25, np.nan]),
    }
    soil = torch.tensor([0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 8])
    options = contrastive_config({"global": {"enabled": True, "positives": 1, "negatives": 2},
                                  "local": {"enabled": True, "max_negatives": 3}})
    rng = torch.Generator().manual_seed(42)
    z = torch.randn((len(soil), 4, 32), generator=rng).to(device).requires_grad_()
    pairs = []
    for q, width in enumerate((1, 7, 30, 31)):
        daily = torch.randn((len(soil), width, 5), generator=rng)
        mask = torch.rand(daily.shape, generator=rng) > 0.1
        if q == 1:
            mask[[0, 5], :, 4] = False
        elif q == 2:
            mask[:, :, 3] = False
        pairs.append((None, {"physics": daily.to(device), "physics_valid": mask.to(device)}))

    expected = _reference_stats(environment, soil.numpy(), z, pairs, options)
    objective = ContrastiveObjective(options, environment)
    first, actual = objective(z, pairs, soil)
    second, repeated = objective(z, pairs, soil)
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=4e-4, rtol=4e-5)
    branch_losses = [np.mean(sums[active, 0] / sums[active, 1]) * spec["weight"]
                     for sums, active, spec in zip(expected, expected[..., 1] > 0, options.values())]
    assert first.item() == pytest.approx(sum(branch_losses), rel=1e-5)
    first.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    assert z.grad[:, 2].count_nonzero() == 0

    tail_z = z[:1].detach().clone().requires_grad_()
    tail, stats = objective(tail_z, [(None, {k: v[:1] for k, v in target.items()}) for _, target in pairs], soil[:1])
    tail.backward()
    assert tail.item() == stats.count_nonzero() == tail_z.grad.count_nonzero() == 0
