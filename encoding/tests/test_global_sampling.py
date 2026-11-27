from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from encoding.sampling import GlobalQueryPlan, _interval_count, _pools, homogeneous_batches
from encoding.specs import QuerySpec
from encoding.validation import ValidationMetrics


def test_cyclic_child_coverage_and_coastal_quota():
    plan = object.__new__(GlobalQueryPlan)
    plan.quota = 4
    plan.children = {0: list(range(16)), 1: list(range(16, 22))}
    rounds = [plan.select_children(epoch, 42) for epoch in range(4)]
    interior = [row[row < 16] for row in rounds]
    np.testing.assert_array_equal(np.sort(np.concatenate(interior)), np.arange(16))
    coast = [row[row >= 16] for row in rounds]
    assert [len(row) for row in coast] == [4, 2, 4, 2]
    np.testing.assert_array_equal(np.sort(np.concatenate(coast[:2])), np.arange(16, 22))
    np.testing.assert_array_equal(plan.select_children(3, 42), rounds[3])
    assert not (plan.select_children(0, 42)[:4] == plan.select_children(4, 42)[:4]).all()


def test_temporal_pools_omit_gaps_and_keep_whole_windows_on_one_side():
    start = date(2019, 1, 1).toordinal()
    boundary = date(2020, 1, 1).toordinal()
    stop = date(2021, 1, 1).toordinal()
    missing = date(2019, 8, 1).toordinal()
    days = np.arange(start, stop)
    days = days[days != missing]
    train = _pools(days, start, boundary, 90, 30)
    validation = _pools(days, boundary, stop, 90, 1)
    assert all(day.toordinal() - 90 >= start and day.toordinal() + 60 <= boundary
               and not day.toordinal() - 90 <= missing < day.toordinal() + 60 for pool in train for day in pool)
    assert all(day.toordinal() - 90 >= boundary and day.toordinal() + 31 <= stop for pool in validation for day in pool)
    assert validation[0][0].date() == date.fromordinal(boundary) + timedelta(days=90)
    assert _interval_count([(3, 10), (1, 8), (3, 5), (15, 19), (18, 22)]) == 16


def test_formal_validation_identity_and_explicit_common_scope(tmp_path, monkeypatch):
    plan = object.__new__(GlobalQueryPlan)
    plan.validation, plan.validation_provenance = {}, {"target_source": "real"}
    plan.history = plan.validation_history = 90
    plan.reference_histories = (30, 90, 180, 365)
    plan.bounds = {"train": (date(2019, 1, 1).toordinal(), date(2021, 1, 1).toordinal()),
                   "validation": (date(2021, 1, 1).toordinal(), date(2026, 1, 1).toordinal())}
    plan.days = np.arange(*plan.bounds["validation"])
    plan.subcells = np.array([0, 1, 4])
    plan.children = {0: [0, 1], 1: [2]}
    plan.quota = 4
    plan.supports = (0., .5)
    groups = [[QuerySpec(25, 10, "2021-05-01", "2021-05-02"), QuerySpec(26, 10, "2023-05-01", "2023-05-02")],
              [QuerySpec(26, 10, "2023-02-01", "2023-03-03", .5, .5)]]
    monkeypatch.setattr(plan, "_groups", lambda *_: (groups, np.arange(3), ["random"] * 3))
    path = tmp_path / "validation.json"
    a, digest = plan.freeze_validation(path, batch_sizes={0.: 1, .5: 1})
    b, larger_digest = plan.freeze_validation(path, batch_sizes={0.: 8, .5: 8})
    assert digest == larger_digest and len(a) == 3 and len(b) == 2
    assert set(sum(a, [])) == set(sum(b, []))
    assert plan.validation_summary["common_queries"] == 2
    plan.history = 365
    with pytest.raises(ValueError, match="complete histories"):
        plan.freeze_validation(path, batch_sizes={0.: 8, .5: 8})
    common, same = plan.freeze_validation(path, batch_sizes={0.: 8, .5: 8}, scope="common")
    assert same == digest and len(sum(common, [])) == 2
    old = tmp_path / "old.json"
    old.write_text('{"version":1,"batches":[]}')
    with pytest.raises(ValueError, match="Legacy global validation manifest"):
        plan.freeze_validation(old, batch_sizes={0.: 8, .5: 8})


def test_coalescing_preserves_membership_and_validation_uses_samples():
    date_a = datetime(2023, 8, 1)
    queries = [QuerySpec(30, i, date_a, date_a + timedelta(days=1), width, width)
               for i, width in enumerate((0., 0., .5, 0.))]
    groups = [queries[:2], queries[2:3], queries[3:]]
    batches = list(homogeneous_batches(groups, {0.: 3, .5: 4}, coalesce=True))
    assert batches == [[queries[0], queries[1], queries[3]], [queries[2]]]
    model = SimpleNamespace(target_weights=torch.ones(2), variance_target=1., variance_weight=.1)
    prediction = torch.tensor([1., 1., 3., 1.]).reshape(4, 1, 1).expand(-1, 2, 2)
    output = {"predictions": prediction, "targets": torch.zeros_like(prediction),
              "context_embedding": torch.arange(8.).reshape(4, 2)}
    q = torch.from_numpy(np.stack([query.metadata() for query in queries]))
    merged = ValidationMetrics(model, ("one", "thirty"))
    merged.update(q, output)
    split = ValidationMetrics(model, ("one", "thirty"))
    for rows in ([0, 1], [2, 3]):
        split.update(q[rows], {name: tensor[rows] for name, tensor in output.items()})
    assert merged.report() == split.report()
    result = merged.report()
    assert result["one"] == result["thirty"] == 3.
    assert result["equal_weight_support_context"]["jepa_loss"] == 5.
    assert result["strata"]["support"]["0deg"]["samples"] == 3
