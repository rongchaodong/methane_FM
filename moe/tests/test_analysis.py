from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from netCDF4 import Dataset
import numpy as np
import pytest
import torch

from baseline.features import RAW_VERSION, RawDrivers
from encoding.gather import GatheredContext
from encoding.model import build_encoder, weights_fingerprint
from encoding.specs import DriverRegistry, EPOCH, QUERY_VERSION, QuerySpec
from encoding.training import load_config
from moe.analysis import expert_color, infer_experts
from moe.analysis.history import growth_records
from moe.analysis.inference import expert_code
from moe.analysis.inputs import checkpoint_model, checkpoint_provider, write_npz
from moe.analysis.maps import calendar_windows, grid_axes, window_support, write_map_shard
from moe.analysis.response import (driver_sensitivity, feature_columns, read_anchors, response_batches,
                                   response_comparison, select_anchors)
from moe.analysis.statistics import RegressionMetrics, removal_predictions, signature_analysis
from moe.checkpoint import restore_model, save_checkpoint
from moe.encoder import EnvironmentalEmbedding, FrozenFeatureProvider, preprocessing_fingerprint
from moe.model import ContinualMethaneMoE


def linear_model(count, dimension=2):
    normalization = {"emission": {"mean": 17., "std": 2.5}, "uptake": {"mean": -4., "std": .5}}
    return ContinualMethaneMoE(latent_dim=dimension, initial_num_experts=count,
                               expert_hidden_dims=(), shared_hidden_dims=(), signature_guided_routing=False,
                               label_normalization=normalization)


@pytest.mark.parametrize("count", [1, 4, 5])
def test_read_only_attribution_in_parameter_order(count):
    model = linear_model(min(count, 4))
    if count == 5:
        model.split_expert(1, "site_child")
    ids = [item["expert_id"] for item in model.expert_records]
    x = torch.tensor([[.1, .2], [1., -1.]])
    with torch.no_grad():
        model.shared[0].weight.zero_()
        model.shared[0].bias.copy_(torch.tensor([2., -3.]))
        for k, (expert, heads) in enumerate(zip(model.experts, model.router.branches)):
            expert[0].weight.zero_()
            expert[0].bias.copy_(torch.tensor([k + 1., -3. * (k + 1.)]))
            for q, head in enumerate(heads):
                head[0].weight.zero_()
                logical_weight = k + 1 if q == 0 else count - k
                head[0].bias.fill_(np.log(logical_weight) - float(model.router.log_mass[k]))
        model.signatures.update(x, torch.full((2, 2, count), 1 / count), torch.ones(2, 2))
    snapshot = deepcopy(model.state_dict())
    restored = restore_model({"model_config": model.metadata(), "model": snapshot, "expert_count": count,
                              "expert_ids": ids})
    restored.experts[0].eval()
    modes = [module.training for module in restored.modules()]
    output = infer_experts(restored, x, signature_distances=True)
    assert [module.training for module in restored.modules()] == modes
    assert output["expert_ids"] == tuple(ids)
    assert output["expert_parent_ids"][-1] == (ids[1] if count == 5 else None)
    assert output["dominant_expert_id"].tolist() == [[ids[-1], ids[0]]] * 2
    ratio = torch.arange(1, count + 1, dtype=torch.float32)
    expected = torch.stack((ratio, ratio.flip(0))) / ratio.sum()
    torch.testing.assert_close(output["routing_weights"], expected.expand(2, -1, -1))
    torch.testing.assert_close(output["routing_weights"].sum(-1), torch.ones(2, 2))
    torch.testing.assert_close(output["residual_normalized"], torch.stack((ratio, -3 * ratio)).expand(2, -1, -1))
    torch.testing.assert_close(output["base_physical"], torch.tensor([22., -5.5]).expand(2, -1))
    exact = expected * torch.stack((ratio * 2.5, -3 * ratio * .5))
    torch.testing.assert_close(output["contribution_physical"], exact.expand(2, -1, -1))
    torch.testing.assert_close(output["prediction_physical"], output["base_physical"] + exact.sum(dim=-1))
    entropy = -(expected * expected.log()).sum(-1).expand(2, -1)
    torch.testing.assert_close(output["routing_entropy"], entropy)
    torch.testing.assert_close(output["normalized_entropy"], entropy / np.log(count) if count > 1 else entropy)
    assert output["signature"]["weight"].dtype == torch.float64
    for key, original in snapshot.items():
        if isinstance(original, torch.Tensor):
            assert torch.equal(restored.state_dict()[key], original), key
        else:
            assert restored.state_dict()[key] == original
    if count == 5:
        assert [expert_color(key) for key in ids[:4]] == [
            expert_color(row["expert_id"]) for row in linear_model(4).expert_records
        ]
        assert len({expert_color(key) for key in ids}) == count


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("precision,tolerance", [("fp32", 1e-5), ("bf16", .015)])
def test_cpu_cuda_attribution_parity(precision, tolerance):
    torch.manual_seed(13)
    features = torch.rand(41, 17)
    model = linear_model(4, dimension=17)
    model.split_expert(2)
    expected = infer_experts(model, features)
    actual = infer_experts(deepcopy(model).cuda(), features, precision=precision)
    for name in ("routing_weights", "residual_normalized", "contribution_physical", "prediction_physical"):
        torch.testing.assert_close(actual[name].cpu(), expected[name], rtol=tolerance, atol=tolerance)


def test_two_expert_removal_semantics_and_zero_mass():
    weight = torch.tensor([[[1., 1e-30, 2e-30], [1., 0., 0.]]])
    residual = torch.tensor([[[5., 4., -2.], [-4., 3., 4.]]])
    base = torch.tensor([[11., 20.]])
    contribution = weight * residual
    prediction = base + contribution.sum(-1)
    data = {"routing_weights": weight, "residual_physical": residual, "base_physical": base,
            "contribution_physical": contribution, "prediction_physical": prediction}
    direct, reroute, fallback = removal_predictions(data)
    torch.testing.assert_close(direct, (prediction[..., None] - contribution).double())
    torch.testing.assert_close(reroute, torch.tensor([[[11., 16., 16.], [20., 16., 16.]]], dtype=torch.float64))
    assert fallback.tolist() == [[[False, False, False], [True, False, False]]]
    single = infer_experts(linear_model(1), torch.ones(1, 2))
    direct, reroute, fallback = removal_predictions(single)
    base = single["base_physical"][..., None].double()
    torch.testing.assert_close(direct, base)
    torch.testing.assert_close(reroute, base)
    assert bool(fallback.all())


def test_streamed_pooled_metrics_match_full_precision_arrays():
    label = np.arange(200, dtype=np.float64) + 1e8
    predictions = np.column_stack((label + np.sin(label), label + np.cos(label) * 4.))
    metrics = RegressionMetrics(2)
    for y, p in zip(np.array_split(label, 17), np.array_split(predictions, 17)):
        metrics.update(y, p)
    values = metrics.values()
    error = predictions - label[:, None]
    np.testing.assert_allclose(values["mse"], (error ** 2).mean(0))
    np.testing.assert_allclose(values["mae"], np.abs(error).mean(0))
    np.testing.assert_allclose(values["rmse"], np.sqrt((error ** 2).mean(0)))
    np.testing.assert_allclose(values["r2"], 1 - (error ** 2).sum(0) / ((label - label.mean()) ** 2).sum())
    metric = RegressionMetrics(1)
    metric.update(np.ones(8), np.zeros((8, 1)))
    assert np.isnan(metric.values()["r2"][0])


def test_descriptive_signature_is_streamed_without_changing_checkpoint_statistics(tmp_path, monkeypatch):
    import moe.analysis.plots as plots

    monkeypatch.setattr(plots, "matrix_plot", lambda *args, **kwargs: None)
    x = torch.tensor([[1., 2.], [3., 1.], [6., 2.]])
    model = linear_model(4)
    model.signatures.update(x, torch.full((3, 2, 4), .25), torch.ones(3, 2))
    prior = deepcopy(model.state_dict())
    provider = SimpleNamespace(accept_cached=lambda x: x, provenance={})
    batches = [{"latent": x[:1], "target": torch.ones(1), "target_type": torch.tensor([0])},
               {"latent": x[1:], "target": torch.ones(2), "target_type": torch.tensor([0, 1])}]
    weights = infer_experts(model, x)["routing_weights"].numpy().astype(np.float64)
    signature_analysis(tmp_path, model, provider, batches, torch.device("cpu"), "fp32", {})
    for name in ("weight", "mean", "m2"):
        assert torch.equal(model.state_dict()[f"signatures.{name}"], prior[f"signatures.{name}"])
    with (tmp_path / "signature_features.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    target = next(row for row in rows if row["signature"] == "analysis_subset" and row["task"] == "uptake"
                  and row["expert_id"] == "expert_0002" and row["column"] == "feature_000")
    mean = np.average(x[:, 0].numpy(), weights=weights[:, 1, 2])
    variance = np.average((x[:, 0].numpy().astype(np.float64) - mean) ** 2, weights=weights[:, 1, 2])
    assert float(target["mean"]) == pytest.approx(mean)
    assert float(target["variance"]) == pytest.approx(variance)


def raw_provenance():
    options = load_config(Path(__file__).resolve().parents[2] / "encoding/configs/environmental_jepa.yaml")
    registry = DriverRegistry.from_dict(options["registry"])
    raw = RawDrivers(registry, options["sampling"])
    return {"feature_sha256": "raw-fixture", "feature_definition": {"kind": RAW_VERSION, "columns": list(raw.names)},
            "normalization": {"registry": registry.to_dict()}, "sampling": options["sampling"]}


def test_raw_column_groups_resolve_units_from_the_registry():
    provenance = raw_provenance()
    columns = feature_columns(provenance, len(provenance["feature_definition"]["columns"]))
    columns = {row["column"]: row for row in columns}
    assert len({row["group"] for row in columns.values()}) == 5
    assert columns["PREC.current.mean"]["unit"] == "mm/day"
    assert columns["PREC.current.std"]["offset"] == 0
    assert columns["Ph.spatial_mean"]["unit"] == "pH"
    assert columns["Ph.spatial_mean"]["offset"] == pytest.approx(6.2)
    assert columns["SOC.spatial_mean"]["unit"] == "g/kg"
    assert columns["cltveg.fraction_category_7"]["unit"] == "fraction"
    assert columns["year_minus_2000_over_100"]["group"] == "query_metadata"


def test_restores_frozen_recurrent_provider_at_saved_dimension(tmp_path, monkeypatch):
    import encoding.sources as sources

    monkeypatch.setattr(sources, "driver_inventory", lambda *args, **kwargs: {})
    registry = DriverRegistry.from_dict({
        "sources": [{"name": "weather", "frequency": "daily", "resolution": [1, 1],
                     "coordinates": ["lat", "lon", "time"], "drivers": {"air": {}}}],
    })
    encoder = build_encoder(registry, {"architecture": "spatio_temporal_gru", "spatial_embedding_dim": 8,
                                      "gru_hidden_dim": 6, "embedding_dim": 7, "attention_heads": 2})
    architecture = {**encoder.to_config(), "latent_dim": encoder.latent_dim}
    saved_registry = registry.to_dict()
    sampling = {"history_days": 3}
    provenance = {"registry": saved_registry, "sampling": sampling, "model_config": architecture,
                  "weights_sha256": weights_fingerprint(encoder.state_dict()), "query_version": QUERY_VERSION,
                  "drivers": {}, "preprocessing_version": preprocessing_fingerprint(saved_registry, architecture)}
    provider = FrozenFeatureProvider(EnvironmentalEmbedding(encoder, sampling, provenance), "jepa",
                                     {"kind": "frozen_jepa", "architecture": architecture},
                                     {"kind": "registry_fixed", "registry": saved_registry})
    path = tmp_path / "frozen.pt"
    model = linear_model(4, dimension=provider.latent_dim)
    save_checkpoint(path, model, provider, {}, stage="pretrain")
    payload, restored_model = checkpoint_model(path, torch.device("cpu"))
    restored = checkpoint_provider(payload, torch.device("cpu"))
    assert restored.recurrent and restored.latent_dim == restored_model.latent_dim == 7
    assert weights_fingerprint(restored.state_dict()) == weights_fingerprint(provider.state_dict())


def test_shared_anchors_reproducible_across_order_and_checkpoint(tmp_path):
    features = torch.arange(36, dtype=torch.float32).reshape(12, 3) * .1
    locations = [(23, -87), (-32, 22), (41, 13), (68, 102)]
    dates = list(calendar_windows(start="2020-01-01", end="2021-01-01", interval="month"))
    queries = [QuerySpec(*locations[i % len(locations)], *dates[i]) for i in range(len(features))]
    provider = SimpleNamespace(accept_cached=lambda x: x, latent_dim=3, provenance={"feature_sha256": "test"})
    forward, backward = ({"latent": features[indices], "query": [queries[i] for i in indices], "product": ["chamber"] * 12}
                         for indices in (list(range(12)), list(reversed(range(12)))))
    example = select_anchors([forward], provider, torch.device("cpu"), 8, 42)
    repeat = select_anchors([backward], provider, torch.device("cpu"), 8, 42)
    np.testing.assert_array_equal(example["anchor_id"], repeat["anchor_id"])
    np.testing.assert_array_equal(example["features"], repeat["features"])
    path = tmp_path / "anchors.npz"
    write_npz(path, {"feature_provenance": provider.provenance}, **example)
    anchors, _ = read_anchors(path, provider.provenance)
    with pytest.raises(ValueError, match="Incompatible feature"):
        read_anchors(path, {"feature_sha256": "wrong"})
    model = linear_model(4, dimension=3)
    x = torch.from_numpy(anchors["features"])
    result = response_batches(model, anchors["features"], 3, "fp32")
    with torch.no_grad():
        independently = torch.stack([expert(x) for expert in model.experts], dim=-1)
    np.testing.assert_allclose(result["residual_normalized"], independently.numpy(), rtol=2e-6, atol=2e-6)
    comparisons = response_comparison(result)
    np.testing.assert_allclose(np.diagonal(comparisons["response_distance"], axis1=1, axis2=2), 0)
    np.testing.assert_allclose(np.diagonal(comparisons["response_correlation"], axis1=1, axis2=2), 1)


def test_driver_response_only_replaces_whole_observed_profiles(tmp_path, monkeypatch):
    provenance = raw_provenance()
    columns = feature_columns(provenance, len(provenance["feature_definition"]["columns"]))
    # Keep a complete, varying precipitation profile. The other variables have
    # ambiguous zero-coded availability and must be skipped.
    indices = [i for i, row in enumerate(columns) if row["driver"] == "PREC"]
    x = np.zeros((3, len(columns)), dtype=np.float32)
    x[:, indices] = np.asarray([[.1, .1, .2, .2, .3, .3],
                                [.5, .5, .6, .6, .7, .7],
                                [.3, .3, .4, .4, .5, .5]])
    day = "2020-06-01T00:00:00"
    stop = "2020-07-01T00:00:00"
    anchors = {"features": x, "anchor_id": np.array(["one", "two", "three"]),
               "query": np.asarray([json.dumps([50., lng, day, stop, 0., 0.]) for lng in (10., 12., 14.)]),
               "product": np.repeat("chamber", 3)}
    model = linear_model(1, dimension=x.shape[1])
    import moe.analysis.response as response

    original = response.response_batches
    seen = []

    def capture(model, features, *args):
        seen.append(features.copy())
        return original(model, features, *args)

    monkeypatch.setattr(response, "response_batches", capture)
    driver_sensitivity(tmp_path, model, anchors, provenance, {}, 3, "fp32")
    report = json.loads((tmp_path / "driver_response.json").read_text())["drivers"]
    assert report["PREC"]["changed_columns"] == [columns[i]["column"] for i in indices]
    assert report["TAIR"]["status"] == "skipped"
    assert len(seen) == 6
    for changed in seen[1:]:
        assert all((x[:, indices] == row).all(axis=1).any() for row in changed[:, indices])
        np.testing.assert_array_equal(np.delete(changed, indices, axis=1), 0.)


def test_window_support_clock_and_missing_drivers():
    registry = DriverRegistry.from_dict({
        "sources": [{"name": "weather", "frequency": "daily", "resolution": [1, 1],
                     "coordinates": ["lat", "lon", "time"], "drivers": {"a": {}, "b": {}}},
                    {"name": "soil", "frequency": "static", "resolution": [1, 1],
                     "coordinates": ["lat", "lon"], "drivers": {"c": {}}}],
    })
    query = QuerySpec(40., -75., "2020-02-28", "2020-03-01")
    start = (query.start_time - EPOCH).days
    metadata = np.zeros((4, 6))
    metadata[:, 4] = [start - 1, start, start, start + 1]
    weather = SimpleNamespace(source="weather", driver_names=["a", "b"], metadata=metadata,
                              variable_mask=np.asarray([[1, 1], [1, 0], [0, 1], [0, 1]], dtype=bool))
    soil = SimpleNamespace(source="soil", driver_names=["c"], variable_mask=np.asarray([[True]]))
    assert window_support(GatheredContext(query, [weather, soil]), registry, query) == (1, True)
    assert window_support(GatheredContext(query, [weather]), registry, query) == (1, False)


def test_map_shard_indexes_mask_and_day_weighted_aggregation(tmp_path):
    dates = list(calendar_windows(start="2020-02-01", end="2020-04-01", interval="month"))
    model = linear_model(2, dimension=1)
    with torch.no_grad():
        for k, branch in enumerate(model.router.branches):
            for q, head in enumerate(branch):
                head[0].bias.zero_()
                head[0].weight.fill_((1 - 2 * q) * (1 - k))
        model.experts[0][0].weight.fill_(1.)
        model.experts[0][0].bias.zero_()
    lat, lon, support = grid_axes({}, .5, (40, 41, -76, -75))

    class Reader:
        def read(self, samples, read_batch_size):
            positions, features, days = [], [], []
            for i, sample in enumerate(samples):
                query = sample["query"]
                duration = (query.end_time - query.start_time).days
                missing = query.lat > 40.5 and query.lon > -75.5
                partial = query.lat < 40.5 and query.lon > -75.5 and query.start_time.month == 2
                days.append(0 if missing else duration - int(partial))
                if not (missing or partial):
                    positions.append(i)
                    features.append([4. if query.start_time.month == 2 else -.1])
            return (np.array(positions), torch.tensor(features) if positions else None,
                    np.array(days), np.ones(len(samples), dtype=bool))

    path = tmp_path / "test.nc"
    assert write_map_shard(path, model, Reader(), lat, lon, support, dates, "global", 3, 2, "fp32") == 3
    with Dataset(path) as ds:
        np.testing.assert_array_equal(ds["lat"][:], lat)
        np.testing.assert_array_equal(ds["lon"][:], lon)
        np.testing.assert_array_equal(np.diff(ds["time_bounds"][:], axis=1).ravel(), [29, 31])
        np.testing.assert_array_equal(ds["available_days"][:, 0, 1], [28, 31])
        np.testing.assert_array_equal(ds["analyzed_days"][:], [[60, 31], [60, 0]])
        assert bool(ds["prediction_physical"][:, 1, 1].mask.all())
        assert bool(ds["dominant_expert_code"][0, 0, 1].mask.all())
        assert ds["dominant_by_mean_weight_code"][0, 0, 0] == expert_code("expert_0000")
        assert ds["dominant_by_frequency_code"][0, 0, 0] == expert_code("expert_0001")
        np.testing.assert_allclose(ds["dominant_expert_frequency"][0, 0, 0], [29 / 60, 31 / 60])
        physical = ds["contribution_physical"][:, 0, 0]
        np.testing.assert_allclose(ds["mean_signed_contribution"][0, 0], np.average(physical, weights=[29, 31], axis=0))
        np.testing.assert_allclose(ds["mean_absolute_contribution"][0, 0],
                                   np.average(np.abs(physical), weights=[29, 31], axis=0))
        np.testing.assert_allclose(ds["mean_prediction_physical"][0, 0],
                                   ds["mean_base_physical"][0, 0] + ds["mean_total_contribution_physical"][0, 0])
        np.testing.assert_allclose(ds["prediction_physical"][1, 0, 1],
                                   infer_experts(model, torch.tensor([[-.1]]))["prediction_physical"][0].numpy())


def test_monitor_only_history_has_no_synthetic_growth_event():
    payload = {"progress": {"history": [{"event": "epoch", "optimizer_steps": 8}]},
               "growth": {"history": [{"status": "monitor_only", "step": 2, "expert_count": 4}]}}
    epochs, events, monitoring = growth_records(payload)
    assert len(epochs) == 1
    assert not events
    assert monitoring[0]["expert_count"] == 4
