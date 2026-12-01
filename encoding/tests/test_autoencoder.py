"""Check native reconstruction targets, objectives, and real Encoder gradient paths."""

from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from encoding.autoencoder import (METADATA_FIELDS, EnvironmentalAutoencoder, QueryConditionedDecoder, ReconstructionCollator,
                                   ReconstructionLoss, ReconstructionMetrics, ReconstructionSampler, decoder_query)
from encoding.gather import GatheredSequence
from encoding.model import build_encoder
from encoding.specs import EPOCH, DataSourceSpec, DriverRegistry, DriverSpec, QuerySpec, TokenBlock
from encoding.train_environmental_autoencoder import evaluate, make_gatherer
from encoding.training import load_config


def block(source, names, values, starts, ends, locations, *, static=False, resolution=(.25, .25), valid=None):
    values = np.asarray(values, dtype=np.float32).reshape(-1, len(names))
    days = lambda dates: [(day - EPOCH).days for day in dates]
    n = len(values)
    metadata = np.zeros((n, 9), dtype=np.float32)
    metadata[:, :2], metadata[:, 2:4] = locations, resolution
    metadata[:, 4], metadata[:, 5] = days(starts), days(ends)
    mask = np.isfinite(values) if valid is None else np.asarray(valid, dtype=bool)
    return TokenBlock(source, names, values, mask, metadata, np.full(n, static))


def fixture_environment():
    sources = [DataSourceSpec("day", (.25, .25), "daily", ("lat", "lon", "time")),
               DataSourceSpec("land", (.5, .5), "static", ("lat", "lon")),
               DataSourceSpec("annual", (180, 360), "annual")]
    drivers = [DriverSpec("weather", "day"), DriverSpec("soil", "land", std=2),
               DriverSpec("class", "land", categories=3), DriverSpec("gas", "annual")]
    return DriverRegistry(drivers, sources)


def test_native_rows_no_future_annual_once_valid_classes_and_same_pixel_changes():
    registry = fixture_environment()
    anchor = datetime(2000, 2, 29)
    end = anchor + timedelta(days=3)
    query = QuerySpec(43., 179.9, anchor, end, 1., 1.)
    dates = [anchor + timedelta(days=offset) for offset in range(-91, 6) for _ in range(2)]
    dynamic = block("day", ("weather",), [[offset + pixel * 1000] for offset in range(-91, 6) for pixel in (0, 1)],
                    dates, [date + timedelta(days=1) for date in dates], [[43, 179.75], [43, -180]] * (len(dates) // 2))
    land = block("land", ("soil", "class"), [[4, 0], [8, 2], [np.nan, np.nan]],
                 [EPOCH] * 3, [EPOCH] * 3, [[43, 179.75], [43, -179.75], [43, 178]],
                 static=True, resolution=(.5, .5))
    annual = [block("annual", ("gas",), [[year]], [datetime(year, 1, 1)], [datetime(year + 1, 1, 1)], [[0, 0]],
                    resolution=(180, 360)) for year in (1997, 1998, 1999, 2000)]
    context = GatheredSequence(query, anchor - timedelta(days=90), [dynamic, land, *annual, annual[2]])
    sampler = ReconstructionSampler(registry, static_per_variable=20, dynamic_per_band=3, change_pairs_per_band=2)
    actual = sampler.sample(context)
    for name, values in actual.items():
        np.testing.assert_array_equal(values, sampler.sample(context)[name])
    assert not np.array_equal(actual["metadata"], sampler.sample(context, epoch=1)["metadata"])
    driver = actual["driver"]
    np.testing.assert_array_equal(np.sort(actual["value"][driver == 1]), [4, 8])
    np.testing.assert_array_equal(np.sort(actual["value"][driver == 2]), [0, 2])
    np.testing.assert_array_equal(actual["value"][driver == 3], [1998, 1999])
    assert (actual["metadata"][driver == 3, :2] == 0).all()
    days = np.rint(actual["metadata"][:, 2] * 90).astype(int)
    assert days[driver == 0].min() >= -90 and days[driver == 0].max() < 3
    assert set(actual["stratum"]) >= set(range(7))
    first, last = actual["pairs"].T
    np.testing.assert_array_equal(driver[first], driver[last])
    np.testing.assert_array_equal(actual["metadata"][first, :2], actual["metadata"][last, :2])
    lag = days[last] - days[first]
    assert np.all((1 <= lag[actual["pair_stratum"] == 7]) & (lag[actual["pair_stratum"] == 7] <= 7))
    assert np.all((31 <= lag[actual["pair_stratum"] == 8]) & (lag[actual["pair_stratum"] == 8] <= 90))
    np.testing.assert_array_equal(actual["value"][last] - actual["value"][first], lag)


def test_decoder_has_no_value_bypass_and_loss_uses_variable_balance():
    registry = fixture_environment()
    count = 7
    metadata = np.zeros((count, len(METADATA_FIELDS)), dtype=np.float32)
    metadata[:, 2] = np.arange(count) / 90
    targets = ReconstructionCollator(registry).collate_targets([{
        "metadata": metadata, "driver": np.array([0, 0, 0, 1, 2, 3, 0]), "source": np.array([0, 0, 0, 1, 1, 2, 0]),
        "value": np.array([1, 2, 3, 4, 2, 1, 6], dtype=np.float32), "stratum": np.array([2, 3, 4, 0, 0, 1, -1]),
        "pairs": np.array([[1, 6]]), "pair_stratum": np.array([8]),
    }])
    normal = {name: {"mean": 0, "std": drv.std} for name, drv in registry.drivers.items()}
    criterion = ReconstructionLoss(registry, normal, {"static": 1, "annual": 1, "dynamic": 1, "change": .25})
    outputs = (torch.zeros(count, requires_grad=True), {2: torch.zeros(1, 3, requires_grad=True)})
    stats = ReconstructionMetrics(criterion, detailed=True)
    stats.update(outputs, targets, "point")
    report = stats.report()
    expected = {"static": (4 + np.log(3)) / 2, "annual": 1, "dynamic": 14 / 3, "change": 16}
    assert report["components"] == pytest.approx(expected)
    assert report["weighted_contributions"]["change"] == 4
    assert report["variables"]["soil"]["physical_rmse"] == 4
    assert report["variables"]["class"]["accuracy"] == 0
    assert report["by_time"]["change_31_90"]["targets"] == 1
    loss = criterion(outputs, targets)
    assert loss.item() == pytest.approx(report["loss"])
    loss.backward()
    assert outputs[1][2].grad[0, 2] < 0
    assert outputs[0].grad[-1] != 0

    decoder = QueryConditionedDecoder(registry)
    z = torch.randn(1, 64, requires_grad=True)
    first = decoder(z, **decoder_query(targets))
    second = decoder(z, **decoder_query({**targets, "value": torch.full_like(targets["value"], 1e9)}))
    torch.testing.assert_close(first[0], second[0], atol=0, rtol=0)
    torch.testing.assert_close(first[1][2], second[1][2], atol=0, rtol=0)
    first[0].sum().backward()
    assert torch.count_nonzero(z.grad) > 0


@pytest.mark.parametrize("width", [0, .05, .25, .5, 1])
def test_real_ae_all_supports_leap_day_and_gradient(width):
    if not Path("ERA5_daily/processed/daily_ERA5_TAIR_2000.nc").is_file():
        pytest.skip("Native driver files are unavailable")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = load_config("encoding/configs/environmental_jepa.yaml")
    registry = DriverRegistry.from_dict(config["registry"])
    sampler = ReconstructionSampler(registry)
    collator = ReconstructionCollator(registry)
    normalization = {d.name: {"mean": d.mean, "std": d.std} for d in registry.drivers.values()}
    criterion = ReconstructionLoss(registry, normalization, {"static": 1, "annual": 1, "dynamic": 1, "change": .25})
    date = datetime(2000, 2, 29)
    queries = [QuerySpec(40.25, -93.75, date, date + timedelta(days=duration), width, width) for duration in (1, 30)]
    with closing(make_gatherer(registry, config["sampling"], {})) as gatherer:
        requests = []
        reader = gatherer.sources["era5_daily"]
        read = reader.read_window

        def record(query, start, stop, *args, **kwargs):
            requests.append((start, stop))
            return read(query, start, stop, *args, **kwargs)

        reader.read_window = record
        contexts = [gatherer.gather_sequence(query) for query in queries]
    assert requests == [(query.start_time - timedelta(days=90), query.end_time) for query in queries]
    batch = collator([(context, sampler.sample(context)) for context in contexts])
    assert batch["context"]["observed_history_days"].tolist() == [90, 90]
    assert batch["context"]["lengths"] == [91, 120]
    torch.testing.assert_close(batch["context"]["day_query"][0, 4], torch.tensor(float((datetime(1999, 12, 1) - EPOCH).days)))
    model = EnvironmentalAutoencoder(build_encoder(registry, config["model"]))
    model.eval()
    z, reconstruction = model(batch["context"], decoder_query(batch["targets"]))
    assert z.shape == (2, 64)
    loss = criterion(reconstruction, batch["targets"])
    loss.backward()
    for module in (model.encoder.spatial.attention, model.encoder.gru, model.encoder.temporal_attention,
                   model.encoder.temporal_query, model.decoder):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())

    class Loader(list):
        pin_memory = False

    control = QueryConditionedDecoder(registry)
    splits = Loader(collator([(context, sampler.sample(context))]) for context in contexts)
    diagnostics = evaluate(model, control, criterion, splits, torch.device("cpu"), "fp32", expected=2)
    assert diagnostics["latents"]["vectors"] == 2
    assert diagnostics["latents"]["effective_rank"] == pytest.approx(1, abs=1e-5)
    target_counts = [v["target_counts"] for k, v in diagnostics.items()
                     if k in ("normal_z", "zero_z", "shuffled_z", "metadata_only")]
    assert all(item == target_counts[0] for item in target_counts)
    assert diagnostics["normal_z"]["loss"] != diagnostics["shuffled_z"]["loss"]
