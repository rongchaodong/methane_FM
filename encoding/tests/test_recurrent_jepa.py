from datetime import datetime, timedelta
from hashlib import sha256
import json

import netCDF4
import numpy as np
import pytest
import torch
import yaml

from encoding import (
    DataSourceSpec, DriverRegistry, DriverSpec, EnvironmentalCollator, EnvironmentalJEPA,
    EnvironmentalJEPADataset, MultiResolutionGatherer, QuerySpec, SpatioTemporalEnvironmentalEncoder,
    build_data_sources, load_encoder, save_encoder,
)
from encoding.specs import EPOCH
from encoding.training import run_training


@pytest.fixture
def environment(tmp_path):
    daily_path = tmp_path / "daily.nc"
    start = datetime(2019, 12, 1)
    dates = [start + timedelta(days=step) for step in range(150)]
    dates.remove(datetime(2020, 2, 28))
    with netCDF4.Dataset(daily_path, "w") as dataset:
        for name, values in (("lat", [40.5]), ("lon", [-93.5]), ("time", [(day - start).days for day in dates])):
            dataset.createDimension(name, len(values))
            dataset.createVariable(name, "f8", (name,))[:] = values
        dataset["time"].units = "days since 2019-12-01"
        dataset.createVariable("temperature", "f4", ("time", "lat", "lon"))[:, 0, 0] = np.sin(np.arange(len(dates)))
    annual_path = tmp_path / "annual.txt"
    annual_path.write_text("2018 10\n2019 20\n2020 30\n")
    registry = DriverRegistry(
        [DriverSpec("temperature", "era5_daily", str(daily_path)), DriverSpec("annual", "annual", str(annual_path))],
        [DataSourceSpec("era5_daily", (.25, .25), "daily", ("lat", "lon", "time")),
         DataSourceSpec("annual", (180, 360), "annual")],
    )
    sources = build_data_sources(registry)
    gatherer = MultiResolutionGatherer(registry, sources, {"daily_start": start.isoformat(), "history_days": 90})
    try:
        yield gatherer, EnvironmentalCollator(registry)
    finally:
        for source in sources.values():
            source.close()


def at(start, end):
    return QuerySpec(40.5, -93.5, start, end)


def test_spatial_day_is_invariant_to_final_query_and_window(environment):
    gatherer, collator = environment
    contexts = [gatherer.gather_sequence(at("2020-03-01", "2020-03-02"), history_days=30),
                gatherer.gather_sequence(at("2020-02-01", "2020-03-03"), history_days=90)]
    model = SpatioTemporalEnvironmentalEncoder(gatherer.registry, dropout=0.2).eval()
    date = (datetime(2020, 2, 25) - EPOCH).days
    with torch.inference_mode():
        batches = [collator.collate_contexts([item]) for item in contexts]
        daily = [model.encode_daily(batch)[batch["day_query"][:, 4] == date] for batch in batches]
    assert daily[0].shape == daily[1].shape == (1, 64)
    torch.testing.assert_close(*daily, atol=1e-6, rtol=1e-6)


def test_chronology_leap_day_annual_availability_and_padding(environment):
    gatherer, collator = environment
    near_start = gatherer.gather_sequence(at("2019-12-05", "2019-12-06"))
    leap_month = gatherer.gather_sequence(at("2020-02-01", "2020-03-01"))
    batch = collator.collate_contexts([near_start, leap_month])
    assert batch["lengths"] == [5, 91]
    assert batch["history_lengths"].tolist() == [4, 62]
    assert batch["observed_history_days"].tolist() == [4, 62]
    dates = batch["day_query"][:, 4]
    missing = dates == (datetime(2020, 2, 28) - EPOCH).days
    leap = dates == (datetime(2020, 2, 29) - EPOCH).days
    assert not batch["daily_dynamic_mask"][missing].any() and batch["daily_dynamic_mask"][leap].all()
    for date, expected in ((datetime(2019, 12, 31), 10), (datetime(2020, 1, 1), 20)):
        indices = batch["day_tokens"][dates == (date - EPOCH).days].flatten()
        indices = indices[indices >= 0]
        assert batch["values"][indices[batch["source_ids"][indices] == 1], 1].item() == expected

    model = SpatioTemporalEnvironmentalEncoder(gatherer.registry, spatial_embedding_dim=12, gru_hidden_dim=7,
                                               embedding_dim=11, attention_heads=3, gru_num_layers=2).eval()
    with torch.inference_mode():
        daily = model.encode_daily(batch)
        states = model.encode_history(batch, daily)
        output = model.readout(batch, states)
        individual = model(collator.collate_contexts([near_start]))
    assert daily.shape == (96, 12) and states.shape == (2, 91, 7) and output.shape == (2, 11)
    assert not states[0, 5:].any()
    torch.testing.assert_close(individual, output[:1], atol=1e-6, rtol=1e-6)


def test_jepa_targets_masks_ema_and_checkpoint(environment, tmp_path):
    gatherer, collator = environment
    queries = [at("2020-02-01", "2020-02-02"), at("2020-01-01", "2020-01-31")]
    dataset = EnvironmentalJEPADataset(gatherer, queries, target_source="era5_daily")
    samples = [dataset[index] for index in range(len(dataset))]
    for query, sample in zip(queries, samples):
        assert all(block.metadata[:, 5].max() <= (query.end_time - EPOCH).days
                   for block in sample["context"].blocks)
        for days, target in zip((1, 30), sample["targets"]):
            assert target.start_time == target.query.start_time == query.end_time
            assert target.query.end_time == query.end_time + timedelta(days=days)
            assert {block.source for block in target.blocks} == {"era5_daily"}

    batch = collator(samples)
    model = EnvironmentalJEPA(SpatioTemporalEnvironmentalEncoder(gatherer.registry),
                              ema_momentum=0.9, variance_weight=0.1, target_weights=[1, 3])
    model.train()
    output = model(batch)
    torch.testing.assert_close(output["jepa_loss"], (output["target_losses"] * torch.tensor([0.25, 0.75])).sum())
    assert output["predictions"].shape == (2, 2, 64) and not output["targets"].requires_grad
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    for component in (model.online_encoder.spatial, model.online_encoder.gru,
                      model.online_encoder.temporal_attention, model.predictor):
        assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in component.parameters())
    assert not model.target_encoder.training and all(parameter.grad is None for parameter in model.target_encoder.parameters())
    target = model.target_encoder.gru.weight_ih_l0.detach().clone()
    optimizer = torch.optim.AdamW(model.online_encoder.parameters(), lr=0.01)
    optimizer.step()
    model.update_target()
    online = model.online_encoder.gru.weight_ih_l0
    torch.testing.assert_close(model.target_encoder.gru.weight_ih_l0, target.lerp(online, 0.1))

    export = tmp_path / "encoder.pt"
    save_encoder(export, model.online_encoder, {"history_days": 90})
    with torch.inference_mode():
        torch.testing.assert_close(load_encoder(export)(batch["context"]), model.online_encoder.eval()(batch["context"]))


def test_overlapping_daily_reuse_preserves_independent_windows(environment):
    gatherer, collator = environment
    queries = [at("2020-03-01", "2020-03-02"), at("2020-03-02", "2020-03-03")]
    requests = gatherer.gather_sequences(queries, history_days=30)
    assert requests[0].storage is requests[1].storage
    assert all(block.metadata[:, 5].max() <= (queries[0].end_time - EPOCH).days for block in requests[0].blocks)
    batch = collator.collate_contexts(requests)
    independent = collator.collate_contexts([gatherer.gather_sequence(query, history_days=30) for query in queries])
    assert batch["lengths"] == independent["lengths"] == [31, 31]
    assert len(batch["day_query"]) == 32 and len(independent["day_query"]) == 62
    model = SpatioTemporalEnvironmentalEncoder(gatherer.registry).eval()
    assert not model.gru.bidirectional
    with torch.inference_mode():
        daily = model.encode_daily(batch)
        tokens, valid = model.spatial.token_encoder.encode_tokens(batch, batch["metadata"].new_zeros(len(batch["metadata"])),
                                                                  batch["spatial_offset"])
        indices = batch["day_tokens"]
        padded = torch.cat((tokens, tokens.new_zeros(1, 64)))
        mask = torch.cat((valid, valid.new_zeros(1)))[indices]
        direct = model.spatial.attend(batch["day_query"], padded[indices], mask)
        direct += (~batch["daily_dynamic_mask"])[:, None] * model.missing_dynamic
        torch.testing.assert_close(daily, direct)
        original = model(batch)
        torch.testing.assert_close(original, model(independent))
        changed = batch["values"].clone()
        after_first_query = batch["dynamic_tokens"] & (batch["metadata"][:, 4] >= batch["query"][0, 5])
        changed[after_first_query, 0] += 100
        modified = model({**batch, "values": changed})
        torch.testing.assert_close(modified[0], original[0], atol=0, rtol=0)
        assert not torch.allclose(modified[1], original[1])


def test_all_dynamic_rows_missing_preserve_sequence_mask(environment):
    gatherer, collator = environment
    day = at("2020-02-28", "2020-02-29")
    target = gatherer.gather_sequence(day, history_days=0, target_source="era5_daily")
    batch = collator.collate_contexts([target])
    assert not target.blocks and not batch["daily_dynamic_mask"].any()
    assert batch["lengths"] == [1]
    model = SpatioTemporalEnvironmentalEncoder(gatherer.registry).eval()
    assert model(batch).isfinite().all()


def test_resume_keeps_optimizer_cursor_and_rng(environment, tmp_path):
    gatherer, _ = environment
    config = {
        "registry": gatherer.registry.to_dict(), "sampling": {"history_days": 30, "daily_start": "2019-12-01"},
        "queries": [{"lat": 40.5, "lon": -93.5, "start_time": f"2020-01-0{day}", "end_time": f"2020-01-0{day + 1}"}
                    for day in (1, 2, 3, 4, 5, 6)],
        "dataset": {"target_source": "era5_daily", "validation_fraction": 0},
        "model": {"architecture": "spatio_temporal_gru", "spatial_embedding_dim": 8, "gru_hidden_dim": 8,
                  "embedding_dim": 8, "attention_heads": 2, "dropout": .2},
        "training": {"epochs": 1, "batch_size": 2, "device": "cpu", "cpu_threads": 2, "checkpoint_every_steps": 1,
                     "deterministic": True},
    }
    reference = run_training(config, tmp_path / "reference")
    interrupted = run_training(config, tmp_path / "interrupted", max_steps=1)
    resumed = run_training(config, resume=interrupted["checkpoint_path"])
    assert interrupted["optimizer_steps"] == 1 and resumed["optimizer_steps"] == reference["optimizer_steps"] == 3
    full, restored = [torch.load(result["checkpoint_path"], weights_only=True) for result in (reference, resumed)]
    for key, state in full["model"].items():
        torch.testing.assert_close(state, restored["model"][key], rtol=0, atol=0)
    assert full["optimizer"]["param_groups"] == restored["optimizer"]["param_groups"]
    for key, state in full["optimizer"]["state"].items():
        torch.testing.assert_close(state, restored["optimizer"]["state"][key], rtol=0, atol=0)
    assert full["rng"]["numpy"] == restored["rng"]["numpy"] and full["rng"]["python"] == restored["rng"]["python"]
    assert torch.equal(full["rng"]["torch"], restored["rng"]["torch"])
    assert restored["resume_options"]["deterministic"] and restored["resume_options"]["cpu_threads"] == 2


@pytest.mark.parametrize("args", [
    ["--global", "--plan-epochs", "4"], ["--plan-global", "--epochs", "4"],
    ["--plan-global", "--resume", "last.pt"], ["--plan-global", "--max-steps", "4"], ["--epochs", "0"],
])
def test_jepa_rejects_conflicting_plan_and_training_flags(args):
    from encoding.train_environmental_jepa import main

    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_jepa_cli_epoch_limit_best_export_and_validation_drop(environment, tmp_path, monkeypatch, capsys):
    import encoding.training as training
    from encoding.model import weights_fingerprint
    from encoding.train_environmental_jepa import main
    from moe.encoder import load_environmental_encoder

    gatherer, _ = environment
    config = {
        "registry": gatherer.registry.to_dict(), "sampling": {"history_days": 30, "daily_start": "2019-12-01"},
        "dataset": {"target_source": "era5_daily"},
        "model": {"architecture": "spatio_temporal_gru", "spatial_embedding_dim": 8, "gru_hidden_dim": 8,
                  "embedding_dim": 8, "attention_heads": 2, "dropout": .2},
        "training": {"epochs": 4, "batch_size": 2, "device": "cpu", "cpu_threads": 2, "checkpoint_every_steps": 1},
        "global_training": {"epochs": 20}, "global_sampling": {},
        "global_validation": {"dynamic_diagnostics": False},
    }

    class Plan:
        sizes = {0.: 2}
        fingerprint = "test-plan"
        validation_provenance = {"bounds": {"train": ["2019-12-01", "2020-02-01"]}}
        validation_summary = {"queries": 2, "uncovered_coarse_cells": []}
        validation_groups = [[at("2020-03-01", "2020-03-02"), at("2020-03-02", "2020-03-03")]]
        children, subcells = [1], [1]

        def __init__(self, registry, sampling, options, target_source, validation):
            self.options = options

        def freeze_validation(self, path, **_):
            text = b"test-validation"
            path.write_bytes(text)
            return self.validation_groups, sha256(text).hexdigest()

        def epoch(self, _):
            return [[at("2020-01-01", "2020-01-02"), at("2020-01-02", "2020-01-03")]], [1], {}

    monkeypatch.setattr(training, "GlobalQueryPlan", Plan)
    evaluate = training.evaluate_jepa
    epoch_scores = iter((1., 2., 0.))

    def score(*args, **kwargs):
        report = evaluate(*args, **kwargs)
        report["loss"] = next(epoch_scores)
        if report["loss"] == 0.:
            report["dropped_samples"] = 1
            report["samples"] -= 1
        return report

    monkeypatch.setattr(training, "evaluate_jepa", score)
    path, output = tmp_path / "config.yaml", tmp_path / "run"
    path.write_text(yaml.safe_dump(config))
    args = ["--config", str(path), "--global", "--output-dir", str(output)]
    with pytest.raises(SystemExit):
        main(args)
    assert "conflict" in capsys.readouterr().err
    run = main(args + ["--epochs", "2"])
    assert run["optimizer_steps"] == 2
    assert {p.name for p in output.glob("*.pt")} == {
        "epoch_001.pt", "epoch_002.pt", "best.pt", "last.pt", "encoder_best.pt", "encoder_last.pt"}
    exports = [torch.load(output / f"encoder_{suffix}.pt", weights_only=True) for suffix in ("best", "last")]
    for epoch, export in enumerate(exports, 1):
        payload = torch.load(output / f"epoch_{epoch:03d}.pt", weights_only=True)
        provenance = export["provenance"]
        assert payload["effective_config"]["epoch_limit"] == 2
        assert payload["effective_config"]["training"]["epochs"] == 2
        assert payload["epoch"] == provenance["epoch"] == provenance["optimizer_step"] == epoch
        assert {name.split(".")[0] for name in payload["model"]} == {"online_encoder", "target_encoder", "predictor"}
        assert provenance["weight_type"] == "online"
        assert provenance["weights_sha256"] == weights_fingerprint(export["state_dict"])
        assert provenance["checkpoint_sha256"] == sha256((output / provenance["checkpoint"]).read_bytes()).hexdigest()
    frozen = load_environmental_encoder({"checkpoint": output / "encoder_best.pt", "expected_best_epoch": 1,
                                          "best_metric": "loss"})
    assert frozen.provenance["optimizer_step"] == 1 and frozen.provenance["best_metric_value"] == 1.
    loaded_last = load_environmental_encoder({"checkpoint": output / "encoder_last.pt", "expected_best_epoch": None,
                                               "best_metric": "loss"})
    assert loaded_last.provenance["best_metric_value"] is None

    terminal = capsys.readouterr().out
    assert "Epoch 1/2" in terminal and "Epoch 2/2" in terminal and "Epoch 3/" not in terminal
    assert '"event"' not in terminal and "\r" not in terminal
    log = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["event"] for row in log] == ["startup", "sampling", "epoch", "sampling", "epoch"]
    assert log[-1]["train"]["variance_loss_scope"] == "per_training_batch"
    assert log[-1]["validation"]["variance_loss_scope"] == "pooled_validation"
    assert log[-1]["validation"]["strata"]["context"]["1day"]["samples"] == 2

    best = sha256((output / "best.pt").read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="validation lost 1 of 2"):
        main(args + ["--resume", str(output / "last.pt"), "--epochs", "3"])
    assert not (output / "epoch_003.pt").exists()
    failed = torch.load(output / "last.pt", weights_only=True)
    assert failed["current_epoch"] == 3 and failed["epoch"] == 2 and failed["pass_state"]["batches"] == 1
    assert sha256((output / "best.pt").read_bytes()).hexdigest() == best
    with pytest.raises(ValueError, match="already contains weights"):
        main(args + ["--epochs", "1"])


def test_moe_uses_recurrent_current_window_and_versions_cache(environment, tmp_path):
    from moe.checkpoint import load_checkpoint, restore_encoder, restore_model, save_checkpoint
    from moe.data import _collator, save_embedding_cache
    from moe.encoder import load_environmental_encoder
    from moe.model import ContinualMethaneMoE

    gatherer, _ = environment
    model = SpatioTemporalEnvironmentalEncoder(gatherer.registry)
    export = tmp_path / "encoder.pt"
    save_encoder(export, model, {"history_days": 90, "daily_start": "2019-12-01"})
    settings = {"checkpoint": export, "expected_best_epoch": None}
    encoder = load_environmental_encoder(settings)
    with pytest.raises(ValueError, match="latent dimension"):
        load_environmental_encoder({**settings, "latent_dim": 128})
    mode = "history_and_query_window"
    start = datetime(2020, 3, 1)
    rows = [{"query": at(start + timedelta(days=step), start + timedelta(days=step + 1)),
             "source": "TEM", "product": "tem_emission", "site_id": "test", "spatial_support": (0, 0),
             "temporal_support": "day", "target": 1., "target_type": "emission", "quality_mask": True,
             "sample_weight": 1.} for step in (0, 1)]
    with_gatherer = encoder.make_gatherer()
    try:
        batch = _collator({"gather_mode": mode}, with_gatherer, encoder.provenance)(rows)
        environment = batch["environment"]
        assert environment["lengths"] == [91, 91]
        embedding = encoder.train()(environment)
        assert embedding.shape == (2, 64) and not embedding.requires_grad
        assert not any(param.requires_grad for param in encoder.parameters())
        moe = ContinualMethaneMoE(latent_dim=encoder.latent_dim)
        assert moe(embedding)["routing"].shape == (2, 2, 4)
        assert moe.signatures.mean.shape == (2, 4, 64) and moe.signatures.anchors.shape[-1] == 64
        path = save_checkpoint(tmp_path / "moe.pt", moe, encoder, {}, stage="pretrain")
        restored = load_checkpoint(path)
        assert restore_model(restored).latent_dim == 64
        assert restore_encoder(encoder, restored) is encoder
        cache = save_embedding_cache(tmp_path / "cache", ((row["query"], z) for row, z in zip(rows, embedding)),
                                     encoder.provenance, simulation=True, dtype="float16", gather_mode=mode)
        config = {"gather_mode": mode, "embedding_mode": "cached", "cache_path": cache, "cache_dtype": "float16"}
        cached = _collator(config, None, encoder.provenance)(rows)
        torch.testing.assert_close(cached["latent"], embedding.half().float(), rtol=0, atol=0)
        wrong_history = {**encoder.provenance, "sampling": {**encoder.sampling, "history_days": 30}}
        with pytest.raises(ValueError, match="sampling"):
            _collator(config, None, wrong_history)
    finally:
        with_gatherer.close()


def test_frozen_time_block_reuses_spatial_days_without_reusing_states(environment, monkeypatch):
    from moe.cache import encode_cache_block
    from moe.encoder import EnvironmentalEmbedding

    gatherer, collator = environment
    encoder = SpatioTemporalEnvironmentalEncoder(gatherer.registry, spatial_embedding_dim=16,
                                                  gru_hidden_dim=16, embedding_dim=16)
    frozen = EnvironmentalEmbedding(encoder, {}, {})
    day = datetime(2020, 3, 1)
    queries = [QuerySpec(40.5, -93.5, day + timedelta(days=step), day + timedelta(days=step + 1))
               for step in range(9)]
    with torch.inference_mode():
        singles = torch.cat([frozen(collator.collate_contexts([gatherer.gather_sequence(q)])) for q in queries])
    batch = collator.collate_contexts(gatherer.gather_sequences(queries))
    assert len(batch["day_query"]) == 99
    calls = []
    encode_daily = encoder.encode_daily

    def record(inputs):
        calls.append(len(inputs["day_query"]))
        return encode_daily(inputs)

    monkeypatch.setattr(encoder, "encode_daily", record)
    outputs = encode_cache_block(frozen, batch, torch.device("cpu"), 3)
    assert calls == [99]
    torch.testing.assert_close(outputs, singles, atol=2e-6, rtol=1e-5)
