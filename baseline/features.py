"""Native raw features and the three immutable Encoder feature sources."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from encoding.gather import GatheredSequence
from encoding.model import ENCODER_FORMAT, build_encoder, coordinate_features, weights_fingerprint
from encoding.sources import driver_inventory
from encoding.specs import EPOCH, QUERY_VERSION, DriverRegistry
from encoding.train_environmental_autoencoder import FORMAT as AE_FORMAT
from encoding.training import _save_checkpoint, directory_lock, load_config
from moe.cache import CachePreparation
from moe.encoder import EnvironmentalEmbedding, load_environmental_encoder, preprocessing_fingerprint


GATHER_MODE = "history_and_query_window"
RAW_VERSION = "raw-native-drivers-v1"
HISTORICAL_JEPA_SHA256 = "fc1656dd16924538fb0e70b17cc70b9e9a2ff256226e8bfdca27822198a863f1"
RAW_WINDOWS = ("current", "history_1_7", "history_8_90")
RAW_METADATA = ("sphere_x", "sphere_y", "sphere_z", "season_sin", "season_cos",
                "year_minus_2000_over_100", "log_duration_over_6", "log_lat_width", "log_lon_width")
EXPERIMENTS = ("raw", "random", "jepa", "end_to_end", "autoencoder")


class RawDrivers(nn.Module):
    """Average continuous native cells equally and retain discrete class membership."""

    def __init__(self, registry, sampling):
        super().__init__()
        self.registry, self.sampling = registry, sampling
        names = []
        for driver in registry.drivers.values():
            frequency = registry.sources[driver.source].frequency
            if frequency == "daily":
                names.extend(f"{driver.name}.{window}.{stat}" for window in RAW_WINDOWS for stat in ("mean", "std"))
            elif frequency == "annual":
                names.extend(f"{driver.name}.{part}" for part in ("first_visible", "last_visible"))
            elif driver.categories is None:
                names.append(f"{driver.name}.spatial_mean")
            else:
                names.extend(f"{driver.name}.fraction_category_{i}" for i in range(driver.categories))
        self.names = (*names, *RAW_METADATA)
        self.latent_dim = len(self.names)

    @staticmethod
    def _daily_means(block):
        days, indices = np.unique(block.metadata[:, 4].astype(np.int64), return_inverse=True)
        sums = np.zeros((len(days), len(block.driver_names)), dtype=np.float64)
        counts = np.zeros_like(sums)
        np.add.at(sums, indices, np.where(block.variable_mask, block.values, 0))
        np.add.at(counts, indices, block.variable_mask)
        means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        return {name: (days, means[:, i]) for i, name in enumerate(block.driver_names)}

    def _storage_features(self, blocks):
        daily, static, annual = {}, {}, []
        for block in blocks:
            frequency = self.registry.sources[block.source].frequency
            if frequency == "daily":
                daily.update(self._daily_means(block))
            elif frequency == "annual":
                annual.append(block)
            else:
                for i, name in enumerate(block.driver_names):
                    driver = self.registry.drivers[name]
                    values = block.values[block.variable_mask[:, i], i]
                    if driver.categories is not None:
                        count = np.bincount(values.astype(np.int64), minlength=driver.categories)
                        static[name] = count / max(len(values), 1)
                    else:
                        static[name] = ((values.mean(dtype=np.float64) - driver.mean) / driver.std if len(values) else 0,)
        return daily, static, annual

    def extract(self, contexts):
        storage = {}
        rows = []
        for context in contexts:
            key, q = id(context.storage), context.query
            if key not in storage:
                storage[key] = self._storage_features(context.storage)
            daily, static, annual_blocks = storage[key]
            visible = GatheredSequence(q, context.start_time, annual_blocks).blocks
            annual = {}
            for block in visible:
                for i, name in enumerate(block.driver_names):
                    annual.setdefault(name, []).extend(block.values[block.variable_mask[:, i], i])
            anchor, end = ((date - EPOCH).days for date in (q.start_time, q.end_time))
            begin = (context.start_time - EPOCH).days
            windows = ((anchor, end), (max(begin, anchor - 7), anchor), (max(begin, anchor - 90), anchor - 7))
            row = []
            for name, driver in self.registry.drivers.items():
                frequency = self.registry.sources[driver.source].frequency
                if frequency == "daily":
                    days, values = daily.get(name, (np.empty(0), np.empty(0)))
                    spans = [(int(days.searchsorted(low)), int(days.searchsorted(high))) for low, high in windows]
                    for left, right in spans:
                        finite = values[left:right]
                        finite = finite[np.isfinite(finite)]
                        row.extend(((finite.mean() - driver.mean) / driver.std, finite.std() / driver.std)
                                   if len(finite) else (0, 0))
                elif frequency == "annual":
                    values = annual.get(name)
                    row.extend(((values[0] - driver.mean) / driver.std, (values[-1] - driver.mean) / driver.std)
                               if values else (0, 0))
                else:
                    row.extend(static.get(name, (0,) * (driver.categories or 1)))
            rows.append(row)
        features = torch.tensor(np.asarray(rows, dtype=np.float32))
        metadata = coordinate_features(torch.from_numpy(np.stack([context.query.metadata() for context in contexts])))
        return torch.cat((features, metadata), dim=-1)

    def forward(self, features):
        return features


def environment_config(path):
    config = load_config(path)
    registry = DriverRegistry.from_dict(config["registry"])
    model = config["model"]
    if (len(registry.drivers) != 17 or registry.sources["land_05"].center_offset != (.25, .25)
            or config["sampling"]["history_days"] != 90 or config["sampling"]["spatial_selection"] != "intersects"
            or model["architecture"] != "spatio_temporal_gru" or model["embedding_dim"] != 64):
        raise ValueError("Baselines require the Task 6A driver geometry and 64-dimensional recurrent encoder")
    return registry, config["sampling"], model


def _feature_provenance(registry, sampling, model, weights, definition):
    model = {**model, "latent_dim": model.get("embedding_dim", model.get("latent_dim"))}
    version = preprocessing_fingerprint(registry.to_dict(), model)
    raw_code = Path(__file__).read_bytes()
    return {"registry": registry.to_dict(), "sampling": sampling, "model_config": model,
            "query_version": QUERY_VERSION, "weights_sha256": weights, "definition": definition,
            "preprocessing_version": sha256(version.encode() + raw_code).hexdigest(),
            "drivers": driver_inventory(registry, sample_large=True)}


def _verify_export(item, registry, sampling, architecture):
    if (item.get("format_version") != ENCODER_FORMAT or item["registry"] != registry.to_dict()
            or item["model_config"] != architecture
            or item["provenance"]["query_version"] != QUERY_VERSION):
        raise ValueError("Frozen Encoder has incompatible input or architecture provenance")
    for key in ("history_days", "daily_start", "spatial_selection", "max_daily_tokens"):
        if item["sampling"].get(key) != sampling.get(key):
            raise ValueError(f"Frozen Encoder sampling differs in {key}")
    if item["provenance"]["weights_sha256"] != weights_fingerprint(item["state_dict"]):
        raise ValueError("Frozen Encoder weights hash differs from its export")


def _random_weights(config, encoder, sampling, seed, *, persist=True):
    path = Path(config["random_encoder_dir"]) / f"seed-{seed}" / "encoder.pt"
    architecture = encoder.to_config()
    identity = {"kind": "frozen_random", "seed": seed, "query_version": QUERY_VERSION}

    def create():
        weights = encoder.state_dict()
        export = {"format_version": ENCODER_FORMAT, "registry": encoder.registry.to_dict(),
                  "sampling": sampling, "model_config": architecture, "state_dict": weights,
                  "provenance": {**identity, "weights_sha256": weights_fingerprint(weights)}}
        if persist:
            _save_checkpoint(path, export)
        return export

    if persist:
        with directory_lock(path.parent, ".encoder.lock"):
            item = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else create()
    else:
        item = torch.load(path, map_location="cpu", weights_only=True)
    _verify_export(item, encoder.registry, sampling, architecture)
    if any(item["provenance"].get(key) != value for key, value in identity.items()):
        raise ValueError("Random Encoder initialization seed identity differs")
    return item["state_dict"], item["provenance"]


def _validated_jepa(config, registry, sampling, architecture):
    frozen = load_environmental_encoder(config["jepa"])
    trained_registry = frozen.registry.to_dict()
    expected = registry.to_dict()
    provenance = frozen.provenance
    origin = {"kind": "jepa", "query_version": QUERY_VERSION, "checkpoint_sha256": provenance["checkpoint_sha256"],
              "weights_sha256": provenance["weights_sha256"], "epoch": provenance["epoch"],
              "global_validation_loss": provenance["best_metric_value"]}
    if trained_registry != expected:
        shifted = {**trained_registry, "sources": [
            {**source, "center_offset": [.25, .25]} if source["name"] == "land_05" and "center_offset" not in source else source
            for source in trained_registry["sources"]]}
        if provenance["checkpoint_sha256"] != HISTORICAL_JEPA_SHA256 or shifted != expected:
            raise ValueError("JEPA driver schema and geometry are incompatible with the corrected baseline inputs")
        origin.update(kind="historical_jepa", training_geometry="pre-Task 6A",
                      inference_geometry=QUERY_VERSION, coordinate_change="land_05 native centers +0.25 degrees on both axes")
    for key in ("history_days", "daily_start", "spatial_selection", "max_daily_tokens"):
        if frozen.sampling.get(key) != sampling.get(key):
            raise ValueError(f"JEPA has incompatible sampling in {key}")
    if not frozen.recurrent or frozen.encoder.to_config() != architecture or origin["global_validation_loss"] is None:
        raise ValueError("A verified best checkpoint with the common recurrent architecture is required")
    return frozen.encoder.state_dict(), origin


def feature_source(config, experiment, encoder_seed, *, persist=True):
    registry, sampling, options = environment_config(config["environment_config"])
    if experiment == "raw":
        extractor = RawDrivers(registry, sampling)
        definition = {"kind": RAW_VERSION, "columns": list(extractor.names)}
        extractor.provenance = _feature_provenance(registry, sampling, {"latent_dim": extractor.latent_dim}, None, definition)
        return extractor
    if experiment not in ("random", "jepa", "autoencoder"):
        raise ValueError(f"{experiment} cannot generate a frozen feature cache")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(encoder_seed if experiment == "random" else 0)
        encoder = build_encoder(registry, options)
    architecture = encoder.to_config()
    if experiment == "random":
        weights, source = _random_weights(config, encoder, sampling, encoder_seed, persist=persist)
    elif experiment == "jepa":
        weights, source = _validated_jepa(config, registry, sampling, architecture)
    else:
        path = Path(config["autoencoder_export"])
        item = torch.load(path, map_location="cpu", weights_only=True)
        _verify_export(item, registry, sampling, architecture)
        source = item["provenance"]
        selected = source["selection"]
        if (source["kind"] != AE_FORMAT or source["artifact"] != "best"
                or (config["scope"] == "formal" and source["scope"] != "formal")
                or not selected or source["epoch"] != selected["epoch"]
                or source["weights_sha256"] != selected["weights_sha256"]):
            raise ValueError("A validation-selected Autoencoder Encoder export with the matching scope is required")
        weights = item["state_dict"]
    encoder.load_state_dict(weights, strict=True)
    provenance = _feature_provenance(registry, sampling, architecture, weights_fingerprint(weights), source)
    return EnvironmentalEmbedding(encoder, sampling, provenance)


class BaselineCachePreparation(CachePreparation):
    def __init__(self, config, encoder):
        super().__init__(config, encoder)
        self.raw = encoder if isinstance(encoder, RawDrivers) else None

    def gather_contexts(self, samples):
        return self.gatherer.gather_sequences([sample["query"] for sample in samples])

    def collate_contexts(self, contexts):
        if self.raw is not None:
            return self.raw.extract(contexts)
        return super().collate_contexts(contexts)


class MethaneMLP(nn.Sequential):
    def __init__(self, dimension):
        super().__init__(nn.Linear(dimension, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, features):
        return super().forward(features).squeeze(-1)


class EndToEndRegressor(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder, self.head = encoder, MethaneMLP(encoder.latent_dim)

    def forward(self, environment):
        return self.head(self.encoder(environment))
