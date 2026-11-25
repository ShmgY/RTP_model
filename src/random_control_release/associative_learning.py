"""Shared online associative learning interface for frozen frontend features."""

from __future__ import annotations

import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rtp_release.readout_window import load_rtp_readout_window, readout_step_bounds
from rtp_release.frontend_runner import load_rtp_config
from .lif_inference import cpu_lif_kernel


Frontend = Literal[
    "preprocessed_poisson", "random_projection", "rtp", "drosophila_random_sparse",
    "random_projection_sparse", "count_raster",
]


@dataclass(frozen=True)
class AssociativeFeatureSet:
    features: np.ndarray
    targets: np.ndarray
    sample_ids: np.ndarray
    split_ids: np.ndarray | None
    metadata: dict[str, Any]
    raster_sources: tuple[tuple[Path, int], ...] | None = None
    raster_time_steps: int | None = None
    raster_step_start: int = 0
    _raster_cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def raster_at(self, row: int) -> np.ndarray:
        """Reconstruct one sample's configured [neuron, readout-time] binary raster."""
        if self.raster_sources is None or self.raster_time_steps is None:
            raise ValueError("This frontend archive does not provide a temporal raster")
        path, local_row = self.raster_sources[row]
        key = str(path)
        if self._raster_cache.get("path") != key:
            with np.load(path, allow_pickle=False) as archive:
                self._raster_cache.clear()
                cache = {"path": key, "kind": "events"}
                if {"cd_event_offsets", "cd_event_feature_indices", "cd_event_time_steps"}.issubset(archive.files):
                    cache.update({
                        "offsets": np.asarray(archive["cd_event_offsets"], dtype=np.int64),
                        "features": np.asarray(archive["cd_event_feature_indices"], dtype=np.int64),
                        "steps": np.asarray(archive["cd_event_time_steps"], dtype=np.int64),
                        "n_features": (
                            int(archive["n_cd"].item()) if "n_cd" in archive.files
                            else int(archive["cd_counts"].shape[1])
                        ),
                    })
                elif {"event_offsets", "event_feature_indices", "event_time_steps", "n_features"}.issubset(archive.files):
                    cache.update({
                        "offsets": np.asarray(archive["event_offsets"], dtype=np.int64),
                        "features": np.asarray(archive["event_feature_indices"], dtype=np.int64),
                        "steps": np.asarray(archive["event_time_steps"], dtype=np.int64),
                        "n_features": int(archive["n_features"].item()),
                    })
                elif "spikes" in archive.files:
                    cache = {"path": key, "kind": "dense", "spikes": np.asarray(archive["spikes"])}
                elif "raster" in archive.files:
                    cache = {"path": key, "kind": "dense", "spikes": np.asarray(archive["raster"])}
                else:
                    raise ValueError("Raster source has no supported dense raster or event arrays: " + str(path))
                self._raster_cache.update(cache)
        if self._raster_cache["kind"] == "dense":
            raster = np.asarray(self._raster_cache["spikes"][local_row])
            if raster.ndim != 2:
                raise ValueError("A stored sample raster must have shape [feature, time]")
            return raster[:, self.raster_step_start:self.raster_step_start + self.raster_time_steps]
        offsets = self._raster_cache["offsets"]
        start, stop = offsets[local_row:local_row + 2]
        event_steps = self._raster_cache["steps"][start:stop]
        event_features = self._raster_cache["features"][start:stop]
        keep = (
            (event_steps >= self.raster_step_start)
            & (event_steps < self.raster_step_start + self.raster_time_steps)
        )
        raster = np.zeros((self._raster_cache["n_features"], self.raster_time_steps), dtype=np.uint8)
        raster[event_features[keep], event_steps[keep] - self.raster_step_start] = 1
        return raster


class AssociativeLearningReadout(nn.Module):
    """Count-trained associative weights with a timestep LIF raster readout."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        *,
        learning_rate: float = 1.0,
        weight_decay: float = 0.01,
        normalize_pre_rate: bool = True,
        output_decay: float = 0.999,
        output_noise_std: float = 0.01,
        output_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        if min(n_features, n_classes) < 1:
            raise ValueError("Feature and class dimensions must be positive")
        if learning_rate <= 0.0 or weight_decay < 0.0:
            raise ValueError("Invalid associative learning parameters")
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.normalize_pre_rate = bool(normalize_pre_rate)
        self.output_decay = float(output_decay)
        self.output_noise_std = float(output_noise_std)
        self.output_threshold = float(output_threshold)
        self.weight = nn.Parameter(torch.zeros(n_classes, n_features), requires_grad=False)

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """Apply one batch of the Spi-Fly class-association update."""
        values = self._integrated_activity(features)
        labels = labels.to(device=values.device, dtype=torch.long)
        if labels.shape != (values.shape[0],):
            raise ValueError("labels must contain one class index per feature row")
        if torch.any(labels < 0) or torch.any(labels >= self.n_classes):
            raise ValueError("Associative labels are outside [0, n_classes)")
        if self.normalize_pre_rate:
            values = values / values.sum(dim=1, keepdim=True).clamp_min(1.0)
        post_activation = F.one_hot(labels, num_classes=self.n_classes).to(values.dtype)
        delta = post_activation.T @ values - self.weight_decay * self.weight
        self.weight.add_(self.learning_rate * delta)

    @torch.no_grad()
    def forward(
        self,
        features: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Consume [batch, feature, time] raster and return output spike counts."""
        if features.ndim != 3 or features.shape[1] != self.n_features or features.shape[2] < 1:
            raise ValueError("inference requires raster input with shape [batch, n_features, time]")
        values = features.to(device=self.weight.device, dtype=self.weight.dtype)
        if (not torch.isfinite(values).all() or torch.any(values < 0)
                or torch.any((values != 0) & (values != 1))):
            raise ValueError("Inference raster must contain finite binary spike events")
        drive = torch.einsum("bft,cf->tbc", values, self.weight).contiguous().numpy()
        time_steps, batch_size, _ = drive.shape
        noise = torch.randn(
            drive.shape, dtype=torch.float32, generator=generator,
        )
        noise_array = np.ascontiguousarray(noise.numpy())
        counts = np.zeros((batch_size, self.n_classes), dtype=np.float32)
        cpu_lif_kernel()(
            np.ascontiguousarray(drive), noise_array,
            int(time_steps), int(batch_size), int(self.n_classes),
            self.output_decay, self.output_threshold, self.output_noise_std, counts,
        )
        return torch.from_numpy(counts)

    def _integrated_activity(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim not in (2, 3) or features.shape[1] != self.n_features:
            raise ValueError("features must have shape [batch, n_features] or [batch, n_features, time]")
        values = features.to(device=self.weight.device, dtype=self.weight.dtype)
        if not torch.isfinite(values).all() or torch.any(values < 0):
            raise ValueError("Frontend spike activity must be finite and nonnegative")
        return values.sum(dim=2) if values.ndim == 3 else values


def build_associative_readout(
    n_features: int,
    n_classes: int,
    config: dict[str, Any] | None = None,
    *,
    device: str | torch.device | None = None,
) -> AssociativeLearningReadout:
    """Build one candidate readout; experiment runs must select candidates by grid."""
    if config is None:
        raise ValueError(
            "A scalar candidate config is required. Formal experiments should use "
            "fit_select_associative_readout with configured parameter grids."
        )
    missing = {"learning_rate", "weight_decay", "normalize_pre_rate", "output_lif"} - set(config)
    if missing:
        raise ValueError(f"Associative candidate config is missing: {sorted(missing)}")
    model = AssociativeLearningReadout(
        n_features,
        n_classes,
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        normalize_pre_rate=bool(config["normalize_pre_rate"]),
        output_decay=float(config["output_lif"]["decay"]),
        output_noise_std=float(config["output_lif"]["noise_std"]),
        output_threshold=float(config["output_lif"]["threshold"]),
    )
    return model.to(device) if device is not None else model


def fit_select_associative_readout(
    data: AssociativeFeatureSet,
    config: dict[str, Any],
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    inference_seed: int = 0,
    training_seed: int = 0,
    max_epochs: int = 10,
) -> dict[str, Any]:
    """Grid-search an associative readout on validation, then score test once.

    Every candidate is trained for up to ``max_epochs`` using one example per
    class in each batch. Training uses count archives; validation and test
    consume native-resolution rasters with timestep LIF output dynamics.
    """
    if data.split_ids is None or not np.isin(data.split_ids, (0, 1, 2)).all():
        raise ValueError("Associative grid search requires train/validation/test split IDs")
    if data.raster_sources is None or data.raster_time_steps is None or data.raster_time_steps < 1:
        raise ValueError("Associative inference requires a time-resolved raster for every sample")
    missing_grids = {"learning_rate_grid", "weight_decay_grid"} - set(config)
    if missing_grids:
        raise ValueError(
            "Formal associative readout config must define parameter grids: "
            f"{sorted(missing_grids)}"
        )
    learning_rates = tuple(float(value) for value in config["learning_rate_grid"])
    weight_decays = tuple(float(value) for value in config["weight_decay_grid"])
    if not learning_rates or not weight_decays:
        raise ValueError("Associative hyperparameter grids must not be empty")
    if any(value <= 0.0 for value in learning_rates) or any(value < 0.0 for value in weight_decays):
        raise ValueError("Associative learning rates must be positive and weight decays nonnegative")
    train_rows = np.flatnonzero(data.split_ids == 0)
    validation_rows = np.flatnonzero(data.split_ids == 1)
    test_rows = np.flatnonzero(data.split_ids == 2)
    if not train_rows.size or not validation_rows.size or not test_rows.size:
        raise ValueError("Associative grid search requires non-empty train, validation, and test splits")
    n_classes = int(data.targets.max()) + 1
    if max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    class_rows = [train_rows[data.targets[train_rows] == label] for label in range(n_classes)]
    class_counts = [int(rows.size) for rows in class_rows]
    if any(count == 0 for count in class_counts) or len(set(class_counts)) != 1:
        raise ValueError(
            "Class-balanced one-sample-per-class batching requires equal nonzero "
            f"training counts; observed counts={class_counts}"
        )
    n_batches_per_epoch = class_counts[0]
    normalize_pre_rate = bool(config.get("normalize_pre_rate", True))
    lif_settings = config["output_lif"]
    raster_dt_ms = float(lif_settings["time_step_ms"])
    reference_dt_ms = float(lif_settings["reference_time_step_ms"])
    reference_decay = float(lif_settings["reference_decay"])
    reference_noise_std = float(lif_settings["reference_noise_std"])
    if raster_dt_ms <= 0.0 or reference_dt_ms <= 0.0 or not 0.0 < reference_decay < 1.0:
        raise ValueError("Output LIF timestep/decay settings are invalid")
    output_decay = reference_decay ** (raster_dt_ms / reference_dt_ms)
    output_noise_std = reference_noise_std * math.sqrt(
        (1.0 - output_decay**2) / (1.0 - reference_decay**2)
    )
    output_lif_config = {
        "decay": output_decay,
        "noise_std": output_noise_std,
        "threshold": float(lif_settings["threshold"]),
    }

    raster_input_cache: dict[int, np.ndarray] = {}

    def row_input(row: int) -> torch.Tensor:
        row = int(row)
        if row not in raster_input_cache:
            # Event-backed frontends otherwise rebuild the same dense binary
            # raster at every validation epoch for every grid candidate.
            raster_input_cache[row] = np.asarray(data.raster_at(row), dtype=np.uint8).copy()
        return torch.as_tensor(raster_input_cache[row][None, ...], dtype=torch.float32)

    def accuracy(readout: AssociativeLearningReadout, rows: np.ndarray, seed_offset: int) -> float:
        correct = 0
        generator = torch.Generator(device="cpu").manual_seed(
            (int(inference_seed) + int(seed_offset)) % (2**63 - 1),
        )
        with torch.inference_mode():
            for start in range(0, len(rows), 32):
                batch_rows = rows[start:start + 32]
                batch_input = torch.cat([row_input(int(row)) for row in batch_rows], dim=0)
                predictions = readout(batch_input, generator=generator).argmax(dim=1).numpy()
                correct += int(np.count_nonzero(predictions == data.targets[batch_rows]))
        return float(correct / len(rows))

    grid_results: list[dict[str, Any]] = []
    best_readout: AssociativeLearningReadout | None = None
    best_selected: dict[str, Any] | None = None
    best_rank: tuple[float, float, float, int] | None = None
    total = len(learning_rates) * len(weight_decays)
    candidate_index = 0
    batch_rows_by_epoch: list[list[list[int]]] = []
    batch_sample_ids_by_epoch: list[list[list[int]]] = []
    for epoch in range(max_epochs):
        rng = np.random.default_rng(np.random.SeedSequence([int(training_seed), epoch]))
        shuffled = [rng.permutation(rows) for rows in class_rows]
        epoch_batches = [
            [int(shuffled[label][batch]) for label in range(n_classes)]
            for batch in range(n_batches_per_epoch)
        ]
        batch_rows_by_epoch.append(epoch_batches)
        batch_sample_ids_by_epoch.append([
            [int(data.sample_ids[row]) for row in rows] for rows in epoch_batches
        ])
    candidate_configs = [
        (index, learning_rate, weight_decay)
        for index, (learning_rate, weight_decay) in enumerate(
            ((lr, wd) for lr in learning_rates for wd in weight_decays), start=1
        )
    ]
    requested_workers = int(os.environ.get("ASSOCIATIVE_CANDIDATE_WORKERS", "4"))
    if requested_workers < 1:
        raise ValueError("ASSOCIATIVE_CANDIDATE_WORKERS must be a positive integer")
    worker_count = min(requested_workers, len(candidate_configs))
    labels = torch.as_tensor(data.targets, dtype=torch.long)
    callback_lock = threading.Lock()

    def report(info: dict[str, Any]) -> None:
        if progress_callback is not None:
            # Keep each progress record intact when candidates finish epochs concurrently.
            with callback_lock:
                progress_callback(info)

    def run_candidate(candidate: tuple[int, float, float]) -> tuple[dict[str, Any], np.ndarray]:
        index, learning_rate, weight_decay = candidate
        report({
            "phase": "start", "candidate": index, "total": total,
            "learning_rate": learning_rate, "weight_decay": weight_decay,
        })
        readout = build_associative_readout(
            int(data.features.shape[1]), n_classes,
            config={
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "normalize_pre_rate": normalize_pre_rate,
                "output_lif": output_lif_config,
            },
            device="cpu",
        )
        candidate_trajectory: list[dict[str, Any]] = []
        candidate_best_accuracy = -1.0
        candidate_best_epoch = 0
        candidate_best_weight: torch.Tensor | None = None
        # Each hyperparameter candidate is independent. Keep the same epoch and
        # batch schedule for every worker, and keep all persistence in the caller.
        for epoch, epoch_batches in enumerate(batch_rows_by_epoch, start=1):
            for batch_rows in epoch_batches:
                batch_indices = np.asarray(batch_rows, dtype=np.int64)
                count_input = torch.as_tensor(data.features[batch_indices], dtype=torch.float32)
                readout.update(count_input, labels[batch_indices])
            validation_accuracy = accuracy(readout, validation_rows, seed_offset=1)
            candidate_trajectory.append({
                "epoch": epoch,
                "validation_accuracy": validation_accuracy,
            })
            # Keep the earliest epoch on ties for deterministic checkpoint selection.
            if validation_accuracy > candidate_best_accuracy:
                candidate_best_accuracy = validation_accuracy
                candidate_best_epoch = epoch
                candidate_best_weight = readout.weight.detach().clone()
            report({
                "phase": "epoch_complete", "candidate": index,
                "total": total, "epoch": epoch, "max_epochs": max_epochs,
                "learning_rate": learning_rate, "weight_decay": weight_decay,
                "validation_accuracy": validation_accuracy,
            })
        assert candidate_best_weight is not None
        readout.weight.copy_(candidate_best_weight)
        result = {
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "validation_accuracy": candidate_best_accuracy,
            "selected_epoch": candidate_best_epoch,
            "validation_trajectory": candidate_trajectory,
        }
        report({
            "phase": "complete", "candidate": index, "total": total,
            "learning_rate": learning_rate, "weight_decay": weight_decay,
            "validation_accuracy": candidate_best_accuracy,
            "selected_epoch": candidate_best_epoch,
        })
        return result, readout.weight.detach().cpu().numpy().copy()

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="assoc-grid") as executor:
        candidate_outputs = list(executor.map(run_candidate, candidate_configs))
    for result, weights in candidate_outputs:
        grid_results.append(result)
        learning_rate = float(result["learning_rate"])
        weight_decay = float(result["weight_decay"])
        candidate_best_accuracy = float(result["validation_accuracy"])
        candidate_best_epoch = int(result["selected_epoch"])
        rank = (candidate_best_accuracy, -weight_decay, -learning_rate, -candidate_best_epoch)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_readout = build_associative_readout(
                int(data.features.shape[1]), n_classes,
                config={
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "normalize_pre_rate": normalize_pre_rate,
                    "output_lif": output_lif_config,
                },
                device="cpu",
            )
            best_readout.weight.copy_(torch.as_tensor(weights, dtype=best_readout.weight.dtype))
            best_selected = {
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "validation_accuracy": candidate_best_accuracy,
                "selected_epoch": candidate_best_epoch,
            }
    assert best_readout is not None and best_selected is not None
    return {
        "selected_readout": best_selected,
        "grid_results": grid_results,
        "selected_weights": best_readout.weight.detach().cpu().numpy().copy(),
        "training_schedule": {
            "seed": int(training_seed),
            "max_epochs": int(max_epochs),
            "class_counts": class_counts,
            "batches_per_epoch": int(n_batches_per_epoch),
            "batch_rows_by_epoch": batch_rows_by_epoch,
            "batch_sample_ids_by_epoch": batch_sample_ids_by_epoch,
            "batch_update": "sum normalized presynaptic contributions; apply configured weight decay once per batch",
        },
        "effective_training_config": {
            "learning_rate_grid": list(learning_rates),
            "weight_decay_grid": list(weight_decays),
            "normalize_pre_rate": normalize_pre_rate,
            "max_epochs": int(max_epochs),
            "batches_per_epoch": int(n_batches_per_epoch),
            "samples_per_batch": int(n_classes),
            "balanced_train_class_counts": class_counts,
            "checkpoint_selection": "highest validation accuracy; earliest epoch breaks within-candidate ties",
            "candidate_parallel_workers": int(worker_count),
        },
        "metrics": {
            "validation": float(best_selected["validation_accuracy"]),
            "test": accuracy(best_readout, test_rows, seed_offset=3),
        },
    }


def load_associative_features(
    frontend: Frontend,
    source: str | Path,
    *,
    split_source: str | Path | None = None,
    variant: str | None = None,
    readout_window_ms: tuple[float, float] | None = None,
    raster_source: str | Path | None = None,
) -> AssociativeFeatureSet:
    """Load aligned frontend features; RTP uses its configured tail readout window."""
    if frontend not in (
        "preprocessed_poisson", "random_projection", "rtp",
        "drosophila_random_sparse", "random_projection_sparse", "count_raster",
    ):
        raise ValueError("Unsupported associative frontend: " + str(frontend))
    path = Path(source)
    if frontend == "rtp" and path.is_dir():
        result = _load_rtp_chunks(path, variant, readout_window_ms=readout_window_ms)
    else:
        result = _load_feature_archive(frontend, path, variant)
    if raster_source is not None:
        raster_path = Path(raster_source)
        if not raster_path.is_file():
            raise FileNotFoundError(raster_path)
        with np.load(raster_path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata_json"].item())) if "metadata_json" in archive.files else {}
            raster_steps = int(metadata.get("time_steps", archive["raster"].shape[-1] if "raster" in archive.files else 0))
        if raster_steps < 1:
            raise ValueError("Raster source must declare a positive time_steps value")
        result = AssociativeFeatureSet(
            result.features, result.targets, result.sample_ids, result.split_ids, result.metadata,
            raster_sources=tuple((raster_path, row) for row in range(result.features.shape[0])),
            raster_time_steps=raster_steps,
            raster_step_start=0,
        )
    elif frontend == "preprocessed_poisson" and result.raster_sources is None:
        with np.load(path, allow_pickle=False) as archive:
            raster_steps = int(np.asarray(archive["spikes"]).shape[2])
        result = AssociativeFeatureSet(
            result.features, result.targets, result.sample_ids, result.split_ids, result.metadata,
            raster_sources=tuple((path, row) for row in range(result.features.shape[0])),
            raster_time_steps=raster_steps,
            raster_step_start=0,
        )
    if split_source is not None:
        split_ids = _read_split_ids(Path(split_source), result.sample_ids)
        result = AssociativeFeatureSet(
            result.features, result.targets, result.sample_ids, split_ids, result.metadata,
            raster_sources=result.raster_sources,
            raster_time_steps=result.raster_time_steps,
            raster_step_start=result.raster_step_start,
        )
    return result


def _load_feature_archive(frontend: Frontend, path: Path, variant: str | None) -> AssociativeFeatureSet:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        if frontend == "preprocessed_poisson":
            required = ("spikes", "targets", "sample_ids")
            key = "spikes"
        elif frontend == "random_projection":
            required = ("expansion_counts", "targets", "sample_ids")
            key = "expansion_counts"
        elif frontend == "rtp":
            required = ("cd_counts", "targets", "sample_ids")
            key = "cd_counts"
        elif frontend == "count_raster":
            required = ("cd_counts", "targets", "sample_ids")
            key = "cd_counts"
        elif frontend == "random_projection_sparse":
            required = ("expansion_counts", "targets", "sample_ids")
            key = "expansion_counts"
        else:
            required = ("hidden_counts", "targets", "sample_ids")
            key = "hidden_counts"
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise ValueError("Feature archive is missing: " + ", ".join(missing))
        raw = np.asarray(archive[key])
        if frontend == "preprocessed_poisson":
            if raw.ndim != 3:
                raise ValueError("Poisson input must have shape [sample, channel, time]")
            features = raw.sum(axis=2, dtype=np.uint32)
        else:
            features = raw
        targets = np.asarray(archive["targets"], dtype=np.int64)
        sample_ids = np.asarray(archive["sample_ids"], dtype=np.int64)
        split_ids = np.asarray(archive["split_ids"], dtype=np.int8) if "split_ids" in archive.files else None
        metadata = json.loads(str(archive["metadata_json"].item())) if "metadata_json" in archive.files else {}
    if frontend == "preprocessed_poisson":
        expected_window = load_rtp_readout_window()
        actual_window = tuple(float(value) for value in metadata.get("readout_window_ms", ()))
        dt_ms = float(metadata.get("dt_ms", 0.0))
        expected_rtp = load_rtp_config(
            Path(__file__).resolve().parents[2] / "config" / "rtp_frontend_configs.json",
            str(metadata.get("dataset_id", "")), "small",
        )
        expected_duration = float(expected_rtp.duration_ms)
        expected_steps = int(round((expected_window[1] - expected_window[0]) / dt_ms)) if dt_ms > 0 else -1
        if (metadata.get("schema") != "bptt_poisson_input_cache_v2"
                or actual_window != expected_window
                or not np.isclose(float(metadata.get("simulation_duration_ms", -1.0)), expected_duration)
                or not np.isclose(dt_ms, float(expected_rtp.dt_ms))
                or raw.shape[2] != expected_steps
                or not np.isclose(float(metadata.get("presentation_ms", -1.0)), expected_window[1] - expected_window[0])):
            raise ValueError("preprocessed_poisson input must be the BPTT cache cropped to the configured RTP readout window")
    rtp_variant = metadata.get("variant", metadata.get("rtp_variant"))
    if frontend == "rtp" and variant is not None and rtp_variant != variant:
        raise ValueError("RTP archive variant does not match the requested small/large setting")
    return _validated_set(features, targets, sample_ids, split_ids, metadata)


def _load_rtp_chunks(
    directory: Path,
    variant: str | None,
    *,
    readout_window_ms: tuple[float, float] | None = None,
) -> AssociativeFeatureSet:
    manifest_path = directory / "run_manifest.json"
    chunks_dir = directory / "chunks"
    if not manifest_path.is_file() or not chunks_dir.is_dir():
        raise ValueError("RTP source directory must contain run_manifest.json and chunks/")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if variant is not None and manifest.get("variant") != variant:
        raise ValueError("RTP run variant does not match the requested small/large setting")
    paths = sorted(chunks_dir.glob("*.npz"))
    if not paths:
        raise ValueError("RTP run has no completed chunks")
    features, targets, sample_ids = [], [], []
    raster_sources: list[tuple[Path, int]] = []
    time_steps: int | None = None
    simulation_dt_ms: float | None = None
    n_features: int | None = None
    configured_duration_ms = None
    configured_dt_ms = None
    uses_formal_window = readout_window_ms is None
    readout_window_ms = load_rtp_readout_window() if uses_formal_window else tuple(readout_window_ms)
    rtp_config_path = Path(__file__).resolve().parents[2] / "config" / "rtp_frontend_configs.json"
    if rtp_config_path.is_file():
        config_payload = json.loads(rtp_config_path.read_text(encoding="utf-8"))
        try:
            params = config_payload["datasets"][manifest["dataset_id"]][manifest["variant"]]["parameters"]
            configured_duration_ms = float(params["duration_ms"])
            configured_dt_ms = float(params["dt_ms"])
        except (KeyError, TypeError, ValueError):
            configured_duration_ms = None
            configured_dt_ms = None
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            required = (
                "cd_event_offsets", "cd_event_feature_indices", "cd_event_time_steps",
                "targets", "sample_ids",
            )
            for name in required:
                if name not in archive.files:
                    raise ValueError("RTP chunk is missing: " + name)
            ids = np.asarray(archive["sample_ids"], dtype=np.int64)
            offsets = np.asarray(archive["cd_event_offsets"], dtype=np.int64)
            event_features = np.asarray(archive["cd_event_feature_indices"], dtype=np.int64)
            event_steps = np.asarray(archive["cd_event_time_steps"], dtype=np.int64)
            chunk_time_steps = int(archive["time_steps"].item()) if "time_steps" in archive.files else (
                int(round(configured_duration_ms / configured_dt_ms))
                if configured_duration_ms is not None and configured_dt_ms is not None else None
            )
            chunk_dt_ms = float(archive["dt_ms"].item()) if "dt_ms" in archive.files else configured_dt_ms
            if "n_cd" in archive.files:
                chunk_n_features = int(archive["n_cd"].item())
            elif "cd_counts" in archive.files:
                chunk_n_features = int(archive["cd_counts"].shape[1])
            else:
                raise ValueError("RTP chunk does not declare its CD layer width: " + str(path))
            if chunk_time_steps is None or chunk_time_steps < 1 or chunk_dt_ms is None:
                raise ValueError("Cannot determine the CD raster duration for RTP chunk: " + str(path))
            duration_ms = chunk_time_steps * chunk_dt_ms
            if configured_duration_ms is not None and not np.isclose(duration_ms, configured_duration_ms, atol=1e-3):
                raise ValueError(
                    f"RTP chunk duration {duration_ms:g} ms does not match the selected config "
                    f"duration {configured_duration_ms:g} ms: {path}"
                )
            step_start, step_stop = readout_step_bounds(
                duration_ms=duration_ms, dt_ms=chunk_dt_ms, window_ms=readout_window_ms,
                require_end_of_sample=uses_formal_window,
            )
            if (
                offsets.shape != (ids.size + 1,) or offsets[0] != 0
                or offsets[-1] != event_features.size or event_steps.shape != event_features.shape
                or np.any(np.diff(offsets) < 0)
            ):
                raise ValueError("Invalid CD raster offsets in RTP chunk: " + str(path))
            if (
                np.any((event_features < 0) | (event_features >= chunk_n_features))
                or np.any((event_steps < 0) | (event_steps >= chunk_time_steps))
            ):
                raise ValueError("CD raster event is outside the declared RTP dimensions: " + str(path))
            if time_steps is None:
                time_steps, simulation_dt_ms, n_features = chunk_time_steps, chunk_dt_ms, chunk_n_features
            elif (
                (time_steps, n_features) != (chunk_time_steps, chunk_n_features)
                or not np.isclose(simulation_dt_ms, chunk_dt_ms)
            ):
                raise ValueError("RTP raster dimensions changed across chunks")
            counts = np.zeros((ids.size, chunk_n_features), dtype=np.uint32)
            for row, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
                sample_steps = event_steps[start:stop]
                sample_features = event_features[start:stop]
                keep = (sample_steps >= step_start) & (sample_steps < step_stop)
                counts[row] = np.bincount(sample_features[keep], minlength=chunk_n_features)
            features.append(counts)
            targets.append(np.asarray(archive["targets"], dtype=np.int64))
            sample_ids.append(ids)
            raster_sources.extend((path, row) for row in range(ids.size))
    ids = np.concatenate(sample_ids)
    order = np.argsort(ids, kind="stable")
    merged_features = np.concatenate(features, axis=0)[order]
    merged_targets = np.concatenate(targets)[order]
    ids = ids[order]
    if np.unique(ids).size != ids.size:
        raise ValueError("RTP chunks contain duplicate sample IDs")
    metadata = {
        **manifest,
        "source_directory": str(directory.resolve()),
        "simulation_duration_ms": round(float(time_steps * simulation_dt_ms), 3),
        "readout_window_ms": list(readout_window_ms),
    }
    order_sources = [raster_sources[index] for index in order]
    return _validated_set(
        merged_features, merged_targets, ids, None, metadata,
        raster_sources=tuple(order_sources), raster_time_steps=step_stop - step_start,
        raster_step_start=step_start,
    )


def _read_split_ids(path: Path, sample_ids: np.ndarray) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if "sample_ids" not in archive.files or "split_ids" not in archive.files:
            raise ValueError("Split source must contain sample_ids and split_ids arrays")
        source_ids = np.asarray(archive["sample_ids"], dtype=np.int64)
        source_splits = np.asarray(archive["split_ids"], dtype=np.int8)
    if source_ids.shape != source_splits.shape or np.unique(source_ids).size != source_ids.size:
        raise ValueError("Split source IDs and split labels are invalid")
    lookup = {int(sample_id): int(split) for sample_id, split in zip(source_ids, source_splits)}
    try:
        return np.asarray([lookup[int(sample_id)] for sample_id in sample_ids], dtype=np.int8)
    except KeyError as error:
        raise ValueError("Split source does not cover all frontend sample IDs") from error


def _validated_set(
    features: np.ndarray,
    targets: np.ndarray,
    sample_ids: np.ndarray,
    split_ids: np.ndarray | None,
    metadata: dict[str, Any],
    *,
    raster_sources: tuple[tuple[Path, int], ...] | None = None,
    raster_time_steps: int | None = None,
    raster_step_start: int = 0,
) -> AssociativeFeatureSet:
    if features.ndim != 2 or targets.shape != (features.shape[0],):
        raise ValueError("Frontend features and targets must align as [sample, feature]")
    if sample_ids.shape != targets.shape or np.unique(sample_ids).size != sample_ids.size:
        raise ValueError("Frontend sample IDs must be unique and align with targets")
    if split_ids is not None and split_ids.shape != targets.shape:
        raise ValueError("Frontend split IDs must align with targets")
    if not np.isfinite(features).all() or np.any(features < 0):
        raise ValueError("Frontend activity counts must be finite and nonnegative")
    return AssociativeFeatureSet(
        features=np.asarray(features, dtype=np.float32),
        targets=targets,
        sample_ids=sample_ids,
        split_ids=split_ids,
        metadata=metadata,
        raster_sources=raster_sources,
        raster_time_steps=raster_time_steps,
        raster_step_start=raster_step_start,
    )
