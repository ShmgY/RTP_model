"""Fixed random-weight LIF expansion for non-trained feature extraction."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import nn

from rtp_release.frontend_runner import load_rtp_config
from rtp_release.rtp_frontend import make_pair_delay_layout
from rtp_release.readout_window import load_rtp_readout_window


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
_DATASET_REGISTRY = REPO_ROOT / "config" / "dataset_registry.json"
_RTP_CONFIG = REPO_ROOT / "config" / "rtp_frontend_configs.json"


def save_random_projection_matrix(
    dataset_id: str,
    output_path: str | Path,
    *,
    seed: int,
    rtp_variant: str = "small",
    weight_initialization: str = "xavier_uniform",
) -> Path:
    """Create and save the fixed projection matrix for one dataset."""
    if weight_initialization != "xavier_uniform":
        raise ValueError("Unsupported random projection weight initialization: " + weight_initialization)
    n_inputs, n_outputs, _dt_ms = _projection_dimensions(dataset_id, rtp_variant)
    output = Path(output_path).resolve()
    _require_under(output, RESULTS_ROOT.resolve())
    rng = np.random.default_rng(int(seed))
    limit = math.sqrt(6.0 / float(n_inputs + n_outputs))
    weights = rng.uniform(-limit, limit, size=(n_outputs, n_inputs)).astype(np.float32)
    metadata = {
        "schema": "formal_random_projection_matrix_v1",
        "dataset_id": dataset_id,
        "rtp_variant": rtp_variant,
        "seed": int(seed),
        "input_dimension": n_inputs,
        "output_dimension": n_outputs,
        "distribution": "xavier_uniform",
        "bound": limit,
        "weight_orientation": "[projection_neuron, input_neuron]",
        "shared_across_repetitions": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        try:
            with np.load(output, allow_pickle=False) as archive:
                existing_weights = np.asarray(archive["synaptic_weight"])
                existing_metadata = json.loads(str(archive["metadata_json"].item()))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            # An incomplete or corrupt artifact can be safely rebuilt.
            pass
        else:
            if existing_metadata != metadata:
                raise FileExistsError(
                    "A projection matrix already exists with different settings; "
                    "use a new MODEL_RELEASE_RUN_TAG instead of replacing it: " + str(output)
                )
            if existing_weights.shape != (n_outputs, n_inputs) or not np.isfinite(existing_weights).all():
                raise ValueError("Existing projection matrix is incomplete or invalid: " + str(output))
            return output
    temporary = output.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            synaptic_weight=weights,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def build_random_projection_model(
    dataset_id: str,
    matrix_path: str | Path,
    projection_config: Mapping[str, Any],
    *,
    rtp_variant: str = "small",
    device: str | torch.device | None = None,
) -> "RandomProjectionLIFExpansion":
    """Load a saved fixed matrix and build the dataset-sized LIF projection."""
    n_inputs, n_outputs, dt_ms = _projection_dimensions(dataset_id, rtp_variant)
    with np.load(Path(matrix_path), allow_pickle=False) as archive:
        weights = np.asarray(archive["synaptic_weight"], dtype=np.float32)
        metadata = json.loads(str(archive["metadata_json"].item()))
    expected_seed = int(projection_config["weight_seed"])
    if weights.shape != (n_outputs, n_inputs):
        raise ValueError("Random projection matrix dimensions do not match the dataset RTP layout")
    if (metadata.get("dataset_id") != dataset_id
            or metadata.get("rtp_variant") != rtp_variant
            or int(metadata.get("seed", -1)) != expected_seed):
        raise ValueError("Random projection matrix metadata does not match the selected dataset and seed")
    if metadata.get("distribution") != projection_config["weight_initialization"]:
        raise ValueError("Random projection matrix initialization does not match the selected config")
    model = RandomProjectionLIFExpansion(
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        weights=weights,
        decay=float(projection_config["decay"]),
        threshold=float(projection_config["threshold"]),
        dt_ms=dt_ms,
        weight_seed=expected_seed,
        rtp_variant=rtp_variant,
    )
    return model.to(device) if device is not None else model


class RandomProjectionLIFExpansion(nn.Module):
    """One fixed random-weight LIF layer producing RTP-width spike counts."""

    def __init__(
        self,
        *,
        n_inputs: int,
        n_outputs: int,
        weights: np.ndarray,
        decay: float,
        threshold: float,
        dt_ms: float,
        weight_seed: int,
        rtp_variant: str,
    ) -> None:
        super().__init__()
        if weights.shape != (n_outputs, n_inputs):
            raise ValueError("Projection weight shape must be [n_outputs, n_inputs]")
        if not 0.0 < decay < 1.0 or threshold <= 0.0:
            raise ValueError("LIF decay must be in (0, 1) and threshold must be positive")
        self.n_inputs = int(n_inputs)
        self.n_outputs = int(n_outputs)
        self.decay = float(decay)
        self.threshold = float(threshold)
        self.dt_ms = float(dt_ms)
        self.weight_seed = int(weight_seed)
        self.rtp_variant = str(rtp_variant)
        self.register_buffer("weight", torch.as_tensor(weights, dtype=torch.float32))

    def forward(self, input_spikes: torch.Tensor) -> torch.Tensor:
        """Return projection-neuron spike counts for [batch, input, time] rasters."""
        if input_spikes.ndim != 3 or input_spikes.shape[1] != self.n_inputs:
            raise ValueError("input_spikes must have shape [batch, n_inputs, time_steps]")
        spikes = input_spikes.to(dtype=torch.float32)
        membrane = spikes.new_zeros((spikes.shape[0], self.n_outputs))
        counts = torch.zeros_like(membrane)
        for time_index in range(spikes.shape[2]):
            current = spikes[:, :, time_index].matmul(self.weight.t())
            candidate = self.decay * membrane + current
            output_spikes = candidate.ge(self.threshold).to(dtype=torch.float32)
            membrane = (candidate * (1.0 - output_spikes)).clamp_min(0.0)
            counts = counts + output_spikes
        return counts


def export_random_projection_counts(
    input_cache_path: str | Path,
    model: RandomProjectionLIFExpansion,
    output_path: str | Path,
    *,
    dataset_id: str,
    repetition_id: int,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
    batch_progress_callback: Callable[[int, int, int, int], None] | None = None,
) -> Path:
    """Project a prepared Poisson cache and save aligned per-neuron counts."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output = Path(output_path).resolve()
    _require_under(output, RESULTS_ROOT.resolve())
    _require_under(Path(input_cache_path).resolve(), RESULTS_ROOT.resolve())
    with np.load(Path(input_cache_path), allow_pickle=False) as archive:
        required = ("spikes", "targets", "sample_ids", "split_ids", "metadata_json")
        missing = [name for name in required if name not in archive]
        if missing:
            raise ValueError("Input cache is missing: " + ", ".join(missing))
        spikes = np.asarray(archive["spikes"], dtype=np.uint8)
        targets = np.asarray(archive["targets"], dtype=np.int64)
        sample_ids = np.asarray(archive["sample_ids"], dtype=np.int64)
        split_ids = np.asarray(archive["split_ids"], dtype=np.int8)
        source_metadata = json.loads(str(archive["metadata_json"].item()))
    if spikes.ndim != 3 or spikes.shape[1] != model.n_inputs:
        raise ValueError("Input cache shape does not match the random projection model")
    if targets.shape != (spikes.shape[0],) or sample_ids.shape != targets.shape or split_ids.shape != targets.shape:
        raise ValueError("Input cache labels, sample IDs, and splits must align with spikes")
    if source_metadata.get("dataset_id") != dataset_id or int(source_metadata.get("repetition_id", -1)) != int(repetition_id):
        raise ValueError("Input cache metadata does not match the requested dataset and repetition")
    expected_window = load_rtp_readout_window()
    actual_window = tuple(float(value) for value in source_metadata.get("readout_window_ms", ()))
    expected_rtp = load_rtp_config(_RTP_CONFIG, dataset_id, "small")
    expected_duration = float(expected_rtp.duration_ms)
    if (source_metadata.get("schema") != "bptt_poisson_input_cache_v2"
            or actual_window != expected_window
            or not np.isclose(float(source_metadata.get("simulation_duration_ms", -1.0)), expected_duration)
            or not np.isclose(float(source_metadata.get("dt_ms", -1.0)), model.dt_ms)
            or not np.isclose(float(source_metadata.get("dt_ms", -1.0)), expected_rtp.dt_ms)
            or spikes.shape[2] != int(round((expected_window[1] - expected_window[0]) / model.dt_ms))
            or not np.isclose(float(source_metadata.get("presentation_ms", -1.0)), expected_window[1] - expected_window[0])):
        raise ValueError("Random projection input must use the BPTT Poisson cache cropped to the configured RTP readout window")
    model = model.to(device).eval()
    metadata = {
        "schema": "formal_random_projection_count_archive_v1",
        "dataset_id": dataset_id,
        "repetition_id": int(repetition_id),
        "split_seed": int(source_metadata["split_seed"]),
        "input_cache": str(Path(input_cache_path).resolve()),
        "dt_ms": model.dt_ms,
        "time_steps": int(spikes.shape[2]),
        "simulation_duration_ms": float(source_metadata["simulation_duration_ms"]),
        "readout_window_ms": list(actual_window),
        "feature_width": int(model.n_outputs),
        "weight_seed": model.weight_seed,
        "rtp_variant": model.rtp_variant,
        "projection_parameters": {
            "decay": model.decay,
            "threshold": model.threshold,
            "weight_initialization": "xavier_uniform",
        },
        "source_metadata": source_metadata,
    }
    if output.is_file():
        try:
            with np.load(output, allow_pickle=False) as archive:
                existing_features = np.asarray(archive["expansion_counts"])
                existing_targets = np.asarray(archive["targets"])
                existing_sample_ids = np.asarray(archive["sample_ids"])
                existing_split_ids = np.asarray(archive["split_ids"])
                existing_metadata = json.loads(str(archive["metadata_json"].item()))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            # An incomplete or corrupt artifact can be safely rebuilt.
            pass
        else:
            if existing_metadata != metadata:
                raise FileExistsError(
                    "Random-projection features already exist for different inputs or settings; "
                    "use a new MODEL_RELEASE_RUN_TAG instead of replacing them: " + str(output)
                )
            expected_shape = (spikes.shape[0], model.n_outputs)
            if (
                existing_features.shape != expected_shape
                or existing_features.dtype != np.uint16
                or not np.array_equal(existing_targets, targets)
                or not np.array_equal(existing_sample_ids, sample_ids)
                or not np.array_equal(existing_split_ids, split_ids)
            ):
                raise ValueError("Existing random-projection archive is incomplete or inconsistent: " + str(output))
            print("Reusing completed random-projection archive:", output, flush=True)
            if batch_progress_callback is not None:
                total_batches = (spikes.shape[0] + batch_size - 1) // batch_size
                batch_progress_callback(total_batches, total_batches, spikes.shape[0], spikes.shape[0])
            return output

    feature_batches = []
    with torch.inference_mode():
        starts = range(0, spikes.shape[0], batch_size)
        total_batches = (spikes.shape[0] + batch_size - 1) // batch_size
        for batch_index, start in enumerate(starts, start=1):
            batch = torch.as_tensor(spikes[start:start + batch_size], device=device)
            feature_batches.append(model(batch).cpu().numpy())
            if batch_progress_callback is not None:
                batch_progress_callback(
                    batch_index, total_batches, min(start + batch.shape[0], spikes.shape[0]), spikes.shape[0],
                )
    features = np.concatenate(feature_batches, axis=0).astype(np.uint16, copy=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            expansion_counts=features,
            targets=targets,
            sample_ids=sample_ids,
            split_ids=split_ids,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def _projection_dimensions(dataset_id: str, rtp_variant: str) -> tuple[int, int, float]:
    registry = json.loads(_DATASET_REGISTRY.read_text(encoding="utf-8"))
    try:
        n_channels = int(registry["datasets"][dataset_id]["input_channels"])
    except KeyError as error:
        raise ValueError("Unknown random projection dataset: " + str(dataset_id)) from error
    rtp = load_rtp_config(_RTP_CONFIG, dataset_id, rtp_variant)
    n_inputs = int(n_channels * rtp.n_subnets)
    n_outputs = len(make_pair_delay_layout(n_channels, rtp))
    return n_inputs, n_outputs, float(rtp.dt_ms)


def _require_under(path: Path, root: Path) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError("Random projection artifacts must be stored under " + str(root)) from error
