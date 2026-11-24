"""Fixed random-weight LIF expansion for non-trained feature extraction."""

from __future__ import annotations

import json
import math
import hashlib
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
    connection_probability: float = 1.0,
    connection_sampling: str = "one_plus_binomial_without_replacement_v1",
    shared_across_repetitions: bool = True,
) -> Path:
    """Create and save the fixed projection matrix for one dataset."""
    if weight_initialization != "xavier_uniform":
        raise ValueError("Unsupported random projection weight initialization: " + weight_initialization)
    if not 0.0 < float(connection_probability) <= 1.0:
        raise ValueError("connection_probability must be in (0, 1]")
    if connection_sampling != "one_plus_binomial_without_replacement_v1":
        raise ValueError("Unsupported sparse projection connection-sampling rule: " + connection_sampling)
    n_inputs, n_outputs, _dt_ms = _projection_dimensions(dataset_id, rtp_variant)
    output = Path(output_path).resolve()
    _require_under(output, RESULTS_ROOT.resolve())
    rng = np.random.default_rng(int(seed))
    limit = math.sqrt(6.0 / float(n_inputs + n_outputs))
    weights = rng.uniform(-limit, limit, size=(n_outputs, n_inputs)).astype(np.float32)
    if float(connection_probability) < 1.0:
        # Match Spi-Fly's connector: one guaranteed input plus a binomial
        # number of additional inputs, sampled uniformly without replacement.
        # Keep this stream independent from Xavier weight initialization.
        mask_rng = np.random.RandomState(int(seed) + 1_000_003)
        connection_counts = mask_rng.binomial(
            n_inputs - 1, float(connection_probability), size=n_outputs
        ) + 1
        mask = np.zeros((n_outputs, n_inputs), dtype=bool)
        for output_index, count in enumerate(connection_counts):
            selected_inputs = mask_rng.choice(n_inputs, int(count), replace=False)
            mask[output_index, selected_inputs] = True
        weights *= mask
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
        "shared_across_repetitions": bool(shared_across_repetitions),
    }
    if float(connection_probability) < 1.0:
        metadata["connection_probability"] = float(connection_probability)
        metadata["connection_sampling"] = connection_sampling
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
    expected_connection_probability = float(projection_config.get("input_connection_probability", 1.0))
    if not np.isclose(
        float(metadata.get("connection_probability", 1.0)), expected_connection_probability
    ):
        raise ValueError("Random projection matrix connection density does not match the selected config")
    if expected_connection_probability < 1.0:
        expected_sampling = str(projection_config.get(
            "connection_sampling", "one_plus_binomial_without_replacement_v1"
        ))
        if metadata.get("connection_sampling") != expected_sampling:
            raise ValueError("Random projection matrix connection-sampling rule does not match the selected config")
    model = RandomProjectionLIFExpansion(
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        weights=weights,
        decay=float(projection_config["decay"]),
        threshold=float(projection_config["threshold"]),
        dt_ms=dt_ms,
        weight_seed=expected_seed,
        rtp_variant=rtp_variant,
        connection_probability=expected_connection_probability,
        hidden_inhibition_factor=float(projection_config.get("hidden_inhibition_factor", 0.0)),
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
        connection_probability: float = 1.0,
        hidden_inhibition_factor: float = 0.0,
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
        self.connection_probability = float(connection_probability)
        self.hidden_inhibition_factor = float(hidden_inhibition_factor)
        if not 0.0 < self.connection_probability <= 1.0 or self.hidden_inhibition_factor < 0.0:
            raise ValueError("Invalid projection connection density or lateral inhibition")
        self.register_buffer("weight", torch.as_tensor(weights, dtype=torch.float32))

    def forward(
        self,
        input_spikes: torch.Tensor,
        *,
        count_window_steps: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Return projection-neuron counts, optionally within a readout window.

        The LIF state always evolves over the complete supplied raster. When a
        count window is supplied, only output spikes in that half-open time-step
        interval contribute to the returned counts.
        """
        if input_spikes.ndim != 3 or input_spikes.shape[1] != self.n_inputs:
            raise ValueError("input_spikes must have shape [batch, n_inputs, time_steps]")
        spikes = input_spikes.to(dtype=torch.float32)
        if count_window_steps is None:
            count_start, count_stop = 0, int(spikes.shape[2])
        else:
            if len(count_window_steps) != 2:
                raise ValueError("count_window_steps must contain [start, stop]")
            count_start, count_stop = (int(value) for value in count_window_steps)
            if not 0 <= count_start < count_stop <= int(spikes.shape[2]):
                raise ValueError("count_window_steps must be a non-empty interval within the raster")
        membrane = spikes.new_zeros((spikes.shape[0], self.n_outputs))
        counts = torch.zeros_like(membrane)
        previous_spikes = None
        for time_index in range(spikes.shape[2]):
            current = spikes[:, :, time_index].matmul(self.weight.t())
            if previous_spikes is not None and self.hidden_inhibition_factor:
                lateral_inhibition = (self.hidden_inhibition_factor / self.n_outputs) * (
                    previous_spikes.sum(dim=1, keepdim=True) - previous_spikes
                )
                current = current - lateral_inhibition
            candidate = self.decay * membrane + current
            output_spikes = candidate.ge(self.threshold).to(dtype=torch.float32)
            membrane = (candidate * (1.0 - output_spikes)).clamp_min(0.0)
            previous_spikes = output_spikes
            if count_start <= time_index < count_stop:
                counts = counts + output_spikes
        return counts

    @torch.no_grad()
    def forward_with_events(
        self, input_spikes: torch.Tensor,
        *, count_window_steps: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
        """Return counts plus the exact output raster as sparse event coordinates."""
        if input_spikes.ndim != 3 or input_spikes.shape[1] != self.n_inputs:
            raise ValueError("input_spikes must have shape [batch, n_inputs, time_steps]")
        spikes = input_spikes.to(dtype=torch.float32)
        if count_window_steps is None:
            count_start, count_stop = 0, int(spikes.shape[2])
        else:
            count_start, count_stop = (int(value) for value in count_window_steps)
            if not 0 <= count_start < count_stop <= int(spikes.shape[2]):
                raise ValueError("count_window_steps must be within the input raster")
        membrane = spikes.new_zeros((spikes.shape[0], self.n_outputs))
        counts = torch.zeros_like(membrane)
        previous_spikes = None
        sample_parts, feature_parts, time_parts = [], [], []
        for time_index in range(spikes.shape[2]):
            current = spikes[:, :, time_index].matmul(self.weight.t())
            if previous_spikes is not None and self.hidden_inhibition_factor:
                lateral = (self.hidden_inhibition_factor / self.n_outputs) * (
                    previous_spikes.sum(dim=1, keepdim=True) - previous_spikes
                )
                current = current - lateral
            candidate = self.decay * membrane + current
            output_spikes = candidate.ge(self.threshold).to(dtype=torch.float32)
            membrane = (candidate * (1.0 - output_spikes)).clamp_min(0.0)
            previous_spikes = output_spikes
            if count_start <= time_index < count_stop:
                counts += output_spikes
                active = output_spikes.nonzero(as_tuple=False)
                if active.numel():
                    sample_parts.append(active[:, 0].cpu().numpy().astype(np.int32, copy=False))
                    feature_parts.append(active[:, 1].cpu().numpy().astype(np.uint32, copy=False))
                    time_parts.append(np.full(active.shape[0], time_index, dtype=np.uint32))
        if sample_parts:
            sample_indices = np.concatenate(sample_parts)
            feature_indices = np.concatenate(feature_parts)
            time_steps = np.concatenate(time_parts)
            order = np.lexsort((feature_indices, time_steps, sample_indices))
            sample_indices, feature_indices, time_steps = (
                sample_indices[order], feature_indices[order], time_steps[order]
            )
        else:
            sample_indices = np.empty(0, dtype=np.int32)
            feature_indices = np.empty(0, dtype=np.uint32)
            time_steps = np.empty(0, dtype=np.uint32)
        return counts, sample_indices, feature_indices, time_steps


def export_random_projection_raster_events(
    input_cache_path: str | Path,
    model: RandomProjectionLIFExpansion,
    output_path: str | Path,
    *, dataset_id: str, repetition_id: int, batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> Path:
    """Save a configuration-addressed CSR raster archive for readout inference."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    source_path = Path(input_cache_path).resolve()
    output = Path(output_path).resolve()
    _require_under(output, RESULTS_ROOT.resolve())
    with np.load(source_path, allow_pickle=False) as archive:
        spikes = np.asarray(archive["spikes"], dtype=np.uint8)
        targets = np.asarray(archive["targets"], dtype=np.int64)
        sample_ids = np.asarray(archive["sample_ids"], dtype=np.int64)
        split_ids = np.asarray(archive["split_ids"], dtype=np.int8)
        source_metadata = json.loads(str(archive["metadata_json"].item()))
    if spikes.ndim != 3 or spikes.shape[1] != model.n_inputs:
        raise ValueError("Input raster shape does not match the projection model")
    if source_metadata.get("dataset_id") != dataset_id or int(source_metadata.get("repetition_id", -1)) != int(repetition_id):
        raise ValueError("Input-cache metadata does not match the requested dataset/repetition")
    metadata = {
        "schema": "formal_random_projection_raster_events_v1",
        "dataset_id": dataset_id, "repetition_id": int(repetition_id),
        "input_cache": str(source_path),
        "input_cache_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "dt_ms": model.dt_ms, "time_steps": int(spikes.shape[2]),
        "simulation_duration_ms": source_metadata.get("presentation_ms"),
        "readout_window_ms": source_metadata.get("readout_window_ms"),
        "n_features": int(model.n_outputs), "weight_seed": model.weight_seed,
        "projection_parameters": {
            "decay": model.decay, "threshold": model.threshold,
            "connection_probability": model.connection_probability,
            "hidden_inhibition_factor": model.hidden_inhibition_factor,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        with np.load(output, allow_pickle=False) as archive:
            existing_metadata = json.loads(str(archive["metadata_json"].item()))
            if existing_metadata != metadata:
                raise FileExistsError("Raster sidecar exists for a different configuration/input: " + str(output))
            if not (np.array_equal(archive["targets"], targets)
                    and np.array_equal(archive["sample_ids"], sample_ids)
                    and np.array_equal(archive["split_ids"], split_ids)):
                raise ValueError("Existing raster sidecar labels/splits do not match its input")
        return output
    count_batches, sample_batches, feature_batches, step_batches = [], [], [], []
    model = model.to(device).eval()
    with torch.inference_mode():
        for start in range(0, spikes.shape[0], batch_size):
            batch = torch.as_tensor(spikes[start:start + batch_size], device=device)
            counts, sample_idx, feature_idx, time_idx = model.forward_with_events(batch)
            count_batches.append(counts.cpu().numpy())
            sample_batches.append(sample_idx + start)
            feature_batches.append(feature_idx)
            step_batches.append(time_idx)
    all_counts = np.concatenate(count_batches, axis=0).astype(np.uint32, copy=False)
    event_samples = np.concatenate(sample_batches) if sample_batches else np.empty(0, dtype=np.int64)
    event_features = np.concatenate(feature_batches) if feature_batches else np.empty(0, dtype=np.uint32)
    event_steps = np.concatenate(step_batches) if step_batches else np.empty(0, dtype=np.uint32)
    order = np.lexsort((event_features, event_steps, event_samples))
    event_samples, event_features, event_steps = event_samples[order], event_features[order], event_steps[order]
    offsets = np.concatenate(([0], np.cumsum(np.bincount(event_samples, minlength=len(sample_ids)), dtype=np.uint64)))
    event_counts = np.bincount(
        event_samples * model.n_outputs + event_features,
        minlength=len(sample_ids) * model.n_outputs,
    ).reshape(len(sample_ids), model.n_outputs)
    if not np.array_equal(all_counts, event_counts):
        raise RuntimeError("Random-projection raster event sums do not match its output counts")
    temporary = output.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(
            temporary, expansion_counts=all_counts, event_offsets=offsets,
            event_feature_indices=event_features, event_time_steps=event_steps,
            n_features=np.asarray(model.n_outputs, dtype=np.int32),
            targets=targets, sample_ids=sample_ids, split_ids=split_ids,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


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
    if model.connection_probability < 1.0 or model.hidden_inhibition_factor != 0.0:
        metadata["projection_parameters"].update({
            "input_connection_probability": model.connection_probability,
            "hidden_inhibition_factor": model.hidden_inhibition_factor,
        })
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
