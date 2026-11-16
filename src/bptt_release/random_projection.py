"""Fixed random-weight LIF expansion used as the BPTT random-projection baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from .lif_architectures import DENSE, build_bptt_architecture_spec


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"


def save_random_projection_matrix(
    dataset_config: Any,
    output_path: str | Path,
    *,
    seed: int,
    weight_initialization: str = "xavier_uniform",
) -> Path:
    """Create and save the fixed projection matrix for one dataset."""
    if weight_initialization != "xavier_uniform":
        raise ValueError("Unsupported random projection weight initialization: " + weight_initialization)
    spec = build_bptt_architecture_spec(dataset_config, DENSE)
    output = Path(output_path).resolve()
    _require_under(output, RESULTS_ROOT.resolve())
    rng = np.random.default_rng(int(seed))
    limit = math.sqrt(6.0 / float(spec.n_inputs + spec.n_cd))
    weights = rng.uniform(-limit, limit, size=(spec.n_cd, spec.n_inputs)).astype(np.float32)
    metadata = {
        "schema": "formal_random_projection_matrix_v1",
        "dataset_id": spec.dataset_id,
        "seed": int(seed),
        "input_dimension": spec.n_inputs,
        "output_dimension": spec.n_cd,
        "distribution": "xavier_uniform",
        "bound": limit,
        "weight_orientation": "[projection_neuron, input_neuron]",
        "shared_across_repetitions": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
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
    dataset_config: Any,
    matrix_path: str | Path,
    projection_config: Mapping[str, Any],
    *,
    device: str | torch.device | None = None,
) -> "RandomProjectionLIFExpansion":
    """Load a saved fixed matrix and build the dataset-sized LIF projection."""
    spec = build_bptt_architecture_spec(dataset_config, DENSE)
    with np.load(Path(matrix_path), allow_pickle=False) as archive:
        weights = np.asarray(archive["synaptic_weight"], dtype=np.float32)
        metadata = json.loads(str(archive["metadata_json"].item()))
    expected_seed = int(projection_config["weight_seed"])
    if weights.shape != (spec.n_cd, spec.n_inputs):
        raise ValueError("Random projection matrix dimensions do not match the dataset RTP layout")
    if metadata.get("dataset_id") != spec.dataset_id or int(metadata.get("seed", -1)) != expected_seed:
        raise ValueError("Random projection matrix metadata does not match the selected dataset and seed")
    if metadata.get("distribution") != projection_config["weight_initialization"]:
        raise ValueError("Random projection matrix initialization does not match the selected config")
    model = RandomProjectionLIFExpansion(
        n_inputs=spec.n_inputs,
        n_outputs=spec.n_cd,
        weights=weights,
        decay=float(projection_config["decay"]),
        threshold=float(projection_config["threshold"]),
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


def _require_under(path: Path, root: Path) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError("Random projection artifacts must be stored under " + str(root)) from error
