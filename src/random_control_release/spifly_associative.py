"""Spi-Fly random-sparse spiking features and associative readout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "random_control_configs.json"
_DATASET_REGISTRY = REPO_ROOT / "config" / "dataset_registry.json"


@torch.no_grad()
def encode_drosophila_analog_traces(
    traces: np.ndarray | torch.Tensor,
    *,
    seed: int,
    input_amplitude: float = 5200.0,
    decay_neu: float = 0.99,
    noise_level: float = 0.01,
    threshold: float = 1.0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Encode analog receptor traces with the Spi-Fly noisy LIF input layer."""
    values = torch.as_tensor(traces, dtype=torch.float32, device=device)
    if values.ndim != 3 or values.shape[1] != 5 or values.shape[2] < 1:
        raise ValueError("traces must have shape [sample, 5 receptors, time_steps]")
    if not torch.isfinite(values).all():
        raise ValueError("Drosophila analog traces contain non-finite values")
    if input_amplitude <= 0 or not 0.0 < decay_neu < 1.0 or noise_level < 0 or threshold <= 0:
        raise ValueError("Invalid analog-to-spike encoder parameters")

    generator = torch.Generator(device=values.device)
    generator.manual_seed(int(seed))
    membrane = torch.zeros(values.shape[:2], dtype=torch.float32, device=values.device)
    spike_steps = []
    for time_index in range(values.shape[2]):
        membrane = decay_neu * membrane - input_amplitude * values[:, :, time_index]
        if noise_level:
            membrane = membrane + torch.randn(
                membrane.shape, dtype=membrane.dtype, device=membrane.device, generator=generator
            ) * noise_level
        spikes = membrane.gt(threshold).to(membrane.dtype)
        membrane = (membrane * (1.0 - spikes)).clamp_min(0.0)
        spike_steps.append(spikes)
    return torch.stack(spike_steps, dim=2)


def load_spifly_associative_config(
    *, path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return dict(payload["spifly_associative"])
    except KeyError as error:
        raise ValueError("Spi-Fly associative settings are missing from the feature config") from error


def build_spifly_associative_model(
    seed: int,
    config: Mapping[str, Any] | None = None,
    *,
    device: str | torch.device | None = None,
) -> "SpiFlyAssociativeSNN":
    """Build the dataset-sized model using one recorded experiment seed."""
    settings = dict(load_spifly_associative_config() if config is None else config)
    dataset_id = str(settings["dataset_id"])
    registry = json.loads(_DATASET_REGISTRY.read_text(encoding="utf-8"))
    try:
        dataset = registry["datasets"][dataset_id]
    except KeyError as error:
        raise ValueError("Unknown Spi-Fly dataset: " + dataset_id) from error
    model = SpiFlyAssociativeSNN(
        n_inputs=int(dataset["input_channels"]),
        hidden_dim=int(settings["hidden_dim"]),
        n_outputs=int(dataset["class_count"]),
        input_connection_probability=float(settings["input_connection_probability"]),
        input_weight_min=float(settings["input_weight_min"]),
        input_weight_max=float(settings["input_weight_max"]),
        decay_neu=float(settings["decay_neu"]),
        noise_level=float(settings["noise_level"]),
        hidden_inhibition_factor=float(settings["hidden_inhibition_factor"]),
        associative_learning_rate=float(settings["associative_learning_rate"]),
        associative_weight_decay=float(settings["associative_weight_decay"]),
        input_amplitude=float(settings["input_amplitude"]),
        normalize_pre_rate=bool(settings["normalize_pre_rate"]),
        seed=int(seed),
        input_threshold=float(settings.get("input_threshold", 1.0)),
        hidden_threshold=float(settings.get("hidden_threshold", 1.0)),
        output_threshold=float(settings.get("output_threshold", 1.0)),
    )
    return model.to(device) if device is not None else model


class SpiFlyAssociativeSNN(nn.Module):
    """Fixed random sparse input layer, lateral inhibition, and learned readout."""

    def __init__(
        self,
        *,
        n_inputs: int,
        hidden_dim: int,
        n_outputs: int,
        input_connection_probability: float,
        input_weight_min: float,
        input_weight_max: float,
        decay_neu: float,
        noise_level: float,
        hidden_inhibition_factor: float,
        associative_learning_rate: float,
        associative_weight_decay: float,
        input_amplitude: float,
        normalize_pre_rate: bool,
        seed: int,
        input_threshold: float = 1.0,
        hidden_threshold: float = 1.0,
        output_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        if min(n_inputs, hidden_dim, n_outputs) < 1:
            raise ValueError("Spi-Fly layer dimensions must be positive")
        if not 0.0 < decay_neu < 1.0 or noise_level < 0.0 or input_amplitude <= 0.0:
            raise ValueError("Invalid Spi-Fly neuron dynamics")
        if not 0.0 < input_connection_probability <= 1.0:
            raise ValueError("input_connection_probability must be in (0, 1]")
        if input_weight_min < 0.0 or input_weight_max <= input_weight_min:
            raise ValueError("Random sparse input weights must have a positive range")

        # Consume the same initialization draws as the original FlyModel_snn:
        # Xavier input/readout weights followed by default hidden/output
        # recurrent Linear weights. Those recurrent weights are fixed below,
        # but their initialization determines the subsequent noise RNG stream.
        initial_input = nn.Linear(n_inputs, hidden_dim, bias=False)
        initial_readout = nn.Linear(hidden_dim, n_outputs, bias=False)
        nn.init.xavier_uniform_(initial_input.weight)
        nn.init.xavier_uniform_(initial_readout.weight)
        nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.Linear(n_outputs, n_outputs, bias=False)

        self.n_inputs = int(n_inputs)
        self.hidden_dim = int(hidden_dim)
        self.n_outputs = int(n_outputs)
        self.decay_neu = float(decay_neu)
        self.noise_level = float(noise_level)
        self.hidden_inhibition_factor = float(hidden_inhibition_factor)
        self.associative_learning_rate = float(associative_learning_rate)
        self.associative_weight_decay = float(associative_weight_decay)
        self.input_amplitude = float(input_amplitude)
        self.normalize_pre_rate = bool(normalize_pre_rate)
        self.seed = int(seed)
        self.input_threshold_value = float(input_threshold)
        self.hidden_threshold_value = float(hidden_threshold)
        self.output_threshold_value = float(output_threshold)

        random = np.random.RandomState(self.seed)
        sparse_weights = np.zeros((self.hidden_dim, self.n_inputs), dtype=np.float32)
        connection_counts = random.binomial(
            self.n_inputs - 1, float(input_connection_probability), size=self.hidden_dim
        ) + 1
        for hidden_index, count in enumerate(connection_counts):
            selected_inputs = random.choice(self.n_inputs, int(count), replace=False)
            sparse_weights[hidden_index, selected_inputs] = random.uniform(
                float(input_weight_min), float(input_weight_max), size=int(count)
            )
        inhibition = np.full(
            (self.hidden_dim, self.hidden_dim),
            -float(hidden_inhibition_factor) / float(self.hidden_dim),
            dtype=np.float32,
        )
        np.fill_diagonal(inhibition, 0.0)

        self.register_buffer("input_weight", torch.as_tensor(sparse_weights))
        self.register_buffer("hidden_inhibition", torch.as_tensor(inhibition))
        self.register_buffer("input_threshold", torch.full((self.n_inputs,), self.input_threshold_value))
        self.register_buffer("hidden_threshold", torch.full((self.hidden_dim,), self.hidden_threshold_value))
        self.register_buffer("output_threshold", torch.full((self.n_outputs,), self.output_threshold_value))
        self.associative_weight = nn.Parameter(torch.zeros(self.n_outputs, self.hidden_dim), requires_grad=False)

    @torch.no_grad()
    def forward_encoded_spikes(
        self,
        input_spikes: torch.Tensor,
        *,
        count_window_steps: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Run the random-sparse layers on binary spikes and return hidden counts.

        The hidden state evolves over the full sequence. When ``count_window_steps``
        is given, only spikes in that half-open interval contribute to the returned
        features.
        """
        if input_spikes.ndim != 3 or input_spikes.shape[1] != self.n_inputs or input_spikes.shape[2] < 1:
            raise ValueError("input_spikes must have shape [batch, n_inputs, time_steps]")
        if not torch.isfinite(input_spikes).all() or torch.any((input_spikes != 0) & (input_spikes != 1)):
            raise ValueError("input_spikes must contain only finite binary values")
        batch_size, _, time_steps = input_spikes.shape
        if count_window_steps is None:
            count_start, count_stop = 0, int(time_steps)
        else:
            if len(count_window_steps) != 2:
                raise ValueError("count_window_steps must contain [start, stop]")
            count_start, count_stop = (int(value) for value in count_window_steps)
            if not 0 <= count_start < count_stop <= int(time_steps):
                raise ValueError("count_window_steps must be within the input raster")
        hidden_membrane = input_spikes.new_zeros((batch_size, self.hidden_dim), dtype=torch.float32)
        hidden_spikes = None
        hidden_counts = input_spikes.new_zeros((batch_size, self.hidden_dim), dtype=torch.float32)
        for time_index in range(time_steps):
            hidden_current = F.linear(input_spikes[:, :, time_index].to(torch.float32), self.input_weight)
            if hidden_spikes is not None:
                recurrent = (self.hidden_inhibition_factor / self.hidden_dim) * (
                    hidden_spikes.sum(dim=1, keepdim=True) - hidden_spikes
                )
                hidden_current = hidden_current - recurrent
            hidden_membrane, hidden_spikes = self._lif_step(
                hidden_current, hidden_membrane, self.hidden_threshold
            )
            if count_start <= time_index < count_stop:
                hidden_counts += hidden_spikes
        return hidden_counts

    def forward(
        self,
        traces: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        learning_enabled: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Process [batch, input, time] traces and optionally update associative weights."""
        if traces.ndim != 3 or traces.shape[1] != self.n_inputs or traces.shape[2] < 1:
            raise ValueError("traces must have shape [batch, n_inputs, time_steps]")
        if not torch.isfinite(traces).all():
            raise ValueError("traces contain non-finite values")
        if learning_enabled:
            if labels is None or labels.shape != (traces.shape[0],):
                raise ValueError("learning requires one contiguous class label per trace")
            labels = labels.to(device=traces.device, dtype=torch.long)
            if torch.any(labels < 0) or torch.any(labels >= self.n_outputs):
                raise ValueError("Associative labels must be in [0, n_outputs)")

        with torch.no_grad():
            batch_size, _, time_steps = traces.shape
            input_membrane = traces.new_zeros((batch_size, self.n_inputs), dtype=torch.float32)
            hidden_membrane = traces.new_zeros((batch_size, self.hidden_dim), dtype=torch.float32)
            output_membrane = traces.new_zeros((batch_size, self.n_outputs), dtype=torch.float32)
            hidden_spikes = None
            output_spikes = None
            input_counts = traces.new_zeros((batch_size, self.n_inputs), dtype=torch.float32)
            hidden_counts = traces.new_zeros((batch_size, self.hidden_dim), dtype=torch.float32)
            output_counts = traces.new_zeros((batch_size, self.n_outputs), dtype=torch.float32)

            for time_index in range(time_steps):
                current = -self.input_amplitude * traces[:, :, time_index].to(torch.float32)
                input_membrane, input_spikes = self._lif_step(
                    current, input_membrane, self.input_threshold
                )
                hidden_current = F.linear(input_spikes, self.input_weight)
                if hidden_spikes is not None:
                    recurrent = (self.hidden_inhibition_factor / self.hidden_dim) * (
                        hidden_spikes.sum(dim=1, keepdim=True) - hidden_spikes
                    )
                    hidden_current = hidden_current - recurrent
                hidden_membrane, hidden_spikes = self._lif_step(
                    hidden_current, hidden_membrane, self.hidden_threshold
                )
                output_current = F.linear(hidden_spikes, self.associative_weight)
                output_membrane, output_spikes = self._lif_step(
                    output_current, output_membrane, self.output_threshold
                )
                input_counts += input_spikes
                hidden_counts += hidden_spikes
                output_counts += output_spikes

            if learning_enabled:
                pre_rate = hidden_counts
                if self.normalize_pre_rate:
                    normalizer = pre_rate.sum(dim=1, keepdim=True).clamp_min(1.0)
                    pre_rate = pre_rate / normalizer
                post_activation = F.one_hot(labels, num_classes=self.n_outputs).to(pre_rate.dtype)
                update = post_activation.T @ pre_rate
                update -= self.associative_weight_decay * self.associative_weight
                self.associative_weight.add_(self.associative_learning_rate * update)

        return {
            "input_counts": input_counts,
            "hidden_counts": hidden_counts,
            "output_counts": output_counts,
        }

    def _lif_step(
        self,
        current: torch.Tensor,
        membrane: torch.Tensor,
        threshold: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        membrane = self.decay_neu * membrane + current
        if self.noise_level:
            membrane = membrane + torch.randn_like(membrane) * self.noise_level
        spikes = membrane.gt(threshold).to(membrane.dtype)
        membrane = (membrane * (1.0 - spikes)).clamp_min(0.0)
        return membrane, spikes
