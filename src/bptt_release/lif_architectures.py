"""Config-derived GPU LIF-SNNs for the formal architecture comparison.

The two BPTT baselines consume the same subnet-replicated Poisson input as the
RTP frontend.  They contain LIF RDA-equivalent, CD-equivalent, and output
layers.  The topology-matched baseline keeps the RTP pair/delay-bank edge
layout but replaces every delay with an independent, trainable weight.  The
dense baseline keeps those layer widths and uses dense adjacent-layer
trainable weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn



TOPOLOGY_MATCHED = "topology_matched"
DENSE = "dense"
_ARCHITECTURES = {TOPOLOGY_MATCHED, DENSE}
FORMAL_SPARSE_INIT = "formal_global_vector_xavier"
TOPOLOGY_LOCAL_SPARSE_INIT = "topology_matched_rda_cd_local_fanin_fanout"
_OUTPUT_COUNT_NAMES = ("N_ODOR_CLASSES", "N_GAS_CLASSES", "N_GAS_CONDITION_CLASSES")


def _logit_scalar(value: float) -> float:
    epsilon = 1.0e-6
    clipped = min(max(float(value), epsilon), 1.0 - epsilon)
    return math.log(clipped / (1.0 - clipped))


@dataclass(frozen=True)
class BPTTArchitectureSpec:
    """One dataset's layer widths, BPTT dynamics, and comparison topology."""

    dataset_id: str
    architecture: str
    n_input_channels: int
    n_subnets: int
    n_inputs: int
    n_rda: int
    n_cd: int
    n_outputs: int
    dt_ms: float
    presentation_ms: float
    tau_mem_ms: float
    initial_decay: float
    hidden_to_output_dropout: float
    threshold: float
    surrogate_lens: float
    surrogate_gamma: float
    surrogate_scale: float
    surrogate_height: float
    cd_sources: tuple[int, ...] = ()
    cd_targets: tuple[int, ...] = ()

    @property
    def time_steps(self) -> int:
        return int(round(self.presentation_ms / self.dt_ms))

    @property
    def parameter_counts(self) -> dict[str, int]:
        """Trainable scalar counts for this exact architecture (no biases)."""
        if self.architecture == TOPOLOGY_MATCHED:
            return {
                "input_to_rda_weight": self.n_inputs,
                "rda_to_cd_weight": len(self.cd_sources),
                "cd_to_output_weight": self.n_cd * self.n_outputs,
                "rda_decay": 1,
                "cd_decay": 1,
                "output_decay": 1,
            }
        return {
            "input_to_rda_weight": self.n_inputs * self.n_rda,
            "rda_to_cd_weight": self.n_rda * self.n_cd,
            "cd_to_output_weight": self.n_cd * self.n_outputs,
            "rda_decay": 1,
            "cd_decay": 1,
            "output_decay": 1,
        }


def _gaussian(value: torch.Tensor, *, mean: float, sigma: float) -> torch.Tensor:
    coefficient = 1.0 / (math.sqrt(2.0 * math.pi) * float(sigma))
    return torch.exp(-((value - float(mean)) ** 2) / (2.0 * float(sigma) ** 2)) * coefficient


class _SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor, lens: float, gamma: float, scale: float, height: float) -> torch.Tensor:
        ctx.save_for_backward(value)
        ctx.lens = float(lens)
        ctx.gamma = float(gamma)
        ctx.scale = float(scale)
        ctx.height = float(height)
        return value.gt(0).to(value.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        (value,) = ctx.saved_tensors
        lens = ctx.lens
        gradient = (
            _gaussian(value, mean=0.0, sigma=lens) * (1.0 + ctx.height)
            - _gaussian(value, mean=lens, sigma=ctx.scale * lens) * ctx.height
            - _gaussian(value, mean=-lens, sigma=ctx.scale * lens) * ctx.height
        )
        return grad_output * gradient.to(grad_output.dtype) * ctx.gamma, None, None, None, None


class _SparseLinear(nn.Module):
    """One independent trainable weight per explicit sparse directed edge."""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        sources: tuple[int, ...],
        targets: tuple[int, ...],
        *,
        init_fan_in: float | None = None,
        init_fan_out: float | None = None,
    ) -> None:
        super().__init__()
        if len(sources) != len(targets) or not sources:
            raise ValueError("Sparse connection sources and targets must be non-empty and aligned")
        self.n_inputs = int(n_inputs)
        self.n_outputs = int(n_outputs)
        self.register_buffer("sources", torch.tensor(sources, dtype=torch.long))
        self.register_buffer("targets", torch.tensor(targets, dtype=torch.long))
        # Group edges by destination once so the forward pass can use a
        # capture-friendly segmented reduction instead of index_add. Keep
        # these derived buffers out of checkpoints: they are reconstructed
        # from the architecture's fixed edge list when the model is built.
        edge_order = sorted(range(len(targets)), key=targets.__getitem__)
        target_lengths = [0] * self.n_outputs
        for target in targets:
            target_lengths[target] += 1
        target_offsets = [0]
        for length in target_lengths:
            target_offsets.append(target_offsets[-1] + length)
        source_order = sorted(range(len(sources)), key=sources.__getitem__)
        source_lengths = [0] * self.n_inputs
        for source in sources:
            source_lengths[source] += 1
        source_offsets = [0]
        for length in source_lengths:
            source_offsets.append(source_offsets[-1] + length)
        self.register_buffer("_target_edge_order", torch.tensor(edge_order, dtype=torch.long), persistent=False)
        self.register_buffer("_target_offsets", torch.tensor(target_offsets, dtype=torch.long), persistent=False)
        self.register_buffer("_source_edge_order", torch.tensor(source_order, dtype=torch.long), persistent=False)
        self.register_buffer("_source_offsets", torch.tensor(source_offsets, dtype=torch.long), persistent=False)
        self.weight = nn.Parameter(torch.empty(len(sources), dtype=torch.float32))
        if (init_fan_in is None) != (init_fan_out is None):
            raise ValueError("init_fan_in and init_fan_out must be provided together")
        if init_fan_in is None:
            # Preserve the initialization used by the formal checkpoints.
            nn.init.xavier_uniform_(self.weight.unsqueeze(0))
        else:
            fan_in = float(init_fan_in)
            fan_out = float(init_fan_out)
            if fan_in <= 0.0 or fan_out <= 0.0:
                raise ValueError("Sparse local fan-in and fan-out must be positive")
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 2 or values.shape[1] != self.n_inputs:
            raise ValueError("Sparse layer input has an incompatible shape")
        return _SparseLinearFunction.apply(
            values,
            self.weight,
            self.sources,
            self.targets,
            self._target_edge_order,
            self._target_offsets,
            self._source_edge_order,
            self._source_offsets,
        )


class _SparseLinearFunction(torch.autograd.Function):
    """Sparse linear operation with explicit segmented forward/backward sums."""

    @staticmethod
    def forward(ctx, values, weights, sources, targets, target_order, target_offsets, source_order, source_offsets):
        ctx.save_for_backward(values, weights, sources, targets, target_order, target_offsets, source_order, source_offsets)
        contributions = values.index_select(1, sources) * weights
        grouped = contributions.index_select(1, target_order)
        return torch.segment_reduce(
            grouped.transpose(0, 1), reduce="sum", offsets=target_offsets, axis=0
        ).transpose(0, 1)

    @staticmethod
    def backward(ctx, grad_output):
        values, weights, sources, targets, target_order, target_offsets, source_order, source_offsets = ctx.saved_tensors
        grad_values = None
        if ctx.needs_input_grad[0]:
            edge_gradients = grad_output.index_select(1, targets) * weights
            grouped = edge_gradients.index_select(1, source_order)
            grad_values = torch.segment_reduce(
                grouped.transpose(0, 1), reduce="sum", offsets=source_offsets, axis=0
            ).transpose(0, 1)
        grad_weights = None
        if ctx.needs_input_grad[1]:
            grad_weights = (
                values.index_select(1, sources) * grad_output.index_select(1, targets)
            ).sum(dim=0)
        return grad_values, grad_weights, None, None, None, None, None, None


class LIFBPTTClassifier(nn.Module):
    """One config-derived end-to-end LIF classifier for a BPTT comparator."""

    def __init__(self, spec: BPTTArchitectureSpec, *, sparse_init_mode: str = FORMAL_SPARSE_INIT) -> None:
        super().__init__()
        self.spec = spec
        sparse_init_mode = str(sparse_init_mode)
        if sparse_init_mode not in {FORMAL_SPARSE_INIT, TOPOLOGY_LOCAL_SPARSE_INIT}:
            raise ValueError("Unsupported sparse initialization mode: " + sparse_init_mode)
        self.sparse_init_mode = sparse_init_mode
        if spec.architecture == TOPOLOGY_MATCHED:
            self.input_to_rda = _SparseLinear(spec.n_inputs, spec.n_rda, tuple(range(spec.n_inputs)), tuple(range(spec.n_rda)))
            rda_cd_init = {}
            if sparse_init_mode == TOPOLOGY_LOCAL_SPARSE_INIT:
                # Each CD receives two edges from every subnet.  The source
                # fan-out below is the mean over input channels; this is the
                # sparse analogue of Linear.reset_parameters(), rather than
                # treating the entire edge vector as one [1, E] matrix.
                rda_cd_init = {
                    "init_fan_in": 2.0 * float(spec.n_subnets),
                    "init_fan_out": 2.0 * float(spec.n_cd) / float(spec.n_input_channels),
                }
            self.rda_to_cd = _SparseLinear(spec.n_rda, spec.n_cd, spec.cd_sources, spec.cd_targets, **rda_cd_init)
            self.cd_to_output = nn.Linear(spec.n_cd, spec.n_outputs, bias=False)
        else:
            self.input_to_rda = nn.Linear(spec.n_inputs, spec.n_rda, bias=False)
            self.rda_to_cd = nn.Linear(spec.n_rda, spec.n_cd, bias=False)
            self.cd_to_output = nn.Linear(spec.n_cd, spec.n_outputs, bias=False)
        for module in (self.input_to_rda, self.rda_to_cd, self.cd_to_output):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

        raw_decay = _logit_scalar(spec.initial_decay)
        self.hidden_to_output_dropout = float(spec.hidden_to_output_dropout)
        self.raw_decay_rda = nn.Parameter(torch.tensor(raw_decay, dtype=torch.float32))
        self.raw_decay_cd = nn.Parameter(torch.tensor(raw_decay, dtype=torch.float32))
        self.raw_decay_output = nn.Parameter(torch.tensor(raw_decay, dtype=torch.float32))
        self.register_buffer("rda_threshold", torch.full((spec.n_rda,), spec.threshold, dtype=torch.float32))
        self.register_buffer("cd_threshold", torch.full((spec.n_cd,), spec.threshold, dtype=torch.float32))
        self.register_buffer("output_threshold", torch.full((spec.n_outputs,), spec.threshold, dtype=torch.float32))

    def forward(
        self, input_spikes: torch.Tensor, dropout_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run a native-resolution BPTT forward pass.

        ``input_spikes`` is ``[batch, n_subnets * n_channels, time_step]``.
        The output is classifier spike counts.
        """
        output_counts, _, _ = self._forward_counts(
            input_spikes, collect_hidden=False, dropout_mask=dropout_mask,
        )
        return output_counts

    def forward_with_hidden_counts(self, input_spikes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return classifier counts and the CD hidden-layer counts."""
        output_counts, _, cd_counts = self._forward_counts(input_spikes, collect_hidden=True)
        assert cd_counts is not None
        return output_counts, cd_counts

    def forward_with_layer_counts(
        self, input_spikes: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return classifier counts and per-neuron RDA/CD hidden spike counts."""
        output_counts, rda_counts, cd_counts = self._forward_counts(input_spikes, collect_hidden=True)
        assert rda_counts is not None and cd_counts is not None
        return output_counts, {"rda": rda_counts, "cd": cd_counts}

    @torch.inference_mode()
    def forward_with_cd_events(
        self, input_spikes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return CD counts and their exact sparse time-resolved event raster."""
        if input_spikes.ndim != 3 or input_spikes.shape[1] != self.spec.n_inputs:
            raise ValueError("input_spikes must have shape [batch, n_inputs, time_step]")
        if input_spikes.shape[2] != self.spec.time_steps:
            raise ValueError("input_spikes time axis does not match the dataset BPTT presentation")
        spikes = input_spikes.to(dtype=torch.float32)
        batch_size = int(spikes.shape[0])
        rda_v = spikes.new_zeros((batch_size, self.spec.n_rda))
        cd_v = spikes.new_zeros((batch_size, self.spec.n_cd))
        output_v = spikes.new_zeros((batch_size, self.spec.n_outputs))
        output_counts = spikes.new_zeros((batch_size, self.spec.n_outputs))
        cd_counts = spikes.new_zeros((batch_size, self.spec.n_cd))
        sample_parts, feature_parts, time_parts = [], [], []
        for time_index in range(self.spec.time_steps):
            rda_v, rda_spikes = self._lif_step(
                rda_v, self.input_to_rda(spikes[:, :, time_index]),
                self.rda_threshold, self.raw_decay_rda,
            )
            cd_v, cd_spikes = self._lif_step(
                cd_v, self.rda_to_cd(rda_spikes), self.cd_threshold, self.raw_decay_cd,
            )
            cd_counts += cd_spikes
            output_v, output_spikes = self._lif_step(
                output_v, self.cd_to_output(cd_spikes), self.output_threshold,
                self.raw_decay_output,
            )
            output_counts += output_spikes
            active = cd_spikes.nonzero(as_tuple=False)
            if active.numel():
                sample_parts.append(active[:, 0].cpu())
                feature_parts.append(active[:, 1].cpu())
                time_parts.append(torch.full((active.shape[0],), time_index, dtype=torch.int64))
        if sample_parts:
            samples = torch.cat(sample_parts).numpy().astype(np.int32, copy=False)
            features = torch.cat(feature_parts).numpy().astype(np.uint32, copy=False)
            times = torch.cat(time_parts).numpy().astype(np.uint32, copy=False)
            order = np.lexsort((features, times, samples))
            samples, features, times = samples[order], features[order], times[order]
        else:
            samples = np.empty(0, dtype=np.int32)
            features = np.empty(0, dtype=np.uint32)
            times = np.empty(0, dtype=np.uint32)
        return cd_counts, samples, features, times

    def _forward_counts(
        self, input_spikes: torch.Tensor, *, collect_hidden: bool,
        dropout_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if input_spikes.ndim != 3 or input_spikes.shape[1] != self.spec.n_inputs:
            raise ValueError("input_spikes must have shape [batch, n_inputs, time_step]")
        if input_spikes.shape[2] != self.spec.time_steps:
            raise ValueError("input_spikes time axis does not match the dataset BPTT presentation")
        spikes = input_spikes.to(dtype=torch.float32)
        batch_size = spikes.shape[0]
        rda_v = spikes.new_zeros((batch_size, self.spec.n_rda))
        cd_v = spikes.new_zeros((batch_size, self.spec.n_cd))
        output_v = spikes.new_zeros((batch_size, self.spec.n_outputs))
        output_counts = spikes.new_zeros((batch_size, self.spec.n_outputs))
        rda_counts = spikes.new_zeros((batch_size, self.spec.n_rda)) if collect_hidden else None
        cd_counts = spikes.new_zeros((batch_size, self.spec.n_cd)) if collect_hidden else None
        cd_output_mask = self._cd_output_dropout_mask(spikes, dropout_mask)

        for time_index in range(self.spec.time_steps):
            rda_v, rda_spikes = self._lif_step(rda_v, self.input_to_rda(spikes[:, :, time_index]), self.rda_threshold, self.raw_decay_rda)
            cd_v, cd_spikes = self._lif_step(cd_v, self.rda_to_cd(rda_spikes), self.cd_threshold, self.raw_decay_cd)
            if rda_counts is not None:
                rda_counts = rda_counts + rda_spikes
            if cd_counts is not None:
                cd_counts = cd_counts + cd_spikes
            output_input = cd_spikes if cd_output_mask is None else cd_spikes * cd_output_mask
            output_v, output_spikes = self._lif_step(output_v, self.cd_to_output(output_input), self.output_threshold, self.raw_decay_output)
            output_counts = output_counts + output_spikes
        return output_counts, rda_counts, cd_counts

    def _lif_step(
        self, membrane: torch.Tensor, current: torch.Tensor, threshold: torch.Tensor, raw_decay: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidate = torch.sigmoid(raw_decay).to(dtype=membrane.dtype) * membrane + current
        output = _SurrogateSpike.apply(
            candidate - threshold,
            self.spec.surrogate_lens,
            self.spec.surrogate_gamma,
            self.spec.surrogate_scale,
            self.spec.surrogate_height,
        )
        return (candidate * (1.0 - output)).clamp_min(0.0), output

    def _cd_output_dropout_mask(
        self, spikes: torch.Tensor, dropout_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not self.training or self.hidden_to_output_dropout == 0.0:
            return None
        expected_shape = (spikes.shape[0], self.spec.n_cd)
        if dropout_mask is None or tuple(dropout_mask.shape) != expected_shape:
            raise ValueError("Training with dropout requires a precomputed mask matching [batch, n_cd]")
        return dropout_mask.to(device=spikes.device, dtype=spikes.dtype)

def build_bptt_architecture_spec(
    dataset_config: Any,
    architecture: str,
    *,
    hidden_to_output_dropout: float | None = None,
) -> BPTTArchitectureSpec:
    """Derive a comparator architecture directly from a dataset config module."""
    architecture = str(architecture)
    if architecture not in _ARCHITECTURES:
        raise ValueError("architecture must be one of {0}".format(sorted(_ARCHITECTURES)))
    rtp = _config_value(dataset_config, "RTP_FRONTEND_CONFIG")
    n_channels = _positive_int(_config_value(dataset_config, "N_INPUT_CHANNELS"), "N_INPUT_CHANNELS")
    n_subnets = _positive_int(rtp.n_subnets, "RTP_FRONTEND_CONFIG.n_subnets")
    layout = _make_pair_delay_layout(n_channels, rtp)
    n_cd = len(layout)
    expected = _optional_config_value(dataset_config, "EXPECTED_CD_FEATURE_COUNT")
    if expected is not None and int(expected) != n_cd:
        raise ValueError("EXPECTED_CD_FEATURE_COUNT does not match the delay-bank feature layout")
    n_outputs = _output_count(dataset_config)
    sources, targets = _topology_matched_cd_edges(layout, n_channels, n_subnets)
    return BPTTArchitectureSpec(
        dataset_id=str(_optional_config_value(dataset_config, "DATASET_ID") or "unnamed_dataset"),
        architecture=architecture,
        n_input_channels=n_channels,
        n_subnets=n_subnets,
        n_inputs=n_channels * n_subnets,
        n_rda=n_channels * n_subnets,
        n_cd=n_cd,
        n_outputs=n_outputs,
        dt_ms=float(rtp.dt_ms),
        presentation_ms=float(_positive_int(
            _config_value(dataset_config, "BPTT_INPUT_TIME_STEPS"), "BPTT_INPUT_TIME_STEPS",
        )) * float(rtp.dt_ms),
        tau_mem_ms=float(_optional_config_value(dataset_config, "BPTT_LIF_TAU_MEM_MS") or 20.0),
        initial_decay=_initial_decay(dataset_config, rtp),
        hidden_to_output_dropout=_hidden_to_output_dropout(dataset_config) if hidden_to_output_dropout is None else _dropout_value(
            hidden_to_output_dropout, "hidden_to_output_dropout",
        ),
        threshold=float(_optional_config_value(dataset_config, "BPTT_LIF_THRESHOLD") or 1.0),
        surrogate_lens=float(_optional_config_value(dataset_config, "BPTT_SURROGATE_LENS") or 0.5),
        surrogate_gamma=float(_optional_config_value(dataset_config, "BPTT_SURROGATE_GAMMA") or 0.9),
        surrogate_scale=float(_optional_config_value(dataset_config, "BPTT_SURROGATE_SCALE") or 15.0),
        surrogate_height=float(_optional_config_value(dataset_config, "BPTT_SURROGATE_HEIGHT") or 0.15),
        cd_sources=sources if architecture == TOPOLOGY_MATCHED else (),
        cd_targets=targets if architecture == TOPOLOGY_MATCHED else (),
    )


def build_bptt_model(
    dataset_config: Any,
    architecture: str,
    *,
    device: str | torch.device | None = None,
    hidden_to_output_dropout: float | None = None,
    sparse_init_mode: str = FORMAL_SPARSE_INIT,
) -> LIFBPTTClassifier:
    """Build one CUDA-ready topology-matched or dense BPTT LIF-SNN."""
    model = LIFBPTTClassifier(
        build_bptt_architecture_spec(
            dataset_config,
            architecture,
            hidden_to_output_dropout=hidden_to_output_dropout,
        ),
        sparse_init_mode=sparse_init_mode,
    )
    return model.to(device) if device is not None else model


def _topology_matched_cd_edges(
    layout: tuple[tuple[int, int, float], ...], n_channels: int, n_subnets: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    sources: list[int] = []
    targets: list[int] = []
    for cd_index, (channel_a, channel_b, _delay_ms) in enumerate(layout):
        for subnet_index in range(n_subnets):
            base = subnet_index * n_channels
            sources.extend((base + channel_a, base + channel_b))
            targets.extend((cd_index, cd_index))
    return tuple(sources), tuple(targets)


def _make_pair_delay_layout(n_channels: int, rtp_config: Any) -> tuple[tuple[int, int, float], ...]:
    """Recreate the RTP delay-bank feature order without importing Brian2 code."""
    delays = np.arange(
        float(rtp_config.delay_min_ms),
        float(rtp_config.delay_max_ms) + 0.5 * float(rtp_config.delay_step_ms),
        float(rtp_config.delay_step_ms),
        dtype=np.float64,
    )
    layout = []
    for stride in rtp_config.pair_strides:
        stride = _positive_int(stride, "RTP_FRONTEND_CONFIG.pair_strides")
        if stride >= n_channels:
            raise ValueError("RTP_FRONTEND_CONFIG.pair_strides must be smaller than N_INPUT_CHANNELS")
        for first_channel in range(n_channels - stride):
            for delay_ms in delays:
                layout.append((first_channel, first_channel + stride, float(delay_ms)))
    if not layout:
        raise ValueError("RTP delay bank produced no CD features")
    return tuple(layout)


def _initial_decay(dataset_config: Any, rtp_config: Any) -> float:
    configured = _optional_config_value(dataset_config, "BPTT_LIF_INITIAL_DECAY")
    value = float(configured) if configured is not None else math.exp(
        -float(rtp_config.dt_ms) / float(_optional_config_value(dataset_config, "BPTT_LIF_TAU_MEM_MS") or 20.0),
    )
    if not 0.0 < value < 1.0:
        raise ValueError("BPTT_LIF_INITIAL_DECAY must lie strictly between zero and one")
    return value


def _hidden_to_output_dropout(dataset_config: Any) -> float:
    configured = _optional_config_value(dataset_config, "BPTT_HIDDEN_TO_OUTPUT_DROPOUT")
    return _dropout_value(0.30 if configured is None else configured, "BPTT_HIDDEN_TO_OUTPUT_DROPOUT")


def _dropout_value(value: Any, name: str) -> float:
    value = float(value)
    if not 0.0 <= value < 1.0:
        raise ValueError(name + " must lie in [0, 1)")
    return value


def _output_count(config: Any) -> int:
    for name in _OUTPUT_COUNT_NAMES:
        value = _optional_config_value(config, name)
        if value is not None:
            return _positive_int(value, name)
    raise ValueError("Dataset config must define one class-count constant: {0}".format(", ".join(_OUTPUT_COUNT_NAMES)))


def _config_value(config: Any, name: str) -> Any:
    value = _optional_config_value(config, name)
    if value is None:
        raise ValueError("Dataset config is missing " + name)
    return value


def _optional_config_value(config: Any, name: str) -> Any | None:
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def _positive_int(value: Any, name: str) -> int:
    integer = int(value)
    if integer != value or integer < 1:
        raise ValueError(name + " must be a positive integer")
    return integer
