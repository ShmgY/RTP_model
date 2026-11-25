"""Brian2 implementation of the formal Rate-to-Temporal-to-Population frontend.

This module implements only the RDA--reset--analog-hump-CD dynamics
specified in ``methods_en_draft.tex``.  Inputs are already sampled fixed
Poisson rasters; generation, dataset partitioning, readout learning, and
process variation deliberately belong to separate formal steps.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RTPFrontendConfig:
    """Numerical parameters for the one formal RTP frontend mechanism."""

    dt_ms: float
    duration_ms: float
    n_subnets: int
    pair_strides: tuple[int, ...]
    delay_min_ms: float
    delay_max_ms: float
    delay_step_ms: float
    rda_tau_ms: float
    rda_threshold_v: float
    input_accumulator_increment: float
    reset_depth_scale_v: float
    reset_depth_epsilon: float
    capacitance_fF: float
    reset_tau_ms: float
    reset_bias_pA: float
    reset_threshold_v: float
    rda_to_reset_pA: float
    cd_branch_tau_ms: float
    cd_smooth_tau_ms: float
    cd_branch_input_pA: float
    cd_branch_conductance_pA_per_v: float
    cd_activation_scale_v: float
    cd_activation_threshold: float
    cd_activation_exponent: float
    cd_activation_max: float
    cd_overlap_gain_pA: float
    cd_overlap_max_pA: float
    cd_soma_conductance_pA_per_v: float
    cd_threshold_v: float
    cd_refractory_ms: float = 0.0


@dataclass(frozen=True)
class CDEvents:
    """One sample's sparse CD events in local feature/time coordinates."""

    feature_indices: np.ndarray
    time_steps: np.ndarray


@dataclass(frozen=True)
class RTPFrontendResult:
    """The RTP frontend outputs plus in-memory spike summaries for one chunk."""

    cd_counts: np.ndarray
    cd_events: tuple[CDEvents, ...]
    rda_events: tuple[CDEvents, ...]
    feature_layout: tuple[tuple[int, int, float], ...]
    rda_spike_counts: np.ndarray
    reset_spike_counts: np.ndarray
    reset_events: tuple[CDEvents, ...] | None = None


def pack_spike_events(events: tuple[CDEvents, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack sample-local sparse spike events for durable NPZ storage."""
    offsets = np.zeros(len(events) + 1, dtype=np.int64)
    for sample_index, event in enumerate(events):
        offsets[sample_index + 1] = offsets[sample_index] + event.feature_indices.size
    if offsets[-1] == 0:
        return offsets, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    feature_indices = np.concatenate([event.feature_indices for event in events]).astype(np.int32, copy=False)
    time_steps = np.concatenate([event.time_steps for event in events]).astype(np.int32, copy=False)
    return offsets, feature_indices, time_steps


def pack_cd_events(events: tuple[CDEvents, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible name for packing sparse CD events."""
    return pack_spike_events(events)


def make_pair_delay_layout(
    n_channels: int, config: RTPFrontendConfig
) -> tuple[tuple[int, int, float], ...]:
    """Create the prescribed channel-pair and signed-delay feature layout."""
    _validate_config(config)
    if n_channels < 2:
        raise ValueError("RTP frontend requires at least two input channels")
    delays = np.arange(
        config.delay_min_ms,
        config.delay_max_ms + 0.5 * config.delay_step_ms,
        config.delay_step_ms,
        dtype=np.float64,
    )
    layout = []
    for stride in config.pair_strides:
        if not 0 < stride < n_channels:
            raise ValueError("Each pair stride must be in [1, n_channels - 1]")
        for first_channel in range(n_channels - stride):
            for delay_ms in delays:
                layout.append((first_channel, first_channel + stride, float(delay_ms)))
    if not layout:
        raise ValueError("Pair strides and delay bank produced no CD features")
    return tuple(layout)


def simulate_rtp_frontend(
    poisson_rasters: np.ndarray,
    config: RTPFrontendConfig,
    *,
    cpp_build_directory: str | Path,
    local_mismatch: dict[str, np.ndarray] | None = None,
    record_reset_events: bool = False,
    progress_callback=None,
) -> RTPFrontendResult:
    """Simulate one independent sample chunk using the formal RTP dynamics.

    ``poisson_rasters`` has shape ``[sample, subnet, channel, time_step]``.
    Every sample is simulated with its own RDA-reset and CD states, so no
    state crosses sample boundaries.
    The C++ standalone build directory must be unique to this invocation.
    """
    from brian2 import (
        Network,
        NeuronGroup,
        SpikeGeneratorGroup,
        SpikeMonitor,
        Synapses,
        amp,
        defaultclock,
        farad,
        get_device,
        ms,
        pA,
        prefs,
        second,
        set_device,
        start_scope,
        volt,
    )

    _validate_config(config)
    rasters = _validate_rasters(poisson_rasters, config)
    n_samples, n_subnets, n_channels, n_steps = rasters.shape
    layout = make_pair_delay_layout(n_channels, config)
    n_features = len(layout)
    n_rda_per_sample = n_subnets * n_channels
    n_rda = n_samples * n_rda_per_sample
    n_cd = n_samples * n_features
    build_directory = Path(cpp_build_directory)
    if build_directory.exists():
        raise FileExistsError("cpp_build_directory must not already exist: {0}".format(build_directory))

    input_indices, input_steps = _raster_events(rasters)
    prefs.codegen.loop_invariant_optimisations = False
    prefs.devices.cpp_standalone.extra_make_args_unix = ["-j1"]
    set_device("cpp_standalone", directory=str(build_directory), build_on_run=True)
    start_scope()
    defaultclock.dt = config.dt_ms * ms
    input_group = SpikeGeneratorGroup(
        n_rda, input_indices, input_steps.astype(np.float64) * config.dt_ms * ms
    )
    rda = NeuronGroup(
        n_rda,
        """
        dV/dt = -gate * V / tau_rda : volt
        tau_rda : second (constant)
        H : 1
        gate : 1
        v_th : volt (constant)
        """,
        threshold="gate > 0.5 and V > v_th",
        reset="gate = 0",
        method="euler",
    )
    rda.V = 0 * volt
    rda.H = 0.0
    rda.gate = 0.0
    rda.tau_rda = config.rda_tau_ms * ms
    if local_mismatch is None:
        rda.v_th = config.rda_threshold_v * volt
    else:
        rda.v_th = np.tile(local_mismatch["rda_threshold_v"], n_samples) * volt

    reset = NeuronGroup(
        n_samples,
        """
        dV/dt = (I_syn + I_bias) / Cmem : volt
        dI_syn/dt = -I_syn / tau_reset : amp
        Cmem : farad (constant)
        tau_reset : second (constant)
        I_bias : amp (constant)
        v_th : volt (constant)
        """,
        threshold="V > v_th",
        reset="V = 0*volt",
        method="euler",
    )
    reset.V = 0 * volt
    reset.I_syn = 0 * amp
    reset.Cmem = config.capacitance_fF * 1.0e-15 * farad
    reset.tau_reset = config.reset_tau_ms * ms
    reset.I_bias = config.reset_bias_pA * pA
    reset.v_th = config.reset_threshold_v * volt

    input_to_rda = Synapses(
        input_group, rda, model="w : 1 (constant)", on_pre="H_post += w"
    )
    input_to_rda.connect(j="i")
    if local_mismatch is None:
        input_to_rda.w = config.input_accumulator_increment
    else:
        input_to_rda.w = np.tile(local_mismatch["input_accumulator_increment"], n_samples)
    rda_to_reset = Synapses(
        rda, reset, model="w : amp (constant)", on_pre="I_syn_post += w"
    )
    rda_indices = np.arange(n_rda, dtype=np.int32)
    rda_to_reset.connect(
        i=rda_indices,
        j=(rda_indices // n_rda_per_sample).astype(np.int32),
    )
    rda_to_reset.w = config.rda_to_reset_pA * pA
    reset_to_rda = Synapses(
        reset,
        rda,
        on_pre={
            "capture_reset_voltage": "V_post = -reset_depth_scale / (H_post + reset_depth_epsilon)",
            "clear_accumulator": "H_post = 0",
            "open_input_gate": "gate_post = 1",
        },
        namespace={
            # These are global scalar constants, not per-synapse variables.
            # Keeping reset_depth_scale in the synapse model makes Brian2
            # conservatively warn that the target assignment can depend on
            # synapse iteration order, even though each RDA target is unique.
            "reset_depth_scale": config.reset_depth_scale_v * volt,
            "reset_depth_epsilon": config.reset_depth_epsilon,
        },
    )
    # Preserve the intended sequence explicitly: calculate V from the old H,
    # then clear H, then reopen the gate. Separate pathways avoid Brian2's
    # ambiguity warning for multiple dependent writes in one abstract block.
    reset_to_rda.capture_reset_voltage.order = -3
    reset_to_rda.clear_accumulator.order = -2
    reset_to_rda.open_input_gate.order = -1
    reset_to_rda.connect(
        i=np.repeat(np.arange(n_samples, dtype=np.int32), n_rda_per_sample),
        j=rda_indices,
    )

    cd = NeuronGroup(
        n_cd,
        """
        dI_a/dt = -I_a / tau_branch : amp
        dI_b/dt = -I_b / tau_branch : amp
        dB_a/dt = (I_a - g_branch * B_a) / Cmem : volt
        dB_b/dt = (I_b - g_branch * B_b) / Cmem : volt
        dS_a/dt = (B_a - S_a) / tau_smooth : volt
        dS_b/dt = (B_b - S_b) / tau_smooth : volt
        G_a = clip(S_a / activation_scale - activation_threshold, 0, activation_max) ** activation_exponent : 1
        G_b = clip(S_b / activation_scale - activation_threshold, 0, activation_max) ** activation_exponent : 1
        I_overlap = overlap_max * tanh((overlap_gain / overlap_max) * (2 * G_a * G_b) / (G_a + G_b + overlap_epsilon)) : amp
        dV/dt = (I_overlap - g_soma * V) / Cmem : volt (unless refractory)
        Cmem : farad (constant)
        tau_branch : second (constant)
        tau_smooth : second (constant)
        activation_scale : volt (constant)
        activation_threshold : 1 (constant)
        overlap_gain : amp (constant)
        overlap_max : amp (constant)
        g_branch : siemens (constant)
        g_soma : siemens (constant)
        v_th : volt (constant)
        refractory_period : second (constant)
        """,
        threshold="V > v_th",
        reset="V = 0*volt",
        refractory="refractory_period",
        method="euler",
        namespace={
            "activation_max": config.cd_activation_max,
            "activation_exponent": config.cd_activation_exponent,
            "overlap_epsilon": 1.0e-12,
        },
    )
    cd.I_a = cd.I_b = 0 * amp
    cd.B_a = cd.B_b = cd.S_a = cd.S_b = cd.V = 0 * volt
    cd.Cmem = config.capacitance_fF * 1.0e-15 * farad
    cd.tau_branch = config.cd_branch_tau_ms * ms
    cd.tau_smooth = config.cd_smooth_tau_ms * ms
    cd.activation_scale = config.cd_activation_scale_v * volt
    cd.activation_threshold = config.cd_activation_threshold
    cd.overlap_gain = config.cd_overlap_gain_pA * pA
    cd.overlap_max = config.cd_overlap_max_pA * pA
    cd.g_branch = config.cd_branch_conductance_pA_per_v * pA / volt
    cd.g_soma = config.cd_soma_conductance_pA_per_v * pA / volt
    if local_mismatch is None:
        cd.v_th = config.cd_threshold_v * volt
    else:
        cd.v_th = np.tile(local_mismatch["cd_threshold_v"], n_samples) * volt
    cd.refractory_period = config.cd_refractory_ms * ms
    delay_a, delay_b = _connect_delay_bank(
        rda, cd, layout, n_samples, n_subnets, n_channels, config, local_mismatch
    )

    rda_monitor = SpikeMonitor(rda, record=True)
    reset_monitor = SpikeMonitor(reset, record=record_reset_events)
    cd_monitor = SpikeMonitor(cd, record=True)
    network = Network(
        input_group,
        rda,
        reset,
        input_to_rda,
        rda_to_reset,
        reset_to_rda,
        cd,
        delay_a,
        delay_b,
        rda_monitor,
        reset_monitor,
        cd_monitor,
    )
    if progress_callback is None:
        network.run(
            n_steps * config.dt_ms * ms,
            report="text",
            report_period=1.0 * second,
        )
    else:
        # cpp_standalone report callbacks are C++ snippets, not Python
        # callables. Let the generated executable write its completion fraction
        # to a small file and relay updates to the notebook from this process.
        progress_path = build_directory.parent / (build_directory.name + "_progress.txt")
        progress_code = (
            "{ std::ofstream progress_file(" + json.dumps(str(progress_path)) +
            ", std::ios::trunc); progress_file << completed << std::endl; }"
        )
        stop_polling = threading.Event()
        last_fraction = [None]

        def relay_progress() -> None:
            while not stop_polling.wait(0.25):
                try:
                    fraction = float(progress_path.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    continue
                if last_fraction[0] is None or fraction > last_fraction[0]:
                    last_fraction[0] = fraction
                    progress_callback(fraction)

        poller = threading.Thread(target=relay_progress, name="brian2-rtp-progress", daemon=True)
        poller.start()
        try:
            network.run(
                n_steps * config.dt_ms * ms,
                report=progress_code,
                report_period=1.0 * second,
            )
        finally:
            stop_polling.set()
            poller.join(timeout=2.0)
            try:
                fraction = float(progress_path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                fraction = None
            if fraction is not None and (last_fraction[0] is None or fraction > last_fraction[0]):
                progress_callback(fraction)

    counts, events = _collect_cd_output(
        np.asarray(cd_monitor.i, dtype=np.int64),
        np.asarray(cd_monitor.t / ms, dtype=np.float64),
        n_samples,
        n_features,
        config.dt_ms,
    )
    rda_counts, rda_events = _collect_cd_output(
        np.asarray(rda_monitor.i, dtype=np.int64),
        np.asarray(rda_monitor.t / ms, dtype=np.float64),
        n_samples,
        n_subnets * n_channels,
        config.dt_ms,
    )
    if record_reset_events:
        reset_counts, reset_events = _collect_cd_output(
            np.asarray(reset_monitor.i, dtype=np.int64),
            np.asarray(reset_monitor.t / ms, dtype=np.float64),
            n_samples,
            1,
            config.dt_ms,
        )
    else:
        reset_counts = np.asarray(reset_monitor.count, dtype=np.int64)
        reset_events = None
    result = RTPFrontendResult(
        cd_counts=counts,
        cd_events=events,
        rda_events=rda_events,
        feature_layout=layout,
        rda_spike_counts=rda_counts,
        reset_spike_counts=reset_counts,
        reset_events=reset_events,
    )
    # The formal runner commonly isolates a chunk in its own worker process,
    # while the DM pipeline simulates small and large variants in one process.
    # Reinitialize standalone state so a second independent network can run.
    get_device().reinit()
    return result


def _connect_delay_bank(rda, cd, layout, n_samples, n_subnets, n_channels, config, local_mismatch=None):
    from brian2 import Synapses, ms, pA

    pre_a, post_a, delays_a = [], [], []
    pre_b, post_b, delays_b = [], [], []
    for sample_index in range(n_samples):
        rda_base = sample_index * n_subnets * n_channels
        cd_base = sample_index * len(layout)
        for feature_index, (channel_a, channel_b, signed_delay_ms) in enumerate(layout):
            base_delay_ms = max(config.dt_ms, abs(signed_delay_ms))
            for subnet_index in range(n_subnets):
                rda_offset = rda_base + subnet_index * n_channels
                pre_a.append(rda_offset + channel_a)
                pre_b.append(rda_offset + channel_b)
                post_a.append(cd_base + feature_index)
                post_b.append(cd_base + feature_index)
                connection_index = feature_index * n_subnets + subnet_index
                if local_mismatch is not None and "cd_branch_a_delay_ms" in local_mismatch:
                    delays_a.append(float(local_mismatch["cd_branch_a_delay_ms"][connection_index]))
                    delays_b.append(float(local_mismatch["cd_branch_b_delay_ms"][connection_index]))
                else:
                    delays_a.append(base_delay_ms + max(signed_delay_ms, 0.0))
                    delays_b.append(base_delay_ms + max(-signed_delay_ms, 0.0))
    branch_a = Synapses(rda, cd, model="w : amp (constant)", on_pre="I_a_post += w")
    branch_a.connect(i=np.asarray(pre_a, dtype=np.int32), j=np.asarray(post_a, dtype=np.int32))
    branch_a.delay = np.asarray(delays_a, dtype=np.float64) * ms
    if local_mismatch is None:
        branch_a.w = config.cd_branch_input_pA * pA
    else:
        physical = np.asarray(local_mismatch["cd_branch_a_input_pA"], dtype=np.float64)
        branch_a.w = np.tile(physical, n_samples) * pA
    branch_b = Synapses(rda, cd, model="w : amp (constant)", on_pre="I_b_post += w")
    branch_b.connect(i=np.asarray(pre_b, dtype=np.int32), j=np.asarray(post_b, dtype=np.int32))
    branch_b.delay = np.asarray(delays_b, dtype=np.float64) * ms
    if local_mismatch is None:
        branch_b.w = config.cd_branch_input_pA * pA
    else:
        physical = np.asarray(local_mismatch["cd_branch_b_input_pA"], dtype=np.float64)
        branch_b.w = np.tile(physical, n_samples) * pA
    return branch_a, branch_b


def _raster_events(rasters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sample, subnet, channel, time_step = np.nonzero(rasters)
    if sample.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
    n_subnets, n_channels = rasters.shape[1:3]
    input_index = (sample * n_subnets + subnet) * n_channels + channel
    order = np.lexsort((input_index, time_step))
    return (
        np.asarray(input_index[order], dtype=np.int32),
        np.asarray(time_step[order], dtype=np.int64),
    )


def _collect_cd_output(
    monitor_indices: np.ndarray,
    monitor_times_ms: np.ndarray,
    n_samples: int,
    n_features: int,
    dt_ms: float,
) -> tuple[np.ndarray, tuple[CDEvents, ...]]:
    counts = np.zeros((n_samples, n_features), dtype=np.int32)
    feature_indices = monitor_indices % n_features
    sample_indices = monitor_indices // n_features
    np.add.at(counts, (sample_indices, feature_indices), 1)
    time_steps = np.rint(monitor_times_ms / dt_ms).astype(np.int64)
    events = []
    for sample_index in range(n_samples):
        select = sample_indices == sample_index
        events.append(
            CDEvents(
                feature_indices=np.asarray(feature_indices[select], dtype=np.int32),
                time_steps=np.asarray(time_steps[select], dtype=np.int64),
            )
        )
    return counts, tuple(events)


def _validate_rasters(rasters: np.ndarray, config: RTPFrontendConfig) -> np.ndarray:
    array = np.asarray(rasters)
    if array.ndim != 4:
        raise ValueError("poisson_rasters must have shape [sample, subnet, channel, time_step]")
    if array.shape[0] == 0 or array.shape[2] == 0:
        raise ValueError("poisson_rasters must contain samples and channels")
    if array.shape[1] != config.n_subnets:
        raise ValueError("poisson_rasters subnet axis does not match config.n_subnets")
    expected_steps = int(round(config.duration_ms / config.dt_ms))
    if array.shape[3] != expected_steps:
        raise ValueError("poisson_rasters time axis does not match duration_ms / dt_ms")
    if not np.isin(array, (0, 1)).all():
        raise ValueError("poisson_rasters must be binary")
    return np.asarray(array, dtype=np.uint8)


def _validate_config(config: RTPFrontendConfig) -> None:
    positive_fields = (
        "dt_ms", "duration_ms", "n_subnets", "delay_step_ms", "rda_tau_ms",
        "input_accumulator_increment", "reset_depth_scale_v", "reset_depth_epsilon",
        "capacitance_fF", "reset_tau_ms", "rda_to_reset_pA", "cd_branch_tau_ms",
        "cd_smooth_tau_ms", "cd_branch_input_pA", "cd_branch_conductance_pA_per_v",
        "cd_activation_scale_v", "cd_activation_exponent", "cd_activation_max",
        "cd_overlap_gain_pA", "cd_overlap_max_pA", "cd_soma_conductance_pA_per_v",
    )
    nonnegative_fields = ("cd_refractory_ms",)
    for field_name in positive_fields:
        if float(getattr(config, field_name)) <= 0.0:
            raise ValueError("{0} must be positive".format(field_name))
    for field_name in nonnegative_fields:
        if float(getattr(config, field_name)) < 0.0:
            raise ValueError("{0} must be non-negative".format(field_name))
    if config.delay_min_ms > config.delay_max_ms:
        raise ValueError("delay_min_ms must not exceed delay_max_ms")
    if config.rda_threshold_v >= 0.0:
        raise ValueError("rda_threshold_v must be negative for exponential recovery toward zero")
    if config.cd_activation_threshold < 0.0:
        raise ValueError("cd_activation_threshold must be non-negative")
    if not config.pair_strides:
        raise ValueError("pair_strides must not be empty")
