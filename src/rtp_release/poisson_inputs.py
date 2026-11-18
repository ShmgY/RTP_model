"""On-demand fixed Poisson inputs for the formal RTP frontend.

The functions here reconstruct Poisson rasters from static rates and the
immutable S01 seed library.  They do not write rasters to disk: a dataset
experiment requests one chunk, passes it to the RTP frontend, and discards it
after the frontend output has been collected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .seed_library import (
    HC_SUBSETS,
    PoissonSeedLibrary,
    hc_poisson_rng,
    sensor_poisson_rng,
)


@dataclass(frozen=True)
class PoissonInputChunk:
    """Fixed Poisson rasters and their sample identities for one frontend chunk."""

    rasters: np.ndarray
    labels: np.ndarray
    sample_ids: np.ndarray


def generate_hc_trial_chunk(
    rates_hz: np.ndarray,
    labels: Sequence[int],
    sample_ids: Sequence[int],
    subset_ids: Sequence[int],
    trial_indices: Sequence[int],
    library: PoissonSeedLibrary,
    *,
    repetition_id: int,
    n_subnets: int,
    duration_ms: float,
    dt_ms: float,
    window_steps: tuple[int, int] | None = None,
) -> PoissonInputChunk:
    """Generate one row-addressed HC trial chunk with split-isolated streams.

    If ``window_steps`` is provided, draw the full ``duration_ms`` realization
    from each row/subnet stream and return only that half-open timestep range.
    """
    rates = _validate_rates(rates_hz, duration_ms, dt_ms)
    targets = np.asarray(labels, dtype=np.int64)
    identifiers = np.asarray(sample_ids, dtype=np.int64)
    subsets = np.asarray(subset_ids, dtype=np.int64)
    trials = np.asarray(trial_indices, dtype=np.int64)
    n_samples = rates.shape[0]
    if rates.ndim != 2 or any(array.shape != (n_samples,) for array in (targets, identifiers, subsets, trials)):
        raise ValueError("HC trial arrays must align with rates_hz rows")
    if np.any(targets < 0) or np.any(identifiers < 0) or np.unique(identifiers).size != n_samples:
        raise ValueError("HC labels and sample IDs must be non-negative; IDs must be unique")
    if not np.isin(subsets, tuple(HC_SUBSETS.values())).all() or np.any(trials < 0):
        raise ValueError("HC subset or trial index is invalid")
    n_subnets = _positive_int(n_subnets, "n_subnets")
    n_steps = _n_steps(duration_ms, dt_ms)
    start_step, stop_step = _validate_window_steps(window_steps, n_steps)
    output_steps = stop_step - start_step
    subset_names = {value: name for name, value in HC_SUBSETS.items()}
    rasters = np.zeros((n_samples, n_subnets, rates.shape[1], output_steps), dtype=np.uint8)
    for sample_index in range(n_samples):
        for subnet_index in range(n_subnets):
            rasters[sample_index, subnet_index] = _sample_raster(
                rates[sample_index],
                hc_poisson_rng(
                    library,
                    repetition_id=repetition_id,
                    subset=subset_names[int(subsets[sample_index])],
                    label_index=int(targets[sample_index]),
                    trial_index=int(trials[sample_index]),
                    subnet_index=subnet_index,
                ),
                duration_ms,
                dt_ms,
                window_steps=(start_step, stop_step),
            )
    return PoissonInputChunk(rasters=rasters, labels=targets, sample_ids=identifiers)


def generate_sensor_poisson_chunk(
    rates_hz: np.ndarray,
    labels: Sequence[int],
    raw_row_ids: Sequence[int],
    library: PoissonSeedLibrary,
    *,
    dataset: str,
    repetition_id: int,
    n_subnets: int,
    duration_ms: float,
    dt_ms: float,
    window_steps: tuple[int, int] | None = None,
) -> PoissonInputChunk:
    """Generate one five-subnet Poisson realization for each raw observation.

    The frontend receives the complete mapped raw-observation table for one
    repetition, independent of its later train/validation/test labels.  Its
    immutable raw-row identifier is the sample identity and the source of its
    unique, reusable Poisson key.  This function intentionally creates no
    additional trials for the same static observation.
    """
    rates = _validate_rates(rates_hz, duration_ms, dt_ms)
    if rates.ndim != 2:
        raise ValueError("rates_hz must have shape [sample, channel]")
    targets = np.asarray(labels, dtype=np.int64)
    source_ids = np.asarray(raw_row_ids, dtype=np.int64)
    if targets.ndim != 1 or targets.size != rates.shape[0]:
        raise ValueError("labels must align with rates_hz samples")
    if source_ids.ndim != 1 or source_ids.size != rates.shape[0]:
        raise ValueError("raw_row_ids must align with rates_hz samples")
    if np.any(source_ids < 0) or np.unique(source_ids).size != source_ids.size:
        raise ValueError("raw_row_ids must be non-negative and unique within one repetition")
    n_subnets = _positive_int(n_subnets, "n_subnets")
    n_samples, n_channels = rates.shape
    n_steps = _n_steps(duration_ms, dt_ms)
    start_step, stop_step = _validate_window_steps(window_steps, n_steps)
    output_steps = stop_step - start_step
    rasters = np.zeros((n_samples, n_subnets, n_channels, output_steps), dtype=np.uint8)
    for sample_index, raw_row_id in enumerate(source_ids):
        for subnet_index in range(n_subnets):
            rasters[sample_index, subnet_index] = _sample_raster(
                rates[sample_index],
                sensor_poisson_rng(
                    library,
                    dataset=dataset,
                    repetition_id=repetition_id,
                    raw_row_id=int(raw_row_id),
                    subnet_index=subnet_index,
                ),
                duration_ms,
                dt_ms,
                window_steps=(start_step, stop_step),
            )
    return PoissonInputChunk(rasters=rasters, labels=targets, sample_ids=source_ids)


def _sample_raster(
    rates_hz: np.ndarray,
    rng: np.random.Generator,
    duration_ms: float,
    dt_ms: float,
    *,
    window_steps: tuple[int, int] | None = None,
) -> np.ndarray:
    n_steps = _n_steps(duration_ms, dt_ms)
    probabilities = np.asarray(rates_hz, dtype=np.float64) * (dt_ms / 1000.0)
    raster = (rng.random((probabilities.size, n_steps)) < probabilities[:, None]).astype(np.uint8)
    start_step, stop_step = _validate_window_steps(window_steps, n_steps)
    return raster[:, start_step:stop_step]


def _validate_rates(rates_hz: np.ndarray, duration_ms: float, dt_ms: float) -> np.ndarray:
    _n_steps(duration_ms, dt_ms)
    rates = np.asarray(rates_hz, dtype=np.float64)
    if rates.size == 0 or not np.isfinite(rates).all() or np.any(rates < 0.0):
        raise ValueError("rates must be non-empty, finite, and non-negative")
    if np.any(rates * (dt_ms / 1000.0) > 1.0):
        raise ValueError("rate exceeds the Bernoulli-Poisson limit for the configured dt_ms")
    return rates


def _n_steps(duration_ms: float, dt_ms: float) -> int:
    if not np.isfinite(duration_ms) or not np.isfinite(dt_ms) or duration_ms <= 0.0 or dt_ms <= 0.0:
        raise ValueError("duration_ms and dt_ms must be positive finite values")
    n_steps = int(round(duration_ms / dt_ms))
    if not np.isclose(n_steps * dt_ms, duration_ms):
        raise ValueError("duration_ms must be an integer multiple of dt_ms")
    return n_steps


def _validate_window_steps(
    window_steps: tuple[int, int] | None, total_steps: int
) -> tuple[int, int]:
    if window_steps is None:
        return 0, total_steps
    if len(window_steps) != 2:
        raise ValueError("window_steps must contain [start_step, stop_step]")
    start_step, stop_step = (int(value) for value in window_steps)
    if (start_step, stop_step) != tuple(window_steps) or not 0 <= start_step < stop_step <= total_steps:
        raise ValueError("window_steps must be a valid half-open interval within the full raster")
    return start_step, stop_step


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) <= 0:
        raise ValueError("{0} must be a positive integer".format(name))
    return int(value)
