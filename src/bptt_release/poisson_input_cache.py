"""Validated reader for precomputed formal BPTT Poisson input caches."""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rtp_release.poisson_inputs import generate_hc_trial_chunk, generate_sensor_poisson_chunk
from rtp_release.readout_window import readout_step_bounds
from rtp_release.seed_library import load_seed_library


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"


@dataclass(frozen=True)
class BPTTPoissonInputCache:
    """One repetition's binary input rasters and seeded split metadata."""

    spikes: np.ndarray
    targets: np.ndarray
    split_ids: np.ndarray
    sample_ids: np.ndarray
    dataset_id: str
    repetition_id: int
    split_seed: int
    n_subnets: int
    n_input_channels: int
    dt_ms: float
    time_steps: int
    metadata: Mapping[str, Any]


def load_bptt_poisson_input_cache(path: str | Path) -> BPTTPoissonInputCache:
    """Read the cache format emitted by the formal BPTT preprocessing step."""
    with np.load(Path(path), allow_pickle=False) as archive:
        required = ("spikes", "targets", "split_ids", "sample_ids", "metadata_json")
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError("BPTT cache is missing: " + ", ".join(missing))
        metadata = json.loads(str(archive["metadata_json"].item()))
        cache = BPTTPoissonInputCache(
            spikes=np.asarray(archive["spikes"], dtype=np.uint8),
            targets=np.asarray(archive["targets"], dtype=np.int64),
            split_ids=np.asarray(archive["split_ids"], dtype=np.int8),
            sample_ids=np.asarray(archive["sample_ids"], dtype=np.int64),
            dataset_id=str(metadata["dataset_id"]),
            repetition_id=int(metadata["repetition_id"]),
            split_seed=int(metadata["split_seed"]),
            n_subnets=int(metadata["n_subnets"]),
            n_input_channels=int(metadata["n_input_channels"]),
            dt_ms=float(metadata["dt_ms"]),
            time_steps=int(metadata["time_steps"]),
            metadata=metadata,
        )
    _validate_cache(cache)
    return cache


def prepare_bptt_poisson_input_cache(
    dataset_config: Any,
    *,
    repetition_id: int,
    source_path: str | Path,
    output_path: str | Path,
    seed_library_path: str | Path = REPO_ROOT / "config" / "formal_poisson_seed_library.json",
) -> BPTTPoissonInputCache:
    """Build a deterministic BPTT cache from the same prepared source as RTP.

    Generate the same full-duration Poisson realization as RTP, then retain the
    configured RTP readout window (currently 500–1000 ms) for BPTT. HC retains
    its fixed per-class/split trial identity; sensor inputs use immutable raw IDs.
    """
    output = Path(output_path).resolve()
    source = Path(source_path).resolve()
    if not output.is_relative_to(RESULTS_ROOT.resolve()):
        raise ValueError("BPTT caches must be written under model_release/results/")
    if not source.is_relative_to(RESULTS_ROOT.resolve()):
        raise ValueError("Prepared BPTT source must be under model_release/results/")
    if not source.is_file():
        raise FileNotFoundError(source)
    repetition_id = int(repetition_id)
    library = load_seed_library(seed_library_path)
    split_seed = library.split_seed(repetition_id)
    dataset_id = str(_config_value(dataset_config, "DATASET_ID"))
    n_channels = int(_config_value(dataset_config, "N_INPUT_CHANNELS"))
    n_subnets = int(_config_value(dataset_config, "RTP_FRONTEND_CONFIG").n_subnets)
    rtp_config = _config_value(dataset_config, "RTP_FRONTEND_CONFIG")
    dt_ms = float(rtp_config.dt_ms)
    simulation_duration_ms = float(rtp_config.duration_ms)
    readout_window_ms = tuple(
        float(value) for value in _config_value(dataset_config, "BPTT_INPUT_WINDOW_MS")
    )
    time_steps = int(_config_value(dataset_config, "BPTT_INPUT_TIME_STEPS"))
    if min(n_channels, n_subnets, time_steps) < 1 or dt_ms <= 0:
        raise ValueError("BPTT dimensions and RTP dt_ms must be positive")

    with np.load(source, allow_pickle=False) as archive:
        required = ("rates_hz", "targets", "sample_ids", "split_ids")
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise ValueError("Prepared source is missing: " + ", ".join(missing))
        rates = np.asarray(archive["rates_hz"], dtype=np.float32)
        targets = np.asarray(archive["targets"], dtype=np.int64)
        sample_ids = np.asarray(archive["sample_ids"], dtype=np.int64)
        split_ids = np.asarray(archive["split_ids"], dtype=np.int8)
        if "trial_indices" in archive.files:
            trial_indices = np.asarray(archive["trial_indices"], dtype=np.int64)
        else:
            trial_indices = None
        if "subset_ids" in archive.files:
            subset_ids = np.asarray(archive["subset_ids"], dtype=np.int64)
        else:
            subset_ids = split_ids
        if "split_seed" in archive.files:
            source_split_seed = int(archive["split_seed"].item())
        elif "repetition_seed" in archive.files:
            source_split_seed = int(archive["repetition_seed"].item())
        else:
            raise ValueError("Prepared source must identify its split/repetition seed")
    if source_split_seed != split_seed:
        raise ValueError("Prepared source seed does not match the selected repetition")
    if (rates.ndim != 2 or rates.shape[1] != n_channels or targets.shape != (rates.shape[0],)
            or sample_ids.shape != targets.shape or split_ids.shape != targets.shape):
        raise ValueError("Prepared source arrays do not match configured input channels")
    if not np.isfinite(rates).all() or np.any(rates < 0) or not np.isin(split_ids, (0, 1, 2)).all():
        raise ValueError("Prepared source has invalid rates or split IDs")
    if any(not np.any(split_ids == split) for split in (0, 1, 2)):
        raise ValueError("Prepared source must contain train, validation, and test rows")
    if np.any(rates * (dt_ms / 1000.0) > 1.0):
        raise ValueError("Configured BPTT rates exceed the Bernoulli-Poisson limit")

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    window_start_step, window_stop_step = readout_step_bounds(
        duration_ms=simulation_duration_ms,
        dt_ms=dt_ms,
        window_ms=readout_window_ms,
        require_end_of_sample=True,
    )
    if window_stop_step - window_start_step != time_steps:
        raise ValueError(
            "BPTT time_steps must equal the selected RTP readout-window length "
            f"({window_stop_step - window_start_step})"
        )
    presentation_ms = time_steps * dt_ms
    metadata = {
        "schema": "bptt_poisson_input_cache_v2",
        "dataset_id": dataset_id,
        "repetition_id": repetition_id,
        "split_seed": int(split_seed),
        "n_subnets": n_subnets,
        "n_input_channels": n_channels,
        "dt_ms": dt_ms,
        "time_steps": time_steps,
        "presentation_ms": presentation_ms,
        "simulation_duration_ms": simulation_duration_ms,
        "readout_window_ms": list(readout_window_ms),
        "readout_window_steps": [window_start_step, window_stop_step],
        "source_path": str(source),
        "source_sha256": source_hash,
    }
    if output.is_file():
        cached = load_bptt_poisson_input_cache(output)
        expected = json.dumps(metadata, sort_keys=True)
        observed = json.dumps(dict(cached.metadata), sort_keys=True)
        if observed != expected:
            raise ValueError("Existing BPTT cache does not match the selected source and config: " + str(output))
        return cached

    if dataset_id == "hc_odor_dataset":
        if trial_indices is None:
            raise ValueError("HC prepared source must include trial_indices")
        chunk = generate_hc_trial_chunk(
            rates, targets, sample_ids, subset_ids, trial_indices, library,
            repetition_id=repetition_id, n_subnets=n_subnets,
            duration_ms=simulation_duration_ms, dt_ms=dt_ms,
            window_steps=(window_start_step, window_stop_step),
        )
    else:
        chunk = generate_sensor_poisson_chunk(
            rates, targets, sample_ids, library, dataset=dataset_id,
            repetition_id=repetition_id, n_subnets=n_subnets,
            duration_ms=simulation_duration_ms, dt_ms=dt_ms,
            window_steps=(window_start_step, window_stop_step),
        )
    spikes = chunk.rasters.reshape(rates.shape[0], n_subnets * n_channels, time_steps)
    cache = BPTTPoissonInputCache(
        spikes=spikes.astype(np.uint8, copy=False), targets=targets, split_ids=split_ids,
        sample_ids=sample_ids, dataset_id=dataset_id, repetition_id=repetition_id,
        split_seed=int(split_seed), n_subnets=n_subnets, n_input_channels=n_channels,
        dt_ms=dt_ms, time_steps=time_steps, metadata=metadata,
    )
    _validate_cache(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(
            temporary, spikes=cache.spikes, targets=cache.targets, split_ids=cache.split_ids,
            sample_ids=cache.sample_ids,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return cache


def _validate_cache(cache: BPTTPoissonInputCache) -> None:
    n_samples = cache.spikes.shape[0] if cache.spikes.ndim == 3 else -1
    expected_channels = cache.n_subnets * cache.n_input_channels
    if n_samples < 1 or cache.spikes.shape[1:] != (expected_channels, cache.time_steps):
        raise ValueError("BPTT spikes must have shape [samples, subnets*channels, time_steps]")
    if cache.targets.shape != (n_samples,):
        raise ValueError("BPTT targets must have one label per sample")
    if cache.split_ids.shape != (n_samples,) or not np.isin(cache.split_ids, (0, 1, 2)).all():
        raise ValueError("BPTT split_ids must align with samples and use 0, 1, 2")
    if not np.isin(cache.spikes, (0, 1)).all():
        raise ValueError("BPTT spike rasters must be binary")
    if cache.sample_ids.shape != (n_samples,) or np.unique(cache.sample_ids).size != n_samples:
        raise ValueError("BPTT sample_ids must be unique and aligned with samples")
    if any(np.count_nonzero(cache.split_ids == split_id) == 0 for split_id in (0, 1, 2)):
        raise ValueError("BPTT cache must contain train, validation, and test samples")
    if cache.repetition_id < 1 or cache.n_subnets < 1 or cache.n_input_channels < 1 or cache.time_steps < 1:
        raise ValueError("BPTT cache metadata contains invalid dimensions or repetition")


def _config_value(config: Any, key: str) -> Any:
    if isinstance(config, Mapping) and key in config:
        return config[key]
    dataset = getattr(config, "dataset", None)
    if isinstance(dataset, Mapping) and key in dataset:
        return dataset[key]
    if hasattr(config, key):
        return getattr(config, key)
    raise KeyError("BPTT dataset config is missing " + key)
