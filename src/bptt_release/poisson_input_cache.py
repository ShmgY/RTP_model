"""Validated reader for precomputed formal BPTT Poisson input caches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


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
