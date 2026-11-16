"""Load and use the immutable formal RTP repetition seed library."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


SEED_LIBRARY_SCHEMA = "formal_poisson_seed_library_v1"
N_REPETITIONS = 5
HC_SUBSETS = {"train": 0, "validation": 1, "test": 2}
SENSOR_DATASETS = {"uci_gas_drift": 1, "uci_drift_concentration": 2}


@dataclass(frozen=True)
class PoissonSeedLibrary:
    """Five frozen repetition seeds used to derive all formal input streams."""

    master_seeds: tuple[int, ...]
    schema: str = SEED_LIBRARY_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SEED_LIBRARY_SCHEMA:
            raise ValueError("Unsupported seed-library schema")
        if len(self.master_seeds) != N_REPETITIONS or len(set(self.master_seeds)) != N_REPETITIONS:
            raise ValueError("The formal seed library must contain five distinct master seeds")
        for value in self.master_seeds:
            _uint32(value, "master seed")

    def master_seed(self, repetition_id: int) -> int:
        repetition = _one_based_index(repetition_id, "repetition_id", N_REPETITIONS)
        return self.master_seeds[repetition - 1]

    def split_seed(self, repetition_id: int) -> int:
        """Use the frozen repetition seed for its sensor-data split."""
        return self.master_seed(repetition_id)


def load_seed_library(path: str | Path) -> PoissonSeedLibrary:
    """Load the committed formal seed file without regenerating any seed."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return PoissonSeedLibrary(
        master_seeds=tuple(int(value) for value in payload["master_seeds"]),
        schema=str(payload["schema"]),
    )


def hc_poisson_rng(
    library: PoissonSeedLibrary,
    *,
    repetition_id: int,
    subset: str,
    label_index: int,
    trial_index: int,
    subnet_index: int,
) -> np.random.Generator:
    """Create an HC stream isolated by repetition, split, label, trial, subnet."""
    if subset not in HC_SUBSETS:
        raise ValueError("subset must be train, validation, or test")
    return _rng_from_key(
        library.master_seed(repetition_id),
        0,
        HC_SUBSETS[subset],
        _uint32(label_index, "label_index"),
        _uint32(trial_index, "trial_index"),
        _uint32(subnet_index, "subnet_index"),
    )


def sensor_poisson_rng(
    library: PoissonSeedLibrary,
    *,
    dataset: str,
    repetition_id: int,
    raw_row_id: int,
    subnet_index: int,
) -> np.random.Generator:
    """Create a sensor stream isolated by dataset, repetition, row, and subnet."""
    if dataset not in SENSOR_DATASETS:
        raise ValueError("Unsupported sensor dataset: " + str(dataset))
    return _rng_from_key(
        library.master_seed(repetition_id),
        SENSOR_DATASETS[dataset],
        _uint32(raw_row_id, "raw_row_id"),
        _uint32(subnet_index, "subnet_index"),
    )


def _rng_from_key(master_seed: int, *key: int) -> np.random.Generator:
    sequence = np.random.SeedSequence(entropy=master_seed, spawn_key=tuple(key))
    return np.random.Generator(np.random.PCG64(sequence))


def _one_based_index(value: int, name: str, upper: int) -> int:
    index = _positive_uint32(value, name)
    if index > upper:
        raise ValueError("{0} must be in [1, {1}]".format(name, upper))
    return index


def _positive_uint32(value: int, name: str) -> int:
    result = _uint32(value, name)
    if result == 0:
        raise ValueError(name + " must be positive")
    return result


def _uint32(value: int, name: str) -> int:
    if isinstance(value, bool) or int(value) != value:
        raise ValueError(name + " must be an integer")
    result = int(value)
    if not 0 <= result <= np.iinfo(np.uint32).max:
        raise ValueError(name + " must fit an unsigned 32-bit integer")
    return result
