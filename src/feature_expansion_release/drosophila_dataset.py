"""Reader for the fixed Drosophila melanogaster olfactory release data."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "dataset" / "drosophila_melanogaster_olfactory"
RAW_DATA_PATH = DATASET_ROOT / "original" / "drosophila_melanogaster_olfactory_traces.npz"
SPLIT_PATH = DATASET_ROOT / "trial_splits.csv"
_SPLIT_NAMES = {"train": 0, "validation": 1, "test": 2}


@dataclass(frozen=True)
class DrosophilaOlfactoryDataset:
    traces: np.ndarray
    targets: np.ndarray
    odorant_ids: np.ndarray
    sample_ids: np.ndarray
    raw_row_ids: np.ndarray
    split_ids: np.ndarray
    class_odorant_ids: np.ndarray
    class_names: tuple[str, ...]
    metadata: dict[str, Any]


def load_drosophila_olfactory_dataset(
    data_path: str | Path = RAW_DATA_PATH,
    split_path: str | Path = SPLIT_PATH,
) -> DrosophilaOlfactoryDataset:
    """Load the 18-class SFR-excluded table with its fixed 270/90/90 split."""
    with np.load(Path(data_path), allow_pickle=False) as archive:
        required = ("traces", "odorant_ids", "metadata_json")
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise ValueError("Drosophila dataset archive is missing: " + ", ".join(missing))
        traces = np.asarray(archive["traces"], dtype=np.float32)
        raw_odorant_ids = np.asarray(archive["odorant_ids"], dtype=np.int64)
        metadata = json.loads(str(archive["metadata_json"].item()))

    if traces.ndim != 3 or traces.shape[0] != raw_odorant_ids.size:
        raise ValueError("Drosophila traces and odorant labels must have shape [sample, channel, time]")
    keep = raw_odorant_ids != int(metadata.get("exclude_odorant_id", 0))
    traces = traces[keep]
    odorant_ids = raw_odorant_ids[keep]
    sample_ids = np.arange(odorant_ids.size, dtype=np.int64)
    raw_row_ids = np.flatnonzero(keep).astype(np.int64)
    class_odorant_ids = np.unique(odorant_ids)
    targets = np.searchsorted(class_odorant_ids, odorant_ids).astype(np.int64)
    names_by_id = dict(zip(metadata["odorant_idx"], metadata["odorant_names"]))
    class_names = tuple(str(names_by_id[int(value)]) for value in class_odorant_ids)
    split_ids = _read_fixed_splits(Path(split_path), sample_ids, raw_row_ids, odorant_ids)

    if traces.shape[1:] != (5, 1000) or class_odorant_ids.size != 18:
        raise ValueError("Drosophila dataset dimensions do not match the formal release schema")
    if tuple(int(np.count_nonzero(split_ids == split)) for split in (0, 1, 2)) != (270, 90, 90):
        raise ValueError("Drosophila fixed split must contain 270/90/90 samples")
    for target in range(class_odorant_ids.size):
        if tuple(int(np.count_nonzero((targets == target) & (split_ids == split))) for split in (0, 1, 2)) != (15, 5, 5):
            raise ValueError("Each Drosophila odorant must have a 15/5/5 split")
    return DrosophilaOlfactoryDataset(
        traces=traces,
        targets=targets,
        odorant_ids=odorant_ids,
        sample_ids=sample_ids,
        raw_row_ids=raw_row_ids,
        split_ids=split_ids,
        class_odorant_ids=class_odorant_ids,
        class_names=class_names,
        metadata=metadata,
    )


def _read_fixed_splits(
    path: Path, sample_ids: np.ndarray, raw_row_ids: np.ndarray, odorant_ids: np.ndarray,
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != sample_ids.size:
        raise ValueError("Drosophila split table row count does not match filtered traces")
    split_ids = np.empty(sample_ids.size, dtype=np.int8)
    for row_index, row in enumerate(rows):
        if (
            int(row["sample_id"]) != int(sample_ids[row_index])
            or int(row["raw_row_id"]) != int(raw_row_ids[row_index])
            or int(row["odorant_id"]) != int(odorant_ids[row_index])
        ):
            raise ValueError("Drosophila split table does not match raw sample order or labels")
        split_name = row["split"]
        if split_name not in _SPLIT_NAMES or int(row["split_id"]) != _SPLIT_NAMES[split_name]:
            raise ValueError("Drosophila split table has an invalid split label")
        split_ids[row_index] = _SPLIT_NAMES[split_name]
    return split_ids
