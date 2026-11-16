"""Formal raw-data loading, repetition splits, and static-rate preprocessing."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .chemical_preprocessing import fit_hc_quantile_mapper, scale_hc_response_rates
from .seed_library import load_seed_library


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "dataset"
SEED_LIBRARY_PATH = REPO_ROOT / "config" / "formal_poisson_seed_library.json"
DATASET_REGISTRY_PATH = REPO_ROOT / "config" / "dataset_registry.json"
HC_TRIAL_TABLE_PATH = DATASET_ROOT / "hc_odor_dataset" / "trial_splits.csv"
RESULTS_ROOT = REPO_ROOT / "results"

DATASET_IDS = ("hc_odor_dataset", "uci_gas_drift", "uci_drift_concentration")
_SCHEMA = "formal_static_source_v1"
_HC_ODORANTS = (
    "isopentyl acetate", "a-humulene", "2-3-butanediol", "benzaldehyde",
    "methyl octanoate", "g-decalactone", "ethyl 3-hydroxybutyrate",
    "ethyl methanoate", "ethyl propionate", "p-cymene", "furfural", "nerol",
    "a-terpineol", "E2-hexenyl acetate", "ethyl octanoate", "phenethyl acetate",
    "pentanal", "g-hexalactone", "1-hexanol", "linalool oxide",
)
_HC_RECEPTORS = ("85f", "65a", "33b")
_SUBSET_IDS = {"train": 0, "validation": 1, "test": 2}


@dataclass(frozen=True)
class FormalStaticSource:
    """A repetition-specific static-rate table with immutable sample IDs."""

    rates_hz: np.ndarray
    targets: np.ndarray
    sample_ids: np.ndarray
    split_ids: np.ndarray
    dataset_id: str
    repetition_id: int
    repetition_seed: int
    metadata: dict[str, Any]


def load_dataset_registry(path: str | Path = DATASET_REGISTRY_PATH) -> dict[str, Any]:
    """Load the repository-local dataset paths and class/channel metadata."""
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = registry.get("datasets", {})
    if not set(DATASET_IDS).issubset(entries):
        raise ValueError("Dataset registry is missing one or more formal RTP datasets")
    for dataset_id, entry in entries.items():
        raw_dir = (REPO_ROOT / entry["raw_directory"]).resolve()
        if not raw_dir.is_relative_to(DATASET_ROOT.resolve()):
            raise ValueError("Raw dataset path must stay under the repository dataset directory")
        if not raw_dir.is_dir():
            raise FileNotFoundError("Raw dataset directory does not exist: " + str(raw_dir))
        if dataset_id not in DATASET_IDS:
            raw_file = (raw_dir / entry["raw_file"]).resolve()
            if not raw_file.is_relative_to(raw_dir) or not raw_file.is_file():
                raise FileNotFoundError("Registered raw dataset file does not exist: " + str(raw_file))
            split_file = (REPO_ROOT / entry["split_file"]).resolve()
            if not split_file.is_relative_to(DATASET_ROOT.resolve()) or not split_file.is_file():
                raise FileNotFoundError("Registered dataset split file does not exist: " + str(split_file))
            continue
        if dataset_id == "hc_odor_dataset":
            continue
        archive = raw_dir / entry["raw_archive"]
        if not archive.is_file():
            raise FileNotFoundError("Raw dataset archive does not exist: " + str(archive))
    return entries


def prepare_formal_dataset_source(
    dataset_id: str,
    *,
    repetition_id: int,
    output_path: str | Path,
    seed_library_path: str | Path = SEED_LIBRARY_PATH,
) -> Path:
    """Create one formal HC or sensor source archive for an RTP repetition."""
    if dataset_id not in DATASET_IDS:
        raise ValueError("Unsupported formal RTP dataset: " + str(dataset_id))
    repetition_id = _repetition_id(repetition_id)
    output_path = _result_path(output_path)
    if dataset_id == "hc_odor_dataset":
        return _prepare_hc_trial_source(repetition_id, output_path, seed_library_path)
    prepare_formal_static_source(
        dataset_id,
        repetition_id=repetition_id,
        output_path=output_path,
        seed_library_path=seed_library_path,
    )
    return Path(output_path)


def prepare_formal_static_source(
    dataset_id: str,
    *,
    repetition_id: int,
    output_path: str | Path,
    seed_library_path: str | Path = SEED_LIBRARY_PATH,
) -> FormalStaticSource:
    """Split sensor observations by the formal seed and fit on train rows only."""
    if dataset_id not in ("uci_gas_drift", "uci_drift_concentration"):
        raise ValueError("Static sensor preprocessing does not support: " + str(dataset_id))
    repetition_id = _repetition_id(repetition_id)
    library = load_seed_library(seed_library_path)
    split_seed = int(library.split_seed(repetition_id))
    output = _result_path(output_path)
    expected = {
        "schema": _SCHEMA,
        "dataset_id": dataset_id,
        "repetition_id": repetition_id,
        "split_seed": split_seed,
        "preprocessing": "train_only_hc_quantile",
    }
    if output.is_file():
        source = load_formal_static_source(output)
        for name, value in expected.items():
            if source.metadata.get(name) != value:
                raise ValueError("Existing static source does not match " + name)
        return source

    raw, targets, metadata = _load_raw_sensor_dataset(dataset_id)
    if dataset_id == "uci_gas_drift":
        selected_rows, split_ids = _gas_drift_split(targets, metadata["batches"], split_seed)
    else:
        selected_rows, split_ids = _concentration_split(
            targets, metadata["concentrations"], metadata["batches"], split_seed,
        )
    selected_raw = raw[selected_rows]
    selected_targets = targets[selected_rows].astype(np.int64, copy=False)
    mapper = fit_hc_quantile_mapper(selected_raw[split_ids == 0], _hc_reference_table())
    rates = mapper.transform(selected_raw).astype(np.float32)
    source = FormalStaticSource(
        rates_hz=rates,
        targets=selected_targets,
        sample_ids=selected_rows.astype(np.int64, copy=False),
        split_ids=np.asarray(split_ids, dtype=np.int8),
        dataset_id=dataset_id,
        repetition_id=repetition_id,
        repetition_seed=split_seed,
        metadata={
            **expected,
            "source_signature": _source_signature(rates, selected_targets, selected_rows, split_ids),
        },
    )
    _write_static_source(output, source)
    return source


def prepare_concentration_unseen_source(
    *,
    repetition_id: int,
    output_path: str | Path,
    seed_library_path: str | Path = SEED_LIBRARY_PATH,
) -> FormalStaticSource:
    """Prepare the evaluation-only c60/c70/c90 observations for concentration."""
    repetition_id = _repetition_id(repetition_id)
    library = load_seed_library(seed_library_path)
    split_seed = int(library.split_seed(repetition_id))
    output = _result_path(output_path)
    expected = {
        "schema": _SCHEMA,
        "dataset_id": "uci_drift_concentration",
        "repetition_id": repetition_id,
        "split_seed": split_seed,
        "preprocessing": "train_only_hc_quantile",
        "source_kind": "unseen_c60_c70_c90",
        "evaluation_only": True,
    }
    if output.is_file():
        source = load_formal_static_source(output)
        for name, value in expected.items():
            if source.metadata.get(name) != value:
                raise ValueError("Existing unseen source does not match " + name)
        return source

    raw, targets, metadata = _load_raw_sensor_dataset("uci_drift_concentration")
    seen_rows, seen_split_ids, unseen_rows = _concentration_split_with_unseen(
        targets, metadata["concentrations"], metadata["batches"], split_seed,
    )
    mapper = fit_hc_quantile_mapper(raw[seen_rows][seen_split_ids == 0], _hc_reference_table())
    unseen_rates = mapper.transform(raw[unseen_rows]).astype(np.float32)
    unseen_targets = targets[unseen_rows].astype(np.int64, copy=False)
    unseen_split_ids = np.full(unseen_rows.size, 2, dtype=np.int8)
    source = FormalStaticSource(
        rates_hz=unseen_rates,
        targets=unseen_targets,
        sample_ids=unseen_rows.astype(np.int64, copy=False),
        split_ids=unseen_split_ids,
        dataset_id="uci_drift_concentration",
        repetition_id=repetition_id,
        repetition_seed=split_seed,
        metadata={
            **expected,
            "source_signature": _source_signature(unseen_rates, unseen_targets, unseen_rows, unseen_split_ids),
        },
    )
    _write_static_source(output, source)
    return source


def load_formal_static_source(path: str | Path) -> FormalStaticSource:
    """Load and validate a static-source archive produced by this module."""
    with np.load(Path(path), allow_pickle=False) as archive:
        required = ("rates_hz", "targets", "sample_ids", "split_ids", "split_seed", "metadata_json")
        missing = [name for name in required if name not in archive]
        if missing:
            raise ValueError("Static source is missing: " + ", ".join(missing))
        metadata = json.loads(str(archive["metadata_json"].item()))
        source = FormalStaticSource(
            rates_hz=np.asarray(archive["rates_hz"], dtype=np.float32),
            targets=np.asarray(archive["targets"], dtype=np.int64),
            sample_ids=np.asarray(archive["sample_ids"], dtype=np.int64),
            split_ids=np.asarray(archive["split_ids"], dtype=np.int8),
            dataset_id=str(metadata["dataset_id"]),
            repetition_id=int(metadata["repetition_id"]),
            repetition_seed=int(archive["split_seed"].item()),
            metadata=metadata,
        )
    _validate_static_source(source)
    return source


def _prepare_hc_trial_source(
    repetition_id: int, output_path: str | Path, seed_library_path: str | Path,
) -> Path:
    library = load_seed_library(seed_library_path)
    repetition_seed = int(library.master_seed(repetition_id))
    output = Path(output_path)
    if output.is_file():
        with np.load(output, allow_pickle=False) as archive:
            if int(archive["repetition_id"].item()) != repetition_id:
                raise ValueError("Existing HC trial source has a different repetition")
            if int(archive["repetition_seed"].item()) != repetition_seed:
                raise ValueError("Existing HC trial source has a different repetition seed")
        return output

    trials = np.genfromtxt(HC_TRIAL_TABLE_PATH, delimiter=",", names=True, dtype=None, encoding="utf-8")
    labels = np.asarray(trials["label_index"], dtype=np.int64)
    trial_indices = np.asarray(trials["trial_index"], dtype=np.int64)
    sample_ids = np.asarray(trials["sample_id"], dtype=np.int64)
    split_ids = np.asarray(trials["split_id"], dtype=np.int8)
    subset_ids = np.asarray(trials["split_id"], dtype=np.int8)
    rates_by_label = scale_hc_response_rates(_hc_reference_table()).astype(np.float32)
    rates = rates_by_label[labels]
    metadata = {
        "schema": "formal_hc_trial_source_v1",
        "dataset_id": "hc_odor_dataset",
        "repetition_id": repetition_id,
        "repetition_seed": repetition_seed,
        "split_rule": "fixed_balanced_trial_table",
        "trial_table": str(HC_TRIAL_TABLE_PATH.relative_to(REPO_ROOT)),
        "source_signature": _source_signature(rates, labels, sample_ids, split_ids),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        rates_hz=rates,
        targets=labels,
        sample_ids=sample_ids,
        split_ids=split_ids,
        subset_ids=subset_ids,
        trial_indices=trial_indices,
        repetition_id=np.asarray(repetition_id, dtype=np.int64),
        repetition_seed=np.asarray(repetition_seed, dtype=np.uint32),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    return output


def _write_static_source(path: Path, source: FormalStaticSource) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        rates_hz=source.rates_hz,
        targets=source.targets,
        sample_ids=source.sample_ids,
        split_ids=source.split_ids,
        split_seed=np.asarray(source.repetition_seed, dtype=np.uint32),
        metadata_json=np.asarray(json.dumps(source.metadata, sort_keys=True)),
    )


def _validate_static_source(source: FormalStaticSource) -> None:
    rates = source.rates_hz
    n_samples = rates.shape[0] if rates.ndim == 2 else 0
    if n_samples == 0 or not np.isfinite(rates).all() or np.any(rates < 0.0):
        raise ValueError("rates_hz must be finite, non-negative, and two-dimensional")
    if any(array.shape != (n_samples,) for array in (source.targets, source.sample_ids, source.split_ids)):
        raise ValueError("Static-source arrays must align by sample")
    if np.unique(source.sample_ids).size != n_samples or np.any(source.sample_ids < 0):
        raise ValueError("sample_ids must be unique non-negative raw-row IDs")
    if source.metadata.get("evaluation_only"):
        valid_splits = np.all(source.split_ids == 2)
    else:
        valid_splits = np.isin(source.split_ids, (0, 1, 2)).all() and all(
            np.count_nonzero(source.split_ids == split_id) for split_id in (0, 1, 2)
        )
    if not valid_splits:
        raise ValueError("Static source has invalid train/validation/test assignments")
    signature = _source_signature(rates, source.targets, source.sample_ids, source.split_ids)
    if source.metadata.get("source_signature") != signature:
        raise ValueError("Static source metadata does not match its arrays")


def _load_raw_sensor_dataset(dataset_id: str):
    registry = load_dataset_registry()
    entry = registry[dataset_id]
    archive_path = REPO_ROOT / entry["raw_directory"] / entry["raw_archive"]
    concentration = dataset_id == "uci_drift_concentration"
    rows = _read_gas_rows(archive_path, concentration=concentration)
    raw = np.asarray([row["x"] for row in rows], dtype=np.float64)
    targets = np.asarray([row["y"] for row in rows], dtype=np.int64)
    metadata = {"batches": np.asarray([row["batch"] for row in rows], dtype=np.int64)}
    if concentration:
        metadata["concentrations"] = np.asarray([row["concentration"] for row in rows], dtype=np.float64)
    return raw, targets, metadata


def _read_gas_rows(path: Path, *, concentration: bool) -> list[dict[str, Any]]:
    rows = []
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".dat")]
        members.sort(key=lambda name: int(re.search(r"batch(\d+)", name).group(1)))
        for name in members:
            batch_match = re.search(r"batch(\d+)", name)
            if batch_match is None:
                raise ValueError("Gas dataset member has no batch number: " + name)
            batch = int(batch_match.group(1))
            for line in archive.read(name).decode("utf-8").splitlines():
                if not line:
                    continue
                if concentration:
                    label, values = line.split(";", 1)
                    fields = values.split()
                    target, level, tokens = int(label) - 1, float(fields[0]), fields[1:]
                else:
                    fields = line.split()
                    target, level, tokens = int(fields[0]) - 1, None, fields[1:]
                dense = np.zeros(128, dtype=np.float64)
                for token in tokens:
                    index, value = token.split(":", 1)
                    dense[int(index) - 1] = float(value)
                row = {"x": np.abs(dense[1::8]), "y": target, "batch": batch}
                if concentration:
                    row["concentration"] = level
                rows.append(row)
    return rows


def _gas_drift_split(targets: np.ndarray, batches: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    split = np.full(targets.size, -1, dtype=np.int8)
    for target in range(6):
        by_batch: dict[int, list[int]] = defaultdict(list)
        for index in np.flatnonzero(targets == target):
            by_batch[int(batches[index])].append(int(index))
        groups = sorted(by_batch.items())
        counts = np.asarray([len(indices) for _, indices in groups])
        ideal = counts * 150.0 / counts.sum()
        take = np.floor(ideal).astype(int)
        take[np.argsort(-(ideal - take))[:150 - take.sum()]] += 1
        chosen = [row for (_, indices), count in zip(groups, take) for row in rng.permutation(indices)[:count]]
        for split_id, rows in enumerate(np.split(rng.permutation(chosen), 3)):
            split[rows] = split_id
    selected = np.flatnonzero(split >= 0)
    return selected, split[selected]


def _concentration_split(
    targets: np.ndarray, concentrations: np.ndarray, batches: np.ndarray, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    selected_rows, split_ids, _ = _concentration_split_with_unseen(targets, concentrations, batches, seed)
    return selected_rows, split_ids


def _concentration_split_with_unseen(
    targets: np.ndarray, concentrations: np.ndarray, batches: np.ndarray, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    split = np.full(targets.size, -1, dtype=np.int8)
    for target in range(6):
        for concentration in (50.0, 100.0):
            candidates = np.flatnonzero((targets == target) & (concentrations == concentration))
            selected = _batch_take(candidates, batches, 75, rng)
            for split_id, rows in enumerate(np.split(rng.permutation(selected), 3)):
                split[rows] = split_id
    unseen = np.concatenate([
        _batch_take(
            np.flatnonzero((targets == target) & (concentrations == concentration)),
            batches,
            10,
            rng,
        )
        for concentration in (60.0, 70.0, 90.0)
        for target in range(6)
    ])
    selected_rows = np.flatnonzero(split >= 0)
    return selected_rows, split[selected_rows], unseen


def _batch_take(indices: np.ndarray, batches: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    grouped: dict[int, list[int]] = defaultdict(list)
    for index in indices:
        grouped[int(batches[index])].append(int(index))
    keys = sorted(grouped)
    available = np.asarray([len(grouped[key]) for key in keys])
    ideal = available * count / available.sum()
    take = np.floor(ideal).astype(int)
    take[np.argsort(-(ideal - take))[:count - take.sum()]] += 1
    return np.asarray([
        item for key, number in zip(keys, take) for item in rng.permutation(grouped[key])[:number]
    ])


def _hc_reference_table() -> np.ndarray:
    raw_dir = DATASET_ROOT / "hc_odor_dataset" / "original"
    response = np.loadtxt(raw_dir / "receptor_responses.csv", delimiter=",", dtype=np.float64)
    odorants = [item.strip() for item in (raw_dir / "odorant_labels.txt").read_text(encoding="utf-8").strip().split(",")]
    receptors = [item.strip() for item in (raw_dir / "receptor_labels.txt").read_text(encoding="utf-8").strip().split(",")]
    spontaneous = np.loadtxt(raw_dir / "firingrate_spon.csv", delimiter=",", dtype=np.float64).reshape(-1)
    odors = [odorants.index(name) for name in _HC_ODORANTS]
    channels = [receptors.index(name) for name in _HC_RECEPTORS]
    return np.abs(response[np.ix_(odors, channels)] + spontaneous[channels][None, :])


def _source_signature(rates: np.ndarray, targets: np.ndarray, sample_ids: np.ndarray, split_ids: np.ndarray) -> str:
    digest = hashlib.sha256()
    for name, values in (("rates_hz", rates), ("targets", targets), ("sample_ids", sample_ids), ("split_ids", split_ids)):
        array = np.ascontiguousarray(values)
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _repetition_id(value: int) -> int:
    repetition = int(value)
    if repetition not in range(1, 6):
        raise ValueError("repetition_id must be in 1..5")
    return repetition


def _result_path(path: str | Path) -> Path:
    output = Path(path).resolve()
    if not output.is_relative_to(RESULTS_ROOT.resolve()):
        raise ValueError("Generated dataset sources must be saved under model_release/results/")
    return output
