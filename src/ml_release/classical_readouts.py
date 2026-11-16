"""RBF-SVM and random-forest evaluation for formal frozen feature inputs."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Mapping

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
DEFAULT_CONFIG = REPO_ROOT / "config" / "classical_ml_configs.json"
REPRESENTATIONS = (
    "preprocessed_static",
    "random_projection_count",
    "rtp_cd_small_count",
    "rtp_cd_small_q50",
    "rtp_cd_large_count",
    "rtp_cd_large_q50",
    "cm_snn_hidden_count",
    "fc_snn_hidden_count",
)


def evaluate_classical_readouts(
    *,
    dataset_id: str,
    representation: str,
    feature_paths: Mapping[int, str | Path],
    static_reference_paths: Mapping[int, str | Path],
    output_dir: str | Path,
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Evaluate RF and RBF-SVM for each supplied repetition of one interface.

    The static table is the row-order and split reference. Other feature
    archives are aligned to it by immutable sample IDs before evaluation.
    """
    if representation not in REPRESENTATIONS:
        raise ValueError("Unsupported classical-ML representation: " + str(representation))
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    representation_config = config["representations"][representation]
    repetition_ids = tuple(sorted(int(value) for value in feature_paths))
    if not repetition_ids or repetition_ids != tuple(sorted(int(value) for value in static_reference_paths)):
        raise ValueError("Feature and static-reference paths must cover the same repetitions")
    expected_repetitions = tuple(int(value) for value in config["repetitions"])
    if repetition_ids != expected_repetitions:
        raise ValueError("Formal ML evaluation requires repetitions " + str(expected_repetitions))

    destination = Path(output_dir).resolve()
    _require_under(destination, RESULTS_ROOT.resolve(), "ML output")
    destination.mkdir(parents=True, exist_ok=True)
    repetitions = []
    for repetition_id in repetition_ids:
        reference_path = Path(static_reference_paths[repetition_id]).resolve()
        feature_path = Path(feature_paths[repetition_id]).resolve()
        _require_under(reference_path, RESULTS_ROOT.resolve(), "static reference")
        _require_under(feature_path, RESULTS_ROOT.resolve(), "feature input")
        reference = _read_archive(reference_path, "rates_hz")
        _validate_archive_identity(reference, dataset_id, repetition_id)
        item = _read_feature_source(feature_path, representation_config["feature_key"])
        _validate_archive_identity(item, dataset_id, repetition_id, allow_missing=True)
        expected_variant = representation_config.get("rtp_variant")
        if expected_variant is not None:
            observed_variant = item["metadata"].get("variant") or item["metadata"].get("rtp_variant")
            observed_variant = observed_variant or _rtp_variant_from_manifest(feature_path)
            if observed_variant is not None and observed_variant != expected_variant:
                raise ValueError("RTP feature archive variant does not match " + str(expected_variant))
        expected_architecture = {
            "cm_snn_hidden_count": "topology_matched",
            "fc_snn_hidden_count": "dense",
        }.get(representation)
        if expected_architecture is not None:
            observed_architecture = item["metadata"].get("architecture")
            if observed_architecture is not None and observed_architecture != expected_architecture:
                raise ValueError("BPTT feature archive architecture does not match " + expected_architecture)
        features = _align_features(item, reference)
        transform = representation_config["transform"]
        threshold = None
        if transform == "train_positive_q50_binary":
            threshold = _train_positive_q50(features, reference["split_ids"])
            features = (features >= threshold).astype(np.uint8)
        elif transform != "identity":
            raise ValueError("Unsupported ML feature transform: " + str(transform))

        seed = int(config["model_seed"]) + 1000 * repetition_id
        readouts = {
            "random_forest": _evaluate_rf(features, reference["targets"], reference["split_ids"], config["readouts"]["random_forest"], seed),
            "rbf_svm": _evaluate_svm(features, reference["targets"], reference["split_ids"], config["readouts"]["rbf_svm"], seed + 100),
        }
        row = {
            "dataset_id": dataset_id,
            "representation": representation,
            "repetition_id": repetition_id,
            "feature_path": str(feature_path.resolve()),
            "feature_sha256": _path_sha256(feature_path),
            "static_reference_path": str(reference_path),
            "static_reference_sha256": _sha256(reference_path),
            "feature_width": int(features.shape[1]),
            "transform": transform,
            "threshold": threshold,
            "split_seed": reference.get("split_seed"),
            "readouts": readouts,
        }
        _write_json(destination / ("repeat_{0:02d}.json".format(repetition_id)), row)
        repetitions.append(row)

    summary = {
        "schema": "formal_classical_ml_evaluation_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "representation": representation,
        "rtp_variant": representation_config.get("rtp_variant"),
        "repetition_ids": list(repetition_ids),
        "model_config_path": str(Path(config_path).resolve()),
        "model_config_sha256": _sha256(Path(config_path)),
        "selection_protocol": config["selection"],
        "repetitions": repetitions,
        "aggregate": _aggregate(repetitions),
        "output_dir": str(destination),
    }
    _write_json(destination / "summary.json", summary)
    return summary


def load_representation_features(
    path: str | Path,
    representation: str,
    *,
    config_path: str | Path = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one named archive as feature, target, split, and sample-ID arrays."""
    if representation not in REPRESENTATIONS:
        raise ValueError("Unsupported classical-ML representation: " + str(representation))
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    payload = _read_feature_source(Path(path), config["representations"][representation]["feature_key"])
    return payload["features"], payload["targets"], payload.get("split_ids"), payload["sample_ids"]


def _read_feature_source(path: Path, feature_key: str) -> dict[str, Any]:
    if not path.is_dir():
        return _read_archive(path, feature_key)
    chunk_paths = sorted((path / "chunks").glob("*.npz"))
    if not chunk_paths:
        raise FileNotFoundError("No RTP chunk archives found under " + str(path / "chunks"))
    chunks = [_read_archive(chunk_path, feature_key) for chunk_path in chunk_paths]
    sample_ids = np.concatenate([chunk["sample_ids"] for chunk in chunks])
    if np.unique(sample_ids).size != sample_ids.size:
        raise ValueError("RTP chunk archives contain duplicate sample IDs")
    manifest_path = path / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("RTP chunk directory must contain run_manifest.json: " + str(path))
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "features": np.concatenate([chunk["features"] for chunk in chunks], axis=0),
        "targets": np.concatenate([chunk["targets"] for chunk in chunks]),
        "sample_ids": sample_ids,
        "split_ids": None,
        "metadata": metadata,
        **{key: metadata[key] for key in ("dataset_id", "repetition_id", "repetition_seed") if key in metadata},
    }


def _read_archive(path: Path, feature_key: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        event_encoded_cd = (
            feature_key == "cd_counts"
            and all(key in archive.files for key in (
                "n_cd", "cd_event_offsets", "cd_event_feature_indices", "cd_event_time_steps",
            ))
        )
        required = ("targets", "sample_ids") + (() if event_encoded_cd else (feature_key,))
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise ValueError(str(path) + " is missing " + ", ".join(missing))
        metadata = json.loads(str(archive["metadata_json"].item())) if "metadata_json" in archive.files else {}
        if event_encoded_cd:
            features = _counts_from_sparse_events(
                np.asarray(archive["cd_event_offsets"]),
                np.asarray(archive["cd_event_feature_indices"]),
                int(archive["n_cd"].item()),
            )
        else:
            features = np.asarray(archive[feature_key])
        item = {
            "features": features,
            "targets": np.asarray(archive["targets"], dtype=np.int64),
            "sample_ids": np.asarray(archive["sample_ids"], dtype=np.int64),
            "split_ids": np.asarray(archive["split_ids"], dtype=np.int8) if "split_ids" in archive.files else None,
            "metadata": metadata,
        }
        for key in ("dataset_id", "repetition_id", "split_seed", "repetition_seed"):
            if key in archive.files:
                item[key] = int(archive[key].item())
            elif key in metadata:
                item[key] = int(metadata[key])
    if item["features"].ndim != 2:
        raise ValueError("Feature archive must contain a [sample, feature] matrix: " + str(path))
    if item["targets"].shape != (item["features"].shape[0],) or item["sample_ids"].shape != item["targets"].shape:
        raise ValueError("Feature, target, and sample ID rows do not align: " + str(path))
    if np.unique(item["sample_ids"]).size != item["sample_ids"].size:
        raise ValueError("sample_ids must be unique: " + str(path))
    if not np.isfinite(item["features"]).all():
        raise ValueError("Feature matrix contains non-finite values: " + str(path))
    return item


def _counts_from_sparse_events(
    offsets: np.ndarray, feature_indices: np.ndarray, n_features: int,
) -> np.ndarray:
    """Derive per-sample spike counts from sample-packed sparse events."""
    offsets = np.asarray(offsets, dtype=np.int64)
    feature_indices = np.asarray(feature_indices, dtype=np.int64)
    if offsets.ndim != 1 or offsets.size < 2 or offsets[0] != 0 or offsets[-1] != feature_indices.size:
        raise ValueError("Invalid sample-packed sparse spike offsets")
    if n_features < 1 or np.any(np.diff(offsets) < 0):
        raise ValueError("Invalid sparse spike feature dimensions")
    if np.any((feature_indices < 0) | (feature_indices >= n_features)):
        raise ValueError("Sparse spike feature index is outside the declared layer width")
    counts = np.zeros((offsets.size - 1, n_features), dtype=np.uint32)
    for sample_index, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        counts[sample_index] = np.bincount(
            feature_indices[start:stop], minlength=n_features,
        ).astype(np.uint32, copy=False)
    return counts


def _validate_archive_identity(
    item: Mapping[str, Any],
    dataset_id: str,
    repetition_id: int,
    *,
    allow_missing: bool = False,
) -> None:
    archive_dataset = item.get("dataset_id", item["metadata"].get("dataset_id"))
    archive_repetition = item.get("repetition_id", item["metadata"].get("repetition_id"))
    if archive_dataset is None and not allow_missing:
        raise ValueError("Feature archive does not identify its dataset")
    if archive_dataset is not None and str(archive_dataset) != dataset_id:
        raise ValueError("Feature archive dataset_id does not match " + dataset_id)
    if archive_repetition is None and not allow_missing:
        raise ValueError("Feature archive does not identify its repetition")
    if archive_repetition is not None and int(archive_repetition) != repetition_id:
        raise ValueError("Feature archive repetition_id does not match " + str(repetition_id))


def _align_features(item: Mapping[str, Any], reference: Mapping[str, Any]) -> np.ndarray:
    reference_ids = reference["sample_ids"]
    item_ids = item["sample_ids"]
    if item_ids.size != reference_ids.size or not np.array_equal(np.sort(item_ids), np.sort(reference_ids)):
        raise ValueError("Feature and static reference sample IDs do not match exactly")
    row_by_id = {int(value): row for row, value in enumerate(item_ids)}
    order = np.asarray([row_by_id[int(value)] for value in reference_ids], dtype=np.int64)
    features = item["features"][order]
    if not np.array_equal(item["targets"][order], reference["targets"]):
        raise ValueError("Feature labels do not align with the static reference")
    if item.get("split_ids") is not None and not np.array_equal(item["split_ids"][order], reference["split_ids"]):
        raise ValueError("Feature splits do not align with the static reference")
    # Poisson repetition seeds and dataset split seeds are distinct values.
    feature_seed = item.get("split_seed")
    reference_seed = reference.get("split_seed")
    if feature_seed is not None and reference_seed is not None and int(feature_seed) != int(reference_seed):
        raise ValueError("Feature and static reference use different repetition seeds")
    split_ids = reference["split_ids"]
    if split_ids is None or split_ids.shape != reference["targets"].shape or not np.isin(split_ids, (0, 1, 2)).all():
        raise ValueError("Static reference must define aligned train/validation/test split IDs")
    if features.shape[0] != reference_ids.size:
        raise ValueError("Feature rows changed during sample alignment")
    return features.astype(np.float64, copy=False)


def _rtp_variant_from_manifest(path: Path) -> str | None:
    parents = (path, *path.parents) if path.is_dir() else path.parents
    for parent in parents:
        manifest = parent / "run_manifest.json"
        if manifest.is_file():
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            return str(payload["variant"]) if "variant" in payload else None
        if parent.resolve() == RESULTS_ROOT.resolve():
            break
    return None


def _train_positive_q50(features: np.ndarray, split_ids: np.ndarray) -> int:
    positive = features[split_ids == 0]
    positive = positive[positive > 0]
    if positive.size == 0:
        raise ValueError("RTP q=0.5 interface has no positive training CD counts")
    return max(1, int(np.ceil(np.quantile(positive, 0.5))))


def _evaluate_rf(features: np.ndarray, targets: np.ndarray, split_ids: np.ndarray, grid: Mapping[str, Any], seed: int) -> dict[str, Any]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score

    train, validation, test = _split_masks(split_ids)
    _validate_class_splits(targets, train, validation, test)
    rows, fitted = [], []
    candidates = product(grid["max_features"], grid["min_samples_leaf"], grid["max_depth"])
    for index, (max_features, leaf, depth) in enumerate(candidates):
        model = RandomForestClassifier(
            n_estimators=int(grid["n_estimators"]),
            max_features=max_features,
            min_samples_leaf=int(leaf),
            max_depth=depth,
            n_jobs=-1,
            random_state=int(seed) + index,
        )
        model.fit(features[train], targets[train])
        validation_prediction = model.predict(features[validation])
        row = {
            "candidate_index": index,
            "n_estimators": int(grid["n_estimators"]),
            "max_features": max_features,
            "min_samples_leaf": int(leaf),
            "max_depth": depth,
            "validation_accuracy": float(accuracy_score(targets[validation], validation_prediction)),
            "validation_macro_f1": float(f1_score(targets[validation], validation_prediction, average="macro", zero_division=0)),
            "model_seed": int(seed) + index,
        }
        rows.append(row)
        fitted.append(model)
    selected_index = max(range(len(rows)), key=lambda index: (rows[index]["validation_accuracy"], rows[index]["validation_macro_f1"], -index))
    selected = dict(rows[selected_index])
    selected["test_accuracy"] = float(accuracy_score(targets[test], fitted[selected_index].predict(features[test])))
    selected["test_macro_f1"] = float(f1_score(targets[test], fitted[selected_index].predict(features[test]), average="macro", zero_division=0))
    return {"family": "random_forest", "selected": selected, "candidates": rows}


def _evaluate_svm(features: np.ndarray, targets: np.ndarray, split_ids: np.ndarray, grid: Mapping[str, Any], seed: int) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    train, validation, test = _split_masks(split_ids)
    _validate_class_splits(targets, train, validation, test)
    rows, fitted = [], []
    candidates = product(grid["c_values"], grid["gamma_values"])
    for index, (c_value, gamma) in enumerate(candidates):
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=float(c_value), gamma=gamma))
        model.fit(features[train], targets[train])
        validation_prediction = model.predict(features[validation])
        row = {
            "candidate_index": index,
            "C": float(c_value),
            "gamma": gamma,
            "validation_accuracy": float(accuracy_score(targets[validation], validation_prediction)),
            "validation_macro_f1": float(f1_score(targets[validation], validation_prediction, average="macro", zero_division=0)),
            "model_seed": int(seed),
        }
        rows.append(row)
        fitted.append(model)
    selected_index = max(range(len(rows)), key=lambda index: (rows[index]["validation_accuracy"], rows[index]["validation_macro_f1"], -index))
    selected = dict(rows[selected_index])
    test_prediction = fitted[selected_index].predict(features[test])
    selected["test_accuracy"] = float(accuracy_score(targets[test], test_prediction))
    selected["test_macro_f1"] = float(f1_score(targets[test], test_prediction, average="macro", zero_division=0))
    return {"family": "rbf_svm", "selected": selected, "candidates": rows, "random_seed": int(seed)}


def _split_masks(split_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if split_ids is None or split_ids.ndim != 1 or not np.isin(split_ids, (0, 1, 2)).all():
        raise ValueError("split_ids must contain train=0, validation=1, and test=2")
    masks = tuple(split_ids == value for value in (0, 1, 2))
    if not all(mask.any() for mask in masks):
        raise ValueError("Each train/validation/test split must contain samples")
    return masks


def _validate_class_splits(
    targets: np.ndarray, train: np.ndarray, validation: np.ndarray, test: np.ndarray,
) -> None:
    train_classes = set(targets[train].tolist())
    if not set(targets[validation].tolist()).issubset(train_classes):
        raise ValueError("Validation classes must be represented in the training split")
    if not set(targets[test].tolist()).issubset(train_classes):
        raise ValueError("Test classes must be represented in the training split")


def _aggregate(repetitions: list[Mapping[str, Any]]) -> dict[str, Any]:
    result = {}
    for family in ("random_forest", "rbf_svm"):
        for metric in ("test_accuracy", "test_macro_f1", "validation_accuracy", "validation_macro_f1"):
            values = np.asarray([row["readouts"][family]["selected"][metric] for row in repetitions], dtype=np.float64)
            result.setdefault(family, {})[metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            }
    return result


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")
    temporary.replace(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_sha256(path: Path) -> str:
    if path.is_file():
        return _sha256(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(str(child.relative_to(path)).encode("utf-8"))
            digest.update(_sha256(child).encode("ascii"))
    return digest.hexdigest()


def _require_under(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(label + " must be stored under " + str(root)) from error
