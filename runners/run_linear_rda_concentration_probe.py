"""Run one paired linear-RDA concentration-transfer diagnostic.

This is a diagnostic runner, not a formal release pipeline. It reuses the
frozen concentration-transfer source and Poisson seed library, runs the linear
RDA frontend in parallel chunks, and evaluates both exponential and linear
features with the Notebook 07 classical-ML protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
RESULTS_ROOT = REPO_ROOT / "results"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys

sys.path.insert(0, str(SRC_ROOT))

from ml_release.classical_readouts import load_representation_features
from rtp_release.data import _load_raw_sensor_dataset
from rtp_release.frontend_runner import load_rtp_config
from rtp_release.poisson_inputs import generate_sensor_poisson_chunk
from rtp_release.rtp_frontend import pack_spike_events
from rtp_release.seed_library import load_seed_library


DATASET_ID = "uci_drift_concentration"
RANGE_ID = "range_10_50"
RANGE_LABEL = "[10, 50]"
REPETITION_ID = 1
RANGE_INDEX = 0
CHUNK_SIZE = 64
LINEAR_SLOPE_V_PER_MS = 0.0105
SOURCE_RUN_ID = "20261121_020902_utc_eefbb38b"
SOURCE_PATH = (
    RESULTS_ROOT / "concentration_transfer" / SOURCE_RUN_ID / "prepared_sources"
    / RANGE_ID / "repeat_01.npz"
)
BASELINE_FEATURE_PATH = (
    RESULTS_ROOT / "concentration_transfer" / SOURCE_RUN_ID / "rtp_small"
    / RANGE_ID / "repeat_01"
)
SEED_LIBRARY_PATH = REPO_ROOT / "config" / "formal_poisson_seed_library.json"
RTP_CONFIG_PATH = REPO_ROOT / "config" / "rtp_frontend_configs.json"
ML_CONFIG_PATH = REPO_ROOT / "config" / "classical_ml_configs.json"
OUTPUT_DIR = (
    RESULTS_ROOT / "concentration_transfer" / "diagnostics_rda_decay"
    / "20261122_range_10_50_repeat01_linear0105"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _linear_simulator():
    """Build a diagnostic-only simulator clone with constant RDA recovery."""
    import rtp_release.rtp_frontend as module

    source = inspect.getsource(module.simulate_rtp_frontend)
    source = source.replace(
        "def simulate_rtp_frontend(", "def simulate_rtp_frontend_linear_probe(", 1,
    )
    old_equation = (
        "dV/dt = -gate * V / tau_rda : volt\n"
        "        tau_rda : second (constant)"
    )
    new_equation = (
        "dV/dt = gate * linear_recovery_slope : volt\n"
        "        linear_recovery_slope : volt/second (constant)\n"
        "        tau_rda : second (constant)"
    )
    if old_equation not in source:
        raise RuntimeError("Could not locate the formal exponential RDA equation")
    source = source.replace(old_equation, new_equation, 1)
    old_assignment = "rda.tau_rda = config.rda_tau_ms * ms"
    new_assignment = (
        old_assignment
        + "\n    rda.linear_recovery_slope = linear_slope_v_per_ms * volt / ms"
    )
    if old_assignment not in source:
        raise RuntimeError("Could not locate the formal RDA time-constant assignment")
    source = source.replace(old_assignment, new_assignment, 1)
    source = source.replace(
        "    progress_callback=None,\n) -> RTPFrontendResult:",
        "    progress_callback=None,\n    linear_slope_v_per_ms=0.0105,\n) -> RTPFrontendResult:",
        1,
    )
    exec(compile("from __future__ import annotations\n" + source,
                 "<linear_rda_probe_clone>", "exec"), module.__dict__)
    return module.simulate_rtp_frontend_linear_probe


def _run_linear_chunk(task: dict[str, Any]) -> tuple[int, int, str]:
    """Worker: regenerate the exact frozen input raster and simulate one chunk."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    start, stop = int(task["start"]), int(task["stop"])
    repetition_id = int(task.get("repetition_id", REPETITION_ID))
    range_id = str(task.get("range_id", RANGE_ID))
    range_label = str(task.get("range_label", RANGE_LABEL))
    range_index = int(task.get("range_index", RANGE_INDEX))
    source_path = Path(task["source_path"])
    output_path = Path(task["output_path"])
    with np.load(source_path, allow_pickle=False) as archive:
        rates = np.asarray(archive["rates_hz"][start:stop], dtype=np.float32)
        targets = np.asarray(archive["targets"][start:stop], dtype=np.int64)
        sample_ids = np.asarray(archive["sample_ids"][start:stop], dtype=np.int64)
    config = load_rtp_config(RTP_CONFIG_PATH, DATASET_ID, variant="small")
    seed_library = load_seed_library(SEED_LIBRARY_PATH)
    poisson = generate_sensor_poisson_chunk(
        rates, targets, sample_ids, seed_library,
        dataset=DATASET_ID, repetition_id=repetition_id,
        n_subnets=config.n_subnets, duration_ms=config.duration_ms,
        dt_ms=config.dt_ms,
    )
    simulator = _linear_simulator()
    # Keep one Brian C++ build cache per worker process. The model source is
    # unchanged between chunks, so rebuilding it for every chunk wastes time.
    temp_parent = Path("/tmp") / ("linear_rda_worker_{0}".format(os.getpid()))
    temp_parent.mkdir(parents=True, exist_ok=True)
    build_dir = temp_parent / ("cpp_build_{0}_{1}_{2}_{3}".format(
        range_id, repetition_id, start, stop,
    ))
    if build_dir.exists():
        shutil.rmtree(build_dir)
    result = simulator(
        poisson.rasters, config, cpp_build_directory=build_dir,
        record_reset_events=False,
        linear_slope_v_per_ms=LINEAR_SLOPE_V_PER_MS,
    )
    shutil.rmtree(build_dir, ignore_errors=True)
    cd_offsets, cd_features, cd_steps = pack_spike_events(result.cd_events)
    rda_offsets, rda_features, rda_steps = pack_spike_events(result.rda_events)
    with np.load(source_path, allow_pickle=False) as source:
        source_meta = json.loads(str(source["metadata_json"].item()))
    chunk_meta = {
        "schema": "linear_rda_ablation_chunk_v1",
        "rda_recovery": "constant_slope_toward_zero_after_reset",
        "linear_recovery_slope_v_per_ms": LINEAR_SLOPE_V_PER_MS,
        "source_signature": source_meta["source_signature"],
        "poisson_raster_sha256": hashlib.sha256(
            np.ascontiguousarray(poisson.rasters).tobytes()
        ).hexdigest(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        sample_ids=poisson.sample_ids,
        targets=poisson.labels,
        dataset_id=np.asarray(DATASET_ID),
        repetition_id=np.asarray(repetition_id, dtype=np.int64),
        repetition_seed=np.asarray(seed_library.master_seed(repetition_id), dtype=np.uint32),
        n_cd=np.asarray(result.cd_counts.shape[1], dtype=np.int32),
        n_rda=np.asarray(result.rda_spike_counts.shape[1], dtype=np.int32),
        time_steps=np.asarray(int(round(config.duration_ms / config.dt_ms)), dtype=np.int32),
        dt_ms=np.asarray(config.dt_ms, dtype=np.float32),
        cd_event_offsets=cd_offsets,
        cd_event_feature_indices=cd_features,
        cd_event_time_steps=cd_steps,
        rda_event_offsets=rda_offsets,
        rda_event_feature_indices=rda_features,
        rda_event_time_steps=rda_steps,
        metadata_json=np.asarray(json.dumps(chunk_meta, sort_keys=True)),
    )
    return start, stop, chunk_meta["poisson_raster_sha256"]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty CSV: " + str(path))
    with path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _classification_protocol(
    linear_feature_dir: Path, *, source_path: Path = SOURCE_PATH,
    baseline_feature_path: Path = BASELINE_FEATURE_PATH, repetition_id: int = REPETITION_ID,
    range_id: str = RANGE_ID, range_label: str = RANGE_LABEL, range_index: int = RANGE_INDEX,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    import itertools

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits

    ml_config = json.loads(ML_CONFIG_PATH.read_text(encoding="utf-8"))
    with np.load(source_path, allow_pickle=False) as source:
        targets = np.asarray(source["targets"], dtype=np.int64)
        sample_ids = np.asarray(source["sample_ids"], dtype=np.int64)
        split_ids = np.asarray(source["split_ids"], dtype=np.int8)
        source_signature = json.loads(str(source["metadata_json"].item()))["source_signature"]
    raw_features, raw_targets, raw_metadata = _load_raw_sensor_dataset(DATASET_ID)
    if not np.array_equal(raw_targets, targets):
        raise ValueError("Prepared source labels differ from the current raw dataset")
    concentrations = np.asarray(raw_metadata["concentrations"], dtype=np.float64)
    range_bounds = {"range_10_50": (10.0, 50.0), "range_50_90": (50.0, 90.0),
                    "range_90_130": (90.0, 130.0)}
    lower, upper = range_bounds[range_id]
    if range_id == "range_10_50":
        in_range = np.flatnonzero((concentrations >= lower) & (concentrations <= upper))
    else:
        in_range = np.flatnonzero((concentrations > lower) & (concentrations <= upper))
    split_seed = int(load_seed_library(SEED_LIBRARY_PATH).split_seed(repetition_id)
                     + 100_000 * (range_index + 1))
    train_and_validation, heldout_same = train_test_split(
        in_range, test_size=0.20, random_state=split_seed, stratify=targets[in_range],
    )
    train_rows, validation_rows = train_test_split(
        train_and_validation, test_size=0.25, random_state=split_seed + 1,
        stratify=targets[train_and_validation],
    )
    expected_splits = np.full(targets.size, 2, dtype=np.int8)
    expected_splits[train_rows] = 0
    expected_splits[validation_rows] = 1
    if not np.array_equal(expected_splits, split_ids):
        raise ValueError("Notebook 07 split differs from the saved prepared source")
    outside_rows = np.flatnonzero(~np.isin(sample_ids, in_range))

    readout_config = ml_config["readouts"]
    base_seed = int(ml_config["model_seed"]) + 1000 * repetition_id
    all_candidates: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    results = {}
    with threadpool_limits(limits=1):
        for frontend, feature_path in (
            ("rtp_small_exponential", baseline_feature_path),
            ("rtp_small_linear", linear_feature_dir),
        ):
            features, feature_targets, _, feature_ids = load_representation_features(
                feature_path, "rtp_cd_small_count", config_path=ML_CONFIG_PATH,
            )
            order = np.argsort(feature_ids)
            if not np.array_equal(feature_ids[order], sample_ids):
                raise ValueError(frontend + " features do not cover the source rows in the expected order")
            features = np.asarray(features[order])
            if not np.array_equal(feature_targets[order], targets):
                raise ValueError(frontend + " feature labels do not align with the source")
            chosen_models = {}

            rf = readout_config["random_forest"]
            rf_candidates, rf_models = [], []
            rf_grid = itertools.product(rf["max_features"], rf["min_samples_leaf"], rf["max_depth"])
            for index, (max_features, leaf, depth) in enumerate(rf_grid):
                model = RandomForestClassifier(
                    n_estimators=int(rf["n_estimators"]), max_features=max_features,
                    min_samples_leaf=int(leaf), max_depth=depth, n_jobs=1,
                    random_state=base_seed + index,
                )
                model.fit(features[train_rows], targets[train_rows])
                prediction = model.predict(features[validation_rows])
                candidate = {
                    "frontend": frontend, "model": "random_forest", "candidate_index": index,
                    "max_features": max_features, "min_samples_leaf": int(leaf),
                    "max_depth": depth,
                    "validation_accuracy": float(accuracy_score(targets[validation_rows], prediction)),
                    "validation_macro_f1": float(f1_score(
                        targets[validation_rows], prediction, labels=np.arange(6),
                        average="macro", zero_division=0,
                    )),
                    "model_seed": base_seed + index,
                }
                rf_candidates.append(candidate)
                rf_models.append(model)
                all_candidates.append(candidate)
            rf_index = max(range(len(rf_candidates)), key=lambda i: (
                rf_candidates[i]["validation_accuracy"], rf_candidates[i]["validation_macro_f1"], -i,
            ))
            chosen_models["random_forest"] = (rf_models[rf_index], rf_candidates[rf_index])

            svm = readout_config["rbf_svm"]
            svm_candidates, svm_models = [], []
            for index, (c_value, gamma) in enumerate(itertools.product(svm["c_values"], svm["gamma_values"])):
                model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=float(c_value), gamma=gamma))
                model.fit(features[train_rows], targets[train_rows])
                prediction = model.predict(features[validation_rows])
                candidate = {
                    "frontend": frontend, "model": "rbf_svm", "candidate_index": index,
                    "C": float(c_value), "gamma": gamma,
                    "validation_accuracy": float(accuracy_score(targets[validation_rows], prediction)),
                    "validation_macro_f1": float(f1_score(
                        targets[validation_rows], prediction, labels=np.arange(6),
                        average="macro", zero_division=0,
                    )),
                    "model_seed": base_seed + 100,
                }
                svm_candidates.append(candidate)
                svm_models.append(model)
                all_candidates.append(candidate)
            svm_index = max(range(len(svm_candidates)), key=lambda i: (
                svm_candidates[i]["validation_accuracy"], svm_candidates[i]["validation_macro_f1"], -i,
            ))
            chosen_models["rbf_svm"] = (svm_models[svm_index], svm_candidates[svm_index])

            for model_name, (model, selected) in chosen_models.items():
                selected_rows.append({
                    "frontend": frontend, "training_range": range_label,
                    "training_range_id": range_id, "repetition_id": repetition_id,
                    "model": model_name, "selected_candidate": json.dumps(selected, sort_keys=True),
                    "candidate_count": len(rf_candidates) if model_name == "random_forest" else len(svm_candidates),
                    "training_sample_count": len(train_rows),
                    "validation_sample_count": len(validation_rows),
                    "in_range_test_count": len(heldout_same),
                    "outside_inference_count": len(outside_rows), "split_seed": split_seed,
                })
                for group, rows in (("in_range_test", heldout_same), ("outside_range_inference_pooled", outside_rows)):
                    y_true = targets[rows]
                    y_pred = model.predict(features[rows])
                    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(6))
                    recalls = np.divide(
                        np.diag(matrix), matrix.sum(axis=1), out=np.full(6, np.nan),
                        where=matrix.sum(axis=1) > 0,
                    )
                    metric = {
                        "frontend": frontend, "training_range": range_label,
                        "training_range_id": range_id, "repetition_id": repetition_id,
                        "evaluation_group": group, "model": model_name,
                        "accuracy": float(accuracy_score(y_true, y_pred)),
                        "macro_f1_six_classes": float(f1_score(
                            y_true, y_pred, labels=np.arange(6), average="macro", zero_division=0,
                        )),
                        "macro_recall_present_classes": float(np.nanmean(recalls)),
                        "n_samples": int(len(y_true)),
                        "n_classes_present": int(np.count_nonzero(matrix.sum(axis=1))),
                        "class_support": json.dumps(matrix.sum(axis=1).tolist()),
                        "confusion_matrix_counts": json.dumps(matrix.tolist()),
                    }
                    metric_rows.append(metric)
                    confusion_rows.append({
                        "frontend": frontend, "training_range": range_label,
                        "training_range_id": range_id, "repetition_id": repetition_id,
                        "evaluation_group": group, "model": model_name,
                        "confusion_matrix_counts": json.dumps(matrix.tolist()),
                        "class_support": json.dumps(matrix.sum(axis=1).tolist()),
                    })
                results[(frontend, model_name)] = selected

    _write_csv(output_dir / "classifier_candidates.csv", all_candidates)
    _write_csv(output_dir / "selected_models.csv", selected_rows)
    _write_csv(output_dir / "per_repetition_metrics.csv", metric_rows)
    _write_csv(output_dir / "confusion_matrices.csv", confusion_rows)
    return {
        "split_seed": split_seed,
        "train_count": len(train_rows),
        "validation_count": len(validation_rows),
        "in_range_test_count": len(heldout_same),
        "outside_count": len(outside_rows),
        "source_signature": source_signature,
        "metrics": metric_rows,
        "selected_models": selected_rows,
    }


def run(workers: int) -> None:
    if not SOURCE_PATH.is_file() or not BASELINE_FEATURE_PATH.is_dir():
        raise FileNotFoundError("Frozen source or baseline RTP archive is missing")
    if OUTPUT_DIR.exists() and (OUTPUT_DIR / "experiment_summary.json").is_file():
        raise FileExistsError("Refusing to overwrite completed diagnostic output: " + str(OUTPUT_DIR))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    chunks_dir = OUTPUT_DIR / "linear_rtp_small" / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    with np.load(SOURCE_PATH, allow_pickle=False) as source:
        n_samples = int(source["rates_hz"].shape[0])
        source_meta = json.loads(str(source["metadata_json"].item()))
    tasks = []
    for start in range(0, n_samples, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, n_samples)
        tasks.append({
            "start": start, "stop": stop, "source_path": str(SOURCE_PATH),
            "output_path": str(chunks_dir / ("{0:06d}_{1:06d}.npz".format(start, stop))),
        })
    chunk_hashes = []
    pending_tasks = []
    for task in tasks:
        chunk_path = Path(task["output_path"])
        if chunk_path.is_file():
            with np.load(chunk_path, allow_pickle=False) as archive:
                chunk_meta = json.loads(str(archive["metadata_json"].item()))
                if (chunk_meta.get("source_signature") != source_meta["source_signature"]
                        or chunk_meta.get("linear_recovery_slope_v_per_ms") != LINEAR_SLOPE_V_PER_MS):
                    raise ValueError("Existing diagnostic chunk has mismatched provenance: " + str(chunk_path))
                chunk_hashes.append((int(task["start"]), int(task["stop"]), chunk_meta["poisson_raster_sha256"]))
        else:
            pending_tasks.append(task)
    print("Running {0} remaining linear-RDA chunks across {1} workers.".format(len(pending_tasks), workers), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_linear_chunk, task) for task in pending_tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            start, stop, raster_hash = future.result()
            chunk_hashes.append((start, stop, raster_hash))
            if completed % 10 == 0 or completed == len(pending_tasks):
                print("Completed remaining linear-RDA chunks {0}/{1}.".format(completed, len(pending_tasks)), flush=True)
    chunk_hashes.sort()
    config = load_rtp_config(RTP_CONFIG_PATH, DATASET_ID, variant="small")
    seed_library = load_seed_library(SEED_LIBRARY_PATH)
    manifest = {
        "schema": "concentration_transfer_linear_rda_diagnostic_v1",
        "dataset_id": DATASET_ID, "variant": "small", "repetition_id": REPETITION_ID,
        "repetition_seed": int(seed_library.master_seed(REPETITION_ID)),
        "training_range_id": RANGE_ID, "training_range": RANGE_LABEL,
        "source_run_id": SOURCE_RUN_ID, "source_path": str(SOURCE_PATH.relative_to(REPO_ROOT)),
        "source_signature": source_meta["source_signature"],
        "source_sha256": _sha256(SOURCE_PATH),
        "rtp_config_path": str(RTP_CONFIG_PATH.relative_to(REPO_ROOT)),
        "rtp_config_sha256": _sha256(RTP_CONFIG_PATH),
        "seed_library_sha256": _sha256(SEED_LIBRARY_PATH),
        "rda_recovery": "constant_slope_toward_zero_after_reset",
        "linear_recovery_slope_v_per_ms": LINEAR_SLOPE_V_PER_MS,
        "dt_ms": config.dt_ms, "duration_ms": config.duration_ms,
        "readout_window_ms": [500.0, 1000.0],
        "chunk_size": CHUNK_SIZE, "n_chunks": len(tasks), "n_samples": n_samples,
        "chunk_poisson_hashes": [
            {"start": a, "stop": b, "sha256": h} for a, b, h in chunk_hashes
        ],
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUTPUT_DIR / "linear_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    feature_manifest = {
        **manifest,
        "dataset_id": DATASET_ID, "repetition_id": REPETITION_ID,
        "repetition_seed": int(seed_library.master_seed(REPETITION_ID)),
        "variant": "small", "run_action": "fresh_diagnostic_run",
    }
    (OUTPUT_DIR / "linear_rtp_small" / "run_manifest.json").write_text(
        json.dumps(feature_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print("Linear frontend complete; running the Notebook 07 RF/SVM grid for linear and saved exponential RTP.", flush=True)
    result = _classification_protocol(OUTPUT_DIR / "linear_rtp_small")
    (OUTPUT_DIR / "experiment_summary.json").write_text(
        json.dumps({
            "schema": "linear_rda_concentration_probe_summary_v1",
            "diagnostic_only": True,
            "linear_run_manifest": manifest,
            "split": {k: result[k] for k in (
                "split_seed", "train_count", "validation_count", "in_range_test_count", "outside_count",
            )},
            "selected_models": result["selected_models"],
            "metrics": result["metrics"],
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print("Saved diagnostic results under {0}".format(OUTPUT_DIR.relative_to(REPO_ROOT)), flush=True)
    for row in result["metrics"]:
        print("{frontend} | {model} | {evaluation_group}: accuracy={accuracy:.4f}, macro-F1={macro_f1_six_classes:.4f}, n={n_samples}".format(**row), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    run(args.workers)


if __name__ == "__main__":
    main()
