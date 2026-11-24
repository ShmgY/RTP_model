"""Run the paired full RDA recovery-law ablation for concentration transfer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "runners"))
import run_linear_rda_concentration_probe as probe

SOURCE_RUN_ID = probe.SOURCE_RUN_ID
SOURCE_RUN = probe.RESULTS_ROOT / "concentration_transfer" / SOURCE_RUN_ID
OUTPUT_ROOT = probe.RESULTS_ROOT / "concentration_transfer" / "diagnostics_rda_decay"
RANGES = (
    ("range_10_50", "[10, 50]", 0),
    ("range_50_90", "(50, 90]", 1),
    ("range_90_130", "(90, 130]", 2),
)
REPETITIONS = tuple(range(1, 6))
SLOPE = 0.0105


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty CSV: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _condition_paths(range_id: str, rep: int, output: Path) -> tuple[Path, Path, Path, Path]:
    condition = output / range_id / ("repeat_{0:02d}".format(rep))
    source = SOURCE_RUN / "prepared_sources" / range_id / ("repeat_{0:02d}.npz".format(rep))
    baseline = SOURCE_RUN / "rtp_small" / range_id / ("repeat_{0:02d}".format(rep))
    linear = condition / "linear_rtp_small"
    return condition, source, baseline, linear


def _condition_tasks(condition: dict[str, Any]) -> list[dict[str, Any]]:
    with __import__("numpy").load(condition["source"], allow_pickle=False) as source:
        n_samples = int(source["rates_hz"].shape[0])
    chunks_dir = condition["linear"] / "chunks"
    return [
        {
            "start": start,
            "stop": min(start + probe.CHUNK_SIZE, n_samples),
            "source_path": str(condition["source"]),
            "output_path": str(chunks_dir / ("{0:06d}_{1:06d}.npz".format(
                start, min(start + probe.CHUNK_SIZE, n_samples),
            ))),
            "repetition_id": condition["repetition_id"],
            "range_id": condition["range_id"],
            "range_label": condition["range_label"],
            "range_index": condition["range_index"],
        }
        for start in range(0, n_samples, probe.CHUNK_SIZE)
    ]


def _write_condition_manifest(condition: dict[str, Any], tasks: list[dict[str, Any]], hashes: list[tuple[int, int, str]]) -> dict[str, Any]:
    import numpy as np

    with np.load(condition["source"], allow_pickle=False) as source:
        source_meta = json.loads(str(source["metadata_json"].item()))
        n_samples = int(source["rates_hz"].shape[0])
    config = probe.load_rtp_config(probe.RTP_CONFIG_PATH, probe.DATASET_ID, variant="small")
    library = probe.load_seed_library(probe.SEED_LIBRARY_PATH)
    manifest = {
        "schema": "concentration_transfer_linear_rda_ablation_v1",
        "dataset_id": probe.DATASET_ID,
        "variant": "small",
        "repetition_id": condition["repetition_id"],
        "repetition_seed": int(library.master_seed(condition["repetition_id"])),
        "training_range_id": condition["range_id"],
        "training_range": condition["range_label"],
        "source_run_id": SOURCE_RUN_ID,
        "source_path": str(condition["source"].relative_to(probe.REPO_ROOT)),
        "source_signature": source_meta["source_signature"],
        "source_sha256": _sha256(condition["source"]),
        "baseline_feature_path": str(condition["baseline"].relative_to(probe.REPO_ROOT)),
        "baseline_manifest_sha256": _sha256(condition["baseline"] / "run_manifest.json"),
        "rtp_config_sha256": _sha256(probe.RTP_CONFIG_PATH),
        "seed_library_sha256": _sha256(probe.SEED_LIBRARY_PATH),
        "rda_recovery": "constant_slope_toward_zero_after_reset",
        "linear_recovery_slope_v_per_ms": SLOPE,
        "dt_ms": config.dt_ms,
        "duration_ms": config.duration_ms,
        "readout_window_ms": [500.0, 1000.0],
        "chunk_size": probe.CHUNK_SIZE,
        "n_chunks": len(tasks),
        "n_samples": n_samples,
        "chunk_poisson_hashes": [
            {"start": start, "stop": stop, "sha256": digest}
            for start, stop, digest in sorted(hashes)
        ],
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (condition["path"] / "linear_run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    feature_manifest = {
        **manifest,
        "run_action": "fresh_paired_linear_rda_ablation",
        "archive_schema": "sparse_spike_events_v1",
    }
    (condition["linear"] / "run_manifest.json").write_text(
        json.dumps(feature_manifest, indent=2) + "\n", encoding="utf-8",
    )
    return manifest


def _run_classification(condition: dict[str, Any]) -> dict[str, Any]:
    result = probe._classification_protocol(
        condition["linear"], source_path=condition["source"],
        baseline_feature_path=condition["baseline"],
        repetition_id=condition["repetition_id"], range_id=condition["range_id"],
        range_label=condition["range_label"], range_index=condition["range_index"],
        output_dir=condition["path"],
    )
    summary = {
        "training_range_id": condition["range_id"],
        "training_range": condition["range_label"],
        "repetition_id": condition["repetition_id"],
        "split": {key: result[key] for key in (
            "split_seed", "train_count", "validation_count", "in_range_test_count", "outside_count",
        )},
        "selected_models": result["selected_models"],
        "metrics": result["metrics"],
    }
    (condition["path"] / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    return summary


def run(workers: int, classifier_workers: int, output_id: str, chunk_size: int = 256) -> Path:
    import numpy as np

    if chunk_size < 64:
        raise ValueError("--chunk-size must be at least 64")
    probe.CHUNK_SIZE = int(chunk_size)

    output = OUTPUT_ROOT / output_id
    if (output / "experiment_summary.json").is_file():
        raise FileExistsError("Refusing to overwrite a completed ablation directory: " + str(output))
    resuming = output.exists()
    output.mkdir(parents=True, exist_ok=True)
    conditions = []
    for range_id, label, range_index in RANGES:
        for rep in REPETITIONS:
            condition_path, source, baseline, linear = _condition_paths(range_id, rep, output)
            if not source.is_file() or not (baseline / "run_manifest.json").is_file():
                raise FileNotFoundError("Missing frozen source or exponential RTP archive for " + range_id + " repeat " + str(rep))
            condition_path.mkdir(parents=True, exist_ok=True)
            linear.mkdir(parents=True, exist_ok=True)
            condition = {
                "path": condition_path, "source": source, "baseline": baseline, "linear": linear,
                "range_id": range_id, "range_label": label, "range_index": range_index,
                "repetition_id": rep,
            }
            with np.load(source, allow_pickle=False) as archive:
                condition["source_signature"] = json.loads(str(archive["metadata_json"].item()))["source_signature"]
            conditions.append(condition)

    all_tasks = []
    for condition in conditions:
        condition["tasks"] = _condition_tasks(condition)
        all_tasks.extend(condition["tasks"])
    expected_chunk_paths = {str(Path(task["output_path"]).resolve()) for task in all_tasks}
    if resuming:
        for condition in conditions:
            chunks_dir = condition["linear"] / "chunks"
            if not chunks_dir.exists():
                continue
            for old_chunk in chunks_dir.glob("*.npz"):
                if str(old_chunk.resolve()) not in expected_chunk_paths:
                    archive_dir = condition["linear"] / "chunks_size64_partial"
                    archive_dir.mkdir(parents=True, exist_ok=True)
                    destination = archive_dir / old_chunk.name
                    if destination.exists():
                        raise FileExistsError("Refusing to replace preserved partial chunk: " + str(destination))
                    old_chunk.rename(destination)
    (output / "run_status.json").write_text(json.dumps({
        "status": "frontend_running", "n_conditions": len(conditions),
        "n_chunks": len(all_tasks), "workers": workers, "slope_v_per_ms": SLOPE,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n", encoding="utf-8")
    print("Running {0} linear-RDA chunks across {1} workers for {2} paired conditions.".format(
        len(all_tasks), workers, len(conditions)), flush=True)
    hashes: dict[str, list[tuple[int, int, str]]] = {str(c["path"]): [] for c in conditions}
    pending = []
    for task in all_tasks:
        chunk = Path(task["output_path"])
        if chunk.exists():
            try:
                with np.load(chunk, allow_pickle=False) as archive:
                    meta = json.loads(str(archive["metadata_json"].item()))
                    with np.load(task["source_path"], allow_pickle=False) as source:
                        valid = (
                            meta.get("source_signature") == json.loads(str(source["metadata_json"].item())).get("source_signature")
                            and meta.get("linear_recovery_slope_v_per_ms") == SLOPE
                            and np.array_equal(archive["sample_ids"], source["sample_ids"][task["start"]:task["stop"]])
                            and np.array_equal(archive["targets"], source["targets"][task["start"]:task["stop"]])
                        )
                if not valid:
                    raise ValueError("Chunk provenance or paired row coverage differs")
                condition = next(c for c in conditions if c["range_id"] == task["range_id"] and c["repetition_id"] == task["repetition_id"])
                hashes[str(condition["path"])].append((task["start"], task["stop"], meta["poisson_raster_sha256"]))
            except Exception as error:
                partial = chunk.with_name(chunk.name + ".partial")
                if partial.exists():
                    raise RuntimeError("Cannot quarantine interrupted chunk; partial path already exists: " + str(partial)) from error
                chunk.rename(partial)
                pending.append(task)
        else:
            pending.append(task)
    print("Resuming {0}: {1} of {2} chunks are already complete.".format(
        resuming, len(all_tasks) - len(pending), len(all_tasks)), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(probe._run_linear_chunk, task): task for task in pending}
        for count, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            start, stop, raster_sha = future.result()
            condition = next(c for c in conditions if c["range_id"] == task["range_id"] and c["repetition_id"] == task["repetition_id"])
            hashes[str(condition["path"])].append((start, stop, raster_sha))
            if count % 25 == 0 or count == len(futures):
                print("Completed linear-RDA chunks {0}/{1}.".format(count, len(futures)), flush=True)
    for condition in conditions:
        condition["manifest"] = _write_condition_manifest(condition, condition["tasks"], hashes[str(condition["path"])])
        expected = len(condition["tasks"])
        if len(hashes[str(condition["path"])]) != expected:
            raise RuntimeError("Incomplete chunk coverage for " + condition["range_id"] + " repeat " + str(condition["repetition_id"]))
        expected_source = condition["source_signature"]
        for task in condition["tasks"]:
            with np.load(task["output_path"], allow_pickle=False) as archive:
                meta = json.loads(str(archive["metadata_json"].item()))
                if meta["source_signature"] != expected_source:
                    raise ValueError("Chunk source signature does not match paired source")

    (output / "run_status.json").write_text(json.dumps({
        "status": "classification_running", "n_conditions": len(conditions),
        "n_chunks": len(all_tasks), "workers": workers,
        "classifier_workers": classifier_workers,
        "frontend_completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n", encoding="utf-8")
    print("Frontend complete; fitting paired RF/SVM grids on {0} classifier workers.".format(classifier_workers), flush=True)
    summaries = []
    # Keep the parallel grid count controlled: every task loads large feature matrices.
    with ProcessPoolExecutor(max_workers=classifier_workers) as pool:
        futures = {pool.submit(_run_classification, condition): condition for condition in conditions}
        for count, future in enumerate(as_completed(futures), 1):
            summary = future.result()
            summaries.append(summary)
            print("Classified paired condition {0}/{1}: {2} repeat {3}.".format(
                count, len(conditions), summary["training_range_id"], summary["repetition_id"]), flush=True)

    metric_rows = [row for summary in summaries for row in summary["metrics"]]
    selected_rows = [row for summary in summaries for row in summary["selected_models"]]
    _write_csv(output / "per_repetition_metrics.csv", metric_rows)
    _write_csv(output / "selected_models.csv", selected_rows)
    aggregate = []
    grouped: dict[tuple[str, str, str, str], list[float]] = {}
    for row in metric_rows:
        key = (row["frontend"], row["training_range_id"], row["model"], row["evaluation_group"])
        grouped.setdefault(key, []).append(float(row["accuracy"]))
    for (frontend, range_id, model, group), values in sorted(grouped.items()):
        aggregate.append({
            "frontend": frontend, "training_range_id": range_id, "model": model,
            "evaluation_group": group, "n_repetitions": len(values),
            "accuracy_mean": float(np.mean(values)), "accuracy_sd": float(np.std(values, ddof=1)),
            "accuracy_mean_sd": "{0:.4f} ± {1:.4f}".format(np.mean(values), np.std(values, ddof=1)),
        })
    _write_csv(output / "aggregate_metrics.csv", aggregate)
    lookup = {(r["frontend"], r["training_range_id"], r["model"], r["evaluation_group"], r["repetition_id"]): float(r["accuracy"]) for r in metric_rows}
    paired = []
    for range_id, label, _ in RANGES:
        for model in ("random_forest", "rbf_svm"):
            for group in ("in_range_test", "outside_range_inference_pooled"):
                deltas = [lookup[("rtp_small_linear", range_id, model, group, rep)] - lookup[("rtp_small_exponential", range_id, model, group, rep)] for rep in REPETITIONS]
                paired.append({
                    "training_range_id": range_id, "training_range": label,
                    "model": model, "evaluation_group": group,
                    "linear_minus_exponential_mean_delta": float(np.mean(deltas)),
                    "linear_minus_exponential_sd_delta": float(np.std(deltas, ddof=1)),
                    "paired_deltas": json.dumps(deltas),
                })
    _write_csv(output / "paired_differences.csv", paired)
    summary = {
        "schema": "linear_rda_concentration_ablation_summary_v1",
        "status": "complete", "source_run_id": SOURCE_RUN_ID,
        "rda_recovery": "constant_slope_toward_zero_after_reset",
        "linear_recovery_slope_v_per_ms": SLOPE,
        "n_conditions": len(conditions), "n_repetitions_per_range": len(REPETITIONS),
        "paired_input_and_split_validation": "passed",
        "readout_window_ms": [500.0, 1000.0],
        "aggregate_metrics": aggregate, "paired_differences": paired,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "run_status.json").write_text(json.dumps({
        "status": "complete", "completed_at_utc": summary["completed_at_utc"],
        "n_conditions": len(conditions), "n_chunks": len(all_tasks),
    }, indent=2) + "\n", encoding="utf-8")
    print("Saved complete linear-RDA ablation to " + str(output), flush=True)
    for row in aggregate:
        print("{training_range_id} | {model} | {evaluation_group} | {frontend}: {accuracy_mean_sd}".format(
            training_range_id=row["training_range_id"], model=row["model"],
            evaluation_group=row["evaluation_group"], frontend=row["frontend"],
            accuracy_mean_sd=row["accuracy_mean_sd"]), flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--classifier-workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--output-id", default="linear_rda_ablation_20261122_0105")
    args = parser.parse_args()
    if args.workers < 1 or args.classifier_workers < 1:
        raise ValueError("Worker counts must be positive")
    run(args.workers, args.classifier_workers, args.output_id, args.chunk_size)


if __name__ == "__main__":
    main()
