"""Spawn-safe BPTT tasks for the parallel 02 notebook cell."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from pathlib import Path

# Spawned notebook workers must configure cuBLAS before importing PyTorch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from .config import load_bptt_experiment_config
from .exports import export_bptt_hidden_counts
from .poisson_input_cache import prepare_bptt_poisson_input_cache
from .training import train_and_select_bptt_checkpoint


def run_bptt_notebook_task(
    task_number: int,
    dataset_id: str,
    repetition_id: int,
    architecture_key: str,
    source_path: str,
    result_root: str,
    config_path: str,
    event_queue,
) -> dict[str, str]:
    """Train and export one model, sending small progress records to the notebook."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    def report(action: str, **details) -> None:
        event_queue.put({"task_number": task_number, "action": action, **details})

    root = Path(result_root)
    experiment = load_bptt_experiment_config(dataset_id, config_path=config_path)
    architecture = experiment.architectures[architecture_key]
    cache_path = root / "bptt" / "cache" / dataset_id / f"repeat_{repetition_id:02d}.npz"
    run_dir = (root / "bptt" / "training" / dataset_id
               / f"repeat_{repetition_id:02d}" / architecture_key)
    feature_path = (root / "features" / architecture_key / dataset_id
                    / f"repeat_{repetition_id:02d}.npz")
    log_path = root / "bptt" / "worker_logs" / f"task_{task_number:02d}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    report("start", dataset_id=dataset_id, repetition_id=repetition_id,
           architecture_key=architecture_key, log=str(log_path))

    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.with_suffix(".lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                prepare_bptt_poisson_input_cache(
                    experiment, repetition_id=repetition_id,
                    source_path=source_path, output_path=cache_path,
                )
                fcntl.flock(lock, fcntl.LOCK_UN)
            report("cache_ready", cache=str(cache_path))

            training_config = dict(experiment.training)
            training_config["device"] = "cuda:0"
            completed_candidates = 0
            completed_epoch = 0
            progress_path = run_dir / "training_progress.pt"
            epoch_path = run_dir / "candidate_epoch_progress.pt"
            if progress_path.is_file():
                progress = torch.load(progress_path, map_location="cpu", weights_only=False)
                completed_candidates = int(progress.get("completed_candidate_count", 0))
            if epoch_path.is_file():
                progress = torch.load(epoch_path, map_location="cpu", weights_only=False)
                if int(progress.get("candidate_index", -1)) == completed_candidates:
                    completed_epoch = int(progress.get("completed_epoch", 0))
            if completed_candidates or completed_epoch:
                report("resume", completed_candidates=completed_candidates,
                       completed_epoch=completed_epoch)

            def epoch_progress(candidate, candidates, epoch, epochs, row):
                report(
                    "epoch", candidate=int(candidate), candidates=int(candidates),
                    epoch=int(epoch), epochs=int(epochs),
                    training_loss=float(row["training_loss"]),
                    validation_accuracy=float(row["validation_accuracy"]),
                )

            summary = train_and_select_bptt_checkpoint(
                experiment.dataset, architecture["id"], cache_path, run_dir,
                training_config, sparse_init_mode=architecture["sparse_init_mode"],
                resume=True, epoch_progress_callback=epoch_progress,
            )
            checkpoint_path = Path(summary["checkpoint"]).resolve()
            report("export_start", checkpoint=str(checkpoint_path))
            export_bptt_hidden_counts(
                experiment.dataset, architecture["id"], cache_path,
                checkpoint_path, feature_path, device="cpu",
            )
            report("complete", checkpoint=str(checkpoint_path), feature=str(feature_path))

    return {
        "cache": str(cache_path),
        "checkpoint": str(checkpoint_path),
        "feature": str(feature_path),
        "summary": json.dumps({
            "selected_validation_accuracy": summary["selected"]["validation_accuracy"],
            "selected_candidate_index": summary["selected"]["candidate_index"],
        }),
    }
