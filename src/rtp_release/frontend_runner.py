"""Chunked formal RTP simulation; inputs and configuration are supplied by callers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from experiment_release.snapshots import prepare_snapshot_directory, sha256_file
from .data import DATASET_IDS, REPO_ROOT
from .poisson_inputs import generate_hc_trial_chunk, generate_sensor_poisson_chunk
from .rtp_frontend import RTPFrontendConfig, pack_spike_events, simulate_rtp_frontend
from .seed_library import load_seed_library


SRC_ROOT = REPO_ROOT / "src"
RESULTS_ROOT = REPO_ROOT / "results"
SEED_LIBRARY_PATH = REPO_ROOT / "config" / "formal_poisson_seed_library.json"
_PAIR_DELAY_GRID_FIELDS = {"pair_strides", "delay_min_ms", "delay_max_ms", "delay_step_ms"}


class _CommandLineProgress:
    """Small dependency-free progress reporter for terminal and Slurm runs."""

    def __init__(self) -> None:
        self._status = ""
        self._completed = 0

    def set_description(self, value: str) -> None:
        print(value, flush=True)

    def set_chunk_status(self, index: int, total: int, status: str) -> None:
        self._status = f"{index}/{total} {status}"

    def update(self, amount: int) -> None:
        self._completed += int(amount)
        print(
            f"RTP chunks {self._completed}/{self._total} | {self._status}",
            flush=True,
        )

    def set_total(self, total: int) -> None:
        self._total = int(total)


def load_rtp_config(
    path: str | Path, dataset_id: str, variant: str = "small"
) -> RTPFrontendConfig:
    """Load one dataset and size variant from the shared RTP config file."""
    if variant not in ("small", "large"):
        raise ValueError("variant must be 'small' or 'large'")
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError("RTP config does not exist: " + str(config_path))
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        dataset_variants = payload["datasets"][dataset_id]
        small_parameters = dataset_variants["small"]["parameters"]
        large_parameters = dataset_variants["large"]["parameters"]
        entry = dataset_variants[variant]
        values = dict(entry["parameters"])
    except (KeyError, TypeError) as error:
        raise ValueError(
            "RTP config has no valid {0} entry for dataset: {1}".format(variant, dataset_id)
        ) from error
    all_parameter_names = set(small_parameters) | set(large_parameters)
    shared_fields = all_parameter_names - _PAIR_DELAY_GRID_FIELDS
    if any(small_parameters.get(name) != large_parameters.get(name) for name in shared_fields):
        raise ValueError("Small and large RTP configs may differ only in the pair-delay grid")
    if entry.get("n_subnets") != 5 or values.get("n_subnets") != 5:
        raise ValueError("Main RTP config must use n_subnets=5 for " + dataset_id)
    allowed = {field.name for field in fields(RTPFrontendConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError("Unknown RTP config fields for {0}: {1}".format(dataset_id, sorted(unknown)))
    values["pair_strides"] = tuple(values["pair_strides"])
    return RTPFrontendConfig(**values)


def create_timestamped_result_dir(label: str = "rtp") -> Path:
    """Create a fresh results/<timestamp> directory for one formal run."""
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    root = RESULTS_ROOT / (timestamp + "_" + _safe_label(label))
    suffix = 1
    candidate = root
    while candidate.exists():
        candidate = RESULTS_ROOT / (root.name + "_" + str(suffix))
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def run_dataset_frontend(
    *,
    dataset_id: str,
    source_path: str | Path,
    output_dir: str | Path,
    repetition_id: int,
    config_path: str | Path,
    variant: str = "small",
    seed_library_path: str | Path = SEED_LIBRARY_PATH,
    chunk_size: int = 16,
    record_reset_events: bool = False,
    progress: Any | None = None,
) -> Path:
    """Generate seeded Poisson chunks and run the RTP frontend for one repetition."""
    if dataset_id not in DATASET_IDS:
        raise ValueError("Unsupported formal RTP dataset: " + str(dataset_id))
    if int(repetition_id) not in range(1, 6):
        raise ValueError("repetition_id must be in 1..5")
    if isinstance(chunk_size, bool) or int(chunk_size) <= 0:
        raise ValueError("chunk_size must be a positive integer")

    source_path = Path(source_path).resolve()
    output_dir = Path(output_dir).resolve()
    config_path = Path(config_path).resolve()
    seed_library_path = Path(seed_library_path).resolve()
    _require_under(output_dir, RESULTS_ROOT.resolve(), "simulation output")
    _require_under(source_path, RESULTS_ROOT.resolve(), "prepared dataset source")
    if not source_path.is_file():
        raise FileNotFoundError("Prepared dataset source does not exist: " + str(source_path))
    config = load_rtp_config(config_path, dataset_id, variant)
    library = load_seed_library(seed_library_path)
    source = np.load(source_path, allow_pickle=False)
    n_samples = int(source["rates_hz"].shape[0])
    if n_samples < 1:
        raise ValueError("Prepared dataset source contains no samples")
    chunk_size = int(chunk_size)
    source_metadata = _read_source_metadata(source)
    snapshot = {
        "schema": "rtp_experiment_snapshot_v1",
        "dataset_id": dataset_id,
        "variant": variant,
        "repetition_id": int(repetition_id),
        "repetition_seed": int(library.master_seed(int(repetition_id))),
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "source_signature": source_metadata.get("source_signature"),
        "source_metadata": source_metadata,
        "rtp_config_path": str(config_path),
        "rtp_config_sha256": sha256_file(config_path),
        "rtp_parameters": {name: getattr(config, name) for name in config.__dataclass_fields__},
        "seed_library_path": str(seed_library_path),
        "seed_library_sha256": sha256_file(seed_library_path),
        "seed_library": json.loads(seed_library_path.read_text(encoding="utf-8")),
        "chunk_size": chunk_size,
        "record_reset_events": bool(record_reset_events),
        "sample_count": n_samples,
        "poisson_seed_derivation": "repetition master seed plus dataset/sample/subnet stream key",
    }
    output_dir, run_action = prepare_snapshot_directory(output_dir, snapshot, label="rtp")
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = output_dir / "chunks"
    chunks_dir.mkdir(exist_ok=True)

    started_at = time.time()
    n_chunks = (n_samples + chunk_size - 1) // chunk_size
    if progress is not None:
        if hasattr(progress, "set_total"):
            progress.set_total(n_chunks)
        progress.set_description(
            "{0} | repetition {1} | {2} | {3}/{4} chunks | {5}".format(
                dataset_id, repetition_id, variant, 0, n_chunks, run_action,
            )
        )
    for chunk_index, start in enumerate(range(0, n_samples, chunk_size), start=1):
        stop = min(start + chunk_size, n_samples)
        chunk_path = chunks_dir / ("{0:06d}_{1:06d}.npz".format(start, stop))
        if _rtp_chunk_is_valid(chunk_path, source, start, stop, record_reset_events):
            if progress is not None:
                progress.set_chunk_status(chunk_index, n_chunks, "reused")
                progress.update(1)
            continue
        if progress is not None:
            progress.set_chunk_status(chunk_index, n_chunks, "running")
        _run_chunk_subprocess(
            dataset_id=dataset_id,
            source_path=source_path,
            output_path=chunk_path,
            repetition_id=int(repetition_id),
            config_path=config_path,
            variant=variant,
            seed_library_path=seed_library_path,
            start=start,
            stop=stop,
            record_reset_events=record_reset_events,
        )
        if progress is not None:
            progress.set_chunk_status(chunk_index, n_chunks, "complete")
            progress.update(1)

    manifest = {
        "schema": "formal_rtp_run_v1",
        "archive_schema": "sparse_spike_events_v1",
        "dataset_id": dataset_id,
        "variant": variant,
        "repetition_id": int(repetition_id),
        "repetition_seed": library.master_seed(int(repetition_id)),
        "source_path": str(source_path.relative_to(REPO_ROOT)),
        "source_signature": source_metadata.get("source_signature"),
        "config_path": str(config_path.relative_to(REPO_ROOT)) if config_path.is_relative_to(REPO_ROOT) else str(config_path),
        "config_sha256": _sha256(config_path),
        "seed_library": str(seed_library_path.relative_to(REPO_ROOT)) if seed_library_path.is_relative_to(REPO_ROOT) else str(seed_library_path),
        "seed_library_sha256": _sha256(seed_library_path),
        "experiment_snapshot": str((output_dir / "experiment_snapshot.json").resolve()),
        "run_action": run_action,
        "poisson_seed_derivation": "repetition master seed plus dataset/sample/subnet stream key in formal_poisson_seed_library.json",
        "n_samples": n_samples,
        "chunk_size": chunk_size,
        "started_unix_time": started_at,
        "completed_unix_time": time.time(),
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def _rtp_chunk_is_valid(
    path: Path, source: Any, start: int, stop: int, require_reset_events: bool = False,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = (
                "sample_ids", "targets", "n_cd", "n_rda", "time_steps", "dt_ms",
                "cd_event_offsets", "cd_event_feature_indices", "cd_event_time_steps",
                "rda_event_offsets", "rda_event_feature_indices", "rda_event_time_steps",
            )
            if any(name not in archive.files for name in required):
                return False
            if require_reset_events and any(
                name not in archive.files for name in (
                    "reset_event_offsets", "reset_event_feature_indices", "reset_event_time_steps", "n_reset",
                )
            ):
                return False
            sample_ids = np.asarray(archive["sample_ids"])
            targets = np.asarray(archive["targets"])
            n_cd = int(archive["n_cd"].item())
            n_rda = int(archive["n_rda"].item())
            time_steps = int(archive["time_steps"].item())
            dt_ms = float(archive["dt_ms"].item())
            cd_offsets = np.asarray(archive["cd_event_offsets"])
            cd_features = np.asarray(archive["cd_event_feature_indices"])
            cd_steps = np.asarray(archive["cd_event_time_steps"])
            rda_offsets = np.asarray(archive["rda_event_offsets"])
            rda_features = np.asarray(archive["rda_event_feature_indices"])
            rda_steps = np.asarray(archive["rda_event_time_steps"])
            return (
                sample_ids.shape == (stop - start,)
                and targets.shape == sample_ids.shape
                and np.array_equal(sample_ids, source["sample_ids"][start:stop])
                and np.array_equal(targets, source["targets"][start:stop])
                and n_cd > 0 and n_rda > 0 and time_steps > 0 and np.isfinite(dt_ms) and dt_ms > 0
                and cd_offsets.shape == (stop - start + 1,)
                and rda_offsets.shape == (stop - start + 1,)
                and cd_offsets[0] == 0 and cd_offsets[-1] == cd_features.size == cd_steps.size
                and rda_offsets[0] == 0 and rda_offsets[-1] == rda_features.size == rda_steps.size
                and np.all(np.diff(cd_offsets) >= 0) and np.all(np.diff(rda_offsets) >= 0)
                and np.all((cd_features >= 0) & (cd_features < n_cd))
                and np.all((rda_features >= 0) & (rda_features < n_rda))
                and np.all((cd_steps >= 0) & (cd_steps < time_steps))
                and np.all((rda_steps >= 0) & (rda_steps < time_steps))
            )
    except (OSError, ValueError, KeyError):
        return False


def _run_chunk_subprocess(
    *,
    dataset_id: str,
    source_path: Path,
    output_path: Path,
    repetition_id: int,
    config_path: Path,
    variant: str,
    seed_library_path: Path,
    start: int,
    stop: int,
    record_reset_events: bool = False,
) -> None:
    command = [
        sys.executable,
        "-m", "rtp_release.frontend_runner",
        "--worker",
        "--dataset", dataset_id,
        "--source", str(source_path),
        "--output", str(output_path),
        "--repetition", str(repetition_id),
        "--config", str(config_path),
        "--variant", variant,
        "--seed-library", str(seed_library_path),
        "--start", str(start),
        "--stop", str(stop),
    ]
    if record_reset_events:
        command.append("--record-reset-events")
    python_paths = [str(SRC_ROOT)]
    inherited = os.environ.get("PYTHONPATH")
    if inherited:
        python_paths.append(inherited)
    environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(python_paths),
    }
    completed = subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "RTP chunk {0}:{1} failed:\n{2}".format(start, stop, completed.stderr)
        )


def _run_worker(
    *,
    dataset_id: str,
    source_path: Path,
    output_path: Path,
    repetition_id: int,
    config_path: Path,
    variant: str,
    seed_library_path: Path,
    start: int,
    stop: int,
    record_reset_events: bool = False,
) -> None:
    source = np.load(source_path, allow_pickle=False)
    rates = np.asarray(source["rates_hz"])
    targets = np.asarray(source["targets"])
    sample_ids = np.asarray(source["sample_ids"])
    if not 0 <= start < stop <= rates.shape[0]:
        raise ValueError("Invalid RTP chunk bounds")
    config = load_rtp_config(config_path, dataset_id, variant)
    library = load_seed_library(seed_library_path)
    if dataset_id == "hc_odor_dataset":
        poisson = generate_hc_trial_chunk(
            rates[start:stop],
            targets[start:stop],
            sample_ids[start:stop],
            source["subset_ids"][start:stop],
            source["trial_indices"][start:stop],
            library,
            repetition_id=repetition_id,
            n_subnets=config.n_subnets,
            duration_ms=config.duration_ms,
            dt_ms=config.dt_ms,
        )
    else:
        poisson = generate_sensor_poisson_chunk(
            rates[start:stop],
            targets[start:stop],
            sample_ids[start:stop],
            library,
            dataset=dataset_id,
            repetition_id=repetition_id,
            n_subnets=config.n_subnets,
            duration_ms=config.duration_ms,
            dt_ms=config.dt_ms,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_dir = output_path.parent / ("_cpp_" + output_path.stem)
    if build_dir.exists():
        shutil.rmtree(build_dir)
    try:
        result = simulate_rtp_frontend(
            poisson.rasters,
            config,
            cpp_build_directory=build_dir,
            record_reset_events=record_reset_events,
        )
        cd_offsets, cd_features, cd_steps = pack_spike_events(result.cd_events)
        rda_offsets, rda_features, rda_steps = pack_spike_events(result.rda_events)
        reset_archive = {}
        if result.reset_events is not None:
            reset_offsets, reset_features, reset_steps = pack_spike_events(result.reset_events)
            reset_archive = {
            "reset_event_offsets": reset_offsets,
            "reset_event_feature_indices": reset_features,
            "reset_event_time_steps": reset_steps,
            "n_reset": np.asarray(result.reset_spike_counts.shape[1], dtype=np.int32),
            }
        np.savez_compressed(
            output_path,
            sample_ids=poisson.sample_ids,
            targets=poisson.labels,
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
            **reset_archive,
        )
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


def _read_source_metadata(source: Any) -> dict[str, Any]:
    if "metadata_json" not in source:
        return {}
    return json.loads(str(source["metadata_json"].item()))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_under(path: Path, parent: Path, label: str) -> None:
    if not path.is_relative_to(parent):
        raise ValueError("{0} must be inside {1}".format(label, parent))


def _safe_label(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in value.strip())
    return cleaned.strip("_") or "rtp"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASET_IDS)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repetition", required=True, type=int)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--variant", choices=("small", "large"), default="small")
    parser.add_argument("--seed-library", type=Path, default=SEED_LIBRARY_PATH)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--record-reset-events", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.worker:
        if args.start is None or args.stop is None:
            raise ValueError("Worker requires --start and --stop")
        _run_worker(
            dataset_id=args.dataset,
            source_path=args.source,
            output_path=args.output,
            repetition_id=args.repetition,
            config_path=args.config,
            variant=args.variant,
            seed_library_path=args.seed_library,
            start=args.start,
            stop=args.stop,
            record_reset_events=args.record_reset_events,
        )
        return
    run_dataset_frontend(
        dataset_id=args.dataset,
        source_path=args.source,
        output_dir=args.output,
        repetition_id=args.repetition,
        config_path=args.config,
        variant=args.variant,
        seed_library_path=args.seed_library,
        chunk_size=args.chunk_size,
        record_reset_events=args.record_reset_events,
        progress=_CommandLineProgress(),
    )


if __name__ == "__main__":
    main()
