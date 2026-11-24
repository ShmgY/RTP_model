"""Export hidden RDA/CD spike counts from frozen formal BPTT checkpoints."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .lif_architectures import DENSE, FORMAL_SPARSE_INIT, TOPOLOGY_MATCHED, build_bptt_model
from .poisson_input_cache import load_bptt_poisson_input_cache


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
_ARCHITECTURES = {DENSE, TOPOLOGY_MATCHED}


def export_bptt_hidden_counts(
    dataset_config: Any,
    architecture: str,
    cache_path: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 32,
) -> Path:
    """Run a frozen BPTT model and save per-neuron RDA/CD counts with split IDs."""
    if architecture not in _ARCHITECTURES:
        raise ValueError("architecture must be topology_matched or dense")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    cache_file = Path(cache_path).resolve()
    checkpoint_file = Path(checkpoint_path).resolve()
    output = Path(output_path).resolve()
    _require_under(cache_file, RESULTS_ROOT.resolve(), "BPTT cache")
    _require_under(checkpoint_file, RESULTS_ROOT.resolve(), "BPTT checkpoint")
    _require_under(output, RESULTS_ROOT.resolve(), "hidden-count output")

    cache = load_bptt_poisson_input_cache(cache_file)
    payload = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
        raise ValueError("BPTT checkpoint must contain a state_dict")
    for key, value in (
        ("dataset_id", cache.dataset_id),
        ("architecture", architecture),
        ("repetition_id", cache.repetition_id),
        ("split_seed", cache.split_seed),
    ):
        if payload.get(key) != value:
            raise ValueError("BPTT checkpoint does not match cache " + key)
    model_spec = payload.get("model_spec", {})
    dropout = float(model_spec.get("hidden_to_output_dropout", 0.0))
    sparse_init_mode = str(payload.get("sparse_init_mode", FORMAL_SPARSE_INIT))
    torch_device = torch.device(device)
    if torch_device.type != "cpu":
        raise ValueError("BPTT hidden-count export is CPU-only; CUDA is reserved for CM-SNN/FC-SNN BPTT training")
    model = build_bptt_model(
        dataset_config,
        architecture,
        device=torch_device,
        hidden_to_output_dropout=dropout,
        sparse_init_mode=sparse_init_mode,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()

    metadata = {
        "schema": "formal_bptt_layer_count_archive_v2",
        "dataset_id": cache.dataset_id,
        "architecture": architecture,
        "repetition_id": cache.repetition_id,
        "split_seed": cache.split_seed,
        "input_cache": str(cache_file),
        "checkpoint": str(checkpoint_file),
        "checkpoint_sha256": _sha256(checkpoint_file),
        "feature_key": "cd_counts",
        "layer_count_keys": {"rda": "rda_counts", "cd": "cd_counts"},
        "source_cache_metadata": cache.metadata,
    }
    if output.is_file():
        try:
            with np.load(output, allow_pickle=False) as archive:
                existing_metadata = json.loads(str(archive["metadata_json"].item()))
                existing_rda = np.asarray(archive["rda_counts"])
                existing_cd = np.asarray(archive["cd_counts"])
                existing_targets = np.asarray(archive["targets"])
                existing_splits = np.asarray(archive["split_ids"])
                existing_ids = np.asarray(archive["sample_ids"])
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            # A corrupt archive can be safely rebuilt.
            pass
        else:
            metadata_matches = all(existing_metadata.get(key) == value for key, value in metadata.items())
            arrays_match = (
                existing_rda.ndim == 2 and existing_cd.ndim == 2
                and existing_rda.dtype == np.uint16 and existing_cd.dtype == np.uint16
                and existing_rda.shape[0] == cache.spikes.shape[0]
                and existing_cd.shape[0] == cache.spikes.shape[0]
                and np.array_equal(existing_targets, cache.targets)
                and np.array_equal(existing_splits, cache.split_ids)
                and np.array_equal(existing_ids, cache.sample_ids)
            )
            if metadata_matches and arrays_match:
                return output
            raise FileExistsError(
                "Hidden-count archive already exists for different inputs or settings; "
                "use a new experiment result folder instead of replacing it: " + str(output)
            )

    rda_rows, cd_rows = [], []
    with torch.inference_mode():
        for start in range(0, cache.spikes.shape[0], batch_size):
            spikes = torch.as_tensor(cache.spikes[start:start + batch_size], device=torch_device)
            _, hidden_counts = model.forward_with_layer_counts(spikes)
            rda_rows.append(hidden_counts["rda"].cpu().numpy())
            cd_rows.append(hidden_counts["cd"].cpu().numpy())
    rda_counts = np.concatenate(rda_rows, axis=0).astype(np.uint16, copy=False)
    cd_counts = np.concatenate(cd_rows, axis=0).astype(np.uint16, copy=False)
    metadata["layer_widths"] = {"rda": int(rda_counts.shape[1]), "cd": int(cd_counts.shape[1])}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            rda_counts=rda_counts,
            cd_counts=cd_counts,
            targets=cache.targets,
            split_ids=cache.split_ids,
            sample_ids=cache.sample_ids,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def export_bptt_hidden_raster_events(
    dataset_config: Any,
    architecture: str,
    cache_path: str | Path,
    checkpoint_path: str | Path,
    hidden_count_path: str | Path,
    output_path: str | Path,
    *,
    batch_size: int = 16,
) -> Path:
    """Replay a frozen BPTT model and store exact CD spikes as sparse events."""
    if architecture not in _ARCHITECTURES:
        raise ValueError("architecture must be topology_matched or dense")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    cache_file = Path(cache_path).resolve()
    checkpoint_file = Path(checkpoint_path).resolve()
    count_file = Path(hidden_count_path).resolve()
    output = Path(output_path).resolve()
    for path, label in ((cache_file, "BPTT cache"), (checkpoint_file, "BPTT checkpoint"),
                        (count_file, "hidden-count archive"), (output, "hidden-raster output")):
        _require_under(path, RESULTS_ROOT.resolve(), label)

    cache = load_bptt_poisson_input_cache(cache_file)
    payload = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
        raise ValueError("BPTT checkpoint must contain a state_dict")
    for key, value in (("dataset_id", cache.dataset_id), ("architecture", architecture),
                       ("repetition_id", cache.repetition_id), ("split_seed", cache.split_seed)):
        if payload.get(key) != value:
            raise ValueError("BPTT checkpoint does not match cache " + key)
    with np.load(count_file, allow_pickle=False) as archive:
        expected_counts = np.asarray(archive["cd_counts"])
        expected_ids = np.asarray(archive["sample_ids"], dtype=np.int64)
        expected_targets = np.asarray(archive["targets"], dtype=np.int64)
        expected_splits = np.asarray(archive["split_ids"], dtype=np.int8)
    if (not np.array_equal(expected_ids, cache.sample_ids)
            or not np.array_equal(expected_targets, cache.targets)
            or not np.array_equal(expected_splits, cache.split_ids)):
        raise ValueError("Hidden-count archive rows do not match the BPTT input cache")

    metadata = {
        "schema": "formal_bptt_hidden_raster_events_v1",
        "dataset_id": cache.dataset_id, "architecture": architecture,
        "repetition_id": cache.repetition_id, "dt_ms": cache.dt_ms,
        "time_steps": cache.time_steps,
        "readout_window_ms": list(cache.metadata.get("readout_window_ms", ())),
        "input_cache": str(cache_file), "input_cache_sha256": _sha256(cache_file),
        "checkpoint": str(checkpoint_file), "checkpoint_sha256": _sha256(checkpoint_file),
        "hidden_count_archive": str(count_file),
        "hidden_count_archive_sha256": _sha256(count_file),
        "feature_key": "cd_counts",
    }
    if output.is_file():
        try:
            with np.load(output, allow_pickle=False) as archive:
                old_metadata = json.loads(str(archive["metadata_json"].item()))
                arrays_match = all(np.array_equal(archive[key], value) for key, value in (
                    ("cd_counts", expected_counts), ("sample_ids", expected_ids),
                    ("targets", expected_targets), ("split_ids", expected_splits),
                ))
                has_events = {"cd_event_offsets", "cd_event_feature_indices", "cd_event_time_steps"}.issubset(archive.files)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            old_metadata, arrays_match, has_events = None, False, False
        if old_metadata == metadata and arrays_match and has_events:
            return output
        raise FileExistsError("Hidden-raster archive exists for different inputs: " + str(output))

    model_spec = payload.get("model_spec", {})
    model = build_bptt_model(
        dataset_config, architecture, device=torch.device("cpu"),
        hidden_to_output_dropout=float(model_spec.get("hidden_to_output_dropout", 0.0)),
        sparse_init_mode=str(payload.get("sparse_init_mode", FORMAL_SPARSE_INIT)),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    all_counts, sample_parts, feature_parts, time_parts = [], [], [], []
    with torch.inference_mode():
        for start in range(0, cache.spikes.shape[0], batch_size):
            batch = torch.as_tensor(cache.spikes[start:start + batch_size], device="cpu")
            counts, samples, features, times = model.forward_with_cd_events(batch)
            all_counts.append(counts.cpu().numpy())
            sample_parts.append(samples + start)
            feature_parts.append(features)
            time_parts.append(times)
    counts = np.concatenate(all_counts, axis=0).astype(expected_counts.dtype, copy=False)
    if not np.array_equal(counts, expected_counts):
        raise RuntimeError("Replayed hidden raster counts differ from the canonical Notebook 02 counts")
    samples = np.concatenate(sample_parts) if sample_parts else np.empty(0, dtype=np.int32)
    features = np.concatenate(feature_parts) if feature_parts else np.empty(0, dtype=np.uint32)
    times = np.concatenate(time_parts) if time_parts else np.empty(0, dtype=np.uint32)
    offsets = np.concatenate(([0], np.cumsum(np.bincount(samples, minlength=len(cache.sample_ids)), dtype=np.uint64)))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(
            temporary, cd_counts=counts, cd_event_offsets=offsets,
            cd_event_feature_indices=features, cd_event_time_steps=times,
            n_cd=np.asarray(counts.shape[1], dtype=np.int32), targets=cache.targets,
            sample_ids=cache.sample_ids, split_ids=cache.split_ids,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_under(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(label + " must be stored under " + str(root)) from error
