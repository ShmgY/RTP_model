"""Export hidden RDA/CD spike counts from frozen formal BPTT checkpoints."""

from __future__ import annotations

import json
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
    device: str | torch.device = "cuda:0",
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
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("BPTT hidden-count export requires an available CUDA device")
    model = build_bptt_model(
        dataset_config,
        architecture,
        device=torch_device,
        hidden_to_output_dropout=dropout,
        sparse_init_mode=sparse_init_mode,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()

    rda_rows, cd_rows = [], []
    with torch.inference_mode():
        for start in range(0, cache.spikes.shape[0], batch_size):
            spikes = torch.as_tensor(cache.spikes[start:start + batch_size], device=torch_device)
            _, hidden_counts = model.forward_with_layer_counts(spikes)
            rda_rows.append(hidden_counts["rda"].cpu().numpy())
            cd_rows.append(hidden_counts["cd"].cpu().numpy())
    rda_counts = np.concatenate(rda_rows, axis=0).astype(np.uint16, copy=False)
    cd_counts = np.concatenate(cd_rows, axis=0).astype(np.uint16, copy=False)
    metadata = {
        "schema": "formal_bptt_layer_count_archive_v2",
        "dataset_id": cache.dataset_id,
        "architecture": architecture,
        "repetition_id": cache.repetition_id,
        "split_seed": cache.split_seed,
        "input_cache": str(cache_file),
        "checkpoint": str(checkpoint_file),
        "feature_key": "cd_counts",
        "layer_count_keys": {"rda": "rda_counts", "cd": "cd_counts"},
        "layer_widths": {"rda": int(rda_counts.shape[1]), "cd": int(cd_counts.shape[1])},
        "source_cache_metadata": cache.metadata,
    }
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


def _require_under(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(label + " must be stored under " + str(root)) from error
