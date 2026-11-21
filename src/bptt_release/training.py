"""Clean train/validation selection for one BPTT architecture and repetition."""

from __future__ import annotations

import copy
import json
import os
import random
import sys
from dataclasses import asdict, is_dataclass
from itertools import product
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

# CUDA requires this to be set before the first CUDA context is initialized
# when deterministic algorithms are enabled.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, TensorDataset

from .lif_architectures import FORMAL_SPARSE_INIT, build_bptt_model
from .poisson_input_cache import load_bptt_poisson_input_cache
from experiment_release.snapshots import prepare_snapshot_directory, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"


def default_bptt_training_config() -> dict[str, Any]:
    """Starting GPU training configuration shared by the four dataset drivers."""
    return {
        "epochs": 80,
        "batch_size": 32,
        "gradient_clip_norm": 1.0,
        "learning_rates": (1.0e-3, 3.0e-4),
        "weight_decays": (0.0, 1.0e-4),
        "hidden_to_output_dropouts": (0.0, 0.15, 0.30, 0.45),
        "device": "cuda:0",
        "accelerator": {"type": "cuda_graphs", "enabled": True},
        "progress": True,
        "deterministic": True,
    }


def bptt_selected_hyperparameters(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the validation-selected grid point from one tuning repeat."""
    selected = summary.get("selected", {})
    return {
        "learning_rate": float(selected["learning_rate"]),
        "weight_decay": float(selected["weight_decay"]),
        "hidden_to_output_dropout": float(selected["hidden_to_output_dropout"]),
        "source_repetition_id": int(summary["repetition_id"]),
        "source_split_seed": int(summary["split_seed"]),
        "source_validation_accuracy": float(selected["validation_accuracy"]),
        "source_candidate_index": int(selected["candidate_index"]),
    }


def bptt_fixed_hyperparameter_config(config: Mapping[str, Any], selected: Mapping[str, Any]) -> dict[str, Any]:
    """Collapse this repetition's training grid to its validation-selected point."""
    output = dict(config)
    output["learning_rates"] = (float(selected["learning_rate"]),)
    output["weight_decays"] = (float(selected["weight_decay"]),)
    output["hidden_to_output_dropouts"] = (float(selected["hidden_to_output_dropout"]),)
    output["hyperparameter_protocol"] = "fixed_from_this_repetition_validation_selection"
    return output


def train_and_select_bptt_checkpoint(
    dataset_config: Any,
    architecture: str,
    cache_path: str | Path,
    output_dir: str | Path,
    config: Mapping[str, Any],
    *,
    sparse_init_mode: str = FORMAL_SPARSE_INIT,
    resume: bool = True,
    epoch_progress_callback: Callable[[int, int, int, int, Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train clean candidates and select one checkpoint only on validation."""
    cfg = _resolve_config(config)
    device = _cuda_device(cfg["device"])
    _require_under(Path(cache_path).resolve(), RESULTS_ROOT.resolve(), "BPTT input cache")
    _require_under(Path(output_dir).resolve(), RESULTS_ROOT.resolve(), "BPTT training output")
    cache = load_bptt_poisson_input_cache(cache_path)
    snapshot = {
        "schema": "bptt_experiment_snapshot_v2",
        "reproducibility_policy": "cross_machine_v1",
        "dataset_id": cache.dataset_id,
        "architecture": str(architecture),
        "sparse_init_mode": str(sparse_init_mode),
        "repetition_id": cache.repetition_id,
        "split_seed": cache.split_seed,
        "cache_path": str(Path(cache_path).resolve()),
        "cache_sha256": sha256_file(cache_path),
        "cache_metadata": _jsonable_value(dict(cache.metadata)),
        "dataset_and_model_config": _jsonable_value(dict(dataset_config)),
        "training_config": _jsonable_config(cfg),
        "resume_granularity": "completed_hyperparameter_candidate",
    }
    output, run_action = prepare_snapshot_directory(output_dir, snapshot, label="bptt")
    summary_path = output / "training_summary.json"
    checkpoint_path = output / "selected_checkpoint.pt"
    progress_path = output / "training_progress.pt"
    epoch_progress_path = output / "candidate_epoch_progress.pt"
    snapshot_hash = sha256_file(output / "experiment_snapshot.json")
    if resume and run_action == "resume" and summary_path.is_file() and checkpoint_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        _validate_resume_artifacts(summary, checkpoint_path, cache, dataset_config, architecture, cfg, sparse_init_mode)
        return summary

    train = _loader(cache, 0, int(cfg["batch_size"]), shuffle=True, seed=cache.split_seed)
    validation = _loader(cache, 1, int(cfg["batch_size"]), shuffle=False, seed=None)
    candidate_rows = []
    selected_state = None
    selected = None
    candidates = list(product(cfg["learning_rates"], cfg["weight_decays"], cfg["hidden_to_output_dropouts"]))
    start_candidate = 0
    if resume and run_action == "resume" and progress_path.is_file():
        progress = torch.load(progress_path, map_location="cpu", weights_only=False)
        if progress.get("snapshot_sha256") != snapshot_hash:
            raise ValueError("BPTT progress checkpoint does not match the experiment snapshot")
        candidate_rows = list(progress["candidate_rows"])
        selected = progress["selected"]
        selected_state = progress["selected_state"]
        start_candidate = int(progress["completed_candidate_count"])
        if not 0 <= start_candidate <= len(candidates):
            raise ValueError("BPTT progress checkpoint has an invalid candidate index")
        if "train_generator_state" in progress:
            train.generator.set_state(progress["train_generator_state"])
    for candidate_index, (learning_rate, weight_decay, dropout) in enumerate(candidates):
        if candidate_index < start_candidate:
            continue
        if resume and run_action == "resume" and epoch_progress_path.is_file():
            saved_epoch = torch.load(epoch_progress_path, map_location="cpu", weights_only=False)
            if int(saved_epoch.get("candidate_index", -1)) < candidate_index:
                epoch_progress_path.unlink()
        seed = _candidate_seed(cache.split_seed, candidate_index)
        _set_seed(seed, deterministic=bool(cfg["deterministic"]))
        model = build_bptt_model(
            dataset_config,
            architecture,
            device=device,
            hidden_to_output_dropout=float(dropout),
            sparse_init_mode=sparse_init_mode,
        )
        accelerator = cfg["accelerator"]
        if accelerator.get("enabled", False):
            if accelerator.get("type") != "cuda_graphs":
                raise ValueError("Unsupported BPTT accelerator: " + str(accelerator.get("type")))
            from .cuda_graphs import GraphedBPTTModel

            model = GraphedBPTTModel(
                model,
                train_batch_size=int(cfg["batch_size"]),
                dropout_mask_enabled=float(dropout) > 0.0,
                progress_label=(
                    f"{cache.dataset_id} | {architecture} | repeat {cache.repetition_id:02d} "
                    f"| candidate {candidate_index + 1}/{len(candidates)}"
                    if cfg["progress"] else None
                ),
            )
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
        best_epoch, best_validation, best_state = 0, -float("inf"), None
        epoch_rows = []
        start_epoch = 1
        if resume and run_action == "resume" and epoch_progress_path.is_file():
            saved_epoch = torch.load(epoch_progress_path, map_location="cpu", weights_only=False)
            if (saved_epoch.get("snapshot_sha256") != snapshot_hash
                    or saved_epoch.get("candidate_index") != candidate_index
                    or saved_epoch.get("candidate_seed") != seed):
                raise ValueError("BPTT epoch checkpoint does not match the current candidate")
            completed_epoch = int(saved_epoch["completed_epoch"])
            if not 1 <= completed_epoch <= int(cfg["epochs"]):
                raise ValueError("BPTT epoch checkpoint has an invalid epoch index")
            if len(saved_epoch["epoch_rows"]) != completed_epoch:
                raise ValueError("BPTT epoch checkpoint has incomplete epoch history")
            # CUDA Graph capture warms up the model and consumes random numbers.
            # Capture before restoring parameters and RNG state so the saved
            # training state starts at the next epoch boundary.
            if accelerator.get("enabled", False):
                sample_row = int(np.flatnonzero(cache.split_ids == 0)[0])
                sample = torch.as_tensor(cache.spikes[sample_row:sample_row + 1], device=device)
                sample_mask = None
                if float(dropout) > 0.0:
                    sample_mask = _canonical_dropout_mask(
                        seed, completed_epoch, 0, 1, int(model.spec.n_cd), float(dropout),
                    ).to(device)
                model(sample, sample_mask)
            model.load_state_dict(saved_epoch["model_state"])
            optimizer.load_state_dict(saved_epoch["optimizer_state"])
            best_epoch = int(saved_epoch["best_epoch"])
            best_validation = float(saved_epoch["best_validation"])
            best_state = saved_epoch["best_state"]
            epoch_rows = list(saved_epoch["epoch_rows"])
            random.setstate(saved_epoch["python_rng_state"])
            np.random.set_state(saved_epoch["numpy_rng_state"])
            torch.set_rng_state(saved_epoch["torch_rng_state"])
            torch.cuda.set_rng_state_all(saved_epoch["cuda_rng_states"])
            train.generator.set_state(saved_epoch["train_generator_state"])
            start_epoch = completed_epoch + 1
            if cfg["progress"]:
                print(
                    f"[{cache.dataset_id} | {architecture} | repeat {cache.repetition_id:02d} "
                    f"| candidate {candidate_index + 1}/{len(candidates)}] "
                    f"resumed after epoch {completed_epoch}/{cfg['epochs']}",
                    flush=True,
                )
        for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
            model.train()
            total_loss = total_samples = 0
            for batch_index, (spikes, targets) in enumerate(train):
                optimizer.zero_grad(set_to_none=True)
                model_input = spikes.to(device, non_blocking=True)
                dropout_mask = None
                if float(dropout) > 0.0:
                    dropout_mask = _canonical_dropout_mask(
                        seed, epoch, batch_index, int(spikes.shape[0]),
                        int(model.spec.n_cd), float(dropout),
                    ).to(device, non_blocking=True)
                loss = functional.cross_entropy(
                    model(model_input, dropout_mask), targets.to(device, non_blocking=True),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["gradient_clip_norm"]))
                optimizer.step()
                total_loss += float(loss.detach().item()) * int(targets.numel())
                total_samples += int(targets.numel())
            accuracy = _accuracy(model, validation, device)
            row = {
                "epoch": epoch,
                "training_loss": float(total_loss / total_samples),
                "validation_accuracy": accuracy,
            }
            epoch_rows.append(row)
            if accuracy > best_validation:
                best_epoch, best_validation = epoch, accuracy
                best_state = copy.deepcopy({name: value.detach().cpu() for name, value in model.state_dict().items()})
            epoch_progress_temporary = epoch_progress_path.with_name(epoch_progress_path.name + ".tmp")
            torch.save({
                "snapshot_sha256": snapshot_hash,
                "candidate_index": candidate_index,
                "candidate_seed": seed,
                "completed_epoch": epoch,
                "epoch_rows": epoch_rows,
                "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "best_epoch": best_epoch,
                "best_validation": best_validation,
                "best_state": best_state,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all(),
                "train_generator_state": train.generator.get_state(),
            }, epoch_progress_temporary)
            epoch_progress_temporary.replace(epoch_progress_path)
            if epoch_progress_callback is None:
                _render_epoch_progress(
                    cache.dataset_id, architecture, cache.repetition_id, candidate_index + 1,
                    len(candidates), int(cfg["epochs"]), row, best_validation,
                    enabled=bool(cfg["progress"]), final=epoch == int(cfg["epochs"]),
                )
            else:
                epoch_progress_callback(
                    candidate_index + 1, len(candidates), epoch, int(cfg["epochs"]), row,
                )
        assert best_state is not None
        row = {
            "candidate_index": candidate_index,
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "hidden_to_output_dropout": float(dropout),
            "best_epoch": best_epoch,
            "validation_accuracy": best_validation,
            "training_seed": seed,
            "epochs": epoch_rows,
        }
        candidate_rows.append(row)
        if selected is None or (best_validation, -best_epoch, -candidate_index) > (
            selected["validation_accuracy"], -selected["best_epoch"], -selected["candidate_index"],
        ):
            selected, selected_state = row, best_state
        progress_temporary = progress_path.with_name(progress_path.name + ".tmp")
        torch.save({
            "snapshot_sha256": snapshot_hash,
            "completed_candidate_count": candidate_index + 1,
            "candidate_rows": candidate_rows,
            "selected": selected,
            "selected_state": selected_state,
            "train_generator_state": train.generator.get_state(),
        }, progress_temporary)
        progress_temporary.replace(progress_path)
        epoch_progress_path.unlink(missing_ok=True)

    assert selected is not None and selected_state is not None
    output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "formal_bptt_lif_checkpoint_v1",
        "architecture": str(architecture),
        "sparse_init_mode": str(sparse_init_mode),
        "dataset_id": cache.dataset_id,
        "repetition_id": cache.repetition_id,
        "split_seed": cache.split_seed,
        "cache_path": str(Path(cache_path).resolve()),
        "model_spec": asdict(
            build_bptt_model(
                dataset_config,
                architecture,
                hidden_to_output_dropout=float(selected["hidden_to_output_dropout"]),
                sparse_init_mode=sparse_init_mode,
            ).spec
        ),
        "training_config": _jsonable_config(cfg),
        "experiment_snapshot": str((output / "experiment_snapshot.json").resolve()),
        "selected": selected,
        "state_dict": selected_state,
    }, checkpoint_path)
    summary = {
        "dataset_id": cache.dataset_id,
        "architecture": str(architecture),
        "sparse_init_mode": str(sparse_init_mode),
        "repetition_id": cache.repetition_id,
        "split_seed": cache.split_seed,
        "protocol": _protocol_text(candidates),
        "candidate_rows": candidate_rows,
        "selected": selected,
        "checkpoint": str(checkpoint_path.resolve()),
        "training_config": _jsonable_config(cfg),
        "experiment_snapshot": str((output / "experiment_snapshot.json").resolve()),
        "run_action": run_action,
        "model_spec": _jsonable_value(
            asdict(
                build_bptt_model(
                    dataset_config,
                    architecture,
                    hidden_to_output_dropout=float(selected["hidden_to_output_dropout"]),
                    sparse_init_mode=sparse_init_mode,
                ).spec
            )
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    progress_path.unlink(missing_ok=True)
    epoch_progress_path.unlink(missing_ok=True)
    return summary


def _loader(cache, split_id: int, batch_size: int, *, shuffle: bool, seed: int | None) -> DataLoader:
    rows = np.flatnonzero(cache.split_ids == split_id)
    if rows.size == 0:
        raise ValueError("BPTT cache has no requested split rows")
    dataset = TensorDataset(torch.as_tensor(cache.spikes[rows], dtype=torch.uint8), torch.as_tensor(cache.targets[rows], dtype=torch.long))
    generator = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0, pin_memory=True)


@torch.no_grad()
def _accuracy(model, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    batches = list(loader)
    spikes = torch.cat([batch[0] for batch in batches]).to(device, non_blocking=True)
    targets = torch.cat([batch[1] for batch in batches]).to(device, non_blocking=True)
    predictions = model(spikes).argmax(dim=1)
    return float((predictions == targets).float().mean().item())


def _resolve_config(config: Mapping[str, Any]) -> dict[str, Any]:
    resolved = default_bptt_training_config()
    resolved.update(dict(config))
    if not bool(resolved["deterministic"]):
        raise ValueError("cross_machine_v1 requires deterministic=True")
    if int(resolved["epochs"]) < 1 or int(resolved["batch_size"]) < 1 or float(resolved["gradient_clip_norm"]) <= 0.0:
        raise ValueError("epochs, batch_size, and gradient_clip_norm must be positive")
    if not resolved["learning_rates"] or not resolved["weight_decays"] or not resolved["hidden_to_output_dropouts"]:
        raise ValueError("learning_rates, weight_decays, and hidden_to_output_dropouts must not be empty")
    resolved["hidden_to_output_dropouts"] = tuple(_dropout_value(value) for value in resolved["hidden_to_output_dropouts"])
    return resolved


def _protocol_text(candidates: list[tuple[Any, Any, Any]]) -> str:
    if len(candidates) == 1:
        return (
            "Clean train only with hyperparameters fixed from this repetition's tuning run; "
            "validation selects the epoch only; held-out test is deferred to frozen evaluation."
        )
    return (
        "Clean train only on this repetition's tuning run; validation selects the hyperparameters and epoch; "
        "held-out test is deferred to frozen evaluation."
    )


def _cuda_device(value: str | torch.device) -> torch.device:
    device = torch.device(value)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("BPTT training requires an available CUDA device")
    return device


def _candidate_seed(split_seed: int, candidate_index: int) -> int:
    return int((int(split_seed) * 1_000_003 + int(candidate_index) * 97_409) % ((1 << 63) - 1))


def _canonical_dropout_mask(
    candidate_seed: int,
    epoch: int,
    batch_index: int,
    batch_size: int,
    n_cd: int,
    dropout: float,
) -> torch.Tensor:
    """Generate dropout from a keyed CPU PCG64 stream, independent of CUDA RNG."""
    seed_sequence = np.random.SeedSequence(
        [int(candidate_seed), int(epoch), int(batch_index), 0x525450]
    )
    generator = np.random.Generator(np.random.PCG64(seed_sequence))
    keep_probability = 1.0 - float(dropout)
    values = generator.random((int(batch_size), int(n_cd)), dtype=np.float32)
    mask = (values < keep_probability).astype(np.float32) / np.float32(keep_probability)
    return torch.from_numpy(mask)


def _set_seed(seed: int, *, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(int(seed) % (np.iinfo(np.uint32).max + 1))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=False)


def _render_epoch_progress(
    dataset_id: str,
    architecture: str,
    repetition_id: int,
    candidate_index: int,
    n_candidates: int,
    n_epochs: int,
    row: Mapping[str, Any],
    best_validation: float,
    *,
    enabled: bool,
    final: bool,
) -> None:
    if not enabled:
        return
    line = (
        "[{0} | {1} | repeat {2:02d}] candidate {3}/{4} [{5}{6}] epoch {7:03d}/{8}: "
        "train loss {9:.5f}, val acc {10:.4f}, best {11:.4f}"
    ).format(
        dataset_id, architecture, repetition_id, candidate_index, n_candidates,
        "#" * int(round(20 * int(row["epoch"]) / n_epochs)),
        "-" * (20 - int(round(20 * int(row["epoch"]) / n_epochs))),
        int(row["epoch"]), n_epochs, float(row["training_loss"]),
        float(row["validation_accuracy"]), max(float(best_validation), float(row["validation_accuracy"])),
    )
    if sys.stdout.isatty() and not final:
        sys.stdout.write("\r" + line)
    else:
        sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _validate_resume_artifacts(
    summary: Mapping[str, Any],
    checkpoint_path: Path,
    cache: Any,
    dataset_config: Any,
    architecture: str,
    cfg: Mapping[str, Any],
    sparse_init_mode: str,
) -> None:
    selected = summary.get("selected", {})
    expected_spec = asdict(
        build_bptt_model(
            dataset_config,
            architecture,
            hidden_to_output_dropout=float(selected.get("hidden_to_output_dropout", 0.30)),
            sparse_init_mode=sparse_init_mode,
        ).spec
    )
    for name, value in (("dataset_id", cache.dataset_id), ("architecture", str(architecture)), ("repetition_id", cache.repetition_id), ("split_seed", cache.split_seed)):
        if summary.get(name) != value:
            raise ValueError("Existing BPTT training summary does not match " + name)
    if summary.get("sparse_init_mode") != sparse_init_mode:
        raise ValueError("Existing BPTT summary does not match the sparse initialization mode")
    if summary.get("training_config") != _jsonable_config(cfg) or summary.get("model_spec") != _jsonable_value(expected_spec):
        raise ValueError("Existing BPTT training summary does not match the requested configuration")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("Existing BPTT checkpoint is not a formal checkpoint payload")
    for name, value in (("dataset_id", cache.dataset_id), ("architecture", str(architecture)), ("repetition_id", cache.repetition_id), ("split_seed", cache.split_seed), ("model_spec", expected_spec)):
        if payload.get(name) != value:
            raise ValueError("Existing BPTT checkpoint does not match " + name)
    if payload.get("training_config") != _jsonable_config(cfg):
        raise ValueError("Existing BPTT checkpoint does not match the requested training configuration")
    if payload.get("sparse_init_mode") != sparse_init_mode:
        raise ValueError("Existing BPTT checkpoint does not match the sparse initialization mode")


def _jsonable_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return _jsonable_value(dict(config))


def _dropout_value(value: Any) -> float:
    dropout = float(value)
    if not 0.0 <= dropout < 1.0:
        raise ValueError("hidden_to_output_dropouts entries must lie in [0, 1)")
    return dropout


def _jsonable_value(value: Any) -> Any:
    def convert(item: Any) -> Any:
        if is_dataclass(item):
            return asdict(item)
        if isinstance(item, (Path, torch.device)):
            return str(item)
        if isinstance(item, tuple):
            return list(item)
        raise TypeError(type(item).__name__)

    return json.loads(json.dumps(value, default=convert, sort_keys=True))


def _require_under(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(label + " must be stored under " + str(root)) from error
