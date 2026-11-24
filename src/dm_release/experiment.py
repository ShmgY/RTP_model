"""Run the repository-local Drosophila melanogaster olfactory Figure 6 / Table 5 pipeline."""

from __future__ import annotations

import ctypes
import hashlib
import json
import multiprocessing
import queue
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from random_control_release import (
    build_spifly_associative_model,
    load_drosophila_olfactory_dataset,
)
from rtp_release.rtp_frontend import RTPFrontendConfig, pack_spike_events, simulate_rtp_frontend
from .results import render_figure6_and_table5

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config" / "dm_figure6_configs.json"
RESULT_ROOT = REPO_ROOT / "results" / "dm_figure6"


def load_dm_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("schema") != "dm_figure6_table5_v2":
        raise ValueError("Unexpected DM experiment config schema")
    return config


def _validate_config_against_dataset(config: dict[str, Any], dataset) -> None:
    protocol = config["dataset_protocol"]
    if len(dataset.class_names) != int(protocol["class_count"]):
        raise ValueError("DM config class_count does not match the current dataset")
    actual_split_counts = {
        name: int(np.count_nonzero(dataset.split_ids == split))
        for name, split in (("train", 0), ("validation", 1), ("test", 2))
    }
    if actual_split_counts != {key: int(value) for key, value in protocol["split_counts"].items()}:
        raise ValueError("DM config split_counts do not match the checked-in split table")
    for name, split in (("train", 0), ("validation", 1), ("test", 2)):
        expected = int(protocol["per_class_split_counts"][name])
        if any(np.count_nonzero((dataset.targets == target) & (dataset.split_ids == split)) != expected
               for target in range(len(dataset.class_names))):
            raise ValueError("DM config per-class split counts do not match the checked-in data")
    encoder = config["analog_to_spiking_encoder"]
    if int(encoder["n_subnets"]) != 1:
        raise ValueError("The current DM shared raster protocol requires one repeated subnet")
    integration_dt_ms = float(encoder["integration_dt_ms"])
    archive_dt_ms = float(config["rtp_frontend"]["archive_sample_interval_ms"])
    rtp_dt_ms = float(config["rtp_frontend"]["dt_ms"])
    duration_ms = float(config["rtp_frontend"]["duration_ms"])
    if (integration_dt_ms <= 0 or rtp_dt_ms <= 0 or archive_dt_ms <= 0
            or not np.isclose(integration_dt_ms, rtp_dt_ms)
            or not np.isclose(archive_dt_ms, 5.0)
            or not np.isclose(archive_dt_ms, float(encoder["source_sample_hold_ms"]))
            or not np.isclose(duration_ms, dataset.traces.shape[-1] * archive_dt_ms)
            or not np.isclose(round(archive_dt_ms / rtp_dt_ms) * rtp_dt_ms, archive_dt_ms)
            or not np.isclose(round(duration_ms / archive_dt_ms) * archive_dt_ms, duration_ms)):
        raise ValueError("DM encoder/RTP integration steps must match; all four learning branches use the 5 ms source/archive grid")
    for name in ("rtp_associative_readout", "spifly_random_sparse_associative", "spifly_bptt"):
        section = config[name]
        if int(section["epochs"]) < 1:
            raise ValueError("DM training epoch counts must be positive")
        if int(section["presentation_batch_size"]) != len(dataset.class_names):
            raise ValueError(name + " presentation_batch_size must equal the class count")
    seeds = config["spifly_bptt"]["random_seed_ids"]
    if (len(seeds) != 10 or len(set(seeds)) != 10
            or config["spifly_random_sparse_associative"]["random_seed_ids"] != seeds):
        raise ValueError("DM model comparisons must use the same ten distinct seeds")
    table_epochs = config["result_protocol"]["table_epochs"]
    if (int(config["spifly_bptt"]["epochs"]) != 10
            or any(int(config[name]["epochs"]) != 10 for name in (
                "rtp_associative_readout", "spifly_random_sparse_associative"))
            or table_epochs != [1, 10]
            or config["result_protocol"]["test_evaluation"] != "after each training presentation"
            or config["result_protocol"]["figure_summary"] != "median and interquartile range across ten seeds"
            or config["result_protocol"]["table_summary"] != "median [25th, 75th percentile] across ten seeds"):
        raise ValueError("DM training and Figure 6/Table 5 summary protocols must match the implemented output format")
    if seeds != list(range(10)):
        raise ValueError("The Figure 6/Table 5 renderer expects seed IDs 0 through 9")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def encode_dm_inputs(*, force: bool = False, config_path: str | Path = CONFIG_PATH, result_root: str | Path = RESULT_ROOT) -> Path:
    """Encode repository DM voltage traces to the configured shared LIF raster."""
    config = load_dm_config(config_path)
    dataset = load_drosophila_olfactory_dataset()
    _validate_config_against_dataset(config, dataset)
    result_root = Path(result_root)
    destination = result_root / "inputs" / "dm_analog_lif_spikes.npz"
    if destination.is_file() and not force:
        with np.load(destination, allow_pickle=False) as saved:
            saved_metadata = json.loads(str(saved["metadata_json"].item()))
            if (np.array_equal(saved["sample_ids"], dataset.sample_ids)
                    and np.array_equal(saved["targets"], dataset.targets)
                    and np.array_equal(saved["split_ids"], dataset.split_ids)
                    and saved_metadata.get("encoder") == config["analog_to_spiking_encoder"]
                    and saved_metadata.get("trace_source_sha256") == _sha256(REPO_ROOT / "dataset" / "drosophila_melanogaster_olfactory" / "original" / "drosophila_melanogaster_olfactory_traces.npz")):
                return destination
        raise ValueError("Existing DM encoded input archive/config does not match current repo inputs; use force=True")

    from brian2 import (
        Network, NeuronGroup, SpikeMonitor, TimedArray, amp, defaultclock,
        farad, get_device, ms, second, set_device, start_scope, volt,
    )

    p = config["analog_to_spiking_encoder"]
    n_samples, n_channels, source_steps = dataset.traces.shape
    dt_ms = float(p["integration_dt_ms"])
    source_dt_ms = float(p["source_sample_hold_ms"])
    duration_ms = source_steps * source_dt_ms
    if not np.isclose(source_steps * source_dt_ms, duration_ms):
        raise ValueError("DM trace duration does not match configured source sample interval")
    steps_per_sample = int(round(source_dt_ms / dt_ms))
    if not np.isclose(steps_per_sample * dt_ms, source_dt_ms):
        raise ValueError("Encoder dt must divide the analog sample hold")
    n_steps = int(round(duration_ms / dt_ms))
    n_subnets = int(p["n_subnets"])
    n_cells = n_samples * n_subnets * n_channels

    positive = np.maximum(-dataset.traces, 0.0)
    expanded = np.repeat(positive[:, None, :, :], n_subnets, axis=1)
    drive = expanded.reshape(n_cells, source_steps).T
    with tempfile.TemporaryDirectory(prefix="dm_analog_encoder_") as build_directory:
        set_device("cpp_standalone", directory=build_directory, build_on_run=True)
        start_scope()
        defaultclock.dt = dt_ms * ms
        drive_t = TimedArray(drive * volt, dt=source_dt_ms * ms)
        encoder = NeuronGroup(
            n_cells,
            """
            I_drive = gain * drive_t(t, i) : amp
            dv/dt = (I_drive - g_leak * v) / Cmem : volt (unless refractory)
            gain : amp/volt (constant)
            g_leak : siemens (constant)
            Cmem : farad (constant)
            """,
            threshold="v > v_th",
            reset="v = 0*volt",
            refractory=float(p["refractory_ms"]) * ms,
            method="euler",
            namespace={"drive_t": drive_t, "v_th": float(p["threshold_V"]) * volt},
        )
        encoder.v = 0 * volt
        encoder.gain = float(p["gain_mA_per_V"]) * 1.0e-3 * amp / volt
        capacitance = float(p["capacitance_fF"]) * 1.0e-15 * farad
        encoder.Cmem = capacitance
        encoder.g_leak = capacitance / (float(p["membrane_tau_ms"]) * 1.0e-3 * second)
        monitor = SpikeMonitor(encoder)
        Network(encoder, monitor).run(duration_ms * ms)
        cells = np.asarray(monitor.i[:], dtype=np.int64)
        spike_times_ms = np.asarray(monitor.t[:] / ms, dtype=np.float64)
        get_device().reinit()

    raster = np.zeros((n_cells, n_steps), dtype=np.uint8)
    spike_steps = np.rint(spike_times_ms / dt_ms).astype(np.int64)
    valid = (spike_steps >= 0) & (spike_steps < n_steps)
    raster[cells[valid], spike_steps[valid]] = 1
    raster = raster.reshape(n_samples, n_subnets, n_channels, n_steps)
    manifest = {
        "schema": "dm_shared_analog_lif_raster_v1",
        "dataset_id": config["dataset_id"],
        "encoder": p,
        "raster_shape": list(raster.shape),
        "raster_dtype": str(raster.dtype),
        "trace_source_sha256": _sha256(REPO_ROOT / "dataset" / "drosophila_melanogaster_olfactory" / "original" / "drosophila_melanogaster_olfactory_traces.npz"),
        "sample_ids": dataset.sample_ids.tolist(),
    }
    _atomic_npz(
        destination,
        input_rasters=raster,
        sample_ids=dataset.sample_ids,
        labels=dataset.odorant_ids,
        targets=dataset.targets,
        split_ids=dataset.split_ids,
        metadata_json=np.asarray(json.dumps(manifest, sort_keys=True)),
    )
    manifest["archive_sha256"] = _sha256(destination)
    (destination.parent / "encoder_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


def _rtp_config(config: dict[str, Any], variant: str) -> RTPFrontendConfig:
    p = dict(config["rtp_frontend"])
    delay_step = p.pop("small_delay_step_ms")
    large_step = p.pop("large_delay_step_ms")
    large_max = p.pop("large_delay_max_ms")
    p.pop("archive_sample_interval_ms")  # Applied to output events after the 0.1 ms simulation.
    p["delay_step_ms"] = float(delay_step if variant == "small" else large_step)
    if variant == "large":
        p["delay_max_ms"] = float(large_max)
    p["pair_strides"] = tuple(p["pair_strides"])
    accepted = {field.name for field in fields(RTPFrontendConfig)}
    return RTPFrontendConfig(**{key: value for key, value in p.items() if key in accepted})


def simulate_dm_rtp(
    variant: str, *, force: bool = False, config_path: str | Path = CONFIG_PATH,
    result_root: str | Path = RESULT_ROOT,
    progress_callback: Callable[[float], None] | None = None,
) -> Path:
    """Simulate one DM RTP size from the new repo's encoded input archive."""
    if variant not in ("small", "large"):
        raise ValueError("variant must be small or large")
    config = load_dm_config(config_path)
    dataset = load_drosophila_olfactory_dataset()
    _validate_config_against_dataset(config, dataset)
    result_root = Path(result_root)
    raster_path = encode_dm_inputs(config_path=config_path, result_root=result_root)
    output = result_root / "archives" / f"dm_rtp_{variant}.npz"
    if output.is_file() and not force:
        with np.load(output, allow_pickle=False) as archive:
            stored_metadata = json.loads(str(archive["metadata_json"].item()))
            expected_config = {
                field.name: list(getattr(_rtp_config(config, variant), field.name))
                if field.name == "pair_strides" else getattr(_rtp_config(config, variant), field.name)
                for field in fields(RTPFrontendConfig)
            }
            if (stored_metadata.get("schema") == "dm_rtp_binned_spike_archive_v3"
                    and stored_metadata.get("archive_dt_ms") == float(config["rtp_frontend"]["archive_sample_interval_ms"])
                    and int(archive["time_steps"]) == int(round(
                        float(config["rtp_frontend"]["duration_ms"])
                        / float(config["rtp_frontend"]["archive_sample_interval_ms"])))
                    and np.array_equal(archive["sample_ids"], dataset.sample_ids)
                    and np.array_equal(archive["targets"], dataset.targets)
                    and np.array_equal(archive["split_ids"], dataset.split_ids)
                    and stored_metadata.get("config") == expected_config
                    and stored_metadata.get("input_raster_sha256") == _sha256(raster_path)):
                return output
        raise ValueError("Existing DM RTP archive/config does not match current inputs; use force=True")

    with np.load(raster_path, allow_pickle=False) as encoded:
        rasters = np.asarray(encoded["input_rasters"], dtype=np.uint8)
    rtp_config = _rtp_config(config, variant)
    with tempfile.TemporaryDirectory(prefix=f"dm_rtp_{variant}_") as build_directory:
        result = simulate_rtp_frontend(
            rasters, rtp_config, cpp_build_directory=Path(build_directory) / "cpp",
            # The frontend relays a normalized [0, 1] completion fraction.
            # Forward it unchanged; Brian2's report callback signature is not
            # exposed here because cpp_standalone reports via a generated file.
            progress_callback=progress_callback,
        )
    event_offsets, event_features, event_steps = pack_spike_events(result.cd_events)
    rda_offsets, rda_features, rda_steps = pack_spike_events(result.rda_events)
    archive_dt_ms = float(config["rtp_frontend"]["archive_sample_interval_ms"])
    archive_bin = int(round(archive_dt_ms / rtp_config.dt_ms))
    event_steps = (event_steps // archive_bin).astype(np.int32, copy=False)
    rda_steps = (rda_steps // archive_bin).astype(np.int32, copy=False)
    metadata = {
        "schema": "dm_rtp_binned_spike_archive_v3",
        "dataset_id": config["dataset_id"],
        "variant": variant,
        "config": {field.name: getattr(rtp_config, field.name) for field in fields(RTPFrontendConfig)},
        "archive_dt_ms": archive_dt_ms,
        "event_binning": "floor_spike_step_to_archive_bin; binary_per_feature_and_bin_at_readout",
        "input_raster_sha256": _sha256(raster_path),
    }
    _atomic_npz(
        output,
        sample_ids=dataset.sample_ids,
        targets=dataset.targets,
        labels=dataset.odorant_ids,
        split_ids=dataset.split_ids,
        event_offsets=event_offsets,
        event_feature_indices=event_features,
        event_time_steps=event_steps,
        rda_event_offsets=rda_offsets,
        rda_event_feature_indices=rda_features,
        rda_event_time_steps=rda_steps,
        time_steps=np.asarray(int(round(rtp_config.duration_ms / archive_dt_ms)), dtype=np.int32),
        dt_ms=np.asarray(archive_dt_ms, dtype=np.float32),
        n_inputs=np.asarray(result.cd_counts.shape[1], dtype=np.int32),
        n_rda=np.asarray(result.rda_spike_counts.shape[1], dtype=np.int32),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    return output


def _presentation_batches(rows_by_class: dict[int, np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    labels = np.asarray(sorted(rows_by_class), dtype=np.int64)
    n_presentations = len(rows_by_class[int(labels[0])])
    if any(len(rows_by_class[int(label)]) != n_presentations for label in labels):
        raise ValueError("DM splits must have equal sample count per class")
    row_order = rng.permutation(n_presentations)
    class_order = rng.permuted(np.tile(labels, (n_presentations, 1)), axis=1)
    return [np.asarray([rows_by_class[int(label)][row_order[i]] for label in class_order[i]], dtype=np.int64) for i in range(n_presentations)]


def _dm_batches(dataset, seed: int):
    rng = np.random.default_rng(seed)
    rows = {}
    for split in (0, 1, 2):
        rows[split] = {
            int(label): np.flatnonzero((dataset.targets == label) & (dataset.split_ids == split))
            for label in np.unique(dataset.targets)
        }
    return tuple(_presentation_batches(rows[split], rng) for split in (0, 1, 2))


@lru_cache(maxsize=1)
def _cpu_lif_kernel():
    """Compile the CPU readout once per worker; Brian2 also needs this compiler."""
    source = Path(__file__).with_name("rtp_readout_cpu.cpp")
    with tempfile.TemporaryDirectory(prefix="dm_lif_cpu_") as directory:
        library_path = Path(directory) / "rtp_readout_cpu.so"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
             str(source), "-o", str(library_path)],
            check=True, capture_output=True, text=True,
        )
        library = ctypes.CDLL(str(library_path))
    function = library.dm_lif_counts
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    function.argtypes = [array, array, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         ctypes.c_float, ctypes.c_float, ctypes.c_float, array]
    function.restype = None
    return function


def _unique_sample_events(sample_index, event_offsets, event_features, event_times, n_inputs):
    start, stop = int(event_offsets[sample_index]), int(event_offsets[sample_index + 1])
    positions = np.unique(
        event_times[start:stop].astype(np.int64) * n_inputs
        + event_features[start:stop].astype(np.int64)
    )
    return positions // n_inputs, positions % n_inputs


def _event_pre_rates(rows, event_data, device):
    event_offsets, event_features, event_times, _, n_inputs = event_data
    counts = np.zeros((len(rows), n_inputs), dtype=np.float32)
    for local_index, sample_index in enumerate(rows):
        _, features = _unique_sample_events(
            sample_index, event_offsets, event_features, event_times, n_inputs,
        )
        counts[local_index] = np.bincount(features, minlength=n_inputs)
    return torch.from_numpy(counts).to(device)


def _event_lif_counts(weights, rows, event_data, config):
    """Evaluate a long LIF trace from sparse events without a dense raster."""
    event_offsets, event_features, event_times, time_steps, n_inputs = event_data
    batch_size, classes = len(rows), weights.shape[0]
    drive = np.zeros((time_steps, batch_size, classes), dtype=np.float32)
    weight_array = weights.detach().cpu().numpy()
    for local_index, sample_index in enumerate(rows):
        times, features = _unique_sample_events(
            sample_index, event_offsets, event_features, event_times, n_inputs,
        )
        if len(times):
            np.add.at(drive[:, local_index, :], times, weight_array[:, features].T)
    # Draw one [batch, class] block per time step, as the former PyTorch loop
    # did. A single large randn call changes its CPU RNG sequence.
    noise_tensor = torch.empty(drive.shape, dtype=torch.float32)
    for step in range(time_steps):
        noise_tensor[step].copy_(torch.randn_like(noise_tensor[step]))
    noise = noise_tensor.numpy()
    counts = np.zeros((batch_size, classes), dtype=np.float32)
    _cpu_lif_kernel()(
        drive, noise, int(time_steps), int(batch_size), int(classes),
        float(config["decay"]), float(config["threshold"]),
        float(config["noise_std"]), counts,
    )
    return torch.from_numpy(counts)


def _evaluate_rtp(weights, event_data, batches, targets, config, device):
    correct = total = 0
    for rows in batches:
        count = _event_lif_counts(weights, rows, event_data, config)
        labels = torch.as_tensor(targets[rows], dtype=torch.long)
        correct += int((count.argmax(dim=1) == labels).sum().item())
        total += len(rows)
    return correct / total


def _run_rtp_associative(
    dataset, archive_path: Path, variant: str, seed: int, output: Path,
    config: dict[str, Any], device: torch.device,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    force: bool = False,
) -> None:
    with np.load(archive_path, allow_pickle=False) as archive:
        event_data = (
            np.asarray(archive["event_offsets"], dtype=np.int64),
            np.asarray(archive["event_feature_indices"], dtype=np.int32),
            np.asarray(archive["event_time_steps"], dtype=np.int32),
            int(archive["time_steps"]),
            int(archive["n_inputs"]),
        )
        targets = np.asarray(archive["targets"], dtype=np.int64)
        split_ids = np.asarray(archive["split_ids"], dtype=np.int8)
    if not np.array_equal(targets, dataset.targets) or not np.array_equal(split_ids, dataset.split_ids):
        raise ValueError("RTP archive labels/splits do not match current DM source")
    seed_everything(seed)
    train_batches, val_batches, test_batches = _dm_batches(dataset, seed)
    ordered_test = [np.concatenate(test_batches)]
    readout_config = config["rtp_associative_readout"]
    weights = torch.zeros((len(dataset.class_names), event_data[4]), device=device)
    train_curve, val_curve, test_curve, test_presentations = [], [], [], []
    epochs = int(readout_config["epochs"])
    checkpoint_path = output.with_suffix(".checkpoint.npz")
    identity = {
        "branch": f"rtp_{variant}", "seed": int(seed),
        "config": readout_config, "archive_sha256": _sha256(archive_path),
        "epochs": epochs, "presentations_per_epoch": len(train_batches),
    }
    start_epoch = 0
    saved = None if force else _load_epoch_checkpoint(checkpoint_path, identity, tuple(weights.shape))
    if saved is not None:
        metadata, saved_weights, rng_state = saved
        weights.copy_(torch.from_numpy(saved_weights).to(device))
        train_curve = list(metadata["train"])
        val_curve = list(metadata["validation"])
        test_curve = list(metadata["test"])
        test_presentations = list(metadata["test_presentations"])
        start_epoch = int(metadata["completed_epochs"])
        torch.set_rng_state(torch.from_numpy(rng_state.copy()))
        if progress_callback is not None:
            progress_callback({"action": "resume", "completed_epochs": start_epoch,
                               "epochs": epochs})

    for epoch_index in range(start_epoch, epochs):
        epoch_correct = epoch_total = 0
        for batch_index, rows in enumerate(train_batches, start=1):
            if progress_callback is not None:
                progress_callback({"action": "batch_start", "epoch": epoch_index + 1,
                                   "epochs": epochs, "batch": batch_index,
                                   "batches": len(train_batches)})
            y = torch.as_tensor(dataset.targets[rows], dtype=torch.long, device=device)
            output_sum = _event_lif_counts(weights, rows, event_data, readout_config).to(device)
            predictions = output_sum.argmax(dim=1)
            epoch_correct += int((predictions == y).sum().item())
            epoch_total += len(rows)
            pre_rate = _event_pre_rates(rows, event_data, device)
            if bool(readout_config["normalize_pre_rate"]):
                pre_rate /= pre_rate.sum(dim=1, keepdim=True).clamp_min(1.0)
            post = torch.nn.functional.one_hot(y, num_classes=weights.shape[0]).to(pre_rate.dtype)
            delta = post.T @ pre_rate - float(readout_config["weight_decay"]) * weights
            weights.add_(float(readout_config["learning_rate"]) * delta)
            with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" and device.index is not None else []):
                test_presentations.append(_evaluate_rtp(weights, event_data, ordered_test, dataset.targets, readout_config, device))
            if progress_callback is not None:
                progress_callback({"action": "batch_complete", "epoch": epoch_index + 1,
                                   "epochs": epochs, "batch": batch_index,
                                   "batches": len(train_batches)})
        train_curve.append(epoch_correct / epoch_total)
        if progress_callback is not None:
            progress_callback({"action": "evaluation", "epoch": epoch_index + 1,
                               "epochs": epochs})
        val_curve.append(_evaluate_rtp(weights, event_data, val_batches, dataset.targets, readout_config, device))
        test_curve.append(_evaluate_rtp(weights, event_data, test_batches, dataset.targets, readout_config, device))
        _write_epoch_checkpoint(
            checkpoint_path, identity, epoch_index + 1, weights,
            train_curve, val_curve, test_curve, test_presentations,
        )
        if progress_callback is not None:
            progress_callback({
                "action": "epoch",
                "epoch": epoch_index + 1, "epochs": epochs,
                "train_accuracy": train_curve[-1],
                "validation_accuracy": val_curve[-1], "test_accuracy": test_curve[-1],
            })
    _write_run(output, {
        "seed": seed, "variant": variant, "config": readout_config,
        "rtp_archive_sha256": _sha256(archive_path),
        "protocol": "DM RTP CD binary raster -> Spi-Fly associative output LIF; configured fixed split",
        "train": train_curve, "validation": val_curve, "test": test_curve,
        "test_presentations": test_presentations,
    })
    checkpoint_path.unlink(missing_ok=True)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_run(output: Path, payload: dict[str, Any]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def _load_epoch_checkpoint(path: Path, identity: dict[str, Any], expected_shape: tuple[int, ...]):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata_json"].item()))
        if metadata.get("identity") != identity:
            raise ValueError(f"DM epoch checkpoint belongs to another configuration: {path}")
        weights = np.asarray(saved["weights"], dtype=np.float32)
        rng_state = np.asarray(saved["torch_rng_state"], dtype=np.uint8)
    if weights.shape != expected_shape:
        raise ValueError(f"DM epoch checkpoint has the wrong weight shape: {path}")
    completed = int(metadata["completed_epochs"])
    if not 0 <= completed <= int(identity["epochs"]):
        raise ValueError(f"DM epoch checkpoint has an invalid epoch count: {path}")
    for key in ("train", "validation", "test"):
        if len(metadata[key]) != completed:
            raise ValueError(f"DM epoch checkpoint has incomplete {key} history: {path}")
    if len(metadata["test_presentations"]) != completed * int(identity["presentations_per_epoch"]):
        raise ValueError(f"DM epoch checkpoint has incomplete presentation history: {path}")
    return metadata, weights, rng_state


def _write_epoch_checkpoint(
    path: Path, identity: dict[str, Any], completed_epochs: int,
    weights: torch.Tensor, train_curve: list[float], val_curve: list[float],
    test_curve: list[float], test_presentations: list[float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": "dm_associative_epoch_v1", "identity": identity,
        "completed_epochs": completed_epochs, "train": train_curve,
        "validation": val_curve, "test": test_curve,
        "test_presentations": test_presentations,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(
            stream, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
            weights=weights.detach().cpu().numpy(),
            torch_rng_state=torch.get_rng_state().numpy(),
        )
    temporary.replace(path)


def _run_spifly_associative(
    dataset, seed: int, output: Path, config: dict[str, Any], device: torch.device,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    force: bool = False,
) -> None:
    seed_everything(seed)
    model_config = config["spifly_random_sparse_associative"]
    model = build_spifly_associative_model(seed=seed, config={
        "dataset_id": config["dataset_id"],
        "hidden_dim": model_config["hidden_dim"],
        "input_connection_probability": model_config["input_connection_probability"],
        "input_weight_min": model_config["input_weight_min"],
        "input_weight_max": model_config["input_weight_max"],
        "decay_neu": model_config["decay_neu"],
        "noise_level": model_config["noise_level"],
        "hidden_inhibition_factor": model_config["hidden_inhibition_factor"],
        "associative_learning_rate": model_config["associative_learning_rate"],
        "associative_weight_decay": model_config["associative_weight_decay"],
        "input_amplitude": model_config["input_amplitude"],
        "normalize_pre_rate": model_config["normalize_pre_rate"],
        "input_threshold": model_config["input_threshold"],
        "hidden_threshold": model_config["hidden_threshold"],
        "output_threshold": model_config["output_threshold"],
    }, device=device)
    traces = torch.as_tensor(dataset.traces, dtype=torch.float32, device=device)
    targets = torch.as_tensor(dataset.targets, dtype=torch.long, device=device)
    train_batches, val_batches, test_batches = _dm_batches(dataset, seed)
    ordered_test = [np.concatenate(test_batches)]
    train_curve, val_curve, test_curve, test_presentations = [], [], [], []
    epochs = int(model_config["epochs"])
    source_hash = _sha256(REPO_ROOT / "dataset" / "drosophila_melanogaster_olfactory" / "original" / "drosophila_melanogaster_olfactory_traces.npz")
    checkpoint_path = output.with_suffix(".checkpoint.npz")
    identity = {
        "branch": "spifly_associative", "seed": int(seed),
        "config": model_config, "source_sha256": source_hash,
        "epochs": epochs, "presentations_per_epoch": len(train_batches),
    }
    start_epoch = 0
    saved = None if force else _load_epoch_checkpoint(
        checkpoint_path, identity, tuple(model.associative_weight.shape),
    )
    if saved is not None:
        metadata, saved_weights, rng_state = saved
        model.associative_weight.copy_(torch.from_numpy(saved_weights).to(device))
        train_curve = list(metadata["train"])
        val_curve = list(metadata["validation"])
        test_curve = list(metadata["test"])
        test_presentations = list(metadata["test_presentations"])
        start_epoch = int(metadata["completed_epochs"])
        torch.set_rng_state(torch.from_numpy(rng_state.copy()))
        if progress_callback is not None:
            progress_callback({"action": "resume", "completed_epochs": start_epoch,
                               "epochs": epochs})

    for epoch in range(start_epoch, epochs):
        epoch_started = time.perf_counter()
        correct = total = 0
        for batch_index, rows in enumerate(train_batches, start=1):
            if progress_callback is not None:
                progress_callback({"action": "batch_start", "epoch": epoch + 1,
                                   "epochs": epochs, "batch": batch_index,
                                   "batches": len(train_batches)})
            idx = torch.as_tensor(rows, dtype=torch.long, device=device)
            model_output = model(traces[idx], labels=targets[idx], learning_enabled=True)
            predictions = model_output["output_counts"].argmax(dim=1)
            correct += int((predictions == targets[idx]).sum().item())
            total += len(rows)
            with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" and device.index is not None else []):
                test_idx = torch.as_tensor(ordered_test[0], dtype=torch.long, device=device)
                with torch.inference_mode():
                    scores = model(traces[test_idx])["output_counts"]
                test_presentations.append(float((scores.argmax(dim=1) == targets[test_idx]).float().mean().item()))
            if progress_callback is not None:
                progress_callback({"action": "batch_complete", "epoch": epoch + 1,
                                   "epochs": epochs, "batch": batch_index,
                                   "batches": len(train_batches)})
        train_curve.append(correct / total)
        if progress_callback is not None:
            progress_callback({"action": "evaluation", "epoch": epoch + 1,
                               "epochs": epochs})
        for batches, store in ((val_batches, val_curve), (test_batches, test_curve)):
            indices = np.concatenate(batches)
            idx = torch.as_tensor(indices, dtype=torch.long, device=device)
            with torch.inference_mode():
                scores = model(traces[idx])["output_counts"]
            store.append(float((scores.argmax(dim=1) == targets[idx]).float().mean().item()))
        _write_epoch_checkpoint(
            checkpoint_path, identity, epoch + 1, model.associative_weight,
            train_curve, val_curve, test_curve, test_presentations,
        )
        if progress_callback is not None:
            progress_callback({
                "action": "epoch",
                "epoch": epoch + 1, "epochs": int(model_config["epochs"]),
                "train_accuracy": train_curve[-1],
                "validation_accuracy": val_curve[-1], "test_accuracy": test_curve[-1],
                "elapsed_seconds": time.perf_counter() - epoch_started,
            })
    _write_run(output, {
        "seed": seed, "config": model_config,
        "dataset_source_sha256": source_hash,
        "protocol": "Spi-Fly random-sparse spiking frontend with online associative hidden-to-output learning",
        "train": train_curve, "validation": val_curve, "test": test_curve,
        "test_presentations": test_presentations,
    })
    checkpoint_path.unlink(missing_ok=True)


def _run_spifly_bptt(
    dataset, seed: int, output: Path, config: dict[str, Any], device: torch.device,
    result_root: Path, progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    from .spifly_bptt import train_spifly_bptt

    result = train_spifly_bptt(
        dataset, seed=seed, config=config["spifly_bptt"], device=device,
        progress_callback=progress_callback,
    )
    result["dataset_source_sha256"] = _sha256(REPO_ROOT / "dataset" / "drosophila_melanogaster_olfactory" / "original" / "drosophila_melanogaster_olfactory_traces.npz")
    _write_run(result_root / "bptt_pretraining" / f"seed_{seed}.json", {
        "seed": seed,
        "test": result["initial_test_accuracy"],
    })
    _write_run(output, result)


def _dm_learning_worker(branch, config, result_root, archive_paths, source_hash, force, event_queue):
    """Run one independent CPU learning route in a spawned process."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    dataset = load_drosophila_olfactory_dataset()
    root = Path(result_root)
    device = torch.device("cpu")

    def emit(stage, action, **details):
        event_queue.put({"stage": stage, "action": action, "branch": branch, **details})

    def forward_progress(stage, seed, **extra):
        def callback(row):
            details = dict(row)
            action = details.pop("action", "epoch")
            emit(stage, action, seed=int(seed), device="cpu", **extra, **details)
        return callback

    if branch.startswith("rtp_"):
        variant = branch.removeprefix("rtp_")
        archive_path = Path(archive_paths[variant])
        for seed in config["rtp_associative_readout"].get(
                "random_seed_ids", config["spifly_bptt"]["random_seed_ids"]):
            output = root / "runs" / branch / f"seed_{seed}.json"
            if output.is_file() and not force:
                previous = json.loads(output.read_text(encoding="utf-8"))
                if (previous.get("config") != config["rtp_associative_readout"]
                        or previous.get("variant") != variant
                        or previous.get("rtp_archive_sha256") != _sha256(archive_path)
                        or len(previous.get("test_presentations", [])) != 150):
                    raise ValueError("Existing RTP readout run is stale or incomplete; set force=True: " + str(output))
                output.with_suffix(".checkpoint.npz").unlink(missing_ok=True)
                emit("rtp_associative", "reused", variant=variant, seed=int(seed), run=str(output))
                continue
            emit("rtp_associative", "start", variant=variant, seed=int(seed), device="cpu", run=str(output))
            _run_rtp_associative(
                dataset, archive_path, variant, int(seed), output, config, device,
                progress_callback=forward_progress("rtp_associative", seed, variant=variant),
                force=force,
            )
            emit("rtp_associative", "complete", variant=variant, seed=int(seed), run=str(output))
    elif branch == "spifly_associative":
        for seed in config["spifly_random_sparse_associative"]["random_seed_ids"]:
            output = root / "runs" / "spifly" / f"seed_{seed}.json"
            if output.is_file() and not force:
                previous = json.loads(output.read_text(encoding="utf-8"))
                if (previous.get("config") != config["spifly_random_sparse_associative"]
                        or previous.get("dataset_source_sha256") != source_hash
                        or len(previous.get("test_presentations", [])) != 150):
                    raise ValueError("Existing Spi-Fly associative run is stale or incomplete; set force=True: " + str(output))
                output.with_suffix(".checkpoint.npz").unlink(missing_ok=True)
                emit("spifly_associative", "reused", seed=int(seed), run=str(output))
                continue
            emit("spifly_associative", "start", seed=int(seed), device="cpu", run=str(output))
            _run_spifly_associative(
                dataset, int(seed), output, config, device,
                progress_callback=forward_progress("spifly_associative", seed),
                force=force,
            )
            emit("spifly_associative", "complete", seed=int(seed), run=str(output))
    elif branch == "spifly_bptt":
        for seed in config["spifly_bptt"]["random_seed_ids"]:
            output = root / "runs" / "bptt" / f"seed_{seed}.json"
            pretraining_path = root / "bptt_pretraining" / f"seed_{seed}.json"
            if output.is_file() and not force:
                previous = json.loads(output.read_text(encoding="utf-8"))
                if (previous.get("config") != config["spifly_bptt"]
                        or previous.get("dataset_source_sha256") != source_hash
                        or len(previous.get("test_presentations", [])) != 150):
                    raise ValueError("Existing Spi-Fly BPTT run is stale or incomplete; set force=True: " + str(output))
                if not pretraining_path.is_file():
                    _write_run(pretraining_path, {"seed": int(seed), "test": previous["initial_test_accuracy"]})
                emit("spifly_bptt", "reused", seed=int(seed), device="cpu", run=str(output))
                continue
            emit("spifly_bptt", "start", seed=int(seed), device="cpu", run=str(output))
            _run_spifly_bptt(
                dataset, int(seed), output, config, device, root,
                progress_callback=lambda row, seed=int(seed): emit(
                    "spifly_bptt", "epoch", seed=seed, device="cpu", **row,
                ),
            )
            emit("spifly_bptt", "complete", seed=int(seed), device="cpu", run=str(output))
    else:
        raise ValueError(f"Unknown DM learning branch: {branch}")
    emit("learning_branch", "complete")
    return branch


def _dm_shared_input_worker(config_path, result_root, force, event_queue):
    """Prepare shared Brian2 input in a process, where signal handlers work."""
    event_queue.put({"stage": "analog_to_spiking", "action": "start",
                     "output": str(Path(result_root) / "inputs" / "dm_analog_lif_spikes.npz")})
    raster_path = encode_dm_inputs(
        force=force, config_path=config_path, result_root=result_root,
    )
    event_queue.put({"stage": "analog_to_spiking", "action": "complete"})
    return str(raster_path)


def _dm_rtp_frontend_worker(variant, config_path, result_root, force,
                            include_rtp_simulation, event_queue):
    """Build one RTP archive in an isolated process and stream its progress."""
    branch = f"rtp_{variant}"
    output = Path(result_root) / "archives" / f"dm_rtp_{variant}.npz"
    event_queue.put({"stage": "rtp_frontend", "action": "start", "branch": branch,
                     "variant": variant, "output": str(output)})
    if (force or not output.is_file()) and not include_rtp_simulation:
        raise FileNotFoundError(
            "DM RTP archive is missing and include_rtp_simulation=False: " + str(output)
        )

    archive_path = simulate_dm_rtp(
        variant,
        force=force,
        config_path=config_path,
        result_root=result_root,
        progress_callback=lambda fraction: event_queue.put({
            "stage": "rtp_frontend", "action": "progress", "branch": branch,
            "variant": variant, "completed_fraction": float(fraction),
        }),
    )
    event_queue.put({"stage": "rtp_frontend", "action": "complete", "branch": branch,
                     "variant": variant, "archive": str(archive_path)})
    return str(archive_path)


def run_dm_pipeline(
    *, device: str = "cpu", force: bool = False, include_rtp_simulation: bool = True,
    config_path: str | Path = CONFIG_PATH, result_root: str | Path = RESULT_ROOT,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Path]:
    """Run all DM stages, persisting each stage before downstream loading."""
    config = load_dm_config(config_path)
    dataset = load_drosophila_olfactory_dataset()
    _validate_config_against_dataset(config, dataset)
    result_root = Path(result_root)
    config_root = result_root
    config_root.mkdir(parents=True, exist_ok=True)
    (config_root / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    source_hash = _sha256(REPO_ROOT / "dataset" / "drosophila_melanogaster_olfactory" / "original" / "drosophila_melanogaster_olfactory_traces.npz")
    split_hash = _sha256(REPO_ROOT / "dataset" / "drosophila_melanogaster_olfactory" / "trial_splits.csv")
    manifest_path = result_root / "run_manifest.json"
    if manifest_path.is_file() and not force:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("config") != config or previous.get("dataset_source_sha256") != source_hash or previous.get("split_sha256") != split_hash:
            raise ValueError("Existing DM run manifest does not match current config/data; set force=True")
    def report(stage: str, action: str, **details: Any) -> None:
        if progress_callback is not None:
            progress_callback({"stage": stage, "action": action, **details})

    context = multiprocessing.get_context("spawn")
    branches = ("rtp_small", "rtp_large", "spifly_associative", "spifly_bptt")
    if device != "cpu":
        report("device", "override", requested=device, selected="cpu",
               reason="05 runs all four learning branches concurrently on CPU")
    report("learning", "parallel_start", branches=list(branches), device="cpu", workers=4)

    with context.Manager() as manager:
        events = manager.Queue()
        with ProcessPoolExecutor(max_workers=4, mp_context=context) as executor:
            pending = {}
            worker_errors: list[str] = []

            def harvest(future, *, branch: str, stage: str):
                """Collect worker failures without stopping the event pump."""
                try:
                    return future.result()
                except Exception as exc:
                    message = f"{branch}: {type(exc).__name__}: {exc}"
                    worker_errors.append(message)
                    report(stage, "failed", branch=branch, error=message)
                    return None

            # Spi-Fly reads the original analog traces, so start both branches
            # while the shared raster and the two RTP archives are being built.
            for branch in ("spifly_associative", "spifly_bptt"):
                future = executor.submit(
                    _dm_learning_worker, branch, config, str(result_root), {},
                    source_hash, force, events,
                )
                pending[future] = branch

            preparation = executor.submit(
                _dm_shared_input_worker, str(config_path), str(result_root), force, events,
            )
            last_heartbeat = time.monotonic()

            def pump_events(timeout=0.2):
                nonlocal last_heartbeat
                try:
                    event = events.get(timeout=timeout)
                except queue.Empty:
                    pass
                else:
                    report(event.pop("stage"), event.pop("action"), **event)
                    while True:
                        try:
                            event = events.get_nowait()
                        except queue.Empty:
                            break
                        report(event.pop("stage"), event.pop("action"), **event)
                if time.monotonic() - last_heartbeat >= 5.0:
                    report("learning", "heartbeat")
                    last_heartbeat = time.monotonic()

            # Only the shared raster is a prerequisite for the RTP
            # frontends. Keep pumping other workers while encoding runs,
            # but do not wait for the long Spi-Fly/BPTT training branches
            # to finish before submitting small/large RTP.
            while not preparation.done():
                pump_events()
                for future in list(pending):
                    if future.done():
                        harvest(future, branch=pending[future], stage="learning_branch")
                        del pending[future]
            try:
                raster_path = preparation.result()
            except Exception as exc:
                message = f"shared analog-to-spiking preparation: {type(exc).__name__}: {exc}"
                worker_errors.append(message)
                report("analog_to_spiking", "failed", error=message)
                raster_path = None

            if raster_path is not None:
                # One archive per RTP size contains every DM sample. All ten
                # associative seeds for that size read this same complete archive,
                # so a seed cannot start while its archive is still being written.
                # Small and large remain independent: each begins readout as soon
                # as its own archive is complete.
                frontend_futures = {
                    executor.submit(
                        _dm_rtp_frontend_worker, variant, str(config_path), str(result_root),
                        force, include_rtp_simulation, events,
                    ): variant
                    for variant in ("small", "large")
                }
            else:
                frontend_futures = {}
                for branch in ("rtp_small", "rtp_large"):
                    report("rtp_frontend", "failed", branch=branch,
                           error="Skipped because shared analog-to-spiking preparation failed")

            while frontend_futures or pending:
                pump_events()
                for future, variant in list(frontend_futures.items()):
                    if future.done():
                        archive_result = harvest(
                            future, branch=f"rtp_{variant}", stage="rtp_frontend",
                        )
                        del frontend_futures[future]
                        branch = f"rtp_{variant}"
                        if archive_result is not None:
                            learner = executor.submit(
                                _dm_learning_worker, branch, config, str(result_root),
                                {variant: str(Path(archive_result))}, source_hash, force, events,
                            )
                            pending[learner] = branch
                        else:
                            report("learning_branch", "failed", branch=branch,
                                   error="Skipped because RTP frontend worker failed")
                for future in list(pending):
                    if future.done():
                        harvest(future, branch=pending[future], stage="learning_branch")
                        del pending[future]
            while True:
                try:
                    event = events.get_nowait()
                except queue.Empty:
                    break
                report(event.pop("stage"), event.pop("action"), **event)

            if worker_errors:
                raise RuntimeError("One or more DM pipeline workers failed:\n- " + "\n- ".join(worker_errors))

    archive_paths = {
        variant: result_root / "archives" / f"dm_rtp_{variant}.npz"
        for variant in ("small", "large")
    }
    report("render", "start", output=str(result_root / "figures"))
    paths = render_figure6_and_table5(
        result_root,
        pretraining_root=result_root / "bptt_pretraining",
    )
    manifest = {
        "schema": "dm_figure6_table5_run_v1",
        "config": config,
        "dataset_source_sha256": source_hash,
        "split_sha256": split_hash,
        "input_raster_sha256": _sha256(result_root / "inputs" / "dm_analog_lif_spikes.npz"),
        "rtp_archive_sha256": {variant: _sha256(path) for variant, path in archive_paths.items()},
        "seed_ids": config["spifly_bptt"]["random_seed_ids"],
        "outputs": {key: str(path.relative_to(REPO_ROOT)) for key, path in paths.items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report("render", "complete", outputs={key: str(value) for key, value in paths.items()})
    return paths
