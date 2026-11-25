"""Fresh-data RTP subnet-count experiment for Figure 7."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import multiprocessing
import queue
import tempfile
from concurrent.futures import ProcessPoolExecutor
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np

from rtp_release.data import prepare_formal_dataset_source
from rtp_release.poisson_inputs import generate_hc_trial_chunk, generate_sensor_poisson_chunk
from rtp_release.readout_window import readout_step_bounds
from rtp_release.rtp_frontend import RTPFrontendConfig, make_pair_delay_layout, simulate_rtp_frontend
from rtp_release.seed_library import load_seed_library

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "figure7_configs.json"
RTP_CONFIG_PATH = ROOT / "config" / "rtp_frontend_configs.json"
RESULT_ROOT = ROOT / "results" / "figure7_subnet_count_1p8s_full"
SEED_PATH = ROOT / "config" / "formal_poisson_seed_library.json"


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema") != "rtp_subnet_count_figure7_v4":
        raise ValueError("Unexpected Figure 7 configuration schema")
    if cfg["subnet_counts"] != [1, 3, 5, 8] or cfg["perturbation_levels"] != [0.0, 0.2]:
        raise ValueError("Figure 7 expects N=1,3,5,8 and perturbations 0%,20%")
    protocol = cfg["input_protocol"]
    window = tuple(float(value) for value in protocol["readout_window_ms"])
    duration_ms = float(protocol["frontend_duration_ms"])
    if (not protocol.get("same_poisson_streams_across_subnet_conditions")
            or duration_ms != 1800.0
            or window != (0.0, duration_ms)):
        raise ValueError("Figure 7 must use shared 1.8 s Poisson streams and read out the full 0–1800 ms interval")
    for dataset in cfg["datasets"]:
        duration_ms = float(cfg["rtp_base_parameters"][dataset]["parameters"]["duration_ms"])
        if duration_ms != float(protocol["frontend_duration_ms"]):
            raise ValueError(f"Figure 7 duration does not match its RTP config for {dataset}")
    return cfg


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _frontend_config(cfg: dict, dataset: str, n_subnets: int) -> RTPFrontendConfig:
    values = dict(cfg["rtp_base_parameters"][dataset]["parameters"])
    n5_gain = float(values["cd_branch_input_pA"])
    factor = float(cfg["gain_factors_relative_to_5_over_N"][dataset][str(n_subnets)])
    values["n_subnets"] = int(n_subnets)
    values["cd_branch_input_pA"] = n5_gain * (5.0 / n_subnets) * factor
    values["pair_strides"] = tuple(values["pair_strides"])
    return RTPFrontendConfig(**values)


def _seeded_normal(seed: int, name: str, size: int) -> np.ndarray:
    state = int(seed) & ((1 << 63) - 1)
    for byte in name.encode("utf-8"):
        state = (state * 1_000_003 + int(byte) + 97_409) & ((1 << 63) - 1)
    return np.random.default_rng(state).standard_normal(size)


def _nominal_branch_delays(config: RTPFrontendConfig, channels: int) -> tuple[np.ndarray, np.ndarray]:
    layout = make_pair_delay_layout(channels, config)
    delays_a, delays_b = [], []
    for _, _, signed_delay_ms in layout:
        base_delay_ms = max(config.dt_ms, abs(signed_delay_ms))
        delays_a.append(base_delay_ms + max(signed_delay_ms, 0.0))
        delays_b.append(base_delay_ms + max(-signed_delay_ms, 0.0))
    # Match _connect_delay_bank's feature-major, subnet-minor connection order.
    return (
        np.repeat(np.asarray(delays_a, dtype=np.float64), config.n_subnets),
        np.repeat(np.asarray(delays_b, dtype=np.float64), config.n_subnets),
    )


def _local_mismatch(config: RTPFrontendConfig, channels: int, sigma: float, seed: int) -> dict[str, np.ndarray] | None:
    if sigma == 0:
        return None
    layout = make_pair_delay_layout(channels, config)
    nominal_delay_a, nominal_delay_b = _nominal_branch_delays(config, channels)
    bases = {
        "rda_threshold_v": (config.rda_threshold_v, channels * config.n_subnets, "rda_neuron"),
        "input_accumulator_increment": (config.input_accumulator_increment, channels * config.n_subnets, "input_to_rda_synapse"),
        "cd_threshold_v": (config.cd_threshold_v, len(layout), "cd_neuron"),
        "cd_branch_a_input_pA": (config.cd_branch_input_pA, len(layout) * config.n_subnets, "cd_branch_synapse"),
        "cd_branch_b_input_pA": (config.cd_branch_input_pA, len(layout) * config.n_subnets, "cd_branch_synapse"),
        "cd_branch_a_delay_ms": (nominal_delay_a, nominal_delay_a.size, "cd_branch_delay"),
        "cd_branch_b_delay_ms": (nominal_delay_b, nominal_delay_b.size, "cd_branch_delay"),
    }
    output = {}
    for field, (base, size, resource) in bases.items():
        base_values = np.asarray(base, dtype=np.float64)
        noise = _seeded_normal(seed, resource + "." + field, int(size))
        if field.endswith("_delay_ms"):
            perturbed = base_values * np.maximum(0.0, 1.0 + sigma * noise)
            quantized = np.rint(perturbed / config.dt_ms) * config.dt_ms
            output[field] = np.maximum(quantized, config.dt_ms)
        else:
            values = base_values * np.maximum(0.0, 1.0 + sigma * noise)
            output[field] = (
                np.maximum(values, np.finfo(np.float64).eps)
                if np.all(base_values >= 0.0)
                else np.minimum(values, -np.finfo(np.float64).eps)
            )
    return output


def _mismatch_manifest(
    config: RTPFrontendConfig, channels: int, mismatch: dict[str, np.ndarray] | None,
) -> dict | None:
    if mismatch is None:
        return None
    arrays = {}
    for name, values in sorted(mismatch.items()):
        contiguous = np.ascontiguousarray(values, dtype=np.float64)
        arrays[name] = {
            "shape": list(contiguous.shape),
            "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        }
    nominal_a, nominal_b = _nominal_branch_delays(config, channels)
    effective_a = mismatch["cd_branch_a_delay_ms"]
    effective_b = mismatch["cd_branch_b_delay_ms"]
    return {
        "arrays": arrays,
        "physical_delay_quantization_ms": config.dt_ms,
        "physical_delay_minimum_ms": config.dt_ms,
        "changed_connection_count_by_branch": {
            "a": int(np.count_nonzero(effective_a != nominal_a)),
            "b": int(np.count_nonzero(effective_b != nominal_b)),
        },
        "total_connection_count_by_branch": {
            "a": int(nominal_a.size),
            "b": int(nominal_b.size),
        },
    }


def _load_source(dataset: str, repetition: int, result_root: Path) -> tuple[Path, dict[str, np.ndarray]]:
    path = result_root / "sources" / dataset / f"repeat_{repetition:02d}.npz"
    prepare_formal_dataset_source(dataset, repetition_id=repetition, output_path=path)
    with np.load(path, allow_pickle=False) as data:
        return path, {key: np.asarray(data[key]) for key in data.files}


def _frontend_archive(
    cfg: dict,
    dataset: str,
    n_subnets: int,
    repetition: int,
    sigma: float,
    source_path: Path,
    source: dict[str, np.ndarray],
    force: bool,
    result_root: Path,
    progress_callback: Callable[[dict], None] | None = None,
) -> Path:
    label = "sigma_0" if sigma == 0 else "sigma_0p2"
    output = result_root / "frontends" / dataset / f"n{n_subnets}" / f"repeat_{repetition:02d}" / f"{label}.npz"
    config = _frontend_config(cfg, dataset, n_subnets)
    window_ms = tuple(float(value) for value in cfg["input_protocol"]["readout_window_ms"])
    step_start, step_stop = readout_step_bounds(
        duration_ms=config.duration_ms, dt_ms=config.dt_ms, window_ms=window_ms,
    )
    library = load_seed_library(SEED_PATH)
    # HC sources record the master seed explicitly; sensor sources record only
    # their split seed. Both perturbation paths use the repetition master seed.
    repetition_seed = int(source["repetition_seed"]) if "repetition_seed" in source else int(library.master_seed(repetition))
    mismatch = _local_mismatch(config, source["rates_hz"].shape[1], sigma, repetition_seed)
    fingerprint = json.loads(json.dumps({
        "source_sha256": _digest(source_path),
        "config": {name: getattr(config, name) for name in config.__dataclass_fields__},
        "readout_window_ms": list(window_ms),
        "sigma": sigma,
        "seed": repetition_seed,
        "perturbation_protocol": cfg["implementation_perturbation"],
        "effective_mismatch": _mismatch_manifest(config, source["rates_hz"].shape[1], mismatch),
    }))
    if output.is_file() and not force:
        with np.load(output, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
            if metadata.get("fingerprint") == fingerprint:
                return output
        raise ValueError(f"Stale Figure 7 archive: {output}; use force=True")

    n = len(source["sample_ids"])
    counts = []
    chunk_size = int(cfg["input_protocol"]["chunk_size"])
    n_chunks = ceil(n / chunk_size)
    for chunk_index, start in enumerate(range(0, n, chunk_size), start=1):
        stop = min(n, start + chunk_size)
        chunk_started = perf_counter()
        if progress_callback:
            progress_callback({
                "action": "chunk_start", "chunk": chunk_index, "chunks": n_chunks,
                "sample_start": start + 1, "sample_stop": stop, "samples": n,
            })
        if dataset == "hc_odor_dataset":
            chunk = generate_hc_trial_chunk(
                source["rates_hz"][start:stop], source["targets"][start:stop], source["sample_ids"][start:stop],
                source["subset_ids"][start:stop], source["trial_indices"][start:stop], library,
                repetition_id=repetition, n_subnets=n_subnets, duration_ms=config.duration_ms, dt_ms=config.dt_ms,
            )
        else:
            chunk = generate_sensor_poisson_chunk(
                source["rates_hz"][start:stop], source["targets"][start:stop], source["sample_ids"][start:stop], library,
                dataset=dataset, repetition_id=repetition, n_subnets=n_subnets,
                duration_ms=config.duration_ms, dt_ms=config.dt_ms,
            )

        def report_simulation(fraction: float) -> None:
            if progress_callback:
                progress_callback({
                    "action": "simulation_progress", "chunk": chunk_index,
                    "chunks": n_chunks, "fraction": float(fraction),
                    "sample_start": start + 1, "sample_stop": stop, "samples": n,
                })

        with tempfile.TemporaryDirectory(prefix="figure7_rtp_") as temp:
            result = simulate_rtp_frontend(
                chunk.rasters, config, cpp_build_directory=Path(temp) / "cpp",
                local_mismatch=mismatch,
                progress_callback=report_simulation if progress_callback else None,
            )
        counts.append(np.stack([
            np.bincount(
                event.feature_indices[
                    (event.time_steps >= step_start) & (event.time_steps < step_stop)
                ],
                minlength=result.cd_counts.shape[1],
            )
            for event in result.cd_events
        ]).astype(result.cd_counts.dtype, copy=False))
        if progress_callback:
            progress_callback({
                "action": "chunk_complete", "chunk": chunk_index, "chunks": n_chunks,
                "sample_start": start + 1, "sample_stop": stop, "samples": n,
                "elapsed_seconds": perf_counter() - chunk_started,
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, sample_ids=source["sample_ids"], targets=source["targets"], split_ids=source["split_ids"], cd_counts=np.concatenate(counts), metadata_json=np.asarray(json.dumps({"fingerprint": fingerprint, "dataset": dataset, "n_subnets": n_subnets, "repetition": repetition, "sigma": sigma, "duration_ms": config.duration_ms, "readout_window_ms": list(window_ms)}, sort_keys=True)))
    return output


def _run_subnet_pipeline_worker(
    n_subnets: int, repetition: int, config_path: str, result_root: str,
    force: bool, event_queue,
) -> int:
    """Finish one repetition's RTP archives and ML readout for a subnet count."""
    cfg = load_config(config_path)
    root = Path(result_root)
    if repetition not in cfg["repetitions"]:
        raise ValueError(f"Unknown Figure 7 repetition: {repetition}")
    total = len(cfg["datasets"]) * len(cfg["perturbation_levels"])
    event_queue.put({"stage": "rtp", "action": "subnet_start", "n_subnets": n_subnets,
                     "repetition": repetition, "total_archives": total})
    archive_index = 0
    condition_index = 0
    conditions = len(cfg["datasets"])
    for dataset in cfg["datasets"]:
        condition_index += 1
        source_path, source = _load_source(dataset, int(repetition), root)
        condition_archives = {}
        for sigma in cfg["perturbation_levels"]:
            archive_index += 1
            label = "sigma_0" if float(sigma) == 0 else "sigma_0p2"
            output = root / "frontends" / dataset / f"n{n_subnets}" / f"repeat_{int(repetition):02d}" / f"{label}.npz"
            reused = output.is_file() and not force
            event_queue.put({
                "stage": "rtp", "action": "archive_start", "n_subnets": n_subnets,
                "archive_index": archive_index, "total_archives": total,
                "dataset": dataset, "repetition": int(repetition),
                "sigma": float(sigma), "reused": reused,
            })

            def report_chunk(details, *, dataset=dataset, repetition=int(repetition), sigma=float(sigma),
                             archive_index=archive_index):
                event_queue.put({
                    "stage": "rtp", "action": "chunk", "n_subnets": n_subnets,
                    "archive_index": archive_index, "total_archives": total,
                    "dataset": dataset, "repetition": repetition, "sigma": sigma,
                    **details,
                })

            archive = _frontend_archive(
                cfg, dataset, n_subnets, int(repetition), float(sigma),
                source_path, source, force, root,
                progress_callback=report_chunk,
            )
            condition_archives[float(sigma)] = archive
            event_queue.put({
                "stage": "rtp", "action": "archive_complete", "n_subnets": n_subnets,
                "archive_index": archive_index, "total_archives": total,
                "dataset": dataset, "repetition": int(repetition),
                "sigma": float(sigma), "reused": reused, "archive": str(archive),
            })
        event_queue.put({"stage": "ml", "action": "condition_start",
                         "n_subnets": n_subnets, "condition": condition_index,
                         "conditions": conditions, "dataset": dataset,
                         "repetition": int(repetition)})

        def report_grid(message: str) -> None:
            event_queue.put({"stage": "ml", "action": "grid_progress",
                             "n_subnets": n_subnets, "condition": condition_index,
                             "conditions": conditions, "dataset": dataset,
                             "repetition": int(repetition), "message": message})

        result_path, reused_result = _evaluate_condition(
            cfg, dataset, int(repetition), n_subnets, condition_archives,
            root, force, report_grid,
        )
        event_queue.put({"stage": "ml", "action": "condition_complete",
                         "n_subnets": n_subnets, "condition": condition_index,
                         "conditions": conditions, "dataset": dataset,
                         "repetition": int(repetition), "reused": reused_result,
                         "result": str(result_path)})
    event_queue.put({"stage": "rtp", "action": "subnet_complete", "n_subnets": n_subnets,
                     "repetition": repetition, "total_archives": total})
    return n_subnets


def _fit_evaluate(
    clean: dict,
    varied: dict,
    cfg: dict,
    progress_callback: Callable[[str], None] | None = None,
) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    split = clean["split_ids"]
    train, validation, test = split == 0, split == 1, split == 2
    settings = cfg["readout"]
    rf_specs = [dict(n_estimators=settings["random_forest"]["n_estimators"], max_features=f, min_samples_leaf=l, max_depth=d) for f, l, d in itertools.product(settings["random_forest"]["max_features"], settings["random_forest"]["min_samples_leaf"], settings["random_forest"]["max_depth"])]
    svm_specs = [{"C": c, "gamma": g} for c, g in itertools.product(settings["rbf_svm"]["c_values"], settings["rbf_svm"]["gamma_values"])]
    results = {}
    seed = int(settings["model_seed"])
    for family, specs in (("RF", rf_specs), ("RBF-SVM", svm_specs)):
        best_score, best_model, best_params = -1.0, None, None
        for i, spec in enumerate(specs):
            if family == "RF":
                # Repetition-level workers can reach ML together; one RF thread
                # per worker avoids nested CPU oversubscription.
                model = RandomForestClassifier(**spec, n_jobs=settings["random_forest"]["n_jobs"], random_state=seed + i)
            else:
                model = make_pipeline(StandardScaler(), SVC(kernel="rbf", **spec))
            model.fit(clean["cd_counts"][train], clean["targets"][train])
            score = model.score(clean["cd_counts"][validation], clean["targets"][validation])
            if score > best_score:
                best_score, best_model, best_params = score, model, spec
            report_every = max(1, ceil(len(specs) / 6))
            if progress_callback and ((i + 1) % report_every == 0 or i + 1 == len(specs)):
                progress_callback(f"{family} grid {i + 1}/{len(specs)} complete")
        results[family] = {
            "selected": best_params,
            "validation_accuracy": float(best_score),
            "accuracy": {"0.0": float(best_model.score(clean["cd_counts"][test], clean["targets"][test])), "0.2": float(best_model.score(varied["cd_counts"][test], varied["targets"][test]))},
        }
    return results


def _evaluate_condition(
    cfg: dict, dataset: str, repetition: int, n_subnets: int,
    archive_paths: dict[float, Path], result_root: Path, force: bool,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[Path, bool]:
    """Persist one condition so a notebook restart reuses its completed ML work."""
    output = (result_root / "condition_results" / dataset / f"n{n_subnets}"
              / f"repeat_{repetition:02d}.json")
    fingerprint = {
        "dataset": dataset,
        "repetition": repetition,
        "n_subnets": n_subnets,
        "archive_sha256": {
            str(float(sigma)): _digest(path)
            for sigma, path in sorted(archive_paths.items())
        },
        "readout": cfg["readout"],
    }
    if output.is_file() and not force:
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("fingerprint") != fingerprint:
            raise ValueError(f"Stale Figure 7 condition result: {output}; use force=True")
        return output, True

    loaded = {}
    for sigma, path in archive_paths.items():
        with np.load(path, allow_pickle=False) as item:
            loaded[sigma] = {
                key: np.asarray(item[key])
                for key in ("sample_ids", "targets", "split_ids", "cd_counts")
            }
    scores = _fit_evaluate(
        loaded[0.0], loaded[0.2], cfg, progress_callback=progress_callback,
    )
    rows = [
        {"dataset": dataset, "repetition": repetition, "n_subnets": n_subnets,
         "readout": family, "sigma": float(sigma), "accuracy": accuracy,
         "validation_accuracy": item["validation_accuracy"],
         "selected_parameters": json.dumps(item["selected"], sort_keys=True)}
        for family, item in scores.items()
        for sigma, accuracy in item["accuracy"].items()
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({
        "schema": "figure7_condition_result_v1",
        "fingerprint": fingerprint,
        "rows": rows,
    }, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    return output, False


def run_figure7(
    *, force: bool = False, config_path: str | Path = CONFIG_PATH,
    result_root: str | Path = RESULT_ROOT,
    progress_callback: Callable[[dict], None] | None = None,
) -> dict[str, Path]:
    """Run four subnet pipelines; evaluate each condition after its two archives."""
    cfg = load_config(config_path)
    result_root = Path(result_root)
    result_root.mkdir(parents=True, exist_ok=True)

    def report(event: dict) -> None:
        if progress_callback is not None:
            progress_callback(event)
            return
        action = event.get("action")
        n = event.get("n_subnets", "?")
        if action == "source_start":
            message = (f"preparing shared source {event['source_index']}/{event['total_sources']}: "
                       f"{event['dataset']} repeat {event['repetition']:02d}")
        elif action == "source_complete":
            message = (f"prepared shared source {event['source_index']}/{event['total_sources']} in "
                       f"{event['elapsed_seconds']:.1f}s: {event['dataset']} repeat {event['repetition']:02d}")
        elif action == "chunk_start":
            message = (f"chunk {event['chunk']}/{event['chunks']} starting; "
                       f"samples {event['sample_start']}-{event['sample_stop']}/{event['samples']}")
        elif action == "chunk_complete":
            message = f"chunk {event['chunk']}/{event['chunks']} complete in {event['elapsed_seconds']:.1f}s"
        elif action == "archive_start":
            state = "reuse check" if event["reused"] else "start"
            message = (f"archive {event['archive_index']}/{event['total_archives']} {state}: "
                       f"{event['dataset']} repeat {event['repetition']:02d} sigma={event['sigma']:g}")
        elif action == "archive_complete":
            state = "reused" if event["reused"] else "complete"
            message = (f"archive {event['archive_index']}/{event['total_archives']} {state}: "
                       f"{event['dataset']} repeat {event['repetition']:02d} sigma={event['sigma']:g}")
        elif action in ("subnet_start", "subnet_complete"):
            message = f"{action.replace('_', ' ')} ({event['total_archives']} archives)"
        else:
            message = str(event)
        stage = event.get("stage", "rtp")
        print(f"[{stage} N={n}] {message}", flush=True)

    # Source archives are immutable and shared by all four N workers. Prepare
    # them before starting workers so simultaneous processes never race to
    # create the same source. Report this shared setup phase in the notebook.
    source_tasks = [
        (dataset, int(repetition))
        for dataset in cfg["datasets"]
        for repetition in cfg["repetitions"]
    ]
    for source_index, (dataset, repetition) in enumerate(source_tasks, start=1):
        source_started = perf_counter()
        report({"stage": "prepare", "action": "source_start",
                "source_index": source_index, "total_sources": len(source_tasks),
                "dataset": dataset, "repetition": repetition})
        _load_source(dataset, repetition, result_root)
        report({"stage": "prepare", "action": "source_complete",
                "source_index": source_index, "total_sources": len(source_tasks),
                "dataset": dataset, "repetition": repetition,
                "elapsed_seconds": perf_counter() - source_started})

    total_per_n = len(cfg["datasets"]) * len(cfg["repetitions"]) * len(cfg["perturbation_levels"])
    worker_jobs = [
        (int(n_subnets), int(repetition))
        for n_subnets in cfg["subnet_counts"]
        for repetition in cfg["repetitions"]
    ]
    report({"stage": "rtp", "action": "parallel_start", "subnet_counts": list(cfg["subnet_counts"]),
            "archives_per_subnet": total_per_n,
            "conditions_per_subnet": len(cfg["datasets"]) * len(cfg["repetitions"]),
            "workers": len(worker_jobs), "parallelism": "subnet-count by repetition"})
    context = multiprocessing.get_context("spawn")
    worker_errors: list[str] = []
    with context.Manager() as manager:
        events = manager.Queue()
        with ProcessPoolExecutor(max_workers=len(worker_jobs), mp_context=context) as executor:
            futures = {
                executor.submit(
                    _run_subnet_pipeline_worker, n_subnets, repetition,
                    str(config_path), str(result_root), force, events,
                ): (n_subnets, repetition)
                for n_subnets, repetition in worker_jobs
            }
            while futures:
                try:
                    report(events.get(timeout=0.2))
                    while True:
                        try:
                            report(events.get_nowait())
                        except queue.Empty:
                            break
                except queue.Empty:
                    pass
                for future, job in list(futures.items()):
                    if future.done():
                        try:
                            future.result()
                        except Exception as exc:
                            n_subnets, repetition = job
                            message = f"N={n_subnets}: {type(exc).__name__}: {exc}"
                            worker_errors.append(message)
                            report({"stage": "rtp", "action": "worker_failed",
                                    "n_subnets": n_subnets, "repetition": repetition,
                                    "error": message})
                        del futures[future]
                        n_subnets, repetition = job
                        report({"stage": "rtp", "action": "subnet_worker_exited",
                                "n_subnets": n_subnets, "repetition": repetition})
            while True:
                try:
                    report(events.get_nowait())
                except queue.Empty:
                    break

    if worker_errors:
        raise RuntimeError("One or more Figure 7 subnet workers failed:\n- " + "\n- ".join(worker_errors))

    rows = []
    for dataset in cfg["datasets"]:
        for repetition in cfg["repetitions"]:
            for n_subnets in cfg["subnet_counts"]:
                path = (result_root / "condition_results" / dataset
                        / f"n{int(n_subnets)}" / f"repeat_{int(repetition):02d}.json")
                if not path.is_file():
                    raise FileNotFoundError(f"Figure 7 condition did not finish: {path}")
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("schema") != "figure7_condition_result_v1" or len(payload.get("rows", [])) != 4:
                    raise ValueError(f"Incomplete Figure 7 condition result: {path}")
                rows.extend(payload["rows"])
    report({"stage": "complete", "action": "all_conditions_complete",
            "conditions": len(cfg["datasets"]) * len(cfg["repetitions"]) * len(cfg["subnet_counts"])})
    tables = result_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary_path = tables / "figure7_subnet_count_results.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate_path = tables / "figure7_subnet_count_mean_std.csv"
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["n_subnets"], row["readout"], row["sigma"])
        grouped.setdefault(key, []).append(float(row["accuracy"]))
    with aggregate_path.open("w", newline="", encoding="utf-8") as stream:
        columns = ["dataset", "n_subnets", "readout", "sigma", "repetitions", "mean_accuracy", "std_accuracy"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for (dataset, n, readout, sigma), values in sorted(grouped.items()):
            writer.writerow({"dataset": dataset, "n_subnets": n, "readout": readout, "sigma": sigma, "repetitions": len(values), "mean_accuracy": float(np.mean(values)), "std_accuracy": float(np.std(values, ddof=1))})
    figure_path = render_figure7(rows, result_root / "figures")
    return {"figure": figure_path, "table_repetitions": summary_path, "table_mean_std": aggregate_path}


def render_figure7(rows: list[dict], output_dir: Path) -> Path:
    import matplotlib.pyplot as plt

    datasets = (("hc_odor_dataset", "HC"), ("uci_gas_drift", "Gas drift"), ("uci_drift_concentration", "Gas concentration"))
    subnets = (1, 3, 5, 8)
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0), sharey=True)
    for ax, (dataset, title) in zip(axes, datasets):
        all_positions = []
        for family, base in (("RF", 0), ("RBF-SVM", 5)):
            positions = np.arange(4, dtype=float) + base
            all_positions.extend(positions.tolist())
            for sigma, color, marker, ls, label in ((0.0, "#3e78a7", "o", "-", "0% perturbation (reference)"), (0.2, "#7398b5", "D", "--", "20% perturbation")):
                means, stds = [], []
                for n in subnets:
                    values = [float(row["accuracy"]) * 100 for row in rows if row["dataset"] == dataset and row["readout"] == family and int(row["n_subnets"]) == n and float(row["sigma"]) == sigma]
                    means.append(float(np.mean(values)))
                    stds.append(float(np.std(values, ddof=1)))
                x = positions + (0.03 if sigma == 0 else -0.03)
                ax.plot(x, means, color=color, marker=marker, linestyle=ls, markerfacecolor=(color if sigma == 0 else "white"), markeredgecolor=color, linewidth=1.1, markersize=4.2, label=label if ax is axes[0] and family == "RF" else None)
                ax.fill_between(x, np.asarray(means) - stds, np.asarray(means) + stds, color=color, alpha=0.16, linewidth=0)
            ax.text(1.5 + base, -0.18, family, ha="center", va="top", transform=ax.get_xaxis_transform())
        ax.set_xticks(all_positions, [str(n) for n in subnets] * 2)
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color="#d9dfe5", linestyle=(0, (2, 2)), linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
    fig.supxlabel("Number of timing subnetworks N", y=0.02)
    fig.tight_layout(rect=(0, 0.08, 1, 0.88))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "figure7_rtp_subnet_count.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path
