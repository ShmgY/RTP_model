"""Run one release experiment task or finalize an array of completed tasks.

Run ``init`` once, then pass its session JSON to independent Slurm array jobs.
The stage roots and artifact layout match notebooks 01–06.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATASETS = ("hc_odor_dataset", "uci_gas_drift", "uci_drift_concentration")
REPETITIONS = (1, 2, 3, 4, 5)
ARCHITECTURES = ("cm_snn", "fc_snn")
VARIANTS = ("small", "large")
SUBNET_COUNTS = (1, 3, 5, 8)
RESULTS = ROOT / "results" / "full_model_release"
EXPERIMENTS = RESULTS / "experiments"
SOURCES = ROOT / "results" / "prepared_sources" / "formal_static_v1"
CONFIG = ROOT / "config"


def _source(dataset: str, repetition: int) -> Path:
    return SOURCES / dataset / f"repeat_{repetition:02d}.npz"


def _tasks(stage: str) -> list[tuple]:
    if stage == "rtp":
        return [(dataset, repetition, variant) for dataset in DATASETS
                for repetition in REPETITIONS for variant in VARIANTS]
    if stage == "bptt":
        return [(dataset, repetition, architecture) for dataset in DATASETS
                for repetition in REPETITIONS for architecture in ARCHITECTURES]
    if stage == "projection":
        return [(dataset, repetition) for dataset in DATASETS for repetition in REPETITIONS]
    if stage == "sparse_projection":
        return [(dataset, repetition) for dataset in DATASETS for repetition in REPETITIONS]
    if stage == "figure7":
        return [(dataset, repetition, n_subnets) for dataset in DATASETS
                for repetition in REPETITIONS for n_subnets in SUBNET_COUNTS]
    raise ValueError(f"Stage has no array tasks: {stage}")


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _session(path: Path, requested_stage: str | None = None) -> dict:
    path = path.resolve()
    if not path.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("Session JSON must live under model_release/results")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "model_release_terminal_session_v1":
        raise ValueError(f"Unrecognized terminal session: {path}")
    if requested_stage is not None and requested_stage not in data["roots"]:
        raise ValueError(f"Session has no {requested_stage} stage: {path}")
    for stage, raw_root in data["roots"].items():
        if requested_stage is not None and stage != requested_stage:
            continue
        root = Path(raw_root).resolve()
        if not root.is_relative_to(EXPERIMENTS.resolve()):
            raise ValueError(f"Invalid {stage} result root: {root}")
        config = json.loads((root / "run_config.json").read_text(encoding="utf-8"))["configuration"]
        for key, record in config["configs"].items():
            path = Path(record["path"])
            if "section" in record:
                content = json.loads(path.read_text(encoding="utf-8"))[record["section"]]
                value = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
            else:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != record["sha256"]:
                # Older projection-run manifests fingerprinted the complete
                # random-control file. Later additions to unrelated sections
                # (e.g. associative-readout or Spi-Fly settings) must not make
                # an otherwise identical fixed-projection artifact unusable.
                if stage == "projection" and key == "random_control" and "section" not in record:
                    try:
                        saved_projection = record["content"]["random_projection"]
                        current_projection = json.loads(path.read_text(encoding="utf-8")).get("random_projection")
                    except (OSError, KeyError, TypeError, json.JSONDecodeError):
                        saved_projection = current_projection = None
                    if saved_projection is not None and saved_projection == current_projection:
                        continue
                raise ValueError(f"{stage} config changed after init ({key}: {path}); run init again")
    return data


def init() -> Path:
    from experiment_release.notebook_runs import prepare_notebook_run
    from rtp_release.data import prepare_formal_dataset_source

    source_paths = []
    for dataset in DATASETS:
        for repetition in REPETITIONS:
            path = _source(dataset, repetition)
            prepare_formal_dataset_source(dataset, repetition_id=repetition, output_path=path)
            source_paths.append(path)

    rtp, _ = prepare_notebook_run(
        EXPERIMENTS, "table_ii_rtp_frontend",
        config_files={"rtp_frontend": CONFIG / "rtp_frontend_configs.json",
                      "poisson_seed_library": CONFIG / "formal_poisson_seed_library.json"},
        parameters={"datasets": list(DATASETS), "repetitions": list(REPETITIONS),
                    "variants": list(VARIANTS), "chunk_size": 16}, inputs=source_paths,
    )
    bptt, _ = prepare_notebook_run(
        EXPERIMENTS, "table_ii_bptt",
        config_files={"bptt": CONFIG / "bptt_experiment_configs.json",
                      "bptt_selected_hyperparameters": CONFIG / "bptt_preselected_hyperparameters.json",
                      "rtp_frontend": CONFIG / "rtp_frontend_configs.json",
                      "poisson_seed_library": CONFIG / "formal_poisson_seed_library.json"},
        parameters={"datasets": list(DATASETS), "repetitions": list(REPETITIONS),
                    "architectures": list(ARCHITECTURES), "device": "cuda:0",
                    "reproducibility_policy": "cross_machine_v1"},
        inputs=source_paths,
    )
    projection, _ = prepare_notebook_run(
        EXPERIMENTS, "table_ii_random_projection",
        config_files={"bptt": CONFIG / "bptt_experiment_configs.json",
                      "rtp_frontend": CONFIG / "rtp_frontend_configs.json",
                      "poisson_seed_library": CONFIG / "formal_poisson_seed_library.json"},
        config_sections={"random_control": (CONFIG / "random_control_configs.json", "random_projection")},
        parameters={"datasets": list(DATASETS), "repetitions": list(REPETITIONS),
                    "device": "cpu", "batch_size": 32}, inputs=source_paths,
    )
    dm, _ = prepare_notebook_run(
        EXPERIMENTS, "dm_figure6_table5",
        config_files={"dm_figure6": CONFIG / "dm_figure6_configs.json"},
        parameters={"device": "cpu", "parallel_learning_workers": 4}, inputs=source_paths,
    )
    figure7, _ = prepare_notebook_run(
        EXPERIMENTS, "figure7_subnet_count",
        config_files={"figure7": CONFIG / "figure7_configs.json",
                      "rtp_frontend": CONFIG / "rtp_frontend_configs.json",
                      "poisson_seed_library": CONFIG / "formal_poisson_seed_library.json"},
        inputs=source_paths,
    )
    sparse_projection, _ = prepare_notebook_run(
        EXPERIMENTS, "table_ii_random_projection_sparse",
        config_files={"bptt": CONFIG / "bptt_experiment_configs.json",
                      "rtp_frontend": CONFIG / "rtp_frontend_configs.json",
                      "poisson_seed_library": CONFIG / "formal_poisson_seed_library.json"},
        config_sections={"random_control": (CONFIG / "random_control_configs.json", "random_projection_sparse")},
        parameters={"datasets": list(DATASETS), "repetitions": list(REPETITIONS),
                    "device": "cpu", "batch_size": 32},
        inputs=source_paths,
    )
    session = RESULTS / "terminal_sessions" / (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc") + "_" + uuid4().hex[:8] + ".json"
    )
    _atomic_json(session, {
        "schema": "model_release_terminal_session_v1",
        "roots": {key: str(value) for key, value in {
            "rtp": rtp, "bptt": bptt, "projection": projection,
            "sparse_projection": sparse_projection,
            "dm": dm, "figure7": figure7,
        }.items()},
        "source_root": str(SOURCES),
    })
    return session


def _task_rtp(root: Path, dataset: str, repetition: int, variant: str) -> None:
    from rtp_release.frontend_runner import _CommandLineProgress, run_dataset_frontend
    from rtp_release.notebook_pipeline import _validate_historical_root

    prior_reference = root / "rtp_archive_reference.json"
    if prior_reference.is_file():
        for item in json.loads(prior_reference.read_text(encoding="utf-8")).get("archives", []):
            if (item.get("dataset_id"), item.get("repetition_id"), item.get("variant")) != (dataset, repetition, variant):
                continue
            archive = Path(item["path"]).resolve()
            if archive.name == f"repeat_{repetition:02d}" and len(archive.parents) >= 3:
                reason = _validate_historical_root(
                    archive.parents[2], dataset_ids=(dataset,), repetitions=(repetition,),
                    variants=(variant,), source_paths={(dataset, repetition): _source(dataset, repetition)},
                    config_path=CONFIG / "rtp_frontend_configs.json",
                    seed_library_path=CONFIG / "formal_poisson_seed_library.json", chunk_size=16,
                )
                if reason is None:
                    _atomic_json(root / "task_references" / dataset / variant / f"repeat_{repetition:02d}.json",
                                 {"dataset_id": dataset, "repetition_id": repetition,
                                  "variant": variant, "path": str(archive)})
                    print(f"Reusing validated RTP archive: {archive}", flush=True)
                    return

    manifest = run_dataset_frontend(
        dataset_id=dataset, source_path=_source(dataset, repetition),
        output_dir=root / "archives" / variant / dataset / f"repeat_{repetition:02d}",
        repetition_id=repetition, variant=variant,
        config_path=CONFIG / "rtp_frontend_configs.json",
        seed_library_path=CONFIG / "formal_poisson_seed_library.json",
        chunk_size=16, progress=_CommandLineProgress(),
    )
    _atomic_json(root / "task_references" / dataset / variant / f"repeat_{repetition:02d}.json",
                 {"dataset_id": dataset, "repetition_id": repetition, "variant": variant,
                  "path": str(manifest.parent.resolve())})
    print(f"RTP complete: {manifest.parent}", flush=True)


class _TerminalEvents:
    def put(self, event: dict) -> None:
        action = event.get("action")
        if action in ("start", "cache_ready", "resume", "epoch", "export_start", "complete"):
            print(json.dumps(event, sort_keys=True), flush=True)


def _task_bptt(root: Path, dataset: str, repetition: int, architecture: str, index: int) -> None:
    from bptt_release.notebook_parallel import run_bptt_notebook_task

    result = run_bptt_notebook_task(
        index + 1, dataset, repetition, architecture,
        str(_source(dataset, repetition)), str(root),
        str(CONFIG / "bptt_experiment_configs.json"),
        str(CONFIG / "bptt_preselected_hyperparameters.json"), _TerminalEvents(),
    )
    _atomic_json(root / "task_references" / dataset / architecture / f"repeat_{repetition:02d}.json",
                 {"dataset_id": dataset, "repetition_id": repetition,
                  "architecture": architecture, **result})
    _bptt_test_metric(root, dataset, repetition, architecture,
                      Path(result["cache"]), Path(result["checkpoint"]))
    print(f"BPTT complete: {result['checkpoint']}", flush=True)


def _bptt_test_metric(root: Path, dataset: str, repetition: int, architecture_key: str,
                      cache_path: Path, checkpoint_path: Path) -> None:
    """Write the same held-out Table III metric as notebook 02, once per model."""
    import torch
    from bptt_release import (build_bptt_model, load_bptt_experiment_config,
                              load_bptt_poisson_input_cache)

    config_path = CONFIG / "bptt_experiment_configs.json"
    metric_path = (root / "bptt" / "evaluation" / "table_iii_test_accuracy" / dataset
                   / f"repeat_{repetition:02d}" / f"{architecture_key}.json")
    fingerprint = {
        "dataset_id": dataset, "repetition_id": repetition,
        "architecture": architecture_key,
        "bptt_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "input_cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
    }
    if metric_path.is_file():
        previous = json.loads(metric_path.read_text(encoding="utf-8"))
        if previous.get("fingerprint") == fingerprint:
            print(f"Reusing BPTT test metric: {metric_path}", flush=True)
            return
    experiment = load_bptt_experiment_config(dataset, config_path=config_path)
    architecture = experiment.architectures[architecture_key]
    summary = json.loads((checkpoint_path.parent / "training_summary.json").read_text(encoding="utf-8"))
    model = build_bptt_model(
        experiment.dataset, architecture["id"], device="cpu",
        hidden_to_output_dropout=float(summary["selected"]["hidden_to_output_dropout"]),
        sparse_init_mode=architecture["sparse_init_mode"],
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    cache = load_bptt_poisson_input_cache(cache_path)
    test_rows = cache.split_ids == 2
    spikes = torch.as_tensor(cache.spikes[test_rows], dtype=torch.float32)
    targets = torch.as_tensor(cache.targets[test_rows], dtype=torch.long)
    with torch.inference_mode():
        predictions = model(spikes).argmax(dim=1)
    accuracy = float((predictions == targets).float().mean().item())
    _atomic_json(metric_path, {
        "dataset_id": dataset, "repetition_id": repetition,
        "architecture": architecture_key, "test_accuracy": accuracy,
        "checkpoint": str(checkpoint_path.resolve()), "input_cache": str(cache_path.resolve()),
        "fingerprint": fingerprint,
    })
    print(f"BPTT test accuracy {dataset} r{repetition:02d} {architecture_key}: {accuracy:.4f}", flush=True)


def _task_projection(root: Path, bptt_root: Path, dataset: str, repetition: int) -> None:
    from bptt_release import load_bptt_experiment_config, prepare_bptt_poisson_input_cache
    from random_control_release import (build_random_projection_model,
                                        export_random_projection_counts,
                                        load_random_control_config,
                                        save_random_projection_matrix)

    experiment = load_bptt_experiment_config(dataset)
    cache = bptt_root / "bptt" / "cache" / dataset / f"repeat_{repetition:02d}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_bptt_poisson_input_cache(
            experiment, repetition_id=repetition,
            source_path=_source(dataset, repetition), output_path=cache,
        )
    config = load_random_control_config("random_projection", path=CONFIG / "random_control_configs.json")
    folder = root / "features" / "random_projection" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    matrix = folder / "projection_matrix.npz"
    with matrix.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save_random_projection_matrix(
            dataset, matrix, seed=int(config["weight_seed"]),
            rtp_variant=config["rtp_variant"],
            weight_initialization=config["weight_initialization"],
        )
    model = build_random_projection_model(
        dataset, matrix, config, rtp_variant=config["rtp_variant"], device="cpu",
    )
    output = folder / f"repeat_{repetition:02d}.npz"
    export_random_projection_counts(
        cache, model, output, dataset_id=dataset, repetition_id=repetition,
        batch_size=32, device="cpu",
        batch_progress_callback=lambda batch, total, samples, all_samples:
            print(f"projection {dataset} r{repetition:02d}: batch {batch}/{total} "
                  f"samples {samples}/{all_samples}", flush=True),
    )
    print(f"Projection complete: {output}", flush=True)


def _task_sparse_projection(root: Path, bptt_root: Path, dataset: str, repetition: int) -> None:
    from bptt_release import load_bptt_experiment_config, prepare_bptt_poisson_input_cache
    from random_control_release import (build_random_projection_model,
                                        export_random_projection_counts,
                                        load_random_control_config,
                                        save_random_projection_matrix)

    experiment = load_bptt_experiment_config(dataset)
    cache = bptt_root / "bptt" / "cache" / dataset / f"repeat_{repetition:02d}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_bptt_poisson_input_cache(
            experiment, repetition_id=repetition,
            source_path=_source(dataset, repetition), output_path=cache,
        )
    config = load_random_control_config("random_projection_sparse", path=CONFIG / "random_control_configs.json")
    seed = int(config["base_seed"]) + int(repetition)
    variant = str(config["rtp_variant"])
    folder = root / "features" / "random_projection_sparse" / dataset
    output = folder / f"repeat_{repetition:02d}.npz"
    matrix = folder / f"repeat_{repetition:02d}" / "projection_matrix.npz"
    matrix.parent.mkdir(parents=True, exist_ok=True)
    with matrix.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save_random_projection_matrix(
            dataset, matrix, seed=seed, rtp_variant=variant,
            weight_initialization=config["weight_initialization"],
            connection_probability=float(config["input_connection_probability"]),
            connection_sampling=str(config["connection_sampling"]),
            shared_across_repetitions=False,
        )
    model_config = dict(config)
    model_config["weight_seed"] = seed
    model = build_random_projection_model(
        dataset, matrix, model_config, rtp_variant=variant, device="cpu",
    )
    export_random_projection_counts(
        cache, model, output, dataset_id=dataset, repetition_id=repetition,
        batch_size=32, device="cpu",
        batch_progress_callback=lambda batch, total, samples, all_samples:
            print(f"sparse projection {dataset} r{repetition:02d}: batch {batch}/{total} "
                  f"samples {samples}/{all_samples}", flush=True),
    )
    _atomic_json(root / "task_references" / dataset / f"repeat_{repetition:02d}.json",
                 {"dataset_id": dataset, "repetition_id": repetition,
                  "path": str(output.resolve()), "matrix": str(matrix.resolve())})
    print(f"Sparse projection complete: {output}", flush=True)


def _task_figure7(root: Path, dataset: str, repetition: int, n_subnets: int) -> None:
    from figure7_release.experiment import (_evaluate_condition, _frontend_archive,
                                            _load_source, load_config)

    cfg = load_config(CONFIG / "figure7_configs.json")
    if dataset not in cfg["datasets"] or repetition not in cfg["repetitions"] or n_subnets not in cfg["subnet_counts"]:
        raise ValueError("Figure 7 task is not declared in its config")
    source_folder = root / "sources" / dataset
    source_folder.mkdir(parents=True, exist_ok=True)
    with (source_folder / f"repeat_{repetition:02d}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source_path, source = _load_source(dataset, repetition, root)
    archives = {}
    for sigma in cfg["perturbation_levels"]:
        sigma = float(sigma)
        print(f"Figure 7 RTP {dataset} r{repetition:02d} N={n_subnets} sigma={sigma:g}", flush=True)

        def progress(event: dict) -> None:
            if event.get("action") == "chunk_complete":
                print(f"  chunk {event['chunk']}/{event['chunks']} ({event['elapsed_seconds']:.1f}s)", flush=True)

        archives[sigma] = _frontend_archive(cfg, dataset, n_subnets, repetition, sigma,
                                             source_path, source, False, root, progress)
    def grid(message: str) -> None:
        print(f"Figure 7 ML {dataset} r{repetition:02d} N={n_subnets}: {message}", flush=True)
    result, reused = _evaluate_condition(cfg, dataset, repetition, n_subnets,
                                         archives, root, False, grid)
    print(f"Figure 7 condition {'reused' if reused else 'complete'}: {result}", flush=True)


def task(session: dict, stage: str, index: int) -> None:
    tasks = _tasks(stage)
    if index not in range(len(tasks)):
        raise ValueError(f"{stage} index must be 0..{len(tasks) - 1}")
    roots = {key: Path(value) for key, value in session["roots"].items()}
    if stage == "rtp":
        _task_rtp(roots[stage], *tasks[index])
    elif stage == "bptt":
        _task_bptt(roots[stage], *tasks[index], index)
    elif stage == "figure7":
        _task_figure7(roots[stage], *tasks[index])
    elif stage == "sparse_projection":
        _task_sparse_projection(roots[stage], roots["bptt"], *tasks[index])
    else:
        _task_projection(roots[stage], roots["bptt"], *tasks[index])


def _file_record(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns}


def finalize(session: dict, stage: str) -> None:
    from experiment_release.notebook_runs import mark_notebook_run_complete

    if stage == "figure7":
        whole(session, stage)
        return
    root = Path(session["roots"][stage])
    if stage == "rtp":
        archives = []
        for dataset, repetition, variant in _tasks(stage):
            reference = root / "task_references" / dataset / variant / f"repeat_{repetition:02d}.json"
            item = json.loads(reference.read_text(encoding="utf-8"))
            if not (Path(item["path"]) / "run_manifest.json").is_file():
                raise FileNotFoundError(f"RTP task is incomplete: {reference}")
            archives.append(item)
        _atomic_json(root / "rtp_archive_reference.json", {"archives": archives})
    elif stage == "projection":
        folder = root / "features" / "random_projection"
        matrices = {dataset: _file_record(folder / dataset / "projection_matrix.npz")
                    for dataset in DATASETS}
        features = []
        for dataset, repetition in _tasks(stage):
            features.append({"dataset_id": dataset, "repetition_id": repetition,
                             **_file_record(folder / dataset / f"repeat_{repetition:02d}.npz")})
        _atomic_json(root / "archive_references.json",
                     {"matrices": matrices, "features": features})
    elif stage == "sparse_projection":
        features = []
        matrices = {}
        for dataset, repetition in _tasks(stage):
            reference = root / "task_references" / dataset / f"repeat_{repetition:02d}.json"
            item = json.loads(reference.read_text(encoding="utf-8"))
            output, matrix = Path(item["path"]), Path(item["matrix"])
            if not output.is_file() or not matrix.is_file():
                raise FileNotFoundError(f"Sparse projection task is incomplete: {reference}")
            features.append({"dataset_id": dataset, "repetition_id": repetition, **_file_record(output)})
            matrices[f"{dataset}/repeat_{repetition:02d}"] = _file_record(matrix)
        _atomic_json(root / "archive_references.json", {"matrices": matrices, "features": features})
    elif stage == "bptt":
        for dataset, repetition, architecture in _tasks(stage):
            reference = root / "task_references" / dataset / architecture / f"repeat_{repetition:02d}.json"
            item = json.loads(reference.read_text(encoding="utf-8"))
            for field in ("cache", "checkpoint", "feature"):
                if not Path(item[field]).is_file():
                    raise FileNotFoundError(f"BPTT task is incomplete: {reference} ({field})")
            metric = root / "bptt" / "evaluation" / "table_iii_test_accuracy" / dataset / f"repeat_{repetition:02d}" / f"{architecture}.json"
            if not metric.is_file():
                raise FileNotFoundError(f"BPTT held-out metric is missing: {metric}")
    else:
        raise ValueError(f"Cannot finalize individual tasks for stage: {stage}")
    mark_notebook_run_complete(root)
    print(f"Finalized {stage}: {root}", flush=True)


def whole(session: dict, stage: str) -> None:
    from experiment_release.notebook_runs import _complete_manifest_valid, mark_notebook_run_complete

    root = Path(session["roots"][stage])
    if _complete_manifest_valid(root):
        print(f"Reusing completed {stage}: {root}", flush=True)
        return
    if stage == "dm":
        from dm_release.experiment import run_dm_pipeline
        outputs = run_dm_pipeline(device="cpu", result_root=root,
                                  progress_callback=lambda event: print(json.dumps(event, default=str), flush=True))
    elif stage == "figure7":
        from figure7_release.experiment import run_figure7
        outputs = run_figure7(result_root=root,
                              progress_callback=lambda event: print(json.dumps(event, default=str), flush=True))
    else:
        raise ValueError(f"Unknown whole stage: {stage}")
    for name, path in outputs.items():
        print(f"{name}: {path}", flush=True)
    mark_notebook_run_complete(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Prepare sources and resolve notebook-compatible stage folders")
    listing = sub.add_parser("list", help="Show Slurm array indices and their tasks")
    listing.add_argument("--stage", required=True, choices=("rtp", "bptt", "projection", "sparse_projection", "figure7"))
    for name in ("task", "finalize", "whole"):
        command = sub.add_parser(name)
        command.add_argument("--session", type=Path, required=True)
        command.add_argument("--stage", required=True,
                             choices=("rtp", "bptt", "projection", "sparse_projection", "figure7") if name != "whole"
                             else ("dm", "figure7"))
        if name == "task":
            command.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    if args.command == "init":
        print(init(), flush=True)
    elif args.command == "list":
        for index, values in enumerate(_tasks(args.stage)):
            print(index, *values)
    elif args.command == "task":
        task(_session(args.session, args.stage), args.stage, args.index)
    elif args.command == "finalize":
        finalize(_session(args.session, args.stage), args.stage)
    else:
        whole(_session(args.session, args.stage), args.stage)


if __name__ == "__main__":
    main()
