"""Notebook orchestration for running or reusing the formal RTP frontends."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from html import escape
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from experiment_release.snapshots import sha256_file
from .frontend_runner import load_rtp_config, run_dataset_frontend


class _TaskProgress:
    """Report worker-thread status to the shared, thread-safe progress model."""

    def __init__(self, owner: _ProgressDisplay, key: tuple[str, int, str]) -> None:
        self._owner = owner
        self._key = key

    def set_description(self, description: str) -> None:
        self._owner._set_description(self._key, description)
        if "worker started" in description:
            self._owner._set_stage(self._key, "preparing input and run metadata")
        elif "chunks |" in description:
            self._owner._set_stage(self._key, "ready; entering chunk loop")

    def set_chunk_status(self, chunk_index: int, chunk_total: int, status: str) -> None:
        self._owner._set_chunk_status(self._key, chunk_index, chunk_total, status)

    def update(self, amount: int = 1) -> None:
        self._owner._advance(amount)


class _ProgressDisplay:
    """One live notebook display shared by all active RTP runs."""

    def __init__(self, total_chunks: int, total_runs: int, max_workers: int) -> None:
        from IPython.display import HTML, display

        self._HTML = HTML
        self._display = display
        self.total_chunks = total_chunks
        self.total_runs = total_runs
        self.max_workers = max_workers
        self.completed_chunks = 0
        self.states: dict[tuple[str, int, str], dict[str, object]] = {}
        self._lock = Lock()
        self.run_label = "Starting RTP runs"
        self.handle = display(HTML(self._html()), display_id=True)

    def _html(self) -> str:
        fraction = self.completed_chunks / self.total_chunks if self.total_chunks else 1.0
        percent = 100.0 * fraction
        active = [state for state in self.states.values() if not state["done"]]
        status_lines = "".join(
            "<div>" + escape(f'{state["label"]} · {state["detail"]} · {state["chunk"]}') + "</div>"
            for state in active[: self.max_workers]
        )
        return (
            '<div style="font-family:sans-serif;width:100%">'
            f'<div style="margin-bottom:4px"><b>{escape(self.run_label)}</b></div>'
            '<div style="height:14px;background:#e5e7eb;border-radius:7px;overflow:hidden">'
            f'<div style="height:100%;width:{percent:.3f}%;background:#2878b5;transition:width .2s"></div>'
            "</div>"
            f'<div style="margin-top:4px">Overall: {self.completed_chunks:,} / {self.total_chunks:,} chunks ({percent:.1f}%)</div>'
            f'<div style="margin-top:4px">{status_lines}</div>'
            "</div>"
        )

    def _refresh(self) -> None:
        self.handle.update(self._HTML(self._html()))

    def register_run(
        self,
        key: tuple[str, int, str],
        run_index: int,
        total_runs: int,
        dataset_label: str,
        repetition_index: int,
        repetition_total: int,
        repetition_id: int,
        variant: str,
        config: object,
        output_dir: Path,
    ) -> None:
        label = (
            f"RTP run {run_index}/{total_runs}: {dataset_label} · "
            f"repetition {repetition_index}/{repetition_total} ({repetition_id}) · {variant}"
        )
        with self._lock:
            self.states[key] = {
                "label": label,
                "detail": f"{config.duration_ms:g} ms, dt={config.dt_ms:g} ms; output={output_dir}",
                "chunk": "waiting for worker",
                "done": False,
            }
            self.run_label = f"Running up to {self.max_workers} independent RTP runs in parallel"
        self._refresh()

    def reporter(self, key: tuple[str, int, str]) -> _TaskProgress:
        return _TaskProgress(self, key)

    def _set_description(self, key: tuple[str, int, str], description: str) -> None:
        with self._lock:
            state = self.states[key]
            state["detail"] = str(state["detail"]) + " · " + description.split("|")[-1].strip()

    def _set_chunk_status(
        self, key: tuple[str, int, str], chunk_index: int, chunk_total: int, status: str
    ) -> None:
        with self._lock:
            self.states[key]["chunk"] = f"chunk {chunk_index}/{chunk_total}: {status}"

    def _set_stage(self, key: tuple[str, int, str], stage: str) -> None:
        with self._lock:
            self.states[key]["chunk"] = stage

    def _advance(self, amount: int) -> None:
        with self._lock:
            self.completed_chunks = min(self.total_chunks, self.completed_chunks + amount)

    def refresh(self) -> None:
        self._refresh()

    def mark_done(self, key: tuple[str, int, str]) -> None:
        with self._lock:
            self.states[key]["done"] = True
            self.states[key]["chunk"] = "run complete"
        self._refresh()

    def mark_loaded(self, key: tuple[str, int, str], chunk_count: int) -> None:
        with self._lock:
            self.completed_chunks = min(self.total_chunks, self.completed_chunks + chunk_count)
            self.states[key]["done"] = True
            self.states[key]["chunk"] = f"{chunk_count} chunks loaded"
        self._refresh()

    def finish(self) -> None:
        with self._lock:
            self.completed_chunks = self.total_chunks
            self.run_label = f"RTP complete: {self.total_runs}/{self.total_runs} runs"
        self._refresh()


def _validate_historical_root(
    candidate_root: Path,
    *,
    dataset_ids: Sequence[str],
    repetitions: Sequence[int],
    variants: Sequence[str],
    source_paths: Mapping[tuple[str, int], Path],
    config_path: Path,
    seed_library_path: Path,
    chunk_size: int,
) -> str | None:
    config_hash = sha256_file(config_path)
    seed_hash = sha256_file(seed_library_path)
    for dataset_id in dataset_ids:
        for repetition_id in repetitions:
            source_path = Path(source_paths[(dataset_id, repetition_id)])
            with np.load(source_path, allow_pickle=False) as source:
                sample_count = int(source["rates_hz"].shape[0])
            source_hash = sha256_file(source_path)
            run_chunk_count = (sample_count + chunk_size - 1) // chunk_size
            for variant in variants:
                run_dir = candidate_root / variant / dataset_id / f"repeat_{repetition_id:02d}"
                manifest_path = run_dir / "run_manifest.json"
                snapshot_path = run_dir / "experiment_snapshot.json"
                chunks_dir = run_dir / "chunks"
                if not manifest_path.is_file() or not snapshot_path.is_file() or not chunks_dir.is_dir():
                    return f"missing completed run metadata: {run_dir}"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
                expected_identity = (dataset_id, variant, repetition_id)
                manifest_identity = (
                    manifest.get("dataset_id"), manifest.get("variant"), manifest.get("repetition_id")
                )
                snapshot_identity = (
                    snapshot.get("dataset_id"), snapshot.get("variant"), snapshot.get("repetition_id")
                )
                if manifest_identity != expected_identity or snapshot_identity != expected_identity:
                    return f"run identity mismatch: {run_dir}"
                if (
                    snapshot.get("source_sha256") != source_hash
                    or snapshot.get("rtp_config_sha256") != config_hash
                    or snapshot.get("seed_library_sha256") != seed_hash
                    or snapshot.get("chunk_size") != chunk_size
                    or snapshot.get("sample_count") != sample_count
                    or manifest.get("config_sha256") != config_hash
                    or manifest.get("seed_library_sha256") != seed_hash
                    or manifest.get("n_samples") != sample_count
                    or manifest.get("chunk_size") != chunk_size
                ):
                    return f"data, config, seed, or chunk-size mismatch: {run_dir}"
                expected_names = {
                    f"{start:06d}_{min(start + chunk_size, sample_count):06d}.npz"
                    for start in range(0, sample_count, chunk_size)
                }
                actual_names = {path.name for path in chunks_dir.glob("*.npz")}
                if actual_names != expected_names:
                    return f"RTP chunk archive set is incomplete: {run_dir}"
    return None


def run_or_load_formal_rtp(
    *,
    dataset_ids: Sequence[str],
    repetitions: Sequence[int],
    variants: Sequence[str],
    source_paths: Mapping[tuple[str, int], Path],
    dataset_labels: Mapping[str, str],
    config_path: str | Path,
    seed_library_path: str | Path,
    output_root: str | Path,
    history_root: str | Path,
    mode: str = "run",
    load_root: str | Path | None = None,
    chunk_size: int = 16,
    max_workers: int = 2,
) -> dict[tuple[str, int, str], Path]:
    """Run RTP jobs in parallel or resolve a complete compatible historical archive."""
    if mode not in {"run", "load"}:
        raise ValueError("mode must be either 'run' or 'load'")
    if isinstance(chunk_size, bool) or int(chunk_size) <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(max_workers, bool) or int(max_workers) < 1:
        raise ValueError("max_workers must be a positive integer")
    chunk_size = int(chunk_size)
    max_workers = int(max_workers)
    config_path = Path(config_path).resolve()
    seed_library_path = Path(seed_library_path).resolve()
    output_root = Path(output_root).resolve()
    history_root = Path(history_root).resolve()
    dataset_ids = tuple(dataset_ids)
    repetitions = tuple(int(value) for value in repetitions)
    variants = tuple(variants)
    total_runs = len(dataset_ids) * len(repetitions) * len(variants)
    if not total_runs:
        raise ValueError("At least one dataset, repetition, and variant must be provided")

    configs = {
        (dataset_id, variant): load_rtp_config(config_path, dataset_id, variant)
        for dataset_id in dataset_ids
        for variant in variants
    }
    chunks_per_run: dict[tuple[str, int], int] = {}
    total_chunks = 0
    for dataset_id in dataset_ids:
        for repetition_id in repetitions:
            with np.load(source_paths[(dataset_id, repetition_id)], allow_pickle=False) as source:
                sample_count = int(source["rates_hz"].shape[0])
            chunks_per_run[(dataset_id, repetition_id)] = (sample_count + chunk_size - 1) // chunk_size
            total_chunks += chunks_per_run[(dataset_id, repetition_id)] * len(variants)

    print("RTP SMALL/LARGE FRONTEND EXPERIMENT")
    print(f"Mode: {mode.upper()}")
    if mode == "run":
        print(f"Parallel RTP runs: {max_workers} at a time")
    print(
        f"Planned runs: {total_runs} = {len(dataset_ids)} datasets × "
        f"{len(repetitions)} repetitions × {len(variants)} variants"
    )
    print(f"Archive chunks to process: {total_chunks} total")
    print("Datasets, in execution order:")
    for dataset_id in dataset_ids:
        print(f"  {dataset_id}: {dataset_labels[dataset_id]}")
    print(f"Repetitions: {repetitions}")
    print(f"Variants, in execution order: {variants}")
    print(f"Frontend config: {config_path}")
    print(f"Poisson seed library: {seed_library_path}")
    print(f"New RTP output root: {output_root}")
    if mode == "load":
        print(f"Historical RTP root: {load_root if load_root is not None else 'newest compatible complete run'}")
    print("Execution order: dataset → repetition → variant")
    print("Dataset/variant frontend parameters:")
    for dataset_id in dataset_ids:
        for variant in variants:
            config = configs[(dataset_id, variant)]
            print(
                f"  {dataset_labels[dataset_id]} / {variant}: "
                f"duration={config.duration_ms:g} ms, dt={config.dt_ms:g} ms, "
                f"subnets={config.n_subnets}, pair_strides={config.pair_strides}, "
                f"delay=[{config.delay_min_ms:g}, {config.delay_max_ms:g}] ms "
                f"step={config.delay_step_ms:g} ms"
            )

    progress = _ProgressDisplay(total_chunks, total_runs, max_workers)
    started_at = perf_counter()
    rtp_paths: dict[tuple[str, int, str], Path] = {}

    if mode == "run":
        jobs = [
            (dataset_id, repetition_id, variant)
            for dataset_id in dataset_ids
            for repetition_id in repetitions
            for variant in variants
        ]
        next_index = 0
        futures = {}

        def submit_job(executor: ThreadPoolExecutor, job_index: int) -> None:
            dataset_id, repetition_id, variant = jobs[job_index]
            key = (dataset_id, repetition_id, variant)
            output_dir = output_root / variant / dataset_id / f"repeat_{repetition_id:02d}"
            progress.register_run(
                key, job_index + 1, total_runs, dataset_labels[dataset_id],
                repetitions.index(repetition_id) + 1, len(repetitions), repetition_id,
                variant, configs[(dataset_id, variant)], output_dir,
            )

            def execute_job() -> Path:
                task_progress = progress.reporter(key)
                task_progress.set_description("RTP | worker started; opening prepared input")
                manifest_path = run_dataset_frontend(
                    dataset_id=dataset_id,
                    source_path=source_paths[(dataset_id, repetition_id)],
                    output_dir=output_dir,
                    repetition_id=repetition_id,
                    config_path=config_path,
                    variant=variant,
                    seed_library_path=seed_library_path,
                    chunk_size=chunk_size,
                    progress=task_progress,
                )
                return manifest_path.parent

            future = executor.submit(
                execute_job,
            )
            futures[future] = key

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            while next_index < min(max_workers, len(jobs)):
                submit_job(executor, next_index)
                next_index += 1
            while futures:
                done, _ = wait(futures, timeout=0.2, return_when=FIRST_COMPLETED)
                progress.refresh()
                for future in done:
                    key = futures.pop(future)
                    manifest_path = future.result()
                    rtp_paths[key] = manifest_path.parent
                    progress.mark_done(key)
                    if next_index < len(jobs):
                        submit_job(executor, next_index)
                        next_index += 1
    else:
        if load_root is not None:
            selected_root = Path(load_root).expanduser().resolve()
            if not selected_root.is_dir():
                raise FileNotFoundError(f"RTP load root does not exist: {selected_root}")
            reason = _validate_historical_root(
                selected_root, dataset_ids=dataset_ids, repetitions=repetitions,
                variants=variants, source_paths=source_paths, config_path=config_path,
                seed_library_path=seed_library_path, chunk_size=chunk_size,
            )
            if reason:
                raise ValueError(f"RTP load root is incomplete or incompatible: {reason}")
        else:
            selected_root = None
            rejected = []
            if output_root.is_dir() and any(output_root.iterdir()):
                reason = _validate_historical_root(
                    output_root, dataset_ids=dataset_ids, repetitions=repetitions,
                    variants=variants, source_paths=source_paths, config_path=config_path,
                    seed_library_path=seed_library_path, chunk_size=chunk_size,
                )
                if reason is None:
                    selected_root = output_root
                else:
                    raise ValueError(
                        "RTP archive for the current run tag is incomplete or incompatible: "
                        f"{reason}"
                    )

            if selected_root is None:
                candidates = sorted(
                    history_root.glob("*/table_ii/rtp"),
                    key=lambda path: path.as_posix(),
                    reverse=True,
                )
                candidates = [path.resolve() for path in candidates if path.resolve() != output_root]
                for candidate in candidates:
                    reason = _validate_historical_root(
                        candidate, dataset_ids=dataset_ids, repetitions=repetitions,
                        variants=variants, source_paths=source_paths, config_path=config_path,
                        seed_library_path=seed_library_path, chunk_size=chunk_size,
                    )
                    if reason is None:
                        selected_root = candidate
                        break
                    rejected.append(f"{candidate}: {reason}")
            if selected_root is None:
                details = "\n".join(rejected[:5]) or "No prior RTP run folders were found."
                raise FileNotFoundError(
                    "No complete historical RTP archive matches the prepared sources, config, seed library, and chunk size. "
                    "Set load_root to a compatible archive root or use mode='run'.\n" + details
                )

        print(f"Loading compatible RTP archives from: {selected_root}")
        run_index = 0
        for dataset_id in dataset_ids:
            for repetition_index, repetition_id in enumerate(repetitions, start=1):
                for variant in variants:
                    run_index += 1
                    key = (dataset_id, repetition_id, variant)
                    output_dir = selected_root / variant / dataset_id / f"repeat_{repetition_id:02d}"
                    progress.register_run(
                        key, run_index, total_runs, dataset_labels[dataset_id],
                        repetition_index, len(repetitions), repetition_id, variant,
                        configs[(dataset_id, variant)], output_dir,
                    )
                    progress.mark_loaded(key, chunks_per_run[(dataset_id, repetition_id)])
                    rtp_paths[key] = output_dir.resolve()

    progress.finish()
    action = "Completed" if mode == "run" else "Loaded"
    print(f"{action} {len(rtp_paths)}/{total_runs} RTP runs in {perf_counter() - started_at:.1f} s")
    return rtp_paths
