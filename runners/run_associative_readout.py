"""Fit and report the shared associative readout on one frozen feature source."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from random_control_release import (  # noqa: E402
    fit_select_associative_readout,
    load_associative_features,
    load_random_control_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", required=True, choices=("preprocessed_poisson", "random_projection", "rtp", "drosophila_random_sparse"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--split-source", type=Path, help="Prepared source archive for RTP chunks without split labels")
    parser.add_argument("--variant", choices=("small", "large"))
    parser.add_argument("--output", required=True, type=Path, help="Summary JSON under results/")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "random_control_configs.json")
    parser.add_argument(
        "--frontend-config", type=Path, action="append", default=None,
        help="Frontend config file to include in the reuse fingerprint (repeatable; defaults by frontend)",
    )
    parser.add_argument("--device", choices=("cpu",), default="cpu",
                        help="Associative readout is CPU-only")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((REPO_ROOT / "results").resolve()):
        raise ValueError("Associative readout outputs must be under model_release/results/")
    data = load_associative_features(
        args.frontend, args.source, split_source=args.split_source, variant=args.variant,
    )
    if data.split_ids is None or not np.isin(data.split_ids, (0, 1, 2)).all():
        raise ValueError("Associative training requires train/validation/test split IDs")
    readout_config = load_random_control_config("associative_readout", path=args.config)

    default_frontend_configs = {
        "preprocessed_poisson": ["bptt_experiment_configs.json", "rtp_frontend_configs.json", "formal_poisson_seed_library.json"],
        "random_projection": ["random_control_configs.json", "bptt_experiment_configs.json", "rtp_frontend_configs.json", "formal_poisson_seed_library.json"],
        "rtp": ["rtp_frontend_configs.json", "formal_poisson_seed_library.json"],
        "drosophila_random_sparse": ["random_control_configs.json"],
    }
    frontend_config_paths = [
        path.resolve() for path in (
            args.frontend_config
            if args.frontend_config is not None
            else [REPO_ROOT / "config" / name for name in default_frontend_configs[args.frontend]]
        )
    ]

    def sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def sha256_path(path: Path) -> str:
        path = path.resolve()
        digest = hashlib.sha256()
        paths = [path] if path.is_file() else sorted(child for child in path.rglob("*") if child.is_file())
        if not paths:
            raise FileNotFoundError(f"No files found for input fingerprint: {path}")
        for child in paths:
            relative = child.name if path.is_file() else str(child.relative_to(path))
            digest.update(relative.encode("utf-8"))
            digest.update(sha256_file(child).encode("ascii"))
        return digest.hexdigest()

    for path in [args.config.resolve(), *frontend_config_paths]:
        if not path.is_file():
            raise FileNotFoundError(path)
    fingerprint = {
        "frontend": args.frontend,
        "variant": args.variant,
        "source_path": str(args.source.resolve()),
        "source_sha256": sha256_path(args.source),
        "split_source_path": str(args.split_source.resolve()) if args.split_source else None,
        "split_source_sha256": sha256_path(args.split_source) if args.split_source else None,
        "readout_config_path": str(args.config.resolve()),
        "readout_config_sha256": sha256_file(args.config.resolve()),
        "frontend_configs": [
            {"path": str(path), "sha256": sha256_file(path)} for path in frontend_config_paths
        ],
        "sample_count": int(data.features.shape[0]),
        "feature_width": int(data.features.shape[1]),
        "readout_window_ms": data.metadata.get("readout_window_ms"),
    }
    fingerprint_id = hashlib.sha256(
        json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    if output.is_file():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("fingerprint") == fingerprint:
            print(f"Loaded matching selected grid result from {output}")
            print(json.dumps({"selected_readout": previous["selected_readout"], "metrics": previous["metrics"]}, indent=2))
            return
        output = output.with_name(f"{output.stem}_{fingerprint_id}{output.suffix}")
        if output.is_file():
            previous = json.loads(output.read_text(encoding="utf-8"))
            if previous.get("fingerprint") == fingerprint:
                print(f"Loaded matching selected grid result from {output}")
                print(json.dumps({"selected_readout": previous["selected_readout"], "metrics": previous["metrics"]}, indent=2))
                return
            raise FileExistsError(f"Fingerprint output path is already occupied: {output}")
        print(f"Existing output has a different fingerprint; fresh grid result will be written to {output}")

    def report_grid(progress: dict) -> None:
        if progress["phase"] == "complete":
            print(
                f"Grid {progress['candidate']}/{progress['total']} | "
                f"lr={progress['learning_rate']:g} wd={progress['weight_decay']:g} | "
                f"validation={progress['validation_accuracy']:.4f}",
                flush=True,
            )

    fit_result = fit_select_associative_readout(
        data, readout_config, progress_callback=report_grid,
    )
    metrics = fit_result["metrics"]
    summary = {
        "schema": "formal_associative_readout_summary_v1",
        "frontend": args.frontend,
        "source": str(args.source.resolve()),
        "variant": args.variant,
        "sample_count": int(data.features.shape[0]),
        "feature_width": int(data.features.shape[1]),
        "simulation_duration_ms": data.metadata.get("simulation_duration_ms"),
        "readout_window_ms": data.metadata.get("readout_window_ms"),
        "readout_config_path": str(args.config.resolve()),
        "fingerprint": fingerprint,
        "selected_readout": fit_result["selected_readout"],
        "grid_results": fit_result["grid_results"],
        "metrics": metrics,
        "metadata": data.metadata,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Associative readout summary written to {output}")


if __name__ == "__main__":
    main()
