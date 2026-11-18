"""Prepare one deterministic BPTT Poisson cache under results/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bptt_release import load_bptt_experiment_config, prepare_bptt_poisson_input_cache  # noqa: E402
from rtp_release.data import DATASET_IDS, prepare_formal_dataset_source  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASET_IDS)
    parser.add_argument("--repetition", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", type=Path, help="Prepared source archive; generated when omitted")
    args = parser.parse_args()
    output = args.output.resolve()
    results_root = (REPO_ROOT / "results").resolve()
    if not output.is_relative_to(results_root):
        raise ValueError("BPTT cache must be written under model_release/results/")
    source = args.source.resolve() if args.source else output.parent / "preprocessed" / args.dataset / f"repeat_{args.repetition:02d}.npz"
    if not source.is_file():
        prepare_formal_dataset_source(args.dataset, repetition_id=args.repetition, output_path=source)
    experiment = load_bptt_experiment_config(args.dataset)
    cache = prepare_bptt_poisson_input_cache(
        experiment, repetition_id=args.repetition, source_path=source, output_path=output,
    )
    print(
        f"Prepared BPTT cache: {output} ({cache.spikes.shape[0]} samples, {cache.time_steps} steps, "
        f"{cache.metadata['readout_window_ms'][0]:g}-{cache.metadata['readout_window_ms'][1]:g} ms "
        f"from {cache.metadata['simulation_duration_ms']:g} ms Poisson input)"
    )


if __name__ == "__main__":
    main()
