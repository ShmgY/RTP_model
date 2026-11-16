"""Prepare the seeded dataset source used by one formal RTP repetition."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rtp_release.data import (  # noqa: E402
    DATASET_IDS,
    prepare_concentration_unseen_source,
    prepare_formal_dataset_source,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASET_IDS)
    parser.add_argument("--repetition", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    results_root = (REPO_ROOT / "results").resolve()
    if not output.is_relative_to(results_root):
        raise ValueError("Prepared sources must be saved under model_release/results/")

    source_path = prepare_formal_dataset_source(
        args.dataset,
        repetition_id=args.repetition,
        output_path=output,
    )
    print("Prepared source: " + str(source_path))
    if args.dataset == "uci_drift_concentration":
        unseen_path = output.with_name(output.stem + "_unseen_c60_c70_c90" + output.suffix)
        prepare_concentration_unseen_source(
            repetition_id=args.repetition,
            output_path=unseen_path,
        )
        print("Prepared unseen concentration source: " + str(unseen_path))


if __name__ == "__main__":
    main()
