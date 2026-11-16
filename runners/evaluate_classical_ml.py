"""Evaluate one configured classical readout representation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ml_release import evaluate_classical_readouts  # noqa: E402
from ml_release.classical_readouts import REPRESENTATIONS  # noqa: E402


def _repeat_paths(values: list[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for value in values:
        repetition, separator, path = value.partition("=")
        if not separator or int(repetition) in result:
            raise ValueError("Paths must be unique REPEAT=PATH values")
        result[int(repetition)] = Path(path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("hc_odor_dataset", "uci_gas_drift", "uci_drift_concentration"))
    parser.add_argument("--representation", required=True, choices=REPRESENTATIONS)
    parser.add_argument("--feature", required=True, action="append", metavar="REPEAT=PATH")
    parser.add_argument("--static-reference", required=True, action="append", metavar="REPEAT=PATH")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = evaluate_classical_readouts(
        dataset_id=args.dataset,
        representation=args.representation,
        feature_paths=_repeat_paths(args.feature),
        static_reference_paths=_repeat_paths(args.static_reference),
        output_dir=args.output,
    )
    print(f"Evaluation complete: {summary['output_dir']}")


if __name__ == "__main__":
    main()
