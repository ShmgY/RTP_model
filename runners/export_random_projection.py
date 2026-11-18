"""Export fixed random-projection counts from a prepared BPTT input cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from random_control_release import (  # noqa: E402
    build_random_projection_model,
    export_random_projection_counts,
    load_random_control_config,
    save_random_projection_matrix,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("hc_odor_dataset", "uci_gas_drift", "uci_drift_concentration"))
    parser.add_argument("--repetition", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu",), default="cpu",
                        help="Random-projection export is CPU-only")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    config = load_random_control_config("random_projection")
    variant = str(config["rtp_variant"])
    save_random_projection_matrix(
        args.dataset, args.matrix, seed=int(config["weight_seed"]), rtp_variant=variant,
        weight_initialization=str(config["weight_initialization"]),
    )
    model = build_random_projection_model(
        args.dataset, args.matrix, config, rtp_variant=variant, device=args.device,
    )
    output = export_random_projection_counts(
        args.cache, model, args.output, dataset_id=args.dataset,
        repetition_id=args.repetition, batch_size=args.batch_size, device=args.device,
    )
    print(f"Random-projection counts written to {output}")


if __name__ == "__main__":
    main()
