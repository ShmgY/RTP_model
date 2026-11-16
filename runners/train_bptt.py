"""Train one formal BPTT architecture from a prepared cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bptt_release import load_bptt_experiment_config, train_and_select_bptt_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("hc_odor_dataset", "uci_gas_drift", "uci_drift_concentration"))
    parser.add_argument("--architecture", required=True, choices=("cm_snn", "fc_snn"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", help="Override configured device, for example cuda:0")
    parser.add_argument("--no-cuda-graphs", action="store_true", help="Use eager training instead of CUDA Graph capture")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    experiment = load_bptt_experiment_config(args.dataset)
    config = dict(experiment.training)
    if args.device:
        config["device"] = args.device
    if args.no_cuda_graphs:
        accelerator = dict(config.get("accelerator", {}))
        accelerator["enabled"] = False
        config["accelerator"] = accelerator
    arch = experiment.architectures[args.architecture]
    summary = train_and_select_bptt_checkpoint(
        experiment.dataset, arch["id"], args.cache, args.output, config,
        sparse_init_mode=arch["sparse_init_mode"], resume=not args.no_resume,
    )
    print(f"Training complete: {summary['output_dir']}")


if __name__ == "__main__":
    main()
