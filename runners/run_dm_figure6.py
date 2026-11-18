"""Run DM input encoding, RTP frontends, learning comparisons, Figure 6, and Table 5."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from dm_release.experiment import run_dm_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu",), default="cpu",
                        help="The DM pipeline runs on CPU")
    parser.add_argument("--force", action="store_true", help="Recompute every stage and replace result archives")
    parser.add_argument("--reuse-rtp-archives", action="store_true", help="Read repository-local RTP archives when present")
    args = parser.parse_args()
    outputs = run_dm_pipeline(
        device=args.device,
        force=args.force,
        include_rtp_simulation=not args.reuse_rtp_archives,
    )
    for stage, path in outputs.items():
        print(f"{stage}: {path}", flush=True)


if __name__ == "__main__":
    main()
