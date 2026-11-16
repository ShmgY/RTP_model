"""Run one formal RTP frontend repetition using a notebook-selected config."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rtp_release.frontend_runner import main  # noqa: E402


if __name__ == "__main__":
    main()
