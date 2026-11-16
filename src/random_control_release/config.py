"""Configuration reader for random-control models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]


def load_random_control_config(
    name: str = "random_projection",
    *,
    path: str | Path = REPO_ROOT / "config" / "random_control_configs.json",
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return dict(payload[name])
    except KeyError as error:
        raise ValueError("Unknown random-control frontend: " + str(name)) from error
