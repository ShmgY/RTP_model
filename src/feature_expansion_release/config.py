"""Configuration reader for fixed, non-trained feature expansion frontends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]


def load_feature_expansion_config(
    name: str = "random_projection",
    *,
    path: str | Path = REPO_ROOT / "config" / "feature_expansion_configs.json",
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return dict(payload[name])
    except KeyError as error:
        raise ValueError("Unknown feature expansion frontend: " + str(name)) from error
