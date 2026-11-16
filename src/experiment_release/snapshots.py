"""Stable metadata snapshots and safe result-directory selection."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


SNAPSHOT_NAME = "experiment_snapshot.json"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=list)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_snapshot_directory(
    requested: str | Path,
    snapshot: Mapping[str, Any],
    *,
    label: str,
) -> tuple[Path, str]:
    """Reuse a matching run directory or choose a fresh timestamped sibling."""
    directory = Path(requested).resolve()
    if not directory.exists() or not any(directory.iterdir()):
        directory.mkdir(parents=True, exist_ok=True)
        _write_snapshot(directory / SNAPSHOT_NAME, snapshot)
        return directory, "new"

    snapshot_path = directory / SNAPSHOT_NAME
    if snapshot_path.is_file():
        try:
            previous = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = None
        if previous == json.loads(canonical_json(snapshot)):
            return directory, "resume"

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc")
    base = directory.with_name(directory.name + "_" + timestamp + "_" + _safe_label(label))
    candidate = base
    suffix = 1
    while candidate.exists():
        candidate = base.with_name(base.name + "_" + str(suffix))
        suffix += 1
    candidate.mkdir(parents=True)
    _write_snapshot(candidate / SNAPSHOT_NAME, snapshot)
    return candidate, "new"


def _write_snapshot(path: Path, snapshot: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False, sort_keys=True, default=list) + "\n", encoding="utf-8")
    temporary.replace(path)


def _safe_label(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in value.strip())
    return cleaned.strip("_") or "run"
