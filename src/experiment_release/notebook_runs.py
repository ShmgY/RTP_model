"""Configuration-addressed output folders for notebook experiment sections."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


RUN_CONFIG_NAME = "run_config.json"
RUN_COMPLETE_NAME = "run_complete.json"


def prepare_notebook_run(
    results_root: str | Path,
    experiment_name: str,
    *,
    config_files: Mapping[str, str | Path],
    config_sections: Mapping[str, tuple[str | Path, str]] | None = None,
    parameters: Mapping[str, Any] | None = None,
    inputs: Sequence[str | Path] = (),
    include_inputs_in_identity: bool = True,
) -> tuple[Path, str]:
    """Find a matching prior run or create a timestamped isolated run folder.

    A matching complete run returns ``"load"``. A matching incomplete folder
    returns ``"resume"`` so stage-level checkpoints can continue in place.
    New configurations receive a timestamped directory with config copies.
    """
    root = Path(results_root).resolve()
    safe_name = _safe_name(experiment_name)
    section_root = root / safe_name
    configs: dict[str, Any] = {}
    config_copies: dict[str, str] = {}
    section_copies: dict[str, tuple[Path, Any]] = {}
    for key, raw_path in sorted(config_files.items()):
        path = Path(raw_path).resolve()
        content = json.loads(path.read_text(encoding="utf-8"))
        digest = _sha256(path)
        configs[key] = {"path": str(path), "sha256": digest, "content": content}
        config_copies[key] = str(path)
    for key, (raw_path, section_name) in sorted((config_sections or {}).items()):
        if key in configs:
            raise ValueError(f"Configuration key is declared more than once: {key}")
        path = Path(raw_path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if section_name not in payload:
            raise ValueError(f"Configuration section {section_name!r} is missing from {path}")
        content = payload[section_name]
        digest = hashlib.sha256(_canonical(content).encode("utf-8")).hexdigest()
        configs[key] = {
            "path": str(path), "section": section_name,
            "sha256": digest, "content": content,
        }
        section_copies[key] = (path, content)
    # Paths identify the declared inputs. Their volatile mtimes/sizes do not
    # belong in the run identity: e.g. an RTP run_manifest is rewritten when a
    # completed archive is resumed, even though the experiment configuration
    # and result being requested are unchanged. Individual result loaders
    # validate their configuration and artifact metadata before reusing data.
    input_records = [{"path": str(path)} for path in sorted(
        {Path(p).resolve() for p in inputs}, key=str
    )]
    payload = {
        "schema": "model_release_notebook_run_v1",
        "experiment": safe_name,
        "configs": configs,
        "parameters": dict(parameters or {}),
        "inputs": input_records,
        "include_inputs_in_identity": bool(include_inputs_in_identity),
    }
    payload = json.loads(_canonical(payload))
    fingerprint = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    section_root.mkdir(parents=True, exist_ok=True)
    matching: list[Path] = []
    for candidate in section_root.iterdir():
        if not candidate.is_dir():
            continue
        manifest_path = candidate / RUN_CONFIG_NAME
        if not manifest_path.is_file():
            continue
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if _same_run_configuration(previous.get("configuration"), payload):
            matching.append(candidate)
    # Prefer complete runs; otherwise resume the matching folder that already
    # contains the most work, then break ties by most recent activity.
    for candidate in sorted(matching, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if _complete_manifest_valid(candidate):
            return candidate, "load"
    if matching:
        return max(
            matching,
            key=lambda p: (
                sum(1 for child in p.rglob("*") if child.is_file()
                    and child.name not in (RUN_CONFIG_NAME, RUN_COMPLETE_NAME)),
                p.stat().st_mtime_ns,
            ),
        ), "resume"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc")
    run_dir = section_root / f"{stamp}_{fingerprint[:10]}"
    suffix = 1
    while run_dir.exists():
        run_dir = section_root / f"{stamp}_{fingerprint[:10]}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    (run_dir / "config").mkdir()
    for key, source in config_copies.items():
        source_path = Path(source)
        destination = run_dir / "config" / f"{_safe_name(key)}_{source_path.name}"
        shutil.copyfile(source_path, destination)
    for key, (source_path, content) in section_copies.items():
        destination = run_dir / "config" / f"{_safe_name(key)}_{source_path.stem}_section.json"
        destination.write_text(json.dumps(content, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    record = {"fingerprint": fingerprint, "configuration": payload}
    _atomic_json(run_dir / RUN_CONFIG_NAME, record)
    return run_dir, "new"


def mark_notebook_run_complete(run_dir: str | Path) -> Path:
    """Mark all current files in a section folder as the completed result set."""
    directory = Path(run_dir).resolve()
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name in (RUN_CONFIG_NAME, RUN_COMPLETE_NAME):
            continue
        if "config" in path.relative_to(directory).parts:
            continue
        stat = path.stat()
        files.append({
            "path": str(path.relative_to(directory)),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    if not files:
        raise ValueError("Cannot mark an empty notebook experiment as complete: " + str(directory))
    marker = directory / RUN_COMPLETE_NAME
    _atomic_json(marker, {"schema": "model_release_notebook_complete_v1", "files": files})
    return marker


def _complete_manifest_valid(directory: Path) -> bool:
    marker = directory / RUN_COMPLETE_NAME
    if not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        files = record["files"]
        return bool(files) and all(
            (directory / item["path"]).is_file()
            and (directory / item["path"]).stat().st_size == int(item["size_bytes"])
            and (directory / item["path"]).stat().st_mtime_ns == int(item["mtime_ns"])
            for item in files
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _same_run_configuration(previous: Any, current: Mapping[str, Any]) -> bool:
    """Compare configs, parameters, and input paths, ignoring legacy file stats."""
    if not isinstance(previous, Mapping):
        return False
    if any(previous.get(key) != current.get(key) for key in ("schema", "experiment", "parameters")):
        return False
    previous_configs = previous.get("configs")
    current_configs = current.get("configs")
    if not isinstance(previous_configs, Mapping) or not isinstance(current_configs, Mapping):
        return False
    if set(previous_configs) != set(current_configs):
        return False
    for key, current_record in current_configs.items():
        previous_record = previous_configs.get(key)
        if not isinstance(previous_record, Mapping) or not isinstance(current_record, Mapping):
            return False
        if current_record.get("section") is None:
            if previous_record != current_record:
                return False
            continue
        section = current_record["section"]
        if previous_record.get("path") != current_record.get("path"):
            return False
        previous_content = previous_record.get("content")
        if previous_record.get("section") == section:
            selected_content = previous_content
        elif isinstance(previous_content, Mapping):
            # A section-scoped fingerprint can safely reuse an older run whose
            # manifest recorded the whole config file, provided this section is identical.
            selected_content = previous_content.get(section)
        else:
            return False
        if selected_content != current_record.get("content"):
            return False
        if previous_record.get("section") == section and previous_record.get("sha256") != current_record.get("sha256"):
            return False
    if not current.get("include_inputs_in_identity", True):
        return True
    previous_paths = sorted(
        str(item.get("path")) for item in previous.get("inputs", [])
        if isinstance(item, Mapping) and item.get("path") is not None
    )
    current_paths = sorted(
        str(item.get("path")) for item in current.get("inputs", [])
        if isinstance(item, Mapping) and item.get("path") is not None
    )
    return previous_paths == current_paths


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _safe_name(value: str) -> str:
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value.strip())
    return name.strip("_") or "experiment"
