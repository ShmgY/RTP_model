"""Load dataset-aware BPTT settings from the release repository configs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from rtp_release.frontend_runner import load_rtp_config
from rtp_release.readout_window import load_rtp_readout_window


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class BPTTExperimentConfig:
    dataset: Mapping[str, Any]
    input: Mapping[str, Any]
    lif: Mapping[str, Any]
    training: Mapping[str, Any]
    architectures: Mapping[str, Any]


def load_bptt_experiment_config(
    dataset_id: str,
    *,
    config_path: str | Path = REPO_ROOT / "config" / "bptt_experiment_configs.json",
) -> BPTTExperimentConfig:
    """Resolve BPTT settings and the selected small RTP layout for one dataset."""
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    registry = json.loads((REPO_ROOT / "config" / "dataset_registry.json").read_text(encoding="utf-8"))
    try:
        registered = registry["datasets"][dataset_id]
    except KeyError as error:
        raise ValueError("Unknown BPTT dataset: " + str(dataset_id)) from error
    input_config = dict(payload["input"])
    lif_config = dict(payload["lif"])
    variant = str(input_config["rtp_variant"])
    rtp_config = load_rtp_config(REPO_ROOT / "config" / "rtp_frontend_configs.json", dataset_id, variant)
    rtp_readout_window_ms = load_rtp_readout_window(REPO_ROOT / "config" / "rtp_frontend_configs.json")
    bptt_readout_window_ms = tuple(float(value) for value in input_config["readout_window_ms"])
    if bptt_readout_window_ms != rtp_readout_window_ms:
        raise ValueError("BPTT input window must match the configured RTP readout window")
    dataset_config = {
        "DATASET_ID": dataset_id,
        "N_INPUT_CHANNELS": int(registered["input_channels"]),
        "N_GAS_CLASSES" if dataset_id != "hc_odor_dataset" else "N_ODOR_CLASSES": int(registered["class_count"]),
        "RTP_FRONTEND_CONFIG": rtp_config,
        "BPTT_INPUT_WINDOW_MS": bptt_readout_window_ms,
        "BPTT_INPUT_TIME_STEPS": int(input_config["time_steps"]),
        "BPTT_LIF_INITIAL_DECAY": float(lif_config["initial_decay"]),
        "BPTT_LIF_TAU_MEM_MS": float(lif_config["tau_mem_ms"]),
        "BPTT_LIF_THRESHOLD": float(lif_config["threshold"]),
        "BPTT_SURROGATE_LENS": float(lif_config["surrogate_lens"]),
        "BPTT_SURROGATE_GAMMA": float(lif_config["surrogate_gamma"]),
        "BPTT_SURROGATE_SCALE": float(lif_config["surrogate_scale"]),
        "BPTT_SURROGATE_HEIGHT": float(lif_config["surrogate_height"]),
        "BPTT_HIDDEN_TO_OUTPUT_DROPOUT": float(lif_config["hidden_to_output_dropout_default"]),
    }
    training = dict(payload["training"])
    architectures = {key: dict(value) for key, value in payload["architectures"].items()}
    return BPTTExperimentConfig(dataset_config, input_config, lif_config, training, architectures)
