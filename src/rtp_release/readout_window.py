"""Time-window helpers shared by downstream RTP readouts."""

from __future__ import annotations

import json
from pathlib import Path


DEFAULT_RTP_CONFIG = Path(__file__).resolve().parents[2] / "config" / "rtp_frontend_configs.json"


def load_rtp_readout_window(config_path: str | Path = DEFAULT_RTP_CONFIG) -> tuple[float, float]:
    """Return the configured RTP readout interval in milliseconds."""
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    window = payload.get("readout_window_ms", (500.0, 1000.0))
    if not isinstance(window, (list, tuple)) or len(window) != 2:
        raise ValueError("RTP readout_window_ms must contain [start_ms, stop_ms]")
    start_ms, stop_ms = (float(value) for value in window)
    if start_ms < 0.0 or stop_ms <= start_ms:
        raise ValueError("RTP readout window must have 0 <= start_ms < stop_ms")
    for dataset_id, variants in payload.get("datasets", {}).items():
        for variant, entry in variants.items():
            parameters = entry.get("parameters", {})
            duration_ms = float(parameters.get("duration_ms", 0.0))
            if stop_ms > duration_ms:
                raise ValueError(
                    f"RTP readout window ends at {stop_ms:g} ms, beyond "
                    f"{dataset_id}/{variant} duration {duration_ms:g} ms"
                )
    return start_ms, stop_ms


def readout_step_bounds(
    *, duration_ms: float, dt_ms: float, window_ms: tuple[float, float],
    require_end_of_sample: bool = True,
) -> tuple[int, int]:
    """Convert a millisecond interval to a validated half-open step range."""
    start_ms, stop_ms = window_ms
    tolerance_ms = max(1e-3, abs(dt_ms) * 1e-5)
    if (
        dt_ms <= 0.0 or duration_ms <= 0.0 or stop_ms > duration_ms
        or (require_end_of_sample and abs(stop_ms - duration_ms) >= tolerance_ms)
    ):
        raise ValueError("RTP duration, timestep, and readout window are inconsistent")
    total_steps = int(round(duration_ms / dt_ms))
    start_step = int(round(start_ms / dt_ms))
    stop_step = int(round(stop_ms / dt_ms))
    if (
        not abs(total_steps * dt_ms - duration_ms) < tolerance_ms
        or not abs(start_step * dt_ms - start_ms) < tolerance_ms
        or not abs(stop_step * dt_ms - stop_ms) < tolerance_ms
        or not 0 <= start_step < stop_step <= total_steps
    ):
        raise ValueError("RTP readout window must align to simulation timesteps")
    return start_step, stop_step
