"""Summaries for held-out frontend neuron activity and dense-SNN ratios."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


ACTIVITY_MODELS = (
    ("rtp_small", "RTP-small"),
    ("rtp_large", "RTP-large"),
    ("random_projection_dense", "Random projection dense"),
    ("random_projection_sparse", "Random projection sparse"),
    ("cm_snn_bptt", "CM-SNN"),
    ("fc_snn_bptt", "FC-SNN"),
)
ACTIVITY_METRICS = (
    ("R_RDA_per_neuron_per_s", "RDA-equivalent layer", "spikes/neuron/s"),
    ("R_CD_per_neuron_per_s", "CD-equivalent layer", "spikes/neuron/s"),
    ("R_soma_per_s", "Total frontend activity", "spikes/s"),
)


def summarize_activity_repetitions(
    rows_by_dataset: Mapping[str, Mapping[str, list[Mapping[str, Any]]]],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Compute repeat mean/SD and ratios normalized to mean FC-SNN activity.

    Relative SD follows the source experiment protocol: 100 * frontend SD /
    FC-SNN mean for the same dataset and metric.
    """
    output: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for dataset_id, frontend_rows in rows_by_dataset.items():
        dense_rows = frontend_rows.get("fc_snn_bptt", [])
        if not dense_rows:
            raise ValueError("Missing FC-SNN activity rows for " + dataset_id)
        output[dataset_id] = {frontend: {} for frontend, _ in ACTIVITY_MODELS}
        for metric, _label, _units in ACTIVITY_METRICS:
            dense_values = np.asarray([float(row[metric]) for row in dense_rows], dtype=float)
            dense_mean = float(dense_values.mean())
            if not np.isfinite(dense_values).all() or dense_mean <= 0.0:
                raise ValueError("FC-SNN reference activity must be finite and positive: " + dataset_id + "/" + metric)
            for frontend, _frontend_label in ACTIVITY_MODELS:
                rows = frontend_rows.get(frontend, [])
                if len(rows) != len(dense_rows):
                    raise ValueError("Activity repetitions do not match for " + dataset_id + "/" + frontend)
                values = np.asarray([float(row[metric]) for row in rows], dtype=float)
                if not np.isfinite(values).all() or np.any(values < 0.0):
                    raise ValueError("Activity values must be finite and nonnegative: " + dataset_id + "/" + frontend)
                mean = float(values.mean())
                std = float(values.std(ddof=1)) if values.size > 1 else 0.0
                output[dataset_id][frontend][metric] = {
                    "mean": mean,
                    "std": std,
                    "relative_mean_percent": 100.0 * mean / dense_mean,
                    "relative_std_percent": 100.0 * std / dense_mean,
                }
    return output
