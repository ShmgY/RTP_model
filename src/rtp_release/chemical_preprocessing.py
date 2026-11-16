"""HC response scaling and train-fitted quantile mapping for RTP inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


HC_RATE_SCALE = 60.0
HC_REFERENCE_N_RECEPTORS = 3
HC_REFERENCE_N_ODORANTS = 20
HC_QUANTILE_LEVELS = np.asarray(
    (0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0), dtype=np.float64
)


@dataclass(frozen=True)
class HCQuantileMapper:
    """A scalar piecewise-linear map fitted from one training partition."""

    quantile_levels: np.ndarray
    source_anchors: np.ndarray
    target_rate_anchors_hz: np.ndarray
    hc_rate_scale: float

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Map finite features directly to HC-calibrated firing rates."""
        values = _finite_array(features, "features")
        if self.source_anchors.size == 1:
            return np.full(values.shape, self.target_rate_anchors_hz[0], dtype=np.float64)
        return np.interp(
            values,
            self.source_anchors,
            self.target_rate_anchors_hz,
            left=float(self.target_rate_anchors_hz[0]),
            right=float(self.target_rate_anchors_hz[-1]),
        )


def scale_hc_response_rates(
    response_rates_hz: np.ndarray, *, scale: float = HC_RATE_SCALE
) -> np.ndarray:
    """Scale the selected 3-OR by 20-odor HC reference-rate table.

    This function intentionally rejects the full Hallem--Carlson table.  The
    formal reference contains only receptors 85f, 65a, and 33b and the 20
    odor classes used by the HC experiment.  Either table orientation is
    accepted because quantile calibration pools all entries.
    """
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be a positive finite scalar")
    rates = _finite_array(response_rates_hz, "response_rates_hz")
    valid_shapes = {
        (HC_REFERENCE_N_RECEPTORS, HC_REFERENCE_N_ODORANTS),
        (HC_REFERENCE_N_ODORANTS, HC_REFERENCE_N_RECEPTORS),
    }
    if rates.ndim != 2 or tuple(rates.shape) not in valid_shapes:
        raise ValueError(
            "response_rates_hz must be the selected 3-receptor by 20-odor "
            "HC response-rate table"
        )
    if np.any(rates < 0.0):
        raise ValueError("HC response rates must be non-negative")
    return rates * float(scale)


def fit_hc_quantile_mapper(
    train_features: np.ndarray,
    hc_response_rates_hz: np.ndarray,
    *,
    hc_rate_scale: float = HC_RATE_SCALE,
) -> HCQuantileMapper:
    """Fit the direct HC-quantile mapping from a training matrix only.

    All entries of ``train_features`` are pooled into one empirical source
    distribution.  The target distribution is the selected 3-OR by 20-odor
    HC response-rate table after its fixed rate scaling.  The returned mapper
    must be reused unchanged for validation, held-out test, and
    external-condition samples.
    """
    train = _finite_array(train_features, "train_features")
    if train.ndim != 2 or train.size == 0:
        raise ValueError("train_features must be a non-empty [sample, feature] matrix")
    target_rates = scale_hc_response_rates(hc_response_rates_hz, scale=hc_rate_scale)
    if target_rates.size == 0:
        raise ValueError("hc_response_rates_hz must be non-empty")

    source_quantiles = np.quantile(train.reshape(-1), HC_QUANTILE_LEVELS)
    target_quantiles = np.quantile(target_rates.reshape(-1), HC_QUANTILE_LEVELS)
    source_anchors, target_anchors = _merge_repeated_source_anchors(
        source_quantiles, target_quantiles
    )
    return HCQuantileMapper(
        quantile_levels=HC_QUANTILE_LEVELS.copy(),
        source_anchors=source_anchors,
        target_rate_anchors_hz=target_anchors,
        hc_rate_scale=float(hc_rate_scale),
    )


def _merge_repeated_source_anchors(
    source_quantiles: np.ndarray, target_quantiles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Merge equal source anchors into one well-defined interpolation value."""
    source = np.asarray(source_quantiles, dtype=np.float64)
    target = np.asarray(target_quantiles, dtype=np.float64)
    anchors, inverse = np.unique(source, return_inverse=True)
    target_sum = np.bincount(inverse, weights=target, minlength=anchors.size)
    multiplicity = np.bincount(inverse, minlength=anchors.size)
    return anchors, target_sum / multiplicity


def _finite_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("{0} must be non-empty and finite".format(name))
    return array
