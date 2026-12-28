"""Offline dataset preparation, model training, calibration, and evaluation."""

from .metrics import (
    CalibrationResult,
    MultiHeadCalibrator,
    TemperatureScaler,
    compute_auroc_binary,
    compute_brier_score,
    compute_ece,
    evaluate_hard_labels,
    evaluate_soft_labels,
    log_softmax_np,
    softmax_np,
)

__all__ = [
    "CalibrationResult",
    "MultiHeadCalibrator",
    "TemperatureScaler",
    "compute_auroc_binary",
    "compute_brier_score",
    "compute_ece",
    "evaluate_hard_labels",
    "evaluate_soft_labels",
    "log_softmax_np",
    "softmax_np",
]
