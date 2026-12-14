"""Training, calibration, evaluation, ONNX export, and Colab packaging for name2demo."""

from .metrics import (
    CalibrationResult,
    MultiHeadCalibrator,
    TemperatureScaler,
    compute_auroc_binary,
    compute_brier_score,
    compute_ece,
    evaluate_hard_labels,
    evaluate_soft_labels,
    format_calibration_summary,
    format_hard_report_markdown,
    format_soft_report_markdown,
    log_softmax_np,
    softmax_np,
    to_json_serializable,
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
    "format_calibration_summary",
    "format_hard_report_markdown",
    "format_soft_report_markdown",
    "log_softmax_np",
    "softmax_np",
    "to_json_serializable",
]
