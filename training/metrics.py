"""Evaluation metrics and post-hoc temperature scaling calibration for name2demo.

Supports:
- Hard-label classification metrics for Gender and US Race/Ethnicity:
  Macro-F1, Weighted-F1, Micro-F1, per-class Precision/Recall/F1/Support,
  OVR Macro & Weighted AUROC, Top-1/Top-2 accuracy, NLL, Brier score,
  Top-label ECE/MCE, Classwise ECE, reliability bin diagnostics, and
  selective prediction (coverage/accuracy at confidence thresholds).
- Soft-label distribution metrics (e.g., US Census 2010 surnames & Rosenman et al.):
  KL divergence, Cross-Entropy, Jensen-Shannon divergence, Total Variation
  distance, MAE, Soft Brier, per-class bias & R^2, Top-1 agreement, with
  optional sample weighting (e.g., population counts).
- Globally convex post-hoc Temperature Scaling (exact float64 damped Newton +
  bracketed safeguard) for both hard-label and soft-label calibration, across
  heads and input modes (`first_last`, `last_only`, `first_only`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

_EPS = 1e-12


def _as_float64_2d(arr: Any, *, binary_expand: bool = True) -> np.ndarray:
    """Convert array-like to float64 2D array `(N, K)`.

    If `arr` is 1D and `binary_expand=True`, interprets values as positive-class
    probabilities (or logits) and expands to `(N, 2)` as `[1 - p, p]` for
    probabilities (caller handles logits separately).
    """
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 1:
        if not binary_expand:
            raise ValueError(f"Expected 2D array, got 1D shape {x.shape}")
        x = np.stack([1.0 - x, x], axis=-1)
    elif x.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {x.shape}")
    return x


def _logits_to_2d(logits: Any) -> np.ndarray:
    """Convert 1D binary logits `(N,)` or 2D logits `(N, K)` to `(N, K)` float64."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim == 1:
        # Binary logit z corresponds to 2-class logits [0, z] so softmax gives [1-sigmoid(z), sigmoid(z)].
        z = np.stack([np.zeros_like(z), z], axis=-1)
    elif z.ndim != 2:
        raise ValueError(f"Expected 1D or 2D logits, got shape {z.shape}")
    return z


def softmax_np(logits: Any, axis: int = -1) -> np.ndarray:
    """Numerically stable float64 softmax."""
    z = np.asarray(logits, dtype=np.float64)
    z_max = np.max(z, axis=axis, keepdims=True)
    shifted = z - z_max
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


def log_softmax_np(logits: Any, axis: int = -1) -> np.ndarray:
    """Numerically stable float64 log-softmax."""
    z = np.asarray(logits, dtype=np.float64)
    z_max = np.max(z, axis=axis, keepdims=True)
    shifted = z - z_max
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted mean with exact normalization to avoid float sum drift."""
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return 0.0
    return float(np.sum(weights * values) / w_sum)


def _normalize_weights(
    sample_weights: Any | None,
    n: int,
) -> np.ndarray:
    """Return non-negative normalized weights summing to ~1.0."""
    if sample_weights is None:
        return np.ones(n, dtype=np.float64) / max(n, 1)
    w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != n:
        raise ValueError(f"sample_weights length {w.shape[0]} != n {n}")
    if np.any(w < 0):
        raise ValueError("sample_weights must be non-negative")
    total = float(np.sum(w))
    if total <= 0.0:
        raise ValueError("sample_weights must sum to a positive number")
    return w / total


def compute_auroc_binary(
    y_true_binary: np.ndarray,
    y_score: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
) -> float | None:
    """Exact tie-aware binary ROC-AUC (trapezoidal / Mann-Whitney), supporting optional sample weights.

    Returns `None` if `y_true_binary` contains only one class with positive weight.
    """
    y = np.asarray(y_true_binary, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if y.shape[0] != s.shape[0]:
        raise ValueError("y_true_binary and y_score must have the same length")

    if sample_weights is None:
        w = np.ones(y.shape[0], dtype=np.float64)
    else:
        w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != y.shape[0]:
            raise ValueError("sample_weights length mismatch")

    w_pos_total = float(np.sum(w[y == 1]))
    w_neg_total = float(np.sum(w[y == 0]))
    if w_pos_total <= 0.0 or w_neg_total <= 0.0:
        return None

    # Sort descending by score; group exact ties into single trapezoidal segments.
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    w_sorted = w[order]

    # Identify tie-group end boundaries
    n = len(s_sorted)
    distinct_end = np.empty(n, dtype=bool)
    distinct_end[:-1] = s_sorted[:-1] != s_sorted[1:]
    distinct_end[-1] = True
    idx = np.flatnonzero(distinct_end)

    cum_tp = np.cumsum(w_sorted * (y_sorted == 1))[idx]
    cum_fp = np.cumsum(w_sorted * (y_sorted == 0))[idx]

    tpr = np.concatenate([[0.0], cum_tp / w_pos_total])
    fpr = np.concatenate([[0.0], cum_fp / w_neg_total])
    auc = float(np.sum(np.diff(fpr) * 0.5 * (tpr[:-1] + tpr[1:])))
    return float(np.clip(auc, 0.0, 1.0))


def compute_brier_score(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
) -> float:
    """Generalized multi-class Brier score: mean_i sum_k (p_{i,k} - y_{i,k})^2.

    For 2-class problems, note this equals `2 * mean((p_pos - y)^2)`.
    """
    p = _as_float64_2d(probs)
    n, k = p.shape
    y_idx = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if y_idx.shape[0] != n:
        raise ValueError(f"y_true length {y_idx.shape[0]} != probs rows {n}")
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y_idx] = 1.0
    per_sample = np.sum((p - one_hot) ** 2, axis=-1)
    w = _normalize_weights(sample_weights, n)
    return float(np.sum(w * per_sample))


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_bins: int = 15,
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Top-label ECE, MCE, Classwise ECE, and reliability bin details."""
    p = _as_float64_2d(probs)
    n, k = p.shape
    y_idx = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if n == 0:
        return {
            "ece": 0.0,
            "mce": 0.0,
            "ece_classwise": 0.0,
            "n_bins": n_bins,
            "bins": [],
        }

    w = _normalize_weights(sample_weights, n)
    preds = np.argmax(p, axis=-1)
    confs = np.max(p, axis=-1)
    correct = (preds == y_idx).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_info: list[dict[str, Any]] = []

    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        count = int(np.sum(mask))
        w_bin = float(np.sum(w[mask]))
        if count > 0 and w_bin > 0.0:
            mean_conf = float(np.sum(w[mask] * confs[mask]) / w_bin)
            mean_acc = float(np.sum(w[mask] * correct[mask]) / w_bin)
            gap = abs(mean_acc - mean_conf)
            ece += w_bin * gap
            if gap > mce:
                mce = gap
        else:
            mean_conf = 0.0
            mean_acc = 0.0
            gap = 0.0
        bins_info.append(
            {
                "bin_lower": round(lo, 6),
                "bin_upper": round(hi, 6),
                "count": count,
                "weight": round(w_bin, 6),
                "mean_confidence": round(mean_conf, 6),
                "accuracy": round(mean_acc, 6),
                "gap": round(gap, 6),
            }
        )

    # Classwise ECE (Kull et al., 2019): mean over classes of 1-vs-rest ECE.
    cw_eces: list[float] = []
    for c in range(k):
        p_c = p[:, c]
        y_c = (y_idx == c).astype(np.float64)
        c_ece = 0.0
        for b in range(n_bins):
            lo, hi = float(edges[b]), float(edges[b + 1])
            mask = (p_c >= lo) & (p_c <= hi) if b == 0 else (p_c > lo) & (p_c <= hi)
            w_bin = float(np.sum(w[mask]))
            if w_bin > 0.0:
                mean_p = float(np.sum(w[mask] * p_c[mask]) / w_bin)
                mean_y = float(np.sum(w[mask] * y_c[mask]) / w_bin)
                c_ece += w_bin * abs(mean_y - mean_p)
        cw_eces.append(c_ece)

    return {
        "ece": float(ece),
        "mce": float(mce),
        "ece_classwise": float(np.mean(cw_eces)) if cw_eces else 0.0,
        "n_bins": n_bins,
        "bins": bins_info,
    }


def evaluate_hard_labels(
    probs_or_logits: Any,
    y_true: Any,
    class_names: Sequence[str],
    *,
    from_logits: bool = False,
    n_bins: int = 15,
    sample_weights: Any | None = None,
    confidence_thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Comprehensive evaluation report for hard-labeled classification."""
    if from_logits:
        z = _logits_to_2d(probs_or_logits)
        log_p = log_softmax_np(z, axis=-1)
        p = np.exp(log_p)
    else:
        p = _as_float64_2d(probs_or_logits)
        p_safe = np.clip(p, _EPS, 1.0)
        p = p_safe / np.sum(p_safe, axis=-1, keepdims=True)
        log_p = np.log(np.clip(p, _EPS, 1.0))

    n, k = p.shape
    if len(class_names) != k:
        raise ValueError(
            f"len(class_names)={len(class_names)} does not match num_classes={k}"
        )

    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if y.shape[0] != n:
        raise ValueError(f"y_true length {y.shape[0]} != predictions length {n}")
    if n == 0:
        raise ValueError("Cannot evaluate on empty dataset")
    if np.any((y < 0) | (y >= k)):
        raise ValueError(f"y_true contains indices outside [0, {k - 1}]")

    w = _normalize_weights(sample_weights, n)
    preds = np.argmax(p, axis=-1)
    confs = np.max(p, axis=-1)

    accuracy = _weighted_mean((preds == y).astype(np.float64), w)
    if k >= 2:
        top2 = np.argpartition(p, -2, axis=-1)[:, -2:]
        top2_hit = np.any(top2 == y[:, None], axis=-1)
        top2_accuracy = _weighted_mean(top2_hit.astype(np.float64), w)
    else:
        top2_accuracy = accuracy

    # Confusion matrix: raw integer counts + exact sample-weighted float64 matrix
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, preds), 1)
    cm_w = np.zeros((k, k), dtype=np.float64)
    np.add.at(cm_w, (y, preds), w)

    per_class: dict[str, dict[str, Any]] = {}
    f1_list: list[float] = []
    prec_list: list[float] = []
    rec_list: list[float] = []
    w_support_list: list[float] = []
    auroc_list: list[float] = []
    auroc_weights: list[float] = []

    for c, name in enumerate(class_names):
        tp_w = float(cm_w[c, c])
        fp_w = float(np.sum(cm_w[:, c]) - tp_w)
        fn_w = float(np.sum(cm_w[c, :]) - tp_w)
        w_sup = tp_w + fn_w

        support = int(np.sum(cm[c, :]))
        pred_count = int(np.sum(cm[:, c]))
        prec = tp_w / (tp_w + fp_w) if (tp_w + fp_w) > 0.0 else 0.0
        rec = tp_w / (tp_w + fn_w) if (tp_w + fn_w) > 0.0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        auc = compute_auroc_binary(
            (y == c).astype(np.int64),
            p[:, c],
            sample_weights=w if sample_weights is not None else None,
        )

        per_class[str(name)] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "support": support,
            "weighted_share": float(w_sup / max(float(np.sum(cm_w)), _EPS)),
            "pred_count": pred_count,
            "auroc": auc,
        }
        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)
        w_support_list.append(w_sup)
        if auc is not None:
            auroc_list.append(auc)
            auroc_weights.append(w_sup)

    total_w_sup = max(sum(w_support_list), _EPS)
    macro_f1 = float(np.mean(f1_list))
    weighted_f1 = float(
        sum(f * s for f, s in zip(f1_list, w_support_list)) / total_w_sup
    )
    macro_precision = float(np.mean(prec_list))
    macro_recall = float(np.mean(rec_list))
    micro_f1 = float(np.trace(cm_w) / max(float(np.sum(cm_w)), _EPS))

    if auroc_list:
        auroc_macro: float | None = float(np.mean(auroc_list))
        auroc_weighted: float | None = float(
            sum(a * s for a, s in zip(auroc_list, auroc_weights))
            / max(sum(auroc_weights), _EPS)
        )
    else:
        auroc_macro = None
        auroc_weighted = None

    nll = float(-np.sum(w * log_p[np.arange(n), y]))
    brier = compute_brier_score(p, y, sample_weights=sample_weights)
    brier_binary = float(brier / 2.0) if k == 2 else None
    ece_stats = compute_ece(p, y, n_bins=n_bins, sample_weights=sample_weights)

    result: dict[str, Any] = {
        "n_samples": int(n),
        "num_classes": int(k),
        "class_names": [str(c) for c in class_names],
        "accuracy": accuracy,
        "top2_accuracy": top2_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "micro_f1": micro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "auroc_macro": auroc_macro,
        "auroc_weighted": auroc_weighted,
        "nll": nll,
        "brier_score": brier,
        "brier_score_binary": brier_binary,
        "ece": ece_stats["ece"],
        "mce": ece_stats["mce"],
        "ece_classwise": ece_stats["ece_classwise"],
        "reliability_bins": ece_stats["bins"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    if confidence_thresholds:
        selective: dict[str, dict[str, Any]] = {}
        for thr in confidence_thresholds:
            mask = confs >= float(thr)
            cov = float(np.sum(w[mask]))
            cnt = int(np.sum(mask))
            if cnt > 0:
                sub_w = w[mask] / max(cov, _EPS)
                sub_acc = float(np.sum(sub_w * (preds[mask] == y[mask])))
            else:
                sub_acc = 0.0
            selective[f"{thr:.2f}"] = {
                "threshold": float(thr),
                "count": cnt,
                "coverage": cov,
                "accuracy": sub_acc,
            }
        result["selective_prediction"] = selective

    return result


def evaluate_soft_labels(
    probs_or_logits: Any,
    target_probs: Any,
    class_names: Sequence[str],
    *,
    from_logits: bool = False,
    sample_weights: Any | None = None,
) -> dict[str, Any]:
    """Evaluate predicted distributions against soft target distributions.

    Designed for population distributions such as US Census 2010 surnames and
    Rosenman et al. (2023) empirical race/ethnicity proportions.
    """
    if from_logits:
        z = _logits_to_2d(probs_or_logits)
        log_p = log_softmax_np(z, axis=-1)
        p = np.exp(log_p)
    else:
        p = _as_float64_2d(probs_or_logits)
        p_safe = np.clip(p, _EPS, 1.0)
        p = p_safe / np.sum(p_safe, axis=-1, keepdims=True)
        log_p = np.log(np.clip(p, _EPS, 1.0))

    q = _as_float64_2d(target_probs)
    if p.shape != q.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs target {q.shape}")
    n, k = p.shape
    if len(class_names) != k:
        raise ValueError(
            f"len(class_names)={len(class_names)} != num_classes={k}"
        )
    if n == 0:
        raise ValueError("Cannot evaluate on empty dataset")

    # Renormalize targets safely in case of rounding error (e.g., 99.99% sum)
    q = np.clip(q, 0.0, 1.0)
    q_sum = np.sum(q, axis=-1, keepdims=True)
    if np.any(q_sum <= 0.0):
        raise ValueError("target_probs contains all-zero rows")
    q = q / q_sum

    w = _normalize_weights(sample_weights, n)

    # Cross-entropy, target entropy, KL(q || p)
    ce_per_sample = -np.sum(q * log_p, axis=-1)
    q_pos = np.where(q > 0.0, q, 1.0)
    ent_per_sample = -np.sum(np.where(q > 0.0, q * np.log(q_pos), 0.0), axis=-1)
    kl_per_sample = np.maximum(ce_per_sample - ent_per_sample, 0.0)

    # Jensen-Shannon divergence: 0.5 * KL(q || m) + 0.5 * KL(p || m)
    m = 0.5 * (p + q)
    log_m = np.log(np.clip(m, _EPS, 1.0))
    kl_qm = np.maximum(
        np.sum(np.where(q > 0.0, q * (np.log(q_pos) - log_m), 0.0), axis=-1),
        0.0,
    )
    kl_pm = np.maximum(np.sum(p * (log_p - log_m), axis=-1), 0.0)
    js_per_sample = 0.5 * (kl_qm + kl_pm)

    diff = p - q
    tv_per_sample = 0.5 * np.sum(np.abs(diff), axis=-1)
    mae_per_sample = np.mean(np.abs(diff), axis=-1)
    brier_per_sample = np.sum(diff ** 2, axis=-1)
    top1_agree = (np.argmax(p, axis=-1) == np.argmax(q, axis=-1)).astype(np.float64)

    per_class: dict[str, dict[str, float]] = {}
    for c, name in enumerate(class_names):
        q_c = q[:, c]
        p_c = p[:, c]
        err_c = p_c - q_c
        mae_c = float(np.sum(w * np.abs(err_c)))
        rmse_c = float(math.sqrt(max(float(np.sum(w * (err_c ** 2))), 0.0)))
        bias_c = float(np.sum(w * err_c))
        q_mean = float(np.sum(w * q_c))
        ss_res = float(np.sum(w * (err_c ** 2)))
        ss_tot = float(np.sum(w * ((q_c - q_mean) ** 2)))
        r2_c = float(1.0 - ss_res / ss_tot) if ss_tot > _EPS else 0.0
        per_class[str(name)] = {
            "mae": mae_c,
            "rmse": rmse_c,
            "bias": bias_c,
            "r2": r2_c,
            "mean_target": q_mean,
            "mean_pred": float(np.sum(w * p_c)),
        }

    return {
        "n_samples": int(n),
        "weighted": sample_weights is not None,
        "num_classes": int(k),
        "class_names": [str(c) for c in class_names],
        "kl_divergence": _weighted_mean(kl_per_sample, w),
        "cross_entropy": _weighted_mean(ce_per_sample, w),
        "target_entropy": _weighted_mean(ent_per_sample, w),
        "js_divergence": _weighted_mean(js_per_sample, w),
        "tv_distance": _weighted_mean(tv_per_sample, w),
        "mae": _weighted_mean(mae_per_sample, w),
        "brier_soft": _weighted_mean(brier_per_sample, w),
        "top1_agreement": _weighted_mean(top1_agree, w),
        "per_class": per_class,
    }


@dataclass
class CalibrationResult:
    """Summary of post-hoc temperature scaling calibration."""

    name: str
    temperature: float
    n_samples: int
    loss_before: float
    loss_after: float
    ece_before: float | None = None
    ece_after: float | None = None
    brier_before: float | None = None
    brier_after: float | None = None
    converged: bool = True
    iterations: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TemperatureScaler:
    """Post-hoc temperature scaling calibrator for hard or soft labels.

    Optimizes inverse temperature `beta = 1 / T` directly over the globally
    convex cross-entropy objective `L(beta) = mean_i [logsumexp(beta * z_i) - beta * (q_i . z_i)]`
    using safeguarded damped Newton steps in float64.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        *,
        min_temp: float = 0.05,
        max_temp: float = 20.0,
        max_iter: int = 60,
        tol: float = 1e-10,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    @property
    def inv_temperature(self) -> float:
        return 1.0 / self.temperature

    def transform_logits(self, logits: Any) -> np.ndarray:
        """Divide logits by the fitted temperature."""
        return np.asarray(logits, dtype=np.float64) / self.temperature

    def predict_proba(self, logits: Any) -> np.ndarray:
        """Return temperature-calibrated probabilities."""
        return softmax_np(_logits_to_2d(logits) / self.temperature, axis=-1)

    def fit(
        self,
        logits: Any,
        targets: Any,
        *,
        soft_targets: bool = False,
        sample_weights: Any | None = None,
        name: str = "head",
        n_bins: int = 15,
    ) -> CalibrationResult:
        """Fit optimal scalar temperature T > 0 on validation logits.

        Args:
            logits: `(N, K)` or `(N,)` raw uncalibrated logits.
            targets: `(N,)` integer class labels if `soft_targets=False`,
                else `(N, K)` probability distributions.
            soft_targets: Whether `targets` are soft distributions.
            sample_weights: Optional non-negative per-sample weights.
            name: Identifier for reporting.
            n_bins: ECE bins when computing before/after calibration diagnostics.
        """
        z = _logits_to_2d(logits)
        n, k = z.shape
        if n == 0:
            raise ValueError("Cannot fit TemperatureScaler on empty data")

        w = _normalize_weights(sample_weights, n)

        if soft_targets:
            q = _as_float64_2d(targets)
            if q.shape != (n, k):
                raise ValueError(f"Soft targets shape {q.shape} != logits shape {(n, k)}")
            q = np.clip(q, 0.0, 1.0)
            q_sum = np.sum(q, axis=-1, keepdims=True)
            if np.any(q_sum <= 0.0):
                raise ValueError("Soft targets contain all-zero rows")
            q = q / q_sum
            y_hard: np.ndarray | None = None
            target_dot_z = np.sum(q * z, axis=-1)
        else:
            y_hard = np.asarray(targets, dtype=np.int64).reshape(-1)
            if y_hard.shape[0] != n:
                raise ValueError(f"Hard targets length {y_hard.shape[0]} != n {n}")
            target_dot_z = z[np.arange(n), y_hard]

        beta_min = 1.0 / self.max_temp
        beta_max = 1.0 / self.min_temp

        def loss_grad_hess(beta: float) -> tuple[float, float, float]:
            bz = beta * z
            bz_max = np.max(bz, axis=-1, keepdims=True)
            shifted = bz - bz_max
            exp_s = np.exp(shifted)
            sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
            p = exp_s / sum_exp
            lse = np.squeeze(bz_max + np.log(sum_exp), axis=-1)

            loss = float(np.sum(w * (lse - beta * target_dot_z)))
            ez = np.sum(p * z, axis=-1)
            ez2 = np.sum(p * (z ** 2), axis=-1)
            var_z = np.maximum(ez2 - ez ** 2, 0.0)
            grad = float(np.sum(w * (ez - target_dot_z)))
            hess = float(np.sum(w * var_z))
            return loss, grad, hess

        loss_before, _, _ = loss_grad_hess(1.0)

        # Initialize beta = 1.0 clamped to bounds
        beta = float(np.clip(1.0, beta_min, beta_max))
        converged = False
        iters = 0

        for it in range(1, self.max_iter + 1):
            iters = it
            loss, grad, hess = loss_grad_hess(beta)

            # Check KKT optimality at boundaries as well as interior.
            if abs(grad) <= self.tol:
                converged = True
                break
            if beta <= beta_min + 1e-12 and grad > 0.0:
                converged = True
                break
            if beta >= beta_max - 1e-12 and grad < 0.0:
                converged = True
                break

            if hess > 1e-14:
                step = -grad / hess
            else:
                # Flat curvature fallback: take a small sign step.
                step = -0.25 * math.copysign(1.0, grad)

            # Backtracking line search ensuring monotone decrease inside [beta_min, beta_max]
            alpha = 1.0
            improved = False
            while alpha >= 1e-6:
                cand = float(np.clip(beta + alpha * step, beta_min, beta_max))
                if abs(cand - beta) <= 1e-15:
                    break
                cand_loss, _, _ = loss_grad_hess(cand)
                if cand_loss <= loss + 1e-14:
                    beta = cand
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                converged = abs(grad) <= 1e-6
                break

        self.temperature = float(1.0 / beta)
        loss_after, _, _ = loss_grad_hess(beta)

        ece_before: float | None = None
        ece_after: float | None = None
        brier_before: float | None = None
        brier_after: float | None = None

        if y_hard is not None:
            p_before = softmax_np(z, axis=-1)
            p_after = softmax_np(z * beta, axis=-1)
            ece_before = compute_ece(
                p_before, y_hard, n_bins=n_bins, sample_weights=sample_weights
            )["ece"]
            ece_after = compute_ece(
                p_after, y_hard, n_bins=n_bins, sample_weights=sample_weights
            )["ece"]
            brier_before = compute_brier_score(
                p_before, y_hard, sample_weights=sample_weights
            )
            brier_after = compute_brier_score(
                p_after, y_hard, sample_weights=sample_weights
            )

        return CalibrationResult(
            name=name,
            temperature=self.temperature,
            n_samples=int(n),
            loss_before=loss_before,
            loss_after=loss_after,
            ece_before=ece_before,
            ece_after=ece_after,
            brier_before=brier_before,
            brier_after=brier_after,
            converged=converged,
            iterations=iters,
        )


@dataclass
class MultiHeadCalibrator:
    """Manages post-hoc temperature scaling for Gender and US Race heads.

    Supports both global per-head temperatures and
    optional per-input-mode temperatures (e.g., `race:first_last`,
    `race:last_only`, `race:first_only`, `gender:first_only`, `gender:first_last`).
    """

    temperatures: dict[str, float] = field(default_factory=dict)
    results: dict[str, CalibrationResult] = field(default_factory=dict)

    def fit_head(
        self,
        key: str,
        logits: Any,
        targets: Any,
        *,
        soft_targets: bool = False,
        sample_weights: Any | None = None,
        n_bins: int = 15,
    ) -> CalibrationResult:
        scaler = TemperatureScaler()
        res = scaler.fit(
            logits,
            targets,
            soft_targets=soft_targets,
            sample_weights=sample_weights,
            name=key,
            n_bins=n_bins,
        )
        self.temperatures[key] = res.temperature
        self.results[key] = res
        return res

    def get_temperature(self, key: str, default: float = 1.0) -> float:
        return float(self.temperatures.get(key, default))

    def calibrate_logits(self, key: str, logits: Any) -> np.ndarray:
        t = self.get_temperature(key, default=1.0)
        return np.asarray(logits, dtype=np.float64) / t

    def calibrate_proba(self, key: str, logits: Any) -> np.ndarray:
        return softmax_np(_logits_to_2d(self.calibrate_logits(key, logits)), axis=-1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperatures": dict(self.temperatures),
            "results": {k: v.to_dict() for k, v in self.results.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MultiHeadCalibrator":
        temps = {str(k): float(v) for k, v in data.get("temperatures", {}).items()}
        results = {
            str(k): CalibrationResult(**v)
            for k, v in data.get("results", {}).items()
        }
        return cls(temperatures=temps, results=results)


def fit_temp_and_bias_multiclass(
    logits: Any,
    targets: Any,
    *,
    sample_weights: Any | None = None,
    l2_bias: float = 5e-3,
    min_temp: float = 0.35,
    max_temp: float = 3.5,
) -> tuple[float, list[float]]:
    """Convex joint calibration of scalar temperature `T` and zero-centered bias `b[0..K]`.

    Minimizes weighted cross-entropy of `z / T + b` plus `0.5 * l2_bias * ||b||^2`
    using L-BFGS-B in float64. Because `beta = 1/T` and `b` enter linearly into the
    log-sum-exp, the objective is strictly convex in `(beta, b)`.
    """
    from scipy.optimize import minimize

    z = np.asarray(logits, dtype=np.float64)
    q = _as_float64_2d(targets)
    n, k = z.shape
    if n < 20:
        return 1.0, [0.0] * k
    q = np.clip(q, 0.0, 1.0)
    q /= np.maximum(np.sum(q, axis=-1, keepdims=True), _EPS)
    w = _normalize_weights(sample_weights, n)

    beta_lo = 1.0 / max_temp
    beta_hi = 1.0 / min_temp
    bounds = [(beta_lo, beta_hi)] + [(-1.5, 1.5)] * k
    x0 = np.zeros(1 + k, dtype=np.float64)
    x0[0] = 1.0

    def _obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
        beta = vec[0]
        b = vec[1:]
        s = beta * z + b[None, :]
        lsm = log_softmax_np(s, axis=-1)
        p = np.exp(lsm)
        loss = float(np.sum(w * (-np.sum(q * lsm, axis=-1)))) + 0.5 * l2_bias * float(np.sum(b * b))
        diff = w[:, None] * (p - q)
        g = np.empty_like(vec)
        g[0] = float(np.sum(diff * z))
        g[1:] = np.sum(diff, axis=0) + l2_bias * b
        return loss, g

    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 100, "ftol": 1e-11})
    beta = float(np.clip(res.x[0], beta_lo, beta_hi))
    b = res.x[1:] - np.mean(res.x[1:])
    return float(1.0 / beta), [float(v) for v in b]


def fit_temp_and_bias_binary(
    logits: Any,
    targets_pos: Any,
    *,
    sample_weights: Any | None = None,
    l2_bias: float = 5e-3,
    min_temp: float = 0.35,
    max_temp: float = 3.5,
) -> tuple[float, float]:
    """Convex joint calibration of scalar temperature `T` and scalar bias `b` for binary logits."""
    from scipy.optimize import minimize

    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(targets_pos, dtype=np.float64).reshape(-1)
    n = len(z)
    if n < 20:
        return 1.0, 0.0
    w = _normalize_weights(sample_weights, n)

    beta_lo = 1.0 / max_temp
    beta_hi = 1.0 / min_temp
    bounds = [(beta_lo, beta_hi), (-1.5, 1.5)]
    x0 = np.array([1.0, 0.0], dtype=np.float64)

    def _obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
        beta, b = vec[0], vec[1]
        s = beta * z + b
        bce = np.maximum(s, 0.0) - s * y + np.log1p(np.exp(-np.abs(s)))
        loss = float(np.sum(w * bce)) + 0.5 * l2_bias * (b * b)
        p = np.where(s >= 0.0, 1.0 / (1.0 + np.exp(-s)), np.exp(s) / (1.0 + np.exp(s)))
        diff = w * (p - y)
        return loss, np.array([float(np.sum(diff * z)), float(np.sum(diff)) + l2_bias * b], dtype=np.float64)

    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 100, "ftol": 1e-11})
    beta = float(np.clip(res.x[0], beta_lo, beta_hi))
    return float(1.0 / beta), float(res.x[1])


def to_json_serializable(obj: Any) -> Any:
    """Recursively convert NumPy/dataclass types into JSON-serializable Python types."""
    if isinstance(obj, CalibrationResult):
        return to_json_serializable(obj.to_dict())
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_serializable(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _fmt_opt(val: float | None, digits: int = 4) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def format_hard_report_markdown(
    report: Mapping[str, Any],
    *,
    title: str = "Hard-Label Evaluation",
) -> str:
    """Format `evaluate_hard_labels` output as a concise Markdown report."""
    lines = [
        f"### {title} (n={report['n_samples']:,})",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Accuracy | {report['accuracy']:.4f} |",
        f"| Top-2 Accuracy | {report['top2_accuracy']:.4f} |",
        f"| Macro-F1 | {report['macro_f1']:.4f} |",
        f"| Weighted-F1 | {report['weighted_f1']:.4f} |",
        f"| Macro AUROC | {_fmt_opt(report['auroc_macro'])} |",
        f"| Weighted AUROC | {_fmt_opt(report['auroc_weighted'])} |",
        f"| NLL (Log-Loss) | {report['nll']:.4f} |",
        f"| Brier Score | {report['brier_score']:.4f} |",
        f"| ECE (Top-label) | {report['ece']:.4f} |",
        f"| ECE (Classwise) | {report['ece_classwise']:.4f} |",
        f"| MCE | {report['mce']:.4f} |",
        "",
        "| Class | Precision | Recall | F1 | AUROC | Support | Pred |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cls_name in report["class_names"]:
        c = report["per_class"][cls_name]
        lines.append(
            f"| {cls_name} | {c['precision']:.4f} | {c['recall']:.4f} | "
            f"{c['f1']:.4f} | {_fmt_opt(c['auroc'])} | {c['support']:,} | {c['pred_count']:,} |"
        )
    return "\n".join(lines)


def format_soft_report_markdown(
    report: Mapping[str, Any],
    *,
    title: str = "Soft-Label Distribution Evaluation",
) -> str:
    """Format `evaluate_soft_labels` output as a concise Markdown report."""
    weight_tag = "weighted" if report.get("weighted") else "unweighted"
    lines = [
        f"### {title} (n={report['n_samples']:,}, {weight_tag})",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| KL Divergence | {report['kl_divergence']:.5f} |",
        f"| Cross-Entropy | {report['cross_entropy']:.5f} |",
        f"| JS Divergence | {report['js_divergence']:.5f} |",
        f"| TV Distance | {report['tv_distance']:.5f} |",
        f"| Mean Abs Error | {report['mae']:.5f} |",
        f"| Soft Brier | {report['brier_soft']:.5f} |",
        f"| Top-1 Agreement | {report['top1_agreement']:.4f} |",
        "",
        "| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cls_name in report["class_names"]:
        c = report["per_class"][cls_name]
        lines.append(
            f"| {cls_name} | {c['mae']:.4f} | {c['rmse']:.4f} | "
            f"{c['bias']:+.4f} | {c['r2']:.4f} | {c['mean_target']:.4f} | {c['mean_pred']:.4f} |"
        )
    return "\n".join(lines)


def format_calibration_summary(
    results: Mapping[str, CalibrationResult] | Sequence[CalibrationResult],
) -> str:
    """Format before/after temperature scaling summary table."""
    items = list(results.values()) if isinstance(results, Mapping) else list(results)
    lines = [
        "### Post-Hoc Temperature Scaling Summary",
        "",
        "| Head / Mode | N | Temp (T) | Loss Before | Loss After | ECE Before | ECE After | Brier Before | Brier After |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in items:
        lines.append(
            f"| {r.name} | {r.n_samples:,} | {r.temperature:.4f} | "
            f"{r.loss_before:.4f} | {r.loss_after:.4f} | "
            f"{_fmt_opt(r.ece_before)} | {_fmt_opt(r.ece_after)} | "
            f"{_fmt_opt(r.brier_before)} | {_fmt_opt(r.brier_after)} |"
        )
    return "\n".join(lines)


def save_json_report(data: Any, path: str) -> None:
    """Write metrics/calibration dict cleanly to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_json_serializable(data), f, indent=2, sort_keys=False)
