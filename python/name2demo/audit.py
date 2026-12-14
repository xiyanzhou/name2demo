"""CFPB Fair Lending / ECOA and BISG/BIFSG disparity & proxy-estimation toolkit.

Implements probability-weighted estimators and diagnostics on top of
probabilistic demographic proxies (`prob_white`, `prob_black`, `prob_hispanic`,
`prob_api`, `prob_other` for race; `prob_female`, `prob_male` for gender), with
zero dependencies beyond Polars and the Python standard library (plus optional
Pandas DataFrame interoperability).

Statistical notes:
    - Under calibrated proxy probabilities ``E[1{R=r} | X] = p_{i,r}``, the
      CFPB probability-weighted share estimator ``sum(w_i * p_{i,r}) / sum(w_i)``
      is unbiased for population group shares, whereas hard ``argmax`` and
      high-confidence thresholding (e.g. ``max_prob >= 0.80``) introduce
      majority-class amplification and selection bias.
    - The canonical CFPB BISG/BIFSG disparity estimator
      ``mu_r = sum(w_i * p_{i,r} * y_i) / sum(w_i * p_{i,r})`` is consistent for
      group outcome means when proxy errors are non-differential conditional on
      the observed covariates (``Y _|_ R | X``). Sandwich / delta-method standard
      errors explicitly account for the joint covariance between group ``r`` and
      the ``reference`` group induced by shared soft-weighted observations.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Any

import polars as pl

__all__ = [
    "estimate_group_shares",
    "estimate_disparity",
    "proxy_diagnostics",
    "calibration_summary",
]

_TASK_LABELS: dict[str, tuple[str, ...]] = {
    "race": ("white", "black", "hispanic", "api", "other"),
    "gender": ("female", "male"),
}

_DEFAULT_REFERENCE: dict[str, str] = {
    "race": "white",
    "gender": "male",
}

_BOUND_TOL = 1e-6
_SUM_TOL = 1e-2
_LOG_EPS = 1e-15
_DEFAULT_CONFIDENCE_THRESHOLD = 0.80

_SHARES_RESERVED = {
    "group",
    "n",
    "weighted_share",
    "se",
    "ci_low",
    "ci_high",
    "argmax_share",
    "threshold_share",
    "threshold_coverage",
    "sum_prob",
    "effective_n",
    "mean_max_prob",
}

_DISPARITY_RESERVED = {
    "group",
    "reference",
    "n",
    "weighted_n",
    "effective_n",
    "mean",
    "se",
    "mean_ci_low",
    "mean_ci_high",
    "diff",
    "diff_se",
    "diff_ci_low",
    "diff_ci_high",
    "z_stat",
    "p_value",
    "air",
    "air_ci_low",
    "air_ci_high",
    "below_four_fifths",
    "threshold_mean",
    "threshold_air",
}


# ---------------------------------------------------------------------------
# Pure-stdlib normal distribution utilities
# ---------------------------------------------------------------------------


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _two_sided_p_value(z: float) -> float:
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return min(1.0, max(0.0, p))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF accurate to double precision (Acklam + Newton)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"Probability must be in (0, 1), got {p!r}.")

    # Acklam's rational approximation
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # Two Newton-Raphson refinement steps for full IEEE-754 float64 precision.
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = _norm_cdf(x) - p
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf > 0.0:
            x -= err / pdf
    return x


# ---------------------------------------------------------------------------
# Polars / Pandas interoperability helpers
# ---------------------------------------------------------------------------


def _is_pandas_df(obj: Any) -> bool:
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(obj, pd.DataFrame)


def _pandas_col_to_polars_series(name: str, series: Any, pd: Any) -> pl.Series:
    vals: list[Any] = []
    for v in series.tolist():
        try:
            is_na = bool(pd.isna(v))
        except (TypeError, ValueError):
            is_na = False
        vals.append(None if is_na else v)

    if len(vals) == 0:
        dt = series.dtype
        if pd.api.types.is_bool_dtype(dt):
            return pl.Series(name, vals, dtype=pl.Boolean)
        if pd.api.types.is_integer_dtype(dt):
            return pl.Series(name, vals, dtype=pl.Int64)
        if pd.api.types.is_float_dtype(dt):
            return pl.Series(name, vals, dtype=pl.Float64)
        return pl.Series(name, vals, dtype=pl.String)
    return pl.Series(name, vals)


def _pandas_to_pl(pdf: Any) -> pl.DataFrame:
    import pandas as pd

    try:
        return pl.from_pandas(pdf)
    except (ImportError, ModuleNotFoundError):
        return pl.DataFrame(
            [_pandas_col_to_polars_series(str(c), pdf[c], pd) for c in pdf.columns]
        )


def _pl_to_pandas(df: pl.DataFrame) -> Any:
    import pandas as pd

    try:
        return df.to_pandas()
    except (ImportError, ModuleNotFoundError):
        if len(df) == 0:
            data: dict[str, Any] = {}
            for name, dtype in df.schema.items():
                if dtype == pl.Boolean:
                    data[name] = pd.Series([], dtype="bool")
                elif dtype.is_integer():
                    data[name] = pd.Series([], dtype="int64")
                elif dtype.is_float():
                    data[name] = pd.Series([], dtype="float64")
                else:
                    data[name] = pd.Series([], dtype="object")
            return pd.DataFrame(data)
        return pd.DataFrame(df.to_dict(as_series=False))


def _to_lazy_frame(data: Any) -> tuple[pl.LazyFrame, bool]:
    if isinstance(data, pl.LazyFrame):
        return data, False
    if isinstance(data, pl.DataFrame):
        return data.lazy(), False
    if _is_pandas_df(data):
        return _pandas_to_pl(data).lazy(), True
    raise TypeError(
        f"Expected a Polars DataFrame/LazyFrame or Pandas DataFrame, got {type(data).__name__}."
    )


def _format_return(df: pl.DataFrame, *, was_pandas: bool) -> Any:
    return _pl_to_pandas(df) if was_pandas else df


# ---------------------------------------------------------------------------
# Validation & scored-frame preparation
# ---------------------------------------------------------------------------


def _resolve_task(task: str) -> tuple[str, tuple[str, ...]]:
    if not isinstance(task, str):
        raise TypeError(f"`task` must be a string ('race' or 'gender'), got {type(task).__name__}.")
    norm = task.strip().lower()
    if norm not in _TASK_LABELS:
        raise ValueError(f"Unknown task {task!r}. Expected 'race' or 'gender'.")
    return norm, _TASK_LABELS[norm]


def _prob_columns(labels: tuple[str, ...], prefix: str) -> list[str]:
    return [f"{prefix}prob_{lbl}" for lbl in labels]


def _validate_ci(ci: float) -> float:
    if isinstance(ci, bool) or not isinstance(ci, (int, float)):
        raise TypeError(f"`ci` must be a float in (0, 1), got {type(ci).__name__}.")
    val = float(ci)
    if not (0.0 < val < 1.0) or math.isnan(val):
        raise ValueError(f"`ci` must satisfy 0 < ci < 1, got {ci!r}.")
    return val


def _validate_threshold(threshold: float | None) -> float | None:
    if threshold is None:
        return None
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(
            f"`threshold` must be a float in [0, 1] or None, got {type(threshold).__name__}."
        )
    val = float(threshold)
    if not (0.0 <= val <= 1.0) or math.isnan(val):
        raise ValueError(f"`threshold` must satisfy 0 <= threshold <= 1, got {threshold!r}.")
    return val


def _resolve_by(
    by: str | Sequence[str] | None,
    schema: pl.Schema,
    reserved: set[str],
) -> list[str]:
    if by is None:
        return []
    if isinstance(by, str):
        cols = [by]
    elif isinstance(by, Sequence):
        cols = list(by)
        if not all(isinstance(c, str) for c in cols):
            raise TypeError("All `by` column names must be strings.")
    else:
        raise TypeError(f"`by` must be a str, sequence of str, or None; got {type(by).__name__}.")

    if not cols:
        return []

    seen: set[str] = set()
    for c in cols:
        if c in seen:
            raise ValueError(f"Duplicate column {c!r} in `by`.")
        seen.add(c)
        if c not in schema:
            raise ValueError(
                f"Grouping column {c!r} not found. Available columns: {list(schema.keys())}"
            )
        if c in reserved:
            raise ValueError(
                f"Grouping column {c!r} conflicts with output metric column name {c!r}."
            )
    return cols


def _validate_required_columns(schema: pl.Schema, cols: Sequence[str], kind: str) -> None:
    missing = [c for c in cols if c not in schema]
    if missing:
        raise ValueError(
            f"Missing {kind} column(s): {missing}. Available columns: {list(schema.keys())}"
        )


def _is_numeric_or_null(dtype: pl.DataType) -> bool:
    return dtype == pl.Null or dtype.is_numeric()


def _prepare_scored_frame(
    lf: pl.LazyFrame,
    schema: pl.Schema,
    *,
    prob_cols: list[str],
    weight: str | None = None,
    by_cols: Sequence[str] = (),
    outcome: str | None = None,
) -> pl.DataFrame:
    """Project, validate, filter unscored/null rows, and normalize probability vectors."""
    _validate_required_columns(schema, prob_cols, "probability")
    for c in prob_cols:
        if not _is_numeric_or_null(schema[c]):
            raise TypeError(f"Probability column {c!r} must be numeric, got {schema[c]}.")

    needed: list[str] = [*by_cols, *prob_cols]
    if weight is not None:
        _validate_required_columns(schema, [weight], "weight")
        if not _is_numeric_or_null(schema[weight]):
            raise TypeError(f"Weight column {weight!r} must be numeric, got {schema[weight]}.")
        if weight not in needed:
            needed.append(weight)

    if outcome is not None:
        _validate_required_columns(schema, [outcome], "outcome")
        o_dt = schema[outcome]
        if not (_is_numeric_or_null(o_dt) or o_dt == pl.Boolean):
            raise TypeError(
                f"Outcome column {outcome!r} must be numeric or boolean, got {o_dt}."
            )
        if outcome not in needed:
            needed.append(outcome)

    cast_exprs: list[pl.Expr] = [
        pl.col(c).cast(pl.Float64).fill_nan(None).alias(c) for c in prob_cols
    ]
    valid_cond = pl.all_horizontal([pl.col(c).is_not_null() for c in prob_cols])

    if weight is not None:
        w_alias = "__audit_w__"
        cast_exprs.append(pl.col(weight).cast(pl.Float64).fill_nan(None).alias(w_alias))
        valid_cond = valid_cond & pl.col(w_alias).is_not_null()
    else:
        cast_exprs.append(pl.lit(1.0, dtype=pl.Float64).alias("__audit_w__"))

    if outcome is not None:
        y_alias = "__audit_y__"
        cast_exprs.append(pl.col(outcome).cast(pl.Float64).fill_nan(None).alias(y_alias))
        valid_cond = valid_cond & pl.col(y_alias).is_not_null()

    valid_df = (
        lf.select(needed)
        .with_columns(cast_exprs)
        .filter(valid_cond)
        .collect()
    )

    if len(valid_df) == 0:
        return valid_df

    row_sum_expr = pl.sum_horizontal([pl.col(c) for c in prob_cols])
    min_prob_expr = pl.min_horizontal([pl.col(c) for c in prob_cols])
    max_prob_expr = pl.max_horizontal([pl.col(c) for c in prob_cols])

    checks = valid_df.select(
        min_p=min_prob_expr.min(),
        max_p=max_prob_expr.max(),
        min_sum=row_sum_expr.min(),
        max_sum_err=(row_sum_expr - 1.0).abs().max(),
        min_w=pl.col("__audit_w__").min(),
    ).row(0, named=True)

    if checks["min_p"] < -_BOUND_TOL or checks["max_p"] > 1.0 + _BOUND_TOL:
        raise ValueError(
            "Probability columns must lie within [0, 1] "
            f"(observed range [{checks['min_p']}, {checks['max_p']}])."
        )
    if checks["min_sum"] <= 0.0 or checks["max_sum_err"] > _SUM_TOL:
        raise ValueError(
            "Probability columns must sum to ~1.0 per scored row "
            f"(observed min sum={checks['min_sum']}, max |sum - 1|={checks['max_sum_err']})."
        )
    if checks["min_w"] < 0.0:
        raise ValueError(f"Weight column must be non-negative (observed min={checks['min_w']}).")

    # Clamp tiny FP32 negative jitter and renormalize each row to sum to 1.0.
    clamped = [pl.col(c).clip(0.0, 1.0).alias(c) for c in prob_cols]
    valid_df = valid_df.with_columns(clamped).with_columns(
        pl.sum_horizontal([pl.col(c) for c in prob_cols]).alias("__audit_row_sum__")
    )
    return valid_df.with_columns(
        [(pl.col(c) / pl.col("__audit_row_sum__")).alias(c) for c in prob_cols]
    ).drop("__audit_row_sum__")


def _argmax_and_max_exprs(prob_cols: list[str]) -> tuple[pl.Expr, pl.Expr]:
    max_p = pl.max_horizontal([pl.col(c) for c in prob_cols])
    argmax_expr: pl.Expr | None = None
    for idx, col in enumerate(prob_cols):
        cond = pl.col(col) == max_p
        if argmax_expr is None:
            argmax_expr = pl.when(cond).then(pl.lit(idx))
        else:
            argmax_expr = argmax_expr.when(cond).then(pl.lit(idx))
    assert argmax_expr is not None
    return max_p, argmax_expr.otherwise(pl.lit(0)).cast(pl.Int8)


def _aggregate_strata(df: pl.DataFrame, by_cols: list[str], exprs: list[pl.Expr]) -> pl.DataFrame:
    if by_cols:
        return df.group_by(by_cols, maintain_order=True).agg(exprs)
    return df.select(exprs)


def _join_strata_back(
    df: pl.DataFrame, agg: pl.DataFrame, by_cols: list[str]
) -> pl.DataFrame:
    if by_cols:
        return df.join(agg, on=by_cols, how="left", nulls_equal=True)
    return df.with_columns([pl.lit(agg[c][0]).alias(c) for c in agg.columns])


def _finalize_group_frame(
    rows: list[dict[str, Any]],
    out_schema: dict[str, pl.DataType],
    by_cols: list[str],
    labels: tuple[str, ...],
    *,
    was_pandas: bool,
) -> pl.DataFrame | Any:
    out = pl.DataFrame(rows, schema=out_schema)
    if by_cols:
        group_order = {lbl: i for i, lbl in enumerate(labels)}
        out = (
            out.with_columns(
                pl.col("group")
                .replace_strict(group_order, return_dtype=pl.Int8)
                .alias("__g_ord__")
            )
            .sort([*by_cols, "__g_ord__"], nulls_last=True)
            .drop("__g_ord__")
        )
    return _format_return(out, was_pandas=was_pandas)


def _empty_calibration_result(
    task_norm: str, labels: tuple[str, ...], n_eval: int
) -> dict[str, Any]:
    return {
        "task": task_norm,
        "n": n_eval,
        "accuracy": None,
        "macro_f1": None,
        "log_loss": None,
        "brier_score": None,
        "weighted_share_mae": None,
        "argmax_share_mae": None,
        "per_class": {
            lbl: {
                "true_share": None,
                "weighted_share": None,
                "argmax_share": None,
                "share_diff_weighted": None,
                "share_diff_argmax": None,
                "f1": None,
            }
            for lbl in labels
        },
    }


# ---------------------------------------------------------------------------
# 1. estimate_group_shares
# ---------------------------------------------------------------------------


def estimate_group_shares(
    data: pl.DataFrame | pl.LazyFrame | Any,
    *,
    task: str = "race",
    prefix: str = "",
    weight: str | None = None,
    by: str | Sequence[str] | None = None,
    threshold: float | None = None,
    ci: float = 0.95,
) -> pl.DataFrame | Any:
    """Estimate demographic group shares using CFPB probability weighting vs argmax/thresholding.

    Args:
        data: Polars `DataFrame`/`LazyFrame` or Pandas `DataFrame` containing calibrated
            probability columns (``prob_white``..``prob_other`` or ``prob_female``, ``prob_male``).
        task: ``"race"`` (default) or ``"gender"``.
        prefix: Optional prefix on probability columns (e.g. ``"pred_"``).
        weight: Optional non-negative sample weight column name.
        by: Optional stratification column name or sequence of column names.
        threshold: Confidence threshold for ``threshold_share`` and ``threshold_coverage``.
            Defaults to ``0.80`` when ``None``.
        ci: Confidence level in ``(0, 1)`` for Wald confidence intervals (default ``0.95``).

    Returns:
        Summary Polars `DataFrame` (or Pandas `DataFrame` when input is Pandas) with one
        row per ``(*by, group)``.
    """
    _, labels = _resolve_task(task)
    prob_cols = _prob_columns(labels, prefix)
    ci_level = _validate_ci(ci)
    thr_val = _validate_threshold(threshold)
    eff_thr = _DEFAULT_CONFIDENCE_THRESHOLD if thr_val is None else thr_val
    z_crit = _norm_ppf(0.5 + 0.5 * ci_level)

    lf, was_pandas = _to_lazy_frame(data)
    schema = lf.collect_schema()
    by_cols = _resolve_by(by, schema, _SHARES_RESERVED)

    valid_df = _prepare_scored_frame(
        lf, schema, prob_cols=prob_cols, weight=weight, by_cols=by_cols
    )

    if len(valid_df) == 0:
        empty_schema: dict[str, pl.DataType] = {c: schema[c] for c in by_cols}
        empty_schema.update(
            {
                "group": pl.String,
                "n": pl.Int64,
                "weighted_share": pl.Float64,
                "se": pl.Float64,
                "ci_low": pl.Float64,
                "ci_high": pl.Float64,
                "argmax_share": pl.Float64,
                "threshold_share": pl.Float64,
                "threshold_coverage": pl.Float64,
                "sum_prob": pl.Float64,
                "effective_n": pl.Float64,
                "mean_max_prob": pl.Float64,
            }
        )
        return _format_return(pl.DataFrame(schema=empty_schema), was_pandas=was_pandas)

    max_p_expr, argmax_expr = _argmax_and_max_exprs(prob_cols)
    valid_df = valid_df.with_columns(
        max_p_expr.alias("__audit_max_p__"),
        argmax_expr.alias("__audit_argmax__"),
    ).with_columns(
        (pl.col("__audit_max_p__") >= eff_thr).cast(pl.Float64).alias("__audit_thr__")
    )

    w_col = pl.col("__audit_w__")
    pass1_exprs: list[pl.Expr] = [
        pl.len().cast(pl.Int64).alias("__n__"),
        w_col.sum().alias("__W__"),
        (w_col * pl.col("__audit_thr__")).sum().alias("__W_thr__"),
        (w_col * pl.col("__audit_max_p__")).sum().alias("__sum_w_maxp__"),
    ]
    for idx, p_col in enumerate(prob_cols):
        wp = w_col * pl.col(p_col)
        is_argmax = (pl.col("__audit_argmax__") == idx).cast(pl.Float64)
        pass1_exprs.extend(
            [
                wp.sum().alias(f"__sum_wp_{idx}__"),
                wp.pow(2).sum().alias(f"__sum_wp2_{idx}__"),
                (w_col * is_argmax).sum().alias(f"__sum_w_argmax_{idx}__"),
                (w_col * pl.col("__audit_thr__") * is_argmax)
                .sum()
                .alias(f"__sum_w_thr_argmax_{idx}__"),
            ]
        )

    agg1 = _aggregate_strata(valid_df, by_cols, pass1_exprs)

    share_exprs = [
        pl.when(pl.col("__W__") > 0.0)
        .then(pl.col(f"__sum_wp_{idx}__") / pl.col("__W__"))
        .otherwise(None)
        .alias(f"__share_{idx}__")
        for idx in range(len(labels))
    ]
    agg1 = agg1.with_columns(share_exprs)

    # Pass 2: compute sum(w^2 * (p_r - weighted_share_r)^2) without cancellation.
    share_join_cols = [*by_cols, *[f"__share_{idx}__" for idx in range(len(labels))]]
    df_with_shares = _join_strata_back(valid_df, agg1.select(share_join_cols), by_cols)
    var_exprs = [
        (w_col * (pl.col(prob_cols[idx]) - pl.col(f"__share_{idx}__")))
        .pow(2)
        .sum()
        .alias(f"__var_num_{idx}__")
        for idx in range(len(labels))
    ]
    agg2 = _aggregate_strata(df_with_shares, by_cols, var_exprs)
    agg = agg1.join(agg2, on=by_cols, how="left", nulls_equal=True) if by_cols else pl.concat([agg1, agg2], how="horizontal")

    rows: list[dict[str, Any]] = []
    for rec in agg.iter_rows(named=True):
        base_by = {c: rec[c] for c in by_cols}
        n_obs = int(rec["__n__"])
        total_w = float(rec["__W__"])
        thr_w = float(rec["__W_thr__"])
        has_w = total_w > 0.0
        thr_cov = (thr_w / total_w) if has_w else None
        mean_max_p = (float(rec["__sum_w_maxp__"]) / total_w) if has_w else None

        for idx, label in enumerate(labels):
            sum_wp = float(rec[f"__sum_wp_{idx}__"])
            sum_wp2 = float(rec[f"__sum_wp2_{idx}__"])
            eff_n = (sum_wp * sum_wp / sum_wp2) if sum_wp2 > 0.0 else 0.0

            if has_w:
                w_share = float(rec[f"__share_{idx}__"])
                var_num = max(0.0, float(rec[f"__var_num_{idx}__"]))
                se = math.sqrt(var_num) / total_w
                ci_low = max(0.0, w_share - z_crit * se)
                ci_high = min(1.0, w_share + z_crit * se)
                amax_share = float(rec[f"__sum_w_argmax_{idx}__"]) / total_w
                thr_share = (
                    float(rec[f"__sum_w_thr_argmax_{idx}__"]) / thr_w if thr_w > 0.0 else None
                )
            else:
                w_share = None
                se = None
                ci_low = None
                ci_high = None
                amax_share = None
                thr_share = None

            row = dict(base_by)
            row.update(
                {
                    "group": label,
                    "n": n_obs,
                    "weighted_share": w_share,
                    "se": se,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "argmax_share": amax_share,
                    "threshold_share": thr_share,
                    "threshold_coverage": thr_cov,
                    "sum_prob": sum_wp,
                    "effective_n": eff_n,
                    "mean_max_prob": mean_max_p,
                }
            )
            rows.append(row)

    out_schema: dict[str, pl.DataType] = {c: schema[c] for c in by_cols}
    out_schema.update(
        {
            "group": pl.String,
            "n": pl.Int64,
            "weighted_share": pl.Float64,
            "se": pl.Float64,
            "ci_low": pl.Float64,
            "ci_high": pl.Float64,
            "argmax_share": pl.Float64,
            "threshold_share": pl.Float64,
            "threshold_coverage": pl.Float64,
            "sum_prob": pl.Float64,
            "effective_n": pl.Float64,
            "mean_max_prob": pl.Float64,
        }
    )
    return _finalize_group_frame(
        rows, out_schema, by_cols, labels, was_pandas=was_pandas
    )


# ---------------------------------------------------------------------------
# 2. estimate_disparity
# ---------------------------------------------------------------------------


def estimate_disparity(
    data: pl.DataFrame | pl.LazyFrame | Any,
    outcome: str,
    *,
    task: str = "race",
    reference: str | None = None,
    prefix: str = "",
    weight: str | None = None,
    by: str | Sequence[str] | None = None,
    threshold: float | None = None,
    ci: float = 0.95,
) -> pl.DataFrame | Any:
    """Estimate outcome disparities and Adverse Impact Ratios via the CFPB weighted estimator.

    Computes ``mu_r = sum(w_i * p_{i,r} * y_i) / sum(w_i * p_{i,r})``, robust sandwich /
    delta-method standard errors (incorporating joint covariance with ``reference``),
    difference from ``reference``, two-sided Wald z-test / p-value, and log-ratio
    Adverse Impact Ratio (AIR) with four-fifths rule flag (``air < 0.80``).

    Args:
        data: Polars `DataFrame`/`LazyFrame` or Pandas `DataFrame`.
        outcome: Binary (0/1 or bool) or continuous numeric outcome column name.
        task: ``"race"`` (default) or ``"gender"``.
        reference: Reference group label. Defaults to ``"white"`` for race and
            ``"male"`` for gender.
        prefix: Optional prefix on probability columns.
        weight: Optional non-negative sample weight column name.
        by: Optional stratification column name or sequence of column names.
        threshold: Optional confidence threshold (e.g. ``0.80``) to append
            ``threshold_mean`` and ``threshold_air`` sensitivity-check columns.
        ci: Confidence level in ``(0, 1)`` (default ``0.95``).

    Returns:
        Summary Polars `DataFrame` (or Pandas `DataFrame` when input is Pandas) with one
        row per ``(*by, group)``.
    """
    task_norm, labels = _resolve_task(task)
    prob_cols = _prob_columns(labels, prefix)
    ci_level = _validate_ci(ci)
    thr_val = _validate_threshold(threshold)
    z_crit = _norm_ppf(0.5 + 0.5 * ci_level)

    ref_label = _DEFAULT_REFERENCE[task_norm] if reference is None else reference.strip().lower()
    if ref_label not in labels:
        raise ValueError(
            f"Invalid reference group {reference!r} for task {task_norm!r}. "
            f"Choose from {labels}."
        )
    ref_idx = labels.index(ref_label)

    if not isinstance(outcome, str):
        raise TypeError(f"`outcome` must be a column name string, got {type(outcome).__name__}.")

    lf, was_pandas = _to_lazy_frame(data)
    schema = lf.collect_schema()
    by_cols = _resolve_by(by, schema, _DISPARITY_RESERVED)

    valid_df = _prepare_scored_frame(
        lf, schema, prob_cols=prob_cols, weight=weight, by_cols=by_cols, outcome=outcome
    )

    out_schema: dict[str, pl.DataType] = {c: schema[c] for c in by_cols}
    out_schema.update(
        {
            "group": pl.String,
            "reference": pl.String,
            "n": pl.Int64,
            "weighted_n": pl.Float64,
            "effective_n": pl.Float64,
            "mean": pl.Float64,
            "se": pl.Float64,
            "mean_ci_low": pl.Float64,
            "mean_ci_high": pl.Float64,
            "diff": pl.Float64,
            "diff_se": pl.Float64,
            "diff_ci_low": pl.Float64,
            "diff_ci_high": pl.Float64,
            "z_stat": pl.Float64,
            "p_value": pl.Float64,
            "air": pl.Float64,
            "air_ci_low": pl.Float64,
            "air_ci_high": pl.Float64,
            "below_four_fifths": pl.Boolean,
        }
    )
    if thr_val is not None:
        out_schema["threshold_mean"] = pl.Float64
        out_schema["threshold_air"] = pl.Float64

    if len(valid_df) == 0:
        return _format_return(pl.DataFrame(schema=out_schema), was_pandas=was_pandas)

    if thr_val is not None:
        max_p_expr, argmax_expr = _argmax_and_max_exprs(prob_cols)
        valid_df = valid_df.with_columns(
            max_p_expr.alias("__audit_max_p__"),
            argmax_expr.alias("__audit_argmax__"),
        ).with_columns(
            (pl.col("__audit_max_p__") >= thr_val).cast(pl.Float64).alias("__audit_thr__")
        )

    w_col = pl.col("__audit_w__")
    y_col = pl.col("__audit_y__")

    pass1_exprs: list[pl.Expr] = [pl.len().cast(pl.Int64).alias("__n__")]
    for idx, p_col in enumerate(prob_cols):
        wp = w_col * pl.col(p_col)
        pass1_exprs.extend(
            [
                wp.sum().alias(f"__W_{idx}__"),
                wp.pow(2).sum().alias(f"__W2_{idx}__"),
                (wp * y_col).sum().alias(f"__WY_{idx}__"),
            ]
        )
        if thr_val is not None:
            is_thr_grp = pl.col("__audit_thr__") * (pl.col("__audit_argmax__") == idx).cast(
                pl.Float64
            )
            wt = w_col * is_thr_grp
            pass1_exprs.extend(
                [
                    wt.sum().alias(f"__WT_{idx}__"),
                    (wt * y_col).sum().alias(f"__WTY_{idx}__"),
                ]
            )

    agg1 = _aggregate_strata(valid_df, by_cols, pass1_exprs)

    mean_exprs: list[pl.Expr] = []
    for idx in range(len(labels)):
        mean_exprs.append(
            pl.when(pl.col(f"__W_{idx}__") > 0.0)
            .then(pl.col(f"__WY_{idx}__") / pl.col(f"__W_{idx}__"))
            .otherwise(None)
            .alias(f"__mu_{idx}__")
        )
        if thr_val is not None:
            mean_exprs.append(
                pl.when(pl.col(f"__WT_{idx}__") > 0.0)
                .then(pl.col(f"__WTY_{idx}__") / pl.col(f"__WT_{idx}__"))
                .otherwise(None)
                .alias(f"__tmu_{idx}__")
            )
    agg1 = agg1.with_columns(mean_exprs)

    # Pass 2: joint influence-function sandwich variances and covariances.
    join_cols = [
        *by_cols,
        *[f"__W_{idx}__" for idx in range(len(labels))],
        *[f"__mu_{idx}__" for idx in range(len(labels))],
    ]
    df_if = _join_strata_back(valid_df, agg1.select(join_cols), by_cols)

    if_exprs: list[pl.Expr] = []
    for idx, p_col in enumerate(prob_cols):
        w_r = pl.col(f"__W_{idx}__")
        mu_r = pl.col(f"__mu_{idx}__")
        if_exprs.append(
            pl.when(w_r > 0.0)
            .then(w_col * pl.col(p_col) * (y_col - mu_r) / w_r)
            .otherwise(0.0)
            .alias(f"__IF_{idx}__")
        )
    df_if = df_if.with_columns(if_exprs)

    if_ref = pl.col(f"__IF_{ref_idx}__")
    mu_ref_col = pl.col(f"__mu_{ref_idx}__")
    mu_ref_safe = pl.when(mu_ref_col > 0.0).then(mu_ref_col).otherwise(1.0)
    var_exprs: list[pl.Expr] = []
    for idx in range(len(labels)):
        if_r = pl.col(f"__IF_{idx}__")
        mu_r = pl.col(f"__mu_{idx}__")
        mu_r_safe = pl.when(mu_r > 0.0).then(mu_r).otherwise(1.0)
        var_exprs.extend(
            [
                if_r.pow(2).sum().alias(f"__var_mu_{idx}__"),
                (if_r - if_ref).pow(2).sum().alias(f"__var_diff_{idx}__"),
                pl.when((mu_r > 0.0) & (mu_ref_col > 0.0))
                .then((if_r / mu_r_safe - if_ref / mu_ref_safe).pow(2))
                .otherwise(0.0)
                .sum()
                .alias(f"__var_log_air_{idx}__"),
            ]
        )

    agg2 = _aggregate_strata(df_if, by_cols, var_exprs)
    agg = (
        agg1.join(agg2, on=by_cols, how="left", nulls_equal=True)
        if by_cols
        else pl.concat([agg1, agg2], how="horizontal")
    )

    rows: list[dict[str, Any]] = []
    for rec in agg.iter_rows(named=True):
        base_by = {c: rec[c] for c in by_cols}
        n_obs = int(rec["__n__"])
        mu_ref = rec[f"__mu_{ref_idx}__"]
        tmu_ref = rec[f"__tmu_{ref_idx}__"] if thr_val is not None else None

        for idx, label in enumerate(labels):
            w_r = float(rec[f"__W_{idx}__"])
            w2_r = float(rec[f"__W2_{idx}__"])
            eff_n = (w_r * w_r / w2_r) if w2_r > 0.0 else 0.0
            mu_r = rec[f"__mu_{idx}__"]

            if mu_r is not None and w_r > 0.0:
                mu_val = float(mu_r)
                se_val = math.sqrt(max(0.0, float(rec[f"__var_mu_{idx}__"])))
                mu_ci_low = mu_val - z_crit * se_val
                mu_ci_high = mu_val + z_crit * se_val
            else:
                mu_val = None
                se_val = None
                mu_ci_low = None
                mu_ci_high = None

            if idx == ref_idx and mu_val is not None:
                diff = 0.0
                diff_se = 0.0
                diff_ci_low = 0.0
                diff_ci_high = 0.0
                z_stat = 0.0
                p_value = 1.0
                air = 1.0 if mu_val != 0.0 else None
                if mu_val > 0.0:
                    air_ci_low = 1.0
                    air_ci_high = 1.0
                else:
                    air_ci_low = None
                    air_ci_high = None
                below_ff = False if air is not None else None
            elif mu_val is not None and mu_ref is not None:
                mu_ref_val = float(mu_ref)
                diff = mu_val - mu_ref_val
                diff_se = math.sqrt(max(0.0, float(rec[f"__var_diff_{idx}__"])))
                diff_ci_low = diff - z_crit * diff_se
                diff_ci_high = diff + z_crit * diff_se
                if diff_se > 0.0:
                    z_stat = diff / diff_se
                    p_value = _two_sided_p_value(z_stat)
                elif diff == 0.0:
                    z_stat = 0.0
                    p_value = 1.0
                else:
                    z_stat = None
                    p_value = None

                if mu_ref_val != 0.0:
                    air = mu_val / mu_ref_val
                    below_ff = air < 0.80
                    if mu_val > 0.0 and mu_ref_val > 0.0:
                        log_air_se = math.sqrt(max(0.0, float(rec[f"__var_log_air_{idx}__"])))
                        air_ci_low = air * math.exp(-z_crit * log_air_se)
                        air_ci_high = air * math.exp(z_crit * log_air_se)
                    else:
                        air_ci_low = None
                        air_ci_high = None
                else:
                    air = None
                    air_ci_low = None
                    air_ci_high = None
                    below_ff = None
            else:
                diff = None
                diff_se = None
                diff_ci_low = None
                diff_ci_high = None
                z_stat = None
                p_value = None
                air = None
                air_ci_low = None
                air_ci_high = None
                below_ff = None

            row = dict(base_by)
            row.update(
                {
                    "group": label,
                    "reference": ref_label,
                    "n": n_obs,
                    "weighted_n": w_r,
                    "effective_n": eff_n,
                    "mean": mu_val,
                    "se": se_val,
                    "mean_ci_low": mu_ci_low,
                    "mean_ci_high": mu_ci_high,
                    "diff": diff,
                    "diff_se": diff_se,
                    "diff_ci_low": diff_ci_low,
                    "diff_ci_high": diff_ci_high,
                    "z_stat": z_stat,
                    "p_value": p_value,
                    "air": air,
                    "air_ci_low": air_ci_low,
                    "air_ci_high": air_ci_high,
                    "below_four_fifths": below_ff,
                }
            )
            if thr_val is not None:
                tmu_r = rec[f"__tmu_{idx}__"]
                tmu_val = float(tmu_r) if tmu_r is not None else None
                if idx == ref_idx and tmu_val is not None:
                    tair = 1.0 if tmu_val != 0.0 else None
                elif tmu_val is not None and tmu_ref is not None and float(tmu_ref) != 0.0:
                    tair = tmu_val / float(tmu_ref)
                else:
                    tair = None
                row["threshold_mean"] = tmu_val
                row["threshold_air"] = tair

            rows.append(row)

    return _finalize_group_frame(
        rows, out_schema, by_cols, labels, was_pandas=was_pandas
    )


# ---------------------------------------------------------------------------
# 3. proxy_diagnostics
# ---------------------------------------------------------------------------


def proxy_diagnostics(
    data: pl.DataFrame | pl.LazyFrame | Any,
    *,
    task: str = "race",
    prefix: str = "",
    weight: str | None = None,
) -> dict[str, Any]:
    """Summarize proxy coverage, confidence, normalized Shannon entropy, and ``geo_level``.

    Args:
        data: Polars `DataFrame`/`LazyFrame` or Pandas `DataFrame`.
        task: ``"race"`` (default) or ``"gender"``.
        prefix: Optional prefix on probability (and ``geo_level``) columns.
        weight: Optional non-negative sample weight column name.

    Returns:
        Dictionary containing ``task``, ``row_count``, ``scored_count``,
        ``unscored_count``, ``scored_rate``, ``mean_max_prob``,
        ``mean_normalized_entropy``, ``share_ge_80``, and (when a ``geo_level``
        column is present) ``geo_level``.
    """
    task_norm, labels = _resolve_task(task)
    prob_cols = _prob_columns(labels, prefix)
    lf, _ = _to_lazy_frame(data)
    schema = lf.collect_schema()

    prefixed_geo = f"{prefix}geo_level" if prefix else "geo_level"
    geo_col: str | None
    if prefixed_geo in schema:
        geo_col = prefixed_geo
    elif "geo_level" in schema:
        geo_col = "geo_level"
    else:
        geo_col = None

    row_count = int(lf.select(pl.len()).collect().item())
    valid_df = _prepare_scored_frame(lf, schema, prob_cols=prob_cols, weight=weight)
    scored_count = int(len(valid_df))
    unscored_count = row_count - scored_count
    scored_rate = (scored_count / row_count) if row_count > 0 else 0.0

    mean_max_prob: float | None = None
    mean_entropy: float | None = None
    share_ge_80: float | None = None

    if scored_count > 0:
        log_k = math.log(len(labels))
        max_p_expr = pl.max_horizontal([pl.col(c) for c in prob_cols])
        entropy_terms = []
        for c in prob_cols:
            p_safe = pl.when(pl.col(c) > 0.0).then(pl.col(c)).otherwise(1.0)
            entropy_terms.append(p_safe * p_safe.log())
        norm_entropy_expr = (-pl.sum_horizontal(entropy_terms) / log_k).clip(0.0, 1.0)

        w_col = pl.col("__audit_w__")
        stats = (
            valid_df.select(
                w_sum=w_col.sum(),
                w_max_p=(w_col * max_p_expr).sum(),
                w_ent=(w_col * norm_entropy_expr).sum(),
                w_ge80=(w_col * (max_p_expr >= _DEFAULT_CONFIDENCE_THRESHOLD).cast(pl.Float64)).sum(),
            )
            .row(0, named=True)
        )
        w_sum = float(stats["w_sum"])
        if w_sum > 0.0:
            mean_max_prob = float(stats["w_max_p"]) / w_sum
            mean_entropy = float(stats["w_ent"]) / w_sum
            share_ge_80 = float(stats["w_ge80"]) / w_sum

    result: dict[str, Any] = {
        "task": task_norm,
        "row_count": row_count,
        "scored_count": scored_count,
        "unscored_count": unscored_count,
        "scored_rate": scored_rate,
        "mean_max_prob": mean_max_prob,
        "mean_normalized_entropy": mean_entropy,
        "share_ge_80": share_ge_80,
    }

    if geo_col is not None:
        if weight is not None:
            _validate_required_columns(schema, [weight], "weight")
            geo_df = (
                lf.select(
                    pl.col(geo_col).cast(pl.String).alias("__geo__"),
                    pl.col(weight).cast(pl.Float64).fill_nan(None).alias("__w__"),
                )
                .filter(pl.col("__w__").is_not_null())
                .collect()
            )
            if len(geo_df) > 0 and float(geo_df["__w__"].min()) < 0.0:  # type: ignore[arg-type]
                raise ValueError("Weight column must be non-negative.")
            geo_agg = geo_df.group_by("__geo__").agg(
                count=pl.len().cast(pl.Int64),
                w_sum=pl.col("__w__").sum(),
            )
            total_geo_w = float(geo_agg["w_sum"].sum()) if len(geo_agg) > 0 else 0.0
        else:
            geo_agg = (
                lf.select(pl.col(geo_col).cast(pl.String).alias("__geo__"))
                .group_by("__geo__")
                .agg(
                    count=pl.len().cast(pl.Int64),
                    w_sum=pl.len().cast(pl.Float64),
                )
                .collect()
            )
            total_geo_w = float(row_count)

        canonical_order = {"zip": 0, "county": 1, "state": 2, "none": 3}
        raw_geo: dict[str, dict[str, int | float]] = {}
        for rec in geo_agg.iter_rows(named=True):
            key = "null" if rec["__geo__"] is None else str(rec["__geo__"])
            cnt = int(rec["count"])
            w_val = float(rec["w_sum"])
            share_val = (w_val / total_geo_w) if total_geo_w > 0.0 else 0.0
            raw_geo[key] = {"count": cnt, "share": share_val}

        ordered_keys = sorted(
            raw_geo.keys(),
            key=lambda k: (canonical_order.get(k, 99), k),
        )
        result["geo_level"] = {k: raw_geo[k] for k in ordered_keys}

    return result


# ---------------------------------------------------------------------------
# 4. calibration_summary
# ---------------------------------------------------------------------------


def calibration_summary(
    data: pl.DataFrame | pl.LazyFrame | Any,
    true_col: str,
    *,
    task: str = "race",
    prefix: str = "",
    weight: str | None = None,
) -> dict[str, Any]:
    """Evaluate classification accuracy, calibration, and share-estimation error against truth.

    Args:
        data: Polars `DataFrame`/`LazyFrame` or Pandas `DataFrame`.
        true_col: Ground-truth demographic column name (string labels such as
            ``"white"``/``"black"``/... or integer class indices ``0..K-1``).
        task: ``"race"`` (default) or ``"gender"``.
        prefix: Optional prefix on probability columns.
        weight: Optional non-negative sample weight column name.

    Returns:
        Dictionary with ``task``, ``n``, ``accuracy``, ``macro_f1``, ``log_loss``,
        ``brier_score``, ``weighted_share_mae``, ``argmax_share_mae``, and
        ``per_class`` true vs weighted-predicted and argmax shares.
    """
    task_norm, labels = _resolve_task(task)
    prob_cols = _prob_columns(labels, prefix)
    k = len(labels)

    if not isinstance(true_col, str):
        raise TypeError(f"`true_col` must be a column name string, got {type(true_col).__name__}.")

    lf, _ = _to_lazy_frame(data)
    schema = lf.collect_schema()
    _validate_required_columns(schema, [true_col], "ground-truth")

    t_dtype = schema[true_col]
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}

    # Validate & map true_col to integer class index [0..K-1] before scoring.
    if t_dtype == pl.Null:
        mapped_lf = lf.with_columns(pl.lit(None, dtype=pl.Int8).alias("__audit_true_idx__"))
    elif t_dtype.is_integer():
        bounds = (
            lf.select(
                min_y=pl.col(true_col).min(),
                max_y=pl.col(true_col).max(),
            )
            .collect()
            .row(0, named=True)
        )
        if bounds["min_y"] is not None and (bounds["min_y"] < 0 or bounds["max_y"] >= k):
            raise ValueError(
                f"Integer labels in {true_col!r} must lie in [0, {k - 1}] for task {task_norm!r}; "
                f"observed [{bounds['min_y']}, {bounds['max_y']}]."
            )
        mapped_lf = lf.with_columns(pl.col(true_col).cast(pl.Int8).alias("__audit_true_idx__"))
    elif t_dtype == pl.String or t_dtype == pl.Categorical or t_dtype == pl.Enum:
        norm_str = pl.col(true_col).cast(pl.String).str.strip_chars().str.to_lowercase()
        distinct_vals = (
            lf.select(norm_str.alias("__lbl__"))
            .filter(pl.col("__lbl__").is_not_null())
            .unique()
            .collect()["__lbl__"]
            .to_list()
        )
        unknown = [v for v in distinct_vals if v not in label_to_idx]
        if unknown:
            raise ValueError(
                f"Unknown label(s) {unknown} in {true_col!r} for task {task_norm!r}. "
                f"Expected values from {labels}."
            )
        mapped_lf = lf.with_columns(
            norm_str.replace_strict(label_to_idx, default=None, return_dtype=pl.Int8).alias(
                "__audit_true_idx__"
            )
        )
    else:
        raise TypeError(
            f"Ground-truth column {true_col!r} must be string/categorical or integer indices, "
            f"got {t_dtype}."
        )

    mapped_lf = mapped_lf.filter(pl.col("__audit_true_idx__").is_not_null())
    mapped_schema = mapped_lf.collect_schema()
    valid_df = _prepare_scored_frame(
        mapped_lf,
        mapped_schema,
        prob_cols=prob_cols,
        weight=weight,
        by_cols=["__audit_true_idx__"],
    )

    n_eval = int(len(valid_df))
    if n_eval == 0:
        return _empty_calibration_result(task_norm, labels, 0)

    _, argmax_expr = _argmax_and_max_exprs(prob_cols)
    valid_df = valid_df.with_columns(argmax_expr.alias("__audit_argmax__"))

    w_col = pl.col("__audit_w__")
    y_col = pl.col("__audit_true_idx__")
    pred_col = pl.col("__audit_argmax__")

    # Row-wise true-class probability for log-loss & per-row Brier score.
    true_prob_expr: pl.Expr | None = None
    brier_terms: list[pl.Expr] = []
    for idx, p_col in enumerate(prob_cols):
        is_true = (y_col == idx).cast(pl.Float64)
        brier_terms.append((pl.col(p_col) - is_true).pow(2))
        if true_prob_expr is None:
            true_prob_expr = pl.when(y_col == idx).then(pl.col(p_col))
        else:
            true_prob_expr = true_prob_expr.when(y_col == idx).then(pl.col(p_col))
    assert true_prob_expr is not None
    true_prob_clipped = true_prob_expr.otherwise(0.0).clip(_LOG_EPS, 1.0)

    agg_exprs: list[pl.Expr] = [
        w_col.sum().alias("__W__"),
        (w_col * (pred_col == y_col).cast(pl.Float64)).sum().alias("__w_correct__"),
        (-w_col * true_prob_clipped.log()).sum().alias("__w_nll__"),
        (w_col * pl.sum_horizontal(brier_terms)).sum().alias("__w_brier__"),
    ]
    for idx, p_col in enumerate(prob_cols):
        is_t = (y_col == idx).cast(pl.Float64)
        is_p = (pred_col == idx).cast(pl.Float64)
        agg_exprs.extend(
            [
                (w_col * is_t).sum().alias(f"__w_true_{idx}__"),
                (w_col * pl.col(p_col)).sum().alias(f"__w_prob_{idx}__"),
                (w_col * is_p).sum().alias(f"__w_pred_{idx}__"),
                (w_col * is_t * is_p).sum().alias(f"__tp_{idx}__"),
                (w_col * (1.0 - is_t) * is_p).sum().alias(f"__fp_{idx}__"),
                (w_col * is_t * (1.0 - is_p)).sum().alias(f"__fn_{idx}__"),
            ]
        )

    rec = valid_df.select(agg_exprs).row(0, named=True)
    total_w = float(rec["__W__"])
    if total_w <= 0.0:
        return _empty_calibration_result(task_norm, labels, n_eval)

    accuracy = float(rec["__w_correct__"]) / total_w
    log_loss = float(rec["__w_nll__"]) / total_w
    brier_score = float(rec["__w_brier__"]) / total_w

    f1s: list[float] = []
    w_diffs: list[float] = []
    a_diffs: list[float] = []
    per_class: dict[str, dict[str, float]] = {}

    for idx, lbl in enumerate(labels):
        tp = float(rec[f"__tp_{idx}__"])
        fp = float(rec[f"__fp_{idx}__"])
        fn = float(rec[f"__fn_{idx}__"])
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0.0 else 0.0
        f1s.append(f1)

        true_share = float(rec[f"__w_true_{idx}__"]) / total_w
        weighted_share = float(rec[f"__w_prob_{idx}__"]) / total_w
        argmax_share = float(rec[f"__w_pred_{idx}__"]) / total_w
        diff_w = weighted_share - true_share
        diff_a = argmax_share - true_share
        w_diffs.append(abs(diff_w))
        a_diffs.append(abs(diff_a))

        per_class[lbl] = {
            "true_share": true_share,
            "weighted_share": weighted_share,
            "argmax_share": argmax_share,
            "share_diff_weighted": diff_w,
            "share_diff_argmax": diff_a,
            "f1": f1,
        }

    return {
        "task": task_norm,
        "n": n_eval,
        "accuracy": accuracy,
        "macro_f1": sum(f1s) / k,
        "log_loss": log_loss,
        "brier_score": brier_score,
        "weighted_share_mae": sum(w_diffs) / k,
        "argmax_share_mae": sum(a_diffs) / k,
        "per_class": per_class,
    }
