"""Unit and Monte Carlo tests for `name2demo.audit` (CFPB / ECOA / BISG-BIFSG toolkit)."""

from __future__ import annotations

import math
import random

import pandas as pd
import polars as pl
import pytest

from name2demo.audit import (
    calibration_summary,
    estimate_disparity,
    estimate_group_shares,
    proxy_diagnostics,
)

RACE_LABELS = ("white", "black", "hispanic", "api", "other")


def _row_by_group(df: pl.DataFrame | pd.DataFrame, group: str) -> dict:
    if isinstance(df, pd.DataFrame):
        sub = df[df["group"] == group]
        assert len(sub) == 1
        return sub.iloc[0].to_dict()
    sub = df.filter(pl.col("group") == group)
    assert len(sub) == 1
    return sub.row(0, named=True)


def test_group_shares_analytical_and_argmax_bias() -> None:
    # Two rows at 0.60 female and two rows at 0.55 female:
    # True weighted share = 0.575 female / 0.425 male, while argmax = 1.0 female / 0.0 male!
    df = pl.DataFrame(
        {
            "prob_female": [0.60, 0.60, 0.55, 0.55],
            "prob_male": [0.40, 0.40, 0.45, 0.45],
        }
    )
    res = estimate_group_shares(df, task="gender")
    assert res.columns == [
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
    ]
    assert res["group"].to_list() == ["female", "male"]

    fem = _row_by_group(res, "female")
    male = _row_by_group(res, "male")

    assert fem["n"] == 4
    assert fem["weighted_share"] == pytest.approx(0.575)
    assert male["weighted_share"] == pytest.approx(0.425)
    assert fem["sum_prob"] == pytest.approx(2.30)
    assert male["sum_prob"] == pytest.approx(1.70)

    # Analytic SE: sqrt(4 * 0.025^2) / 4 = 0.05 / 4 = 0.0125
    expected_se = 0.0125
    assert fem["se"] == pytest.approx(expected_se)
    assert male["se"] == pytest.approx(expected_se)
    z95 = 1.959963984540054
    assert fem["ci_low"] == pytest.approx(0.575 - z95 * expected_se)
    assert fem["ci_high"] == pytest.approx(0.575 + z95 * expected_se)

    # Majority amplification under argmax
    assert fem["argmax_share"] == pytest.approx(1.0)
    assert male["argmax_share"] == pytest.approx(0.0)

    # Default threshold=0.80 retains 0 rows
    assert fem["threshold_coverage"] == pytest.approx(0.0)
    assert fem["threshold_share"] is None
    assert male["threshold_share"] is None

    # Kish effective_n: (sum p)^2 / sum(p^2)
    assert fem["effective_n"] == pytest.approx((2.30**2) / (2 * 0.36 + 2 * 0.3025))
    assert male["effective_n"] == pytest.approx((1.70**2) / (2 * 0.16 + 2 * 0.2025))
    assert fem["mean_max_prob"] == pytest.approx(0.575)

    # Custom threshold=0.58 keeps the two 0.60 rows (50% coverage)
    res_t = estimate_group_shares(df, task="gender", threshold=0.58)
    fem_t = _row_by_group(res_t, "female")
    assert fem_t["threshold_coverage"] == pytest.approx(0.5)
    assert fem_t["threshold_share"] == pytest.approx(1.0)


def test_monte_carlo_group_shares_unbiasedness_and_se_calibration() -> None:
    rng = random.Random(2026)
    # Realistic calibrated mixture of 4 covariate profiles where minority groups
    # have substantial latent presence despite non-dominant conditional probabilities.
    strata = [
        (0.45, [0.58, 0.30, 0.06, 0.04, 0.02]),
        (0.25, [0.46, 0.38, 0.09, 0.04, 0.03]),
        (0.20, [0.18, 0.12, 0.52, 0.13, 0.05]),
        (0.10, [0.22, 0.15, 0.15, 0.43, 0.05]),
    ]
    true_pop = [sum(w * p[c] for w, p in strata) for c in range(5)]

    def sample_cat(p_vec: list[float]) -> int:
        u = rng.random()
        acc = 0.0
        for idx, pv in enumerate(p_vec):
            acc += pv
            if u <= acc:
                return idx
        return len(p_vec) - 1

    n_trials = 200
    n_obs = 600
    latent_shares: list[list[float]] = [[] for _ in range(5)]
    est_shares: list[list[float]] = [[] for _ in range(5)]
    argmax_shares: list[list[float]] = [[] for _ in range(5)]
    thresh_shares: list[list[float]] = [[] for _ in range(5)]
    est_ses: list[list[float]] = [[] for _ in range(5)]
    covered = [0] * 5

    for _ in range(n_trials):
        probs_cols: list[list[float]] = [[] for _ in range(5)]
        latent_counts = [0] * 5
        for _i in range(n_obs):
            u = rng.random()
            if u < 0.45:
                p_vec = strata[0][1]
            elif u < 0.70:
                p_vec = strata[1][1]
            elif u < 0.90:
                p_vec = strata[2][1]
            else:
                p_vec = strata[3][1]
            r_true = sample_cat(p_vec)
            latent_counts[r_true] += 1
            for c in range(5):
                probs_cols[c].append(p_vec[c])

        df = pl.DataFrame(
            {f"prob_{lbl}": probs_cols[c] for c, lbl in enumerate(RACE_LABELS)}
        )
        res = estimate_group_shares(df, task="race", threshold=0.50)
        for c, lbl in enumerate(RACE_LABELS):
            row = _row_by_group(res, lbl)
            latent_shares[c].append(latent_counts[c] / n_obs)
            est_shares[c].append(row["weighted_share"])
            argmax_shares[c].append(row["argmax_share"])
            thresh_shares[c].append(row["threshold_share"])
            est_ses[c].append(row["se"])
            if row["ci_low"] <= true_pop[c] <= row["ci_high"]:
                covered[c] += 1

    for c in range(5):
        mean_latent = sum(latent_shares[c]) / n_trials
        mean_est = sum(est_shares[c]) / n_trials
        emp_sd = math.sqrt(sum((x - mean_est) ** 2 for x in est_shares[c]) / (n_trials - 1))
        mean_se = sum(est_ses[c]) / n_trials
        # Weighted share matches both population parameter and latent empirical share
        assert abs(mean_est - true_pop[c]) < 0.003
        assert abs(mean_est - mean_latent) < 0.003
        assert abs(mean_se - emp_sd) / emp_sd < 0.15
        cov_rate = covered[c] / n_trials
        assert 0.90 <= cov_rate <= 0.99

    # Argmax completely misses Black & API groups (0% argmax vs 26.9% / 8.7% true!)
    mean_amax_black = sum(argmax_shares[1]) / n_trials
    mean_amax_white = sum(argmax_shares[0]) / n_trials
    assert mean_amax_black == pytest.approx(0.0)
    assert true_pop[1] > 0.25
    assert mean_amax_white - true_pop[0] > 0.20  # Majority amplification bias!
    # Even threshold=0.50 excludes the mixed stratum and overstates white/hispanic
    mean_thr_white = sum(thresh_shares[0]) / n_trials
    assert mean_thr_white - true_pop[0] > 0.20


def test_calibration_summary_weighted_vs_argmax_mae() -> None:
    rng = random.Random(101)
    strata = [
        (0.50, [0.58, 0.30, 0.06, 0.04, 0.02]),
        (0.30, [0.46, 0.38, 0.09, 0.04, 0.03]),
        (0.20, [0.18, 0.12, 0.52, 0.13, 0.05]),
    ]
    rows_y: list[str] = []
    cols_p: list[list[float]] = [[] for _ in range(5)]
    for _ in range(3000):
        u = rng.random()
        p_vec = strata[0][1] if u < 0.50 else (strata[1][1] if u < 0.80 else strata[2][1])
        r = rng.random()
        acc = 0.0
        y_idx = 4
        for idx, pv in enumerate(p_vec):
            acc += pv
            if r <= acc:
                y_idx = idx
                break
        rows_y.append(RACE_LABELS[y_idx])
        for c in range(5):
            cols_p[c].append(p_vec[c])

    df = pl.DataFrame(
        {"true_race": rows_y, **{f"prob_{lbl}": cols_p[c] for c, lbl in enumerate(RACE_LABELS)}}
    )
    cal = calibration_summary(df, "true_race", task="race")
    assert cal["weighted_share_mae"] < 0.015
    assert cal["argmax_share_mae"] > 0.10
    assert cal["weighted_share_mae"] < cal["argmax_share_mae"] * 0.25


def test_disparity_analytical_joint_covariance_and_air() -> None:
    # 4 observations with fuzzy gender probabilities and binary outcomes
    df = pl.DataFrame(
        {
            "prob_female": [0.80, 0.70, 0.20, 0.10],
            "prob_male": [0.20, 0.30, 0.80, 0.90],
            "approved": [False, True, True, True],  # bool outcome
        }
    )
    res = estimate_disparity(df, "approved", task="gender", reference="male", threshold=0.75)
    assert "threshold_mean" in res.columns
    assert "threshold_air" in res.columns

    fem = _row_by_group(res, "female")
    male = _row_by_group(res, "male")

    # Hand calculations:
    # W_f = 1.8, sum(p_f * y) = 0.7 + 0.2 + 0.1 = 1.0 -> mu_f = 1.0 / 1.8 = 5/9
    # W_m = 2.2, sum(p_m * y) = 0.3 + 0.8 + 0.9 = 2.0 -> mu_m = 2.0 / 2.2 = 10/11
    mu_f = 1.0 / 1.8
    mu_m = 2.0 / 2.2
    ys = [0.0, 1.0, 1.0, 1.0]
    pf = [0.80, 0.70, 0.20, 0.10]
    pm = [0.20, 0.30, 0.80, 0.90]
    if_f = [pf[i] * (ys[i] - mu_f) / 1.8 for i in range(4)]
    if_m = [pm[i] * (ys[i] - mu_m) / 2.2 for i in range(4)]

    expected_se_f = math.sqrt(sum(v * v for v in if_f))
    expected_se_m = math.sqrt(sum(v * v for v in if_m))
    expected_diff = mu_f - mu_m
    expected_diff_se = math.sqrt(sum((if_f[i] - if_m[i]) ** 2 for i in range(4)))
    expected_z = expected_diff / expected_diff_se
    expected_p = math.erfc(abs(expected_z) / math.sqrt(2.0))
    expected_air = mu_f / mu_m
    expected_log_air_se = math.sqrt(
        sum((if_f[i] / mu_f - if_m[i] / mu_m) ** 2 for i in range(4))
    )
    z95 = 1.959963984540054

    assert fem["weighted_n"] == pytest.approx(1.8)
    assert fem["effective_n"] == pytest.approx((1.8**2) / (0.64 + 0.49 + 0.04 + 0.01))
    assert fem["mean"] == pytest.approx(mu_f)
    assert male["mean"] == pytest.approx(mu_m)
    assert fem["se"] == pytest.approx(expected_se_f)
    assert male["se"] == pytest.approx(expected_se_m)
    assert fem["diff"] == pytest.approx(expected_diff)
    assert fem["diff_se"] == pytest.approx(expected_diff_se)
    assert fem["z_stat"] == pytest.approx(expected_z)
    assert fem["p_value"] == pytest.approx(expected_p)
    assert fem["air"] == pytest.approx(expected_air)
    assert fem["air_ci_low"] == pytest.approx(expected_air * math.exp(-z95 * expected_log_air_se))
    assert fem["air_ci_high"] == pytest.approx(expected_air * math.exp(z95 * expected_log_air_se))
    assert fem["below_four_fifths"] is True  # (5/9) / (10/11) = 0.6111 < 0.80

    # Joint covariance makes diff_se strictly differ from naive sqrt(se_f^2 + se_m^2)
    naive_diff_se = math.sqrt(expected_se_f**2 + expected_se_m**2)
    assert fem["diff_se"] != pytest.approx(naive_diff_se, rel=1e-2)

    # Reference row invariants
    assert male["reference"] == "male"
    assert male["diff"] == 0.0
    assert male["diff_se"] == 0.0
    assert male["diff_ci_low"] == 0.0
    assert male["diff_ci_high"] == 0.0
    assert male["z_stat"] == 0.0
    assert male["p_value"] == 1.0
    assert male["air"] == 1.0
    assert male["air_ci_low"] == 1.0
    assert male["air_ci_high"] == 1.0
    assert male["below_four_fifths"] is False

    # Threshold=0.75 sensitivity check keeps rows 0 (female, y=0), 2 (male, y=1), 3 (male, y=1)
    assert fem["threshold_mean"] == pytest.approx(0.0)
    assert male["threshold_mean"] == pytest.approx(1.0)
    assert fem["threshold_air"] == pytest.approx(0.0)


def test_monte_carlo_disparity_unbiasedness_and_delta_method_se() -> None:
    rng = random.Random(77)
    # Fair lending DGP under conditional independence Y _|_ R | X:
    # Two covariate segments X in {A, B} with different approval rates -> true group disparity!
    # Segment A (70%): p = [0.85 white, 0.15 black], approval rate = 0.80
    # Segment B (30%): p = [0.20 white, 0.80 black], approval rate = 0.45
    # Exact true population means:
    # P(white) = 0.7*0.85 + 0.3*0.20 = 0.655
    # mu_white = (0.7*0.85*0.80 + 0.3*0.20*0.45) / 0.655 = 0.767938931
    # P(black) = 0.7*0.15 + 0.3*0.80 = 0.345
    # mu_black = (0.7*0.15*0.80 + 0.3*0.80*0.45) / 0.345 = 0.556521739
    true_mu_w = (0.7 * 0.85 * 0.80 + 0.3 * 0.20 * 0.45) / (0.7 * 0.85 + 0.3 * 0.20)
    true_mu_b = (0.7 * 0.15 * 0.80 + 0.3 * 0.80 * 0.45) / (0.7 * 0.15 + 0.3 * 0.80)
    true_diff = true_mu_b - true_mu_w
    true_air = true_mu_b / true_mu_w

    n_trials = 200
    n_obs = 600
    diffs: list[float] = []
    diff_ses: list[float] = []
    log_airs: list[float] = []
    log_air_ses: list[float] = []
    diff_cov = 0
    air_cov = 0
    z95 = 1.959963984540054

    for _ in range(n_trials):
        pw, pb, ph, pa, po, y = [], [], [], [], [], []
        for _i in range(n_obs):
            if rng.random() < 0.70:
                w_p, b_p, q = 0.85, 0.15, 0.80
            else:
                w_p, b_p, q = 0.20, 0.80, 0.45
            pw.append(w_p)
            pb.append(b_p)
            ph.append(0.0)
            pa.append(0.0)
            po.append(0.0)
            y.append(1.0 if rng.random() < q else 0.0)

        df = pl.DataFrame(
            {
                "prob_white": pw,
                "prob_black": pb,
                "prob_hispanic": ph,
                "prob_api": pa,
                "prob_other": po,
                "approved": y,
            }
        )
        res = estimate_disparity(df, "approved", task="race", reference="white")
        assert "threshold_mean" not in res.columns
        blk = _row_by_group(res, "black")
        diffs.append(blk["diff"])
        diff_ses.append(blk["diff_se"])
        log_airs.append(math.log(blk["air"]))
        # Recover log_air_se from symmetric log-scale CI
        log_air_se = math.log(blk["air_ci_high"] / blk["air"]) / z95
        log_air_ses.append(log_air_se)
        if blk["diff_ci_low"] <= true_diff <= blk["diff_ci_high"]:
            diff_cov += 1
        if blk["air_ci_low"] <= true_air <= blk["air_ci_high"]:
            air_cov += 1

    mean_diff = sum(diffs) / n_trials
    emp_diff_sd = math.sqrt(sum((d - mean_diff) ** 2 for d in diffs) / (n_trials - 1))
    mean_diff_se = sum(diff_ses) / n_trials

    mean_log_air = sum(log_airs) / n_trials
    emp_log_air_sd = math.sqrt(
        sum((la - mean_log_air) ** 2 for la in log_airs) / (n_trials - 1)
    )
    mean_log_air_se = sum(log_air_ses) / n_trials

    assert abs(mean_diff - true_diff) < 0.008
    assert abs(math.exp(mean_log_air) - true_air) < 0.015
    assert abs(mean_diff_se - emp_diff_sd) / emp_diff_sd < 0.15
    assert abs(mean_log_air_se - emp_log_air_sd) / emp_log_air_sd < 0.15
    assert 0.90 <= diff_cov / n_trials <= 0.99
    assert 0.90 <= air_cov / n_trials <= 0.99


def test_polars_lazy_pandas_by_weights_prefix_and_continuous_outcome() -> None:
    # Include Float32 probabilities (matching Rust plugin schema), prefix, weights, and `by`
    df = pl.DataFrame(
        {
            "region": ["NC", "NC", "CA", "CA", None],
            "year": [2024, 2024, 2024, 2025, 2025],
            "w": [2.0, 1.0, 1.5, 3.0, 1.0],
            "pred_prob_white": pl.Series([0.9, 0.2, 0.3, 0.7, 0.5], dtype=pl.Float32),
            "pred_prob_black": pl.Series([0.1, 0.8, 0.1, 0.1, 0.2], dtype=pl.Float32),
            "pred_prob_hispanic": pl.Series([0.0, 0.0, 0.5, 0.1, 0.2], dtype=pl.Float32),
            "pred_prob_api": pl.Series([0.0, 0.0, 0.1, 0.1, 0.1], dtype=pl.Float32),
            "pred_prob_other": pl.Series([0.0, 0.0, 0.0, 0.0, 0.0], dtype=pl.Float32),
            "apr_bps": [320.0, 450.0, 390.0, 340.0, 500.0],
        }
    )

    # Polars eager vs LazyFrame parity
    sh_eager = estimate_group_shares(df, prefix="pred_", weight="w", by="region")
    sh_lazy = estimate_group_shares(df.lazy(), prefix="pred_", weight="w", by="region")
    assert sh_eager.equals(sh_lazy)

    # Multi-column `by`
    disp_eager = estimate_disparity(
        df, "apr_bps", prefix="pred_", weight="w", by=["region", "year"]
    )
    disp_lazy = estimate_disparity(
        df.lazy(), "apr_bps", prefix="pred_", weight="w", by=["region", "year"]
    )
    assert disp_eager.equals(disp_lazy)

    # Null `region` stratum must be preserved
    assert any(v is None for v in sh_eager["region"].to_list())

    # Check exact weighted share in NC: w=[2, 1] -> white=(2*0.9 + 1*0.2)/3 = 2/3
    nc_white = sh_eager.filter((pl.col("region") == "NC") & (pl.col("group") == "white")).row(
        0, named=True
    )
    assert nc_white["weighted_share"] == pytest.approx(2.0 / 3.0, abs=1e-6)

    # Pandas DataFrame interoperability (including custom index, returning Pandas DataFrame)
    pdf = pd.DataFrame(df.to_dict(as_series=False), index=["a", "b", "c", "d", "e"])
    sh_pd = estimate_group_shares(pdf, prefix="pred_", weight="w", by="region")
    disp_pd = estimate_disparity(
        pdf, "apr_bps", prefix="pred_", weight="w", by=["region", "year"]
    )
    assert isinstance(sh_pd, pd.DataFrame)
    assert isinstance(disp_pd, pd.DataFrame)
    assert list(sh_pd.columns) == sh_eager.columns
    assert list(disp_pd.columns) == disp_eager.columns
    assert len(sh_pd) == len(sh_eager)
    assert len(disp_pd) == len(disp_eager)

    # Duplicating an integer-weight row matches weight=2.0 for point estimates
    df_dup = pl.DataFrame(
        {
            "prob_female": [0.8, 0.8, 0.3],
            "prob_male": [0.2, 0.2, 0.7],
            "y": [10.0, 10.0, 20.0],
        }
    )
    df_w = pl.DataFrame(
        {
            "prob_female": [0.8, 0.3],
            "prob_male": [0.2, 0.7],
            "y": [10.0, 20.0],
            "w": [2.0, 1.0],
        }
    )
    s_dup = _row_by_group(estimate_group_shares(df_dup, task="gender"), "female")
    s_w = _row_by_group(estimate_group_shares(df_w, task="gender", weight="w"), "female")
    assert s_dup["weighted_share"] == pytest.approx(s_w["weighted_share"])
    d_dup = _row_by_group(estimate_disparity(df_dup, "y", task="gender"), "female")
    d_w = _row_by_group(estimate_disparity(df_w, "y", task="gender", weight="w"), "female")
    assert d_dup["mean"] == pytest.approx(d_w["mean"])
    assert d_dup["air"] == pytest.approx(d_w["air"])


def test_null_nan_zero_and_empty_edge_cases() -> None:
    # Unscored nulls, NaNs, null weight, null outcome
    df = pl.DataFrame(
        {
            "prob_female": [0.8, None, float("nan"), 0.4, 0.2],
            "prob_male": [0.2, None, 0.5, 0.6, 0.8],
            "w": [1.0, 1.0, 1.0, None, 1.0],
            "y": [1.0, 1.0, 1.0, 1.0, None],
        }
    )
    sh = estimate_group_shares(df, task="gender", weight="w")
    # Valid rows for shares: row 0 and row 4 (n=2)
    assert _row_by_group(sh, "female")["n"] == 2
    assert _row_by_group(sh, "female")["weighted_share"] == pytest.approx(0.5)

    disp = estimate_disparity(df, "y", task="gender", weight="w")
    # Valid rows for disparity: only row 0 (n=1)
    assert _row_by_group(disp, "female")["n"] == 1
    assert _row_by_group(disp, "female")["mean"] == pytest.approx(1.0)
    assert _row_by_group(disp, "female")["se"] == pytest.approx(0.0)

    # Zero-mean / degenerate outcome: no NaN or ZeroDivisionError
    df_zero = pl.DataFrame(
        {
            "prob_female": [1.0, 0.0],
            "prob_male": [0.0, 1.0],
            "y": [0.0, 0.0],
        }
    )
    dz = estimate_disparity(df_zero, "y", task="gender")
    assert _row_by_group(dz, "female")["air"] is None
    assert _row_by_group(dz, "female")["air_ci_low"] is None
    assert _row_by_group(dz, "female")["below_four_fifths"] is None

    # Zero-weight group in race
    df_no_api = pl.DataFrame(
        {
            "prob_white": [0.7, 0.6],
            "prob_black": [0.3, 0.4],
            "prob_hispanic": [0.0, 0.0],
            "prob_api": [0.0, 0.0],
            "prob_other": [0.0, 0.0],
            "y": [1.0, 0.0],
        }
    )
    dna = estimate_disparity(df_no_api, "y", task="race")
    api_row = _row_by_group(dna, "api")
    assert api_row["weighted_n"] == 0.0
    assert api_row["effective_n"] == 0.0
    assert api_row["mean"] is None
    assert api_row["air"] is None

    # Empty DataFrame (Polars + LazyFrame + Pandas with nullable boolean)
    empty_pl = df.clear()
    empty_sh = estimate_group_shares(empty_pl, task="gender")
    assert len(empty_sh) == 0
    assert "weighted_share" in empty_sh.columns

    empty_disp = estimate_disparity(empty_pl.lazy(), "y", task="gender", threshold=0.8)
    assert len(empty_disp) == 0
    assert "threshold_air" in empty_disp.columns

    empty_pd = pd.DataFrame(
        {
            "prob_female": pd.Series([], dtype="float64"),
            "prob_male": pd.Series([], dtype="float64"),
            "y": pd.Series([], dtype="boolean"),
        }
    )
    empty_disp_pd = estimate_disparity(empty_pd, "y", task="gender")
    assert isinstance(empty_disp_pd, pd.DataFrame)
    assert len(empty_disp_pd) == 0


def test_proxy_diagnostics() -> None:
    # Row 0: crisp [1,0,0,0,0] (entropy=0, max=1.0)
    # Row 1: uniform [0.2]*5 (entropy=1.0, max=0.2)
    # Row 2: [0.80, 0.20, 0, 0, 0] (max=0.80)
    # Row 3: unscored null row
    df = pl.DataFrame(
        {
            "prob_white": [1.0, 0.2, 0.80, None],
            "prob_black": [0.0, 0.2, 0.20, None],
            "prob_hispanic": [0.0, 0.2, 0.0, None],
            "prob_api": [0.0, 0.2, 0.0, None],
            "prob_other": [0.0, 0.2, 0.0, None],
            "geo_level": ["zip", "county", "zip", "none"],
        }
    )
    diag = proxy_diagnostics(df, task="race")
    assert diag["task"] == "race"
    assert diag["row_count"] == 4
    assert diag["scored_count"] == 3
    assert diag["unscored_count"] == 1
    assert diag["scored_rate"] == pytest.approx(0.75)
    assert diag["mean_max_prob"] == pytest.approx((1.0 + 0.2 + 0.8) / 3.0)
    ent_row2 = -(0.8 * math.log(0.8) + 0.2 * math.log(0.2)) / math.log(5.0)
    assert diag["mean_normalized_entropy"] == pytest.approx((0.0 + 1.0 + ent_row2) / 3.0)
    assert diag["share_ge_80"] == pytest.approx(2.0 / 3.0)
    assert diag["geo_level"] == {
        "zip": {"count": 2, "share": pytest.approx(0.50)},
        "county": {"count": 1, "share": pytest.approx(0.25)},
        "none": {"count": 1, "share": pytest.approx(0.25)},
    }

    # Without geo_level, weighted Pandas DataFrame
    pdf = pd.DataFrame(
        {
            "p_prob_female": [1.0, 0.5, float("nan")],
            "p_prob_male": [0.0, 0.5, float("nan")],
            "w": [3.0, 1.0, 1.0],
        }
    )
    diag_pd = proxy_diagnostics(pdf, task="gender", prefix="p_", weight="w")
    assert "geo_level" not in diag_pd
    assert diag_pd["row_count"] == 3
    assert diag_pd["scored_count"] == 2
    assert diag_pd["mean_max_prob"] == pytest.approx((3 * 1.0 + 1 * 0.5) / 4.0)
    assert diag_pd["mean_normalized_entropy"] == pytest.approx((3 * 0.0 + 1 * 1.0) / 4.0)
    assert diag_pd["share_ge_80"] == pytest.approx(3.0 / 4.0)


def test_calibration_summary_string_and_int_labels() -> None:
    df = pl.DataFrame(
        {
            "true_race": [" White ", "black", "HISPANIC", "black", None],
            "true_idx": [0, 1, 2, 1, None],
            "prob_white": [0.7, 0.4, 0.1, 0.1, 0.2],
            "prob_black": [0.2, 0.3, 0.1, 0.8, 0.2],
            "prob_hispanic": [0.1, 0.2, 0.7, 0.1, 0.2],
            "prob_api": [0.0, 0.1, 0.1, 0.0, 0.2],
            "prob_other": [0.0, 0.0, 0.0, 0.0, 0.2],
        }
    )
    cal_str = calibration_summary(df, "true_race", task="race")
    cal_int = calibration_summary(df.lazy(), "true_idx", task="race")
    assert cal_str["n"] == 4
    assert cal_int["n"] == 4
    assert cal_str["accuracy"] == pytest.approx(cal_int["accuracy"])
    assert cal_str["macro_f1"] == pytest.approx(cal_int["macro_f1"])
    assert cal_str["log_loss"] == pytest.approx(cal_int["log_loss"])
    assert cal_str["brier_score"] == pytest.approx(cal_int["brier_score"])

    # Exact values on the 4 scored rows:
    # argmax preds: [white(0), white(0), hispanic(2), black(1)] vs true [0, 1, 2, 1] -> 3/4 = 0.75
    assert cal_str["accuracy"] == pytest.approx(0.75)
    expected_nll = -(math.log(0.7) + math.log(0.3) + math.log(0.7) + math.log(0.8)) / 4.0
    assert cal_str["log_loss"] == pytest.approx(expected_nll)
    # Brier:
    b0 = (0.7 - 1) ** 2 + 0.2**2 + 0.1**2
    b1 = 0.4**2 + (0.3 - 1) ** 2 + 0.2**2 + 0.1**2
    b2 = 0.1**2 + 0.1**2 + (0.7 - 1) ** 2 + 0.1**2
    b3 = 0.1**2 + (0.8 - 1) ** 2 + 0.1**2
    assert cal_str["brier_score"] == pytest.approx((b0 + b1 + b2 + b3) / 4.0)

    # True shares: [0.25, 0.50, 0.25, 0, 0]
    # Weighted shares: [1.3/4, 1.4/4, 1.1/4, 0.2/4, 0] = [0.325, 0.35, 0.275, 0.05, 0]
    # Argmax shares: [0.50, 0.25, 0.25, 0, 0]
    expected_w_mae = (abs(0.325 - 0.25) + abs(0.35 - 0.50) + abs(0.275 - 0.25) + 0.05 + 0.0) / 5.0
    expected_a_mae = (abs(0.50 - 0.25) + abs(0.25 - 0.50) + 0.0 + 0.0 + 0.0) / 5.0
    assert cal_str["weighted_share_mae"] == pytest.approx(expected_w_mae)
    assert cal_str["argmax_share_mae"] == pytest.approx(expected_a_mae)
    assert cal_str["per_class"]["black"]["true_share"] == pytest.approx(0.50)
    assert cal_str["per_class"]["black"]["weighted_share"] == pytest.approx(0.35)
    assert cal_str["per_class"]["black"]["argmax_share"] == pytest.approx(0.25)

    # Macro F1:
    # white: tp=1, fp=1, fn=0 -> f1 = 2/3
    # black: tp=1, fp=0, fn=1 -> f1 = 2/3
    # hispanic: tp=1, fp=0, fn=0 -> f1 = 1.0
    # api, other: 0.0
    assert cal_str["macro_f1"] == pytest.approx((2.0 / 3.0 + 2.0 / 3.0 + 1.0) / 5.0)

    # Weighted Pandas DataFrame calibration
    pdf = pd.DataFrame(
        {
            "true_g": ["female", "male"],
            "prob_female": [0.9, 0.2],
            "prob_male": [0.1, 0.8],
            "w": [3.0, 1.0],
        }
    )
    cal_pd = calibration_summary(pdf, "true_g", task="gender", weight="w")
    assert cal_pd["accuracy"] == pytest.approx(1.0)
    assert cal_pd["per_class"]["female"]["true_share"] == pytest.approx(0.75)


def test_validation_errors() -> None:
    df = pl.DataFrame(
        {
            "prob_female": [0.6, 0.4],
            "prob_male": [0.4, 0.6],
            "y": [1, 0],
            "bad_str": ["a", "b"],
            "neg_w": [1.0, -0.5],
            "group": ["x", "y"],
        }
    )

    with pytest.raises(ValueError, match="Unknown task"):
        estimate_group_shares(df, task="age")
    with pytest.raises(ValueError, match="Invalid reference"):
        estimate_disparity(df, "y", task="gender", reference="white")
    with pytest.raises(ValueError, match="0 < ci < 1"):
        estimate_group_shares(df, task="gender", ci=1.0)
    with pytest.raises(TypeError, match="ci"):
        estimate_group_shares(df, task="gender", ci=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threshold"):
        estimate_group_shares(df, task="gender", threshold=1.2)
    with pytest.raises(ValueError, match="Missing probability"):
        estimate_group_shares(df, task="race")
    with pytest.raises(ValueError, match="conflicts with output"):
        estimate_group_shares(df, task="gender", by="group")
    with pytest.raises(ValueError, match="Duplicate"):
        estimate_group_shares(df, task="gender", by=["y", "y"])
    with pytest.raises(TypeError, match="Outcome"):
        estimate_disparity(df, "bad_str", task="gender")
    with pytest.raises(ValueError, match="non-negative"):
        estimate_group_shares(df, task="gender", weight="neg_w")
    with pytest.raises(TypeError, match="Expected a Polars"):
        proxy_diagnostics([{"prob_female": 0.5, "prob_male": 0.5}], task="gender")

    bad_probs = pl.DataFrame({"prob_female": [0.8], "prob_male": [0.8]})
    with pytest.raises(ValueError, match="sum to ~1.0"):
        estimate_group_shares(bad_probs, task="gender")

    bad_neg_p = pl.DataFrame({"prob_female": [-0.1], "prob_male": [1.1]})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        estimate_group_shares(bad_neg_p, task="gender")

    bad_true = pl.DataFrame(
        {"prob_female": [0.6], "prob_male": [0.4], "true_g": ["other"]}
    )
    with pytest.raises(ValueError, match="Unknown label"):
        calibration_summary(bad_true, "true_g", task="gender")

    bad_idx = pl.DataFrame({"prob_female": [0.6], "prob_male": [0.4], "true_i": [2]})
    with pytest.raises(ValueError, match="Integer labels"):
        calibration_summary(bad_idx, "true_i", task="gender")


def test_ci_levels_negative_outcomes_categorical_and_100k_scale() -> None:
    # CI widths scale with z_crit: ci=0.90 < ci=0.95 < ci=0.99
    df_ci = pl.DataFrame(
        {
            "prob_female": [0.9, 0.2, 0.7, 0.3],
            "prob_male": [0.1, 0.8, 0.3, 0.7],
            "y": [10.0, 20.0, 12.0, 25.0],
        }
    )
    d90 = _row_by_group(estimate_disparity(df_ci, "y", task="gender", ci=0.90), "female")
    d95 = _row_by_group(estimate_disparity(df_ci, "y", task="gender", ci=0.95), "female")
    d99 = _row_by_group(estimate_disparity(df_ci, "y", task="gender", ci=0.99), "female")
    w90 = d90["diff_ci_high"] - d90["diff_ci_low"]
    w95 = d95["diff_ci_high"] - d95["diff_ci_low"]
    w99 = d99["diff_ci_high"] - d99["diff_ci_low"]
    assert 0.0 < w90 < w95 < w99
    assert w99 / w95 == pytest.approx(2.5758293035489004 / 1.959963984540054, rel=1e-6)

    # Crisp 1-hot groups: joint covariance is 0 so diff_se == sqrt(se_f^2 + se_m^2)
    df_crisp = pl.DataFrame(
        {
            "prob_female": [1.0, 1.0, 0.0, 0.0],
            "prob_male": [0.0, 0.0, 1.0, 1.0],
            "y": [-10.0, -30.0, 20.0, 40.0],  # negative continuous outcome for female
        }
    )
    dc = estimate_disparity(df_crisp, "y", task="gender")
    fc = _row_by_group(dc, "female")
    mc = _row_by_group(dc, "male")
    assert fc["mean"] == pytest.approx(-20.0)
    assert mc["mean"] == pytest.approx(30.0)
    assert fc["diff_se"] == pytest.approx(math.sqrt(fc["se"] ** 2 + mc["se"] ** 2))
    assert fc["air_ci_low"] is None  # log undefined for negative mean
    assert fc["air_ci_high"] is None

    # Categorical truth + all-null proxy_diagnostics with geo_level
    df_cat = pl.DataFrame(
        {
            "true_g": pl.Series(["female", "male"], dtype=pl.Categorical),
            "prob_female": [0.85, 0.15],
            "prob_male": [0.15, 0.85],
        }
    )
    cal_cat = calibration_summary(df_cat, "true_g", task="gender")
    assert cal_cat["accuracy"] == pytest.approx(1.0)

    all_null = pl.DataFrame(
        {
            "prob_female": pl.Series([None, None], dtype=pl.Float64),
            "prob_male": pl.Series([None, None], dtype=pl.Float64),
            "geo_level": ["none", None],
        }
    )
    diag_null = proxy_diagnostics(all_null, task="gender")
    assert diag_null["row_count"] == 2
    assert diag_null["scored_count"] == 0
    assert diag_null["mean_max_prob"] is None
    assert diag_null["geo_level"] == {
        "none": {"count": 1, "share": 0.5},
        "null": {"count": 1, "share": 0.5},
    }

    # 100k-row vectorized Polars execution sanity check
    n = 100_000
    big = pl.DataFrame(
        {
            "state": ["NC" if i % 2 == 0 else "CA" for i in range(n)],
            "prob_white": [0.7 if i % 3 else 0.2 for i in range(n)],
            "prob_black": [0.2 if i % 3 else 0.6 for i in range(n)],
            "prob_hispanic": [0.05] * n,
            "prob_api": [0.03 if i % 3 else 0.13 for i in range(n)],
            "prob_other": [0.02] * n,
            "y": [1 if i % 4 else 0 for i in range(n)],
        }
    )
    big_disp = estimate_disparity(big.lazy(), "y", by="state")
    assert len(big_disp) == 10
    big_diag = proxy_diagnostics(big.lazy())
    assert big_diag["scored_count"] == n
