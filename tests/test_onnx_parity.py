"""End-to-end Python/Polars/Pandas numerical parity & semantic sanity tests against `training/golden_io.json`."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import name2demo

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = REPO_ROOT / "training" / "golden_io.json"


@pytest.mark.skipif(not GOLDEN_PATH.exists(), reason="golden_io.json not present")
def test_onnx_golden_cases_scalar_polars_pandas() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    cases = golden["cases"]
    assert len(cases) >= 12

    firsts = [c["raw_first"] for c in cases]
    lasts = [c["raw_last"] for c in cases]

    # 1. Polars LazyFrame joint `predict` across all 12 cases (all 3 modes & all 3 buckets L=10/16/24)
    df_pl = pl.DataFrame(
        {"first": firsts, "last": lasts},
        schema={"first": pl.String, "last": pl.String},
    )
    out_pl = df_pl.lazy().select(demo=name2demo.predict(pl.col("first"), pl.col("last"))).collect()
    rows_pl = out_pl["demo"].to_list()

    # 2. Pandas DataFrame accessor
    pdf = pd.DataFrame({"first": firsts, "last": lasts})
    out_pd = pdf.name2demo.predict(first="first", last="last")

    max_diff_onnx_g = 0.0
    max_diff_onnx_r = 0.0
    max_diff_pt_g = 0.0
    max_diff_pt_r = 0.0

    for i, c in enumerate(cases):
        row_pl = rows_pl[i]
        row_sc = name2demo.predict(first=c["raw_first"], last=c["raw_last"])

        g_pl = [row_pl["prob_female"], row_pl["prob_male"]]
        r_pl = [
            row_pl["prob_white"],
            row_pl["prob_black"],
            row_pl["prob_hispanic"],
            row_pl["prob_api"],
            row_pl["prob_other"],
        ]
        g_sc = [row_sc["prob_female"], row_sc["prob_male"]]
        r_sc = [
            row_sc["prob_white"],
            row_sc["prob_black"],
            row_sc["prob_hispanic"],
            row_sc["prob_api"],
            row_sc["prob_other"],
        ]
        g_pd = [float(out_pd.iloc[i]["prob_female"]), float(out_pd.iloc[i]["prob_male"])]
        r_pd = [
            float(out_pd.iloc[i]["prob_white"]),
            float(out_pd.iloc[i]["prob_black"]),
            float(out_pd.iloc[i]["prob_hispanic"]),
            float(out_pd.iloc[i]["prob_api"]),
            float(out_pd.iloc[i]["prob_other"]),
        ]

        # Polars == Pandas == Scalar to < 1e-6
        for k in range(2):
            assert abs(g_pl[k] - g_sc[k]) < 1e-6, f"scalar vs polars gender mismatch on {c['tag']}"
            assert abs(g_pl[k] - g_pd[k]) < 1e-6, f"pandas vs polars gender mismatch on {c['tag']}"
            max_diff_onnx_g = max(max_diff_onnx_g, abs(g_pl[k] - c["onnx_shipped"]["gender_probs"][k]))
            max_diff_pt_g = max(max_diff_pt_g, abs(g_pl[k] - c["pytorch_fp32"]["gender_probs"][k]))

        for k in range(5):
            assert abs(r_pl[k] - r_sc[k]) < 1e-6, f"scalar vs polars race mismatch on {c['tag']}"
            assert abs(r_pl[k] - r_pd[k]) < 1e-6, f"pandas vs polars race mismatch on {c['tag']}"
            max_diff_onnx_r = max(max_diff_onnx_r, abs(r_pl[k] - c["onnx_shipped"]["race_probs"][k]))
            max_diff_pt_r = max(max_diff_pt_r, abs(r_pl[k] - c["pytorch_fp32"]["race_probs"][k]))

    assert max_diff_onnx_g < 1e-5 and max_diff_onnx_r < 1e-5, (
        f"vs shipped ONNX diff too large: g={max_diff_onnx_g:.2e}, r={max_diff_onnx_r:.2e}"
    )
    assert max_diff_pt_g < 5e-4 and max_diff_pt_r < 5e-4, (
        f"vs PyTorch FP32 diff too large: g={max_diff_pt_g:.2e}, r={max_diff_pt_r:.2e}"
    )


def test_production_model_semantic_accuracy() -> None:
    """Verify trained embedded ONNX produces calibrated, accurate real-world predictions."""
    r_js = name2demo.predict("John", "Smith")
    assert r_js["gender"] == "male" and r_js["prob_male"] > 0.95
    assert r_js["race"] == "white" and r_js["prob_white"] > 0.70

    r_mg = name2demo.predict("María", "García")
    assert r_mg["gender"] == "female" and r_mg["prob_female"] > 0.95
    assert r_mg["race"] == "hispanic" and r_mg["prob_hispanic"] > 0.90

    r_wc = name2demo.predict("Wei", "Chen")
    assert r_wc["race"] == "api" and r_wc["prob_api"] > 0.85

    r_dw = name2demo.predict("DeAndre", "Washington")
    assert r_dw["gender"] == "male" and r_dw["prob_male"] > 0.90
    assert r_dw["race"] == "black" and r_dw["prob_black"] > 0.80

    r_ps = name2demo.predict("Priya", "Subramanian")
    assert r_ps["gender"] == "female" and r_ps["prob_female"] > 0.95
    assert r_ps["race"] == "api" and r_ps["prob_api"] > 0.85

    # Full-name auto-split with honorific + compound surname + suffix
    r_full = name2demo.predict("Dr. María Elena De La Cruz Jr.")
    assert r_full["gender"] == "female" and r_full["prob_female"] > 0.95
    assert r_full["race"] == "hispanic" and r_full["prob_hispanic"] > 0.75

    # Last-only mode should keep gender calibrated near 0.50/0.50
    r_last = name2demo.predict(first=None, last="Nguyen")
    assert r_last["race"] == "api" and r_last["prob_api"] > 0.85
    assert 0.40 <= r_last["prob_female"] <= 0.60

