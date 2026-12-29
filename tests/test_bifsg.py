"""Tests for Census 2020 geographic lookup and BIFSG / BISG Bayesian fusion."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

import name2demo
from name2demo.cli import main as cli_main

RACE_PROB_COLS = [
    "prob_white",
    "prob_black",
    "prob_hispanic",
    "prob_api",
    "prob_other",
]
RACE_LABELS = {"white", "black", "hispanic", "api", "other"}


def _assert_probs_valid(row: dict, cols: list[str] = RACE_PROB_COLS) -> None:
    probs = [row[c] for c in cols]
    assert all(p is not None and math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs)
    assert sum(probs) == pytest.approx(1.0, abs=1e-4)


def test_geo_info_and_lookup_geo_scalar_and_fallbacks() -> None:
    info = name2demo.geo_info()
    assert info["states"] == 52
    assert info["counties"] == 3221
    assert info["zctas"] == 33615

    # Exact ZCTA lookup across string, int, ZIP+4, float representations
    g_str = name2demo.lookup_geo(zip="02138")
    g_int = name2demo.lookup_geo(zip=2138)
    g_zip4 = name2demo.lookup_geo(zip="02138-1234")
    g_flt = name2demo.lookup_geo(zip=2138.0)
    assert g_str == g_int == g_zip4 == g_flt
    assert g_str["geo_level"] == "zip"
    assert g_str["geo_code"] == "02138"
    assert g_str["pop18"] == 34063
    _assert_probs_valid(g_str)

    # County lookup: 5-digit FIPS, int FIPS, and wru-style 3-digit + state
    c1 = name2demo.lookup_geo(county="37063")
    c2 = name2demo.lookup_geo(county=37063)
    c3 = name2demo.lookup_geo(county="063", state="NC")
    assert c1 == c2 == c3
    assert c1["geo_level"] == "county"
    assert c1["geo_code"] == "37063"
    assert c1["pop18"] == 259565
    _assert_probs_valid(c1)

    # Hierarchical fallback: invalid zip -> county -> state -> none
    fb_county = name2demo.lookup_geo(zip="99999", county="37063", state="NC")
    assert fb_county["geo_level"] == "county"
    assert fb_county["geo_code"] == "37063"

    fb_state = name2demo.lookup_geo(zip="99999", county="99999", state="NC")
    assert fb_state["geo_level"] == "state"
    assert fb_state["geo_code"] == "37"
    _assert_probs_valid(fb_state)

    none_match = name2demo.lookup_geo(zip="99999", county="bad", state="ZZ")
    assert none_match["geo_level"] is None
    assert none_match["geo_code"] is None
    assert none_match["prob_white"] is None

    all_none = name2demo.lookup_geo()
    assert all_none["geo_level"] is None
    assert all_none["prob_white"] is None


def test_lookup_geo_list_polars_and_pandas() -> None:
    # List mode with scalar broadcast + mixed numeric/None
    rows = name2demo.lookup_geo(zip=[2138, "99999", None], state="NC")
    assert len(rows) == 3
    assert rows[0]["geo_level"] == "zip"
    assert rows[0]["geo_code"] == "02138"
    assert rows[1]["geo_level"] == "state"
    assert rows[1]["geo_code"] == "37"
    assert rows[2]["geo_level"] == "state"

    # Polars DataFrame / LazyFrame / Expr / name2demo.expr / Series
    df = pl.DataFrame(
        {
            "zip_int": pl.Series([2138, 99999, None], dtype=pl.Int64),
            "county_flt": pl.Series([37063.0, float("nan"), 6037.0], dtype=pl.Float64),
            "state": ["MA", "NC", "CA"],
        }
    )
    out_eager = df.with_columns(
        g=name2demo.lookup_geo(
            zip=pl.col("zip_int"),
            county=pl.col("county_flt"),
            state=pl.col("state"),
        ),
        g_expr=name2demo.expr.lookup_geo(zip=2138, county="county_flt", state="state"),
        g_ns=pl.col("zip_int").name2demo.lookup_geo("county_flt", "state"),
    )
    out_lazy = df.lazy().with_columns(
        g=name2demo.lookup_geo(
            zip=pl.col("zip_int"),
            county=pl.col("county_flt"),
            state=pl.col("state"),
        ),
    ).collect()
    assert out_eager["g"].equals(out_lazy["g"])
    assert out_eager["g"].equals(out_eager["g_ns"])

    g_list = out_eager["g"].to_list()
    assert [r["geo_level"] for r in g_list] == ["zip", "state", "county"]
    assert [r["geo_code"] for r in g_list] == ["02138", "37", "06037"]

    # name2demo.expr.lookup_geo with int literal zip=2138 matches 02138 on all rows
    assert out_eager["g_expr"].struct.field("geo_code").to_list() == ["02138", "02138", "02138"]

    # Polars Series & DataFrame namespaces (incl. 0-row DataFrame)
    s_geo = df["zip_int"].name2demo.lookup_geo(state="NC")
    assert s_geo.struct.field("geo_level").to_list() == ["zip", "state", "state"]

    df_flat = df.rename({"zip_int": "zip", "county_flt": "county"}).name2demo.lookup_geo(
        prefix="geo_"
    )
    assert "geo_geo_level" in df_flat.columns
    assert df_flat["geo_geo_code"].to_list() == ["02138", "37", "06037"]

    # Explicit column-name override when column name isn't auto-detected
    df_flat_explicit = df.name2demo.lookup_geo(
        zip="zip_int", county="county_flt", state="state", prefix="geo_"
    )
    assert df_flat_explicit["geo_geo_code"].to_list() == ["02138", "37", "06037"]

    df_zero = df.head(0)
    out_zero = df_zero.with_columns(
        g=name2demo.lookup_geo(zip=pl.col("zip_int"), state=pl.col("state"))
    )
    assert out_zero.height == 0

    # Pandas Series & DataFrame with custom index, Int64, NaN, pd.NA
    pdf = pd.DataFrame(
        {
            "zip": pd.Series([2138, 99999, pd.NA], dtype="Int64", index=["a", "b", "c"]),
            "county": pd.Series([np.nan, 37063.0, np.nan], dtype="float64", index=["a", "b", "c"]),
            "state": pd.Series(["MA", "NC", "ZZ"], index=["a", "b", "c"]),
        },
        index=["a", "b", "c"],
    )
    p_ser = name2demo.lookup_geo(zip=pdf["zip"], county=pdf["county"], state=pdf["state"])
    assert list(p_ser.index) == ["a", "b", "c"]
    assert p_ser["geo_level"].iloc[:2].tolist() == ["zip", "county"]
    assert pd.isna(p_ser.iloc[2]["geo_level"])

    p_df = pdf.name2demo.lookup_geo(prefix="g_")
    assert list(p_df.index) == ["a", "b", "c"]
    assert p_df["g_geo_code"].tolist()[:2] == ["02138", "37063"]


def test_backward_compatibility_without_geo_args() -> None:
    df = pl.DataFrame({"first": ["Ada", "José"], "last": ["Lovelace", "Nuñez"]})
    out_race = df.select(r=name2demo.predict_race(pl.col("first"), pl.col("last"))).unnest("r")
    assert "geo_level" not in out_race.columns
    assert out_race.columns == ["race", *RACE_PROB_COLS, "confidence"]

    out_both = df.select(b=name2demo.predict(pl.col("first"), pl.col("last"))).unnest("b")
    assert "geo_level" not in out_both.columns
    assert "gender" in out_both.columns and "race" in out_both.columns


def test_bifsg_exact_parity_across_backends_and_geo_shift() -> None:
    firsts = ["Maria", "DeAndre", "Wei", None, ""]
    lasts = ["Garcia", "Washington", "Chen", None, ""]
    zips = ["10027", 27601, "90210", "02138", "99999"]
    counties = ["36061", 37183, "06037", "25017", "99999"]
    states = ["NY", "NC", "CA", "MA", "ZZ"]

    # Scalar
    r_scalar = [
        name2demo.predict_race(
            f, l, zip=z, county=c, state=s, include_geo_level=True
        )
        for f, l, z, c, s in zip(firsts, lasts, zips, counties, states)
    ]
    b_scalar = [
        name2demo.predict(
            f, l, zip=z, county=c, state=s, include_geo_level=True
        )
        for f, l, z, c, s in zip(firsts, lasts, zips, counties, states)
    ]

    # Row 3 has no name + valid zip -> geo-only prediction; row 4 has no name + no valid geo -> None
    assert r_scalar[3]["geo_level"] == "zip"
    assert r_scalar[3]["race"] in RACE_LABELS
    _assert_probs_valid(r_scalar[3])
    assert r_scalar[4]["geo_level"] is None
    assert r_scalar[4]["race"] is None
    assert r_scalar[4]["prob_white"] is None

    # Name present + unmatched geo -> geo_level == "none" and matches name-only
    r_unmatched_geo = name2demo.predict_race(
        "Ada", "Lovelace", zip="99999", include_geo_level=True
    )
    r_name_only = name2demo.predict_race("Ada", "Lovelace")
    assert r_unmatched_geo["geo_level"] == "none"
    for c in RACE_PROB_COLS:
        assert r_unmatched_geo[c] == pytest.approx(r_name_only[c], abs=1e-6)

    # List parity
    r_list = name2demo.predict_race(
        firsts, lasts, zip=zips, county=counties, state=states, include_geo_level=True
    )
    b_list = name2demo.predict(
        firsts, lasts, zip=zips, county=counties, state=states, include_geo_level=True
    )
    for got, exp in zip(r_list, r_scalar):
        assert got["race"] == exp["race"]
        assert got["geo_level"] == exp["geo_level"]
        for c in RACE_PROB_COLS:
            if exp[c] is None:
                assert got[c] is None
            else:
                assert got[c] == pytest.approx(exp[c], abs=1e-5)

    for b_row, r_row in zip(b_list, r_scalar):
        assert b_row["race"] == r_row["race"]
        assert b_row["geo_level"] == r_row["geo_level"]
        for c in RACE_PROB_COLS:
            if r_row[c] is None:
                assert b_row[c] is None
            else:
                assert b_row[c] == pytest.approx(r_row[c], abs=1e-5)
    assert b_scalar[0]["gender"] == name2demo.predict_gender("Maria", "Garcia")["gender"]

    # Polars DataFrame / LazyFrame parity
    df = pl.DataFrame(
        {
            "first": firsts,
            "last": lasts,
            "zip": [str(z) for z in zips],
            "county": [str(c) for c in counties],
            "state": states,
        }
    )
    out_pl = (
        df.lazy()
        .select(
            r=name2demo.predict_race(
                pl.col("first"),
                pl.col("last"),
                zip=pl.col("zip"),
                county=pl.col("county"),
                state=pl.col("state"),
                include_geo_level=True,
            ),
            b=name2demo.predict(
                pl.col("first"),
                pl.col("last"),
                zip=pl.col("zip"),
                county=pl.col("county"),
                state=pl.col("state"),
                include_geo_level=True,
            ),
        )
        .collect()
    )
    for i, exp in enumerate(r_scalar):
        got_r = out_pl["r"].to_list()[i]
        assert got_r["race"] == exp["race"]
        assert got_r["geo_level"] == exp["geo_level"]
        if exp["prob_white"] is not None:
            assert got_r["prob_white"] == pytest.approx(exp["prob_white"], abs=1e-5)

    # Geographic Bayesian shift: same ambiguous name shifts toward neighborhood prior
    p_name_only = name2demo.predict_race("Jordan", "Taylor")
    p_harlem = name2demo.predict_race("Jordan", "Taylor", zip="10027")
    p_beverly = name2demo.predict_race("Jordan", "Taylor", zip="90210")
    assert p_harlem["prob_black"] > p_name_only["prob_black"]
    assert p_beverly["prob_white"] > p_harlem["prob_white"]


def test_polars_bifsg_numeric_broadcast_zerorow_prior_smoothing_threshold() -> None:
    df = pl.DataFrame(
        {
            "first": ["Maria", "Wei", "Ada"],
            "last": ["Garcia", "Chen", "Lovelace"],
            "full_name": ["Maria Garcia", "Wei Chen", "Ada Lovelace"],
            "zip_i32": pl.Series([601, 99999, None], dtype=pl.Int32),
            "county_f64": pl.Series([float("nan"), 37063.0, float("nan")], dtype=pl.Float64),
        }
    )

    out = (
        df.lazy()
        .with_columns(
            bifsg=name2demo.predict_race(
                pl.col("first"),
                pl.col("last"),
                zip=pl.col("zip_i32"),
                county=pl.col("county_f64"),
                state=pl.lit("NC"),
                include_geo_level=True,
            ),
            full_bifsg=name2demo.predict_race(
                full_name=pl.col("full_name"),
                zip=pl.col("zip_i32"),
                county=pl.col("county_f64"),
                state=pl.lit("NC"),
                include_geo_level=True,
            ),
            geo_only=name2demo.predict_race(
                county=pl.col("county_f64"),
                state=pl.lit("NC"),
                include_geo_level=True,
            ),
            expr_ns=pl.col("first").name2demo.predict_race(
                "last",
                zip="zip_i32",
                county="county_f64",
                include_geo_level=True,
                threshold=1.01,
            ),
            expr_lit_int=name2demo.expr.predict_race(
                "first",
                "last",
                zip=2138,
                include_geo_level=True,
            ),
            sm0=name2demo.predict_race(
                pl.col("first"),
                pl.col("last"),
                zip=pl.col("zip_i32"),
                smoothing=0.0,
            ),
            sm05=name2demo.predict_race(
                pl.col("first"),
                pl.col("last"),
                zip=pl.col("zip_i32"),
                smoothing=0.5,
            ),
            prior_list=name2demo.predict_race(
                pl.col("first"),
                pl.col("last"),
                prior=[1, 4, 1, 1, 1],
            ),
            prior_dict=name2demo.predict_race(
                pl.col("first"),
                pl.col("last"),
                prior={"white": 0.125, "black": 0.5, "hispanic": 0.125, "api": 0.125, "other": 0.125},
            ),
            prior_18=name2demo.predict_race(pl.col("first"), pl.col("last"), prior="us_18plus"),
            prior_all=name2demo.predict_race(pl.col("first"), pl.col("last"), prior="us_all"),
        )
        .collect()
    )

    assert out["bifsg"].equals(out["full_bifsg"])
    assert out["bifsg"].struct.field("geo_level").to_list() == ["zip", "county", "state"]
    assert out["geo_only"].struct.field("geo_level").to_list() == ["state", "county", "state"]
    assert out["expr_lit_int"].struct.field("geo_level").to_list() == ["zip", "zip", "zip"]

    # Threshold turns label to "unknown" while preserving probabilities and geo_level
    assert out["expr_ns"].struct.field("race").to_list() == ["unknown", "unknown", "unknown"]
    assert out["expr_ns"].struct.field("geo_level").to_list() == ["zip", "county", "none"]
    assert out["expr_ns"].struct.field("prob_white").null_count() == 0

    # Custom prior normalization parity between unnormalized list and normalized dict
    assert out["prior_list"].equals(out["prior_dict"])
    # Custom black-heavy prior shifts prob_black upward vs default
    p_default = name2demo.predict_race("Ada", "Lovelace")["prob_black"]
    p_custom = out["prior_list"].struct.field("prob_black").to_list()[2]
    assert p_custom > p_default
    # us_18plus and us_all priors produce distinct finite probabilities
    assert not out["prior_18"].equals(out["prior_all"])

    # Smoothing=0.0 vs 0.5 remain finite and sum to 1.0 (ZCTA 00601 has tiny/zero cells)
    for col in ("sm0", "sm05"):
        rows = out[col].to_list()
        for r in rows:
            _assert_probs_valid(r)
    assert out["sm0"].to_list()[0]["prob_white"] != out["sm05"].to_list()[0]["prob_white"]

    # Polars Series + scalar broadcast & geo-only Series
    s_res = name2demo.predict_race(
        df["first"], df["last"], state="NC", include_geo_level=True
    )
    assert s_res.struct.field("geo_level").to_list() == ["state", "state", "state"]
    s_geo_only = name2demo.predict_race(
        county=pl.Series("county", ["37063", "06037"]), include_geo_level=True
    )
    assert s_geo_only.struct.field("geo_level").to_list() == ["county", "county"]
    s_ns_geo = df["first"].name2demo.predict_race(
        df["last"], zip=2138, include_geo_level=True
    )
    assert s_ns_geo.struct.field("geo_level").to_list() == ["zip", "zip", "zip"]

    # DataFrame / LazyFrame .name2demo namespaces with auto_geo, threshold, and geo-only
    df_named = pl.DataFrame(
        {
            "first_name": ["Ada", "Maria"],
            "last_name": ["Lovelace", "Garcia"],
            "zip_code": [2138, 27601],
        }
    )
    auto_out = df_named.lazy().name2demo.predict(auto_geo=True, include_geo_level=True).collect()
    assert "geo_level" in auto_out.columns
    assert auto_out["geo_level"].to_list() == ["zip", "zip"]
    auto_race_thr = (
        df_named.lazy()
        .name2demo.predict_race(auto_geo=True, include_geo_level=True, threshold=1.01)
        .collect()
    )
    assert auto_race_thr["race"].to_list() == ["unknown", "unknown"]
    assert auto_race_thr["geo_level"].to_list() == ["zip", "zip"]

    geo_only_df = pl.DataFrame({"county_fips": [37063, 6037]}).name2demo.predict_race(
        auto_geo=True, include_geo_level=True, prefix="g_"
    )
    assert geo_only_df["g_geo_level"].to_list() == ["county", "county"]
    assert geo_only_df["g_race"].null_count() == 0

    # 0-row DataFrame & LazyFrame
    zero_df = df.head(0)
    z_out = zero_df.lazy().with_columns(
        r=name2demo.predict_race(
            pl.col("first"),
            pl.col("last"),
            zip=pl.col("zip_i32"),
            include_geo_level=True,
        ),
        b=name2demo.predict(
            pl.col("first"),
            pl.col("last"),
            zip=pl.col("zip_i32"),
            include_geo_level=True,
        ),
    ).collect()
    assert z_out.height == 0
    assert "geo_level" in [f.name for f in z_out.schema["r"].fields]
    assert "geo_level" in [f.name for f in z_out.schema["b"].fields]

    # BISG surname+zip, first-only+zip, and full_name predict() with geo
    bisg_s = name2demo.predict_race("Garcia", zip="10027", include_geo_level=True)
    assert bisg_s["geo_level"] == "zip"
    _assert_probs_valid(bisg_s)
    first_only_s = name2demo.predict_race(first="Maria", zip=2138, include_geo_level=True)
    assert first_only_s["geo_level"] == "zip"
    _assert_probs_valid(first_only_s)
    both_full = name2demo.predict("Maria Garcia", zip="02138", include_geo_level=True)
    assert both_full["geo_level"] == "zip"
    assert both_full["gender"] == "female"
    _assert_probs_valid(both_full)


def test_prior_and_smoothing_validation() -> None:
    with pytest.raises(ValueError, match="Unknown prior"):
        name2demo.predict_race("Ada", "Lovelace", prior="invalid_preset")
    with pytest.raises(ValueError, match="5 elements"):
        name2demo.predict_race("Ada", "Lovelace", prior=[0.5, 0.5])
    with pytest.raises(ValueError, match=">= 0"):
        name2demo.predict_race("Ada", "Lovelace", prior=[-0.1, 0.5, 0.2, 0.2, 0.2])
    with pytest.raises(ValueError, match="positive sum"):
        name2demo.predict_race("Ada", "Lovelace", prior=[0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="exact keys"):
        name2demo.predict_race("Ada", "Lovelace", prior={"white": 0.5, "black": 0.5})
    with pytest.raises(ValueError, match="smoothing"):
        name2demo.predict_race("Ada", "Lovelace", smoothing=-1.0)


def test_pandas_bifsg_series_dataframe_and_broadcast() -> None:
    idx = ["id1", "id2", "id3"]
    pdf = pd.DataFrame(
        {
            "first": pd.Series(["Maria", "Wei", "Ada"], index=idx),
            "last": pd.Series(["Garcia", "Chen", "Lovelace"], index=idx),
            "zip": pd.Series([27601, pd.NA, 2138], dtype="Int64", index=idx),
            "county_fips": pd.Series([np.nan, 6037.0, np.nan], dtype="float64", index=idx),
        },
        index=idx,
    )

    # Top-level function with scalar str & scalar int broadcast
    r_state = name2demo.predict_race(
        pdf["first"], pdf["last"], state="NC", include_geo_level=True
    )
    assert list(r_state.index) == idx
    assert r_state["geo_level"].tolist() == ["state", "state", "state"]

    r_zip_int = name2demo.predict_race(
        pdf["first"], pdf["last"], zip=2138, include_geo_level=True
    )
    assert r_zip_int["geo_level"].tolist() == ["zip", "zip", "zip"]

    # Geo-only Pandas Series call
    r_geo_only = name2demo.predict_race(
        zip=pdf["zip"], county=pdf["county_fips"], include_geo_level=True
    )
    assert list(r_geo_only.index) == idx
    assert r_geo_only["geo_level"].tolist() == ["zip", "county", "zip"]

    # Series accessor
    s_acc = pdf["first"].name2demo.predict(
        pdf["last"], zip=pdf["zip"], county=pdf["county_fips"], include_geo_level=True
    )
    assert list(s_acc.index) == idx
    assert s_acc["geo_level"].tolist() == ["zip", "county", "zip"]

    # DataFrame accessor with auto_geo + threshold + joint predict
    df_acc = pdf.name2demo.predict_race(
        auto_geo=True, include_geo_level=True, threshold=1.01, prefix="b_"
    )
    assert list(df_acc.index) == idx
    assert df_acc["b_race"].tolist() == ["unknown", "unknown", "unknown"]
    assert df_acc["b_geo_level"].tolist() == ["zip", "county", "zip"]

    df_both_acc = pdf.name2demo.predict(auto_geo=True, include_geo_level=True)
    assert "gender" in df_both_acc.columns and "race" in df_both_acc.columns
    assert df_both_acc["geo_level"].tolist() == ["zip", "county", "zip"]

    # 0-row Pandas Series with scalar broadcast
    empty_s = pd.Series([], dtype="str")
    empty_res = name2demo.predict_race(empty_s, empty_s, state="NC", include_geo_level=True)
    assert len(empty_res) == 0
    assert "geo_level" in empty_res.columns


def test_predict_file_bifsg_and_auto_geo(tmp_path: Path) -> None:
    df_in = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "first_name": ["Maria", "Jordan", "Wei"],
            "last_name": ["Garcia", "Taylor", "Chen"],
            "zip_code": [27601, 10027, 99999],
            "county_fips": ["37183", "36061", "06037"],
            "state_abbr": ["NC", "NY", "CA"],
        }
    )
    csv_in = tmp_path / "voters.csv"
    csv_out = tmp_path / "voters_scored.csv"
    df_in.write_csv(csv_in)

    # Default auto_geo=False remains name-only (backward compatible)
    name_only = name2demo.predict_file(csv_in)
    assert "geo_level" not in name_only.columns

    # auto_geo=True detects zip_code, county_fips, state_abbr
    bifsg = name2demo.predict_file(
        csv_in,
        output=csv_out,
        auto_geo=True,
        include_geo_level=True,
        smoothing=0.5,
    )
    assert csv_out.exists()
    assert bifsg["geo_level"].to_list() == ["zip", "zip", "county"]
    assert bifsg["prob_black"][1] > name_only["prob_black"][1]

    # Geo-only file with tasks=("race",)
    geo_csv = tmp_path / "geo_only.csv"
    pl.DataFrame({"zcta": [2138, 90210]}).write_csv(geo_csv)
    geo_res = name2demo.predict_file(
        geo_csv,
        tasks=("race",),
        auto_geo=True,
        include_geo_level=True,
        return_pandas=True,
    )
    assert isinstance(geo_res, pd.DataFrame)
    assert geo_res["geo_level"].tolist() == ["zip", "zip"]


def test_cli_bifsg_single_and_file_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc1 = cli_main(["Maria Garcia", "--zip", "02138", "--include-geo-level"])
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "geo_level=zip" in out1
    assert "US Race:" in out1

    rc2 = cli_main(
        [
            "--first",
            "Jordan",
            "--last",
            "Taylor",
            "--county",
            "37063",
            "--state",
            "NC",
            "--tasks",
            "race",
            "--smoothing",
            "0.5",
            "--include-geo-level",
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "geo_level=county" in out2
    assert "Gender:" not in out2

    # Geo-only single invocation
    rc3 = cli_main(["--zip", "02138", "--tasks", "race", "--include-geo-level"])
    assert rc3 == 0
    out3 = capsys.readouterr().out
    assert "geo_level=zip" in out3

    # File mode with --auto-geo --include-geo-level
    csv_in = tmp_path / "cli_in.csv"
    csv_out = tmp_path / "cli_out.csv"
    pl.DataFrame(
        {
            "first_name": ["Ada", "Maria"],
            "last_name": ["Lovelace", "Garcia"],
            "zip": [2138, 27601],
        }
    ).write_csv(csv_in)
    rc4 = cli_main(
        [str(csv_in), "--auto-geo", "--include-geo-level", "-o", str(csv_out)]
    )
    assert rc4 == 0
    reloaded = pl.read_csv(csv_out)
    assert reloaded["geo_level"].to_list() == ["zip", "zip"]


def test_top_level_exports() -> None:
    for attr in (
        "geo_info",
        "lookup_geo",
        "estimate_group_shares",
        "estimate_disparity",
        "proxy_diagnostics",
        "calibration_summary",
    ):
        assert hasattr(name2demo, attr)
        assert callable(getattr(name2demo, attr))


def test_numpy_scalars_and_mixed_sequences_regression() -> None:
    # 0-D NumPy scalars / arrays must NOT be misclassified as sequences
    g_np = name2demo.lookup_geo(zip=np.int64(2138))
    assert g_np["geo_level"] == "zip"
    assert g_np["geo_code"] == "02138"
    assert name2demo.lookup_geo(zip=np.array(2138)) == g_np
    assert name2demo.lookup_geo(zip=np.float64(2138.0)) == g_np

    r_np_scalar = name2demo.predict_race(
        "Ada", "Lovelace", zip=np.int64(2138), include_geo_level=True
    )
    assert r_np_scalar["geo_level"] == "zip"
    b_np_scalar = name2demo.predict(
        "Ada", "Lovelace", zip=np.int64(2138), include_geo_level=True
    )
    assert b_np_scalar["geo_level"] == "zip"

    r_pl_np = name2demo.predict_race(
        pl.Series("first", ["Ada"]),
        pl.Series("last", ["Lovelace"]),
        zip=np.int64(2138),
        include_geo_level=True,
    )
    assert r_pl_np.struct.field("geo_level").to_list() == ["zip"]
    assert r_pl_np.struct.field("prob_white").to_list()[0] == pytest.approx(
        r_np_scalar["prob_white"], abs=1e-5
    )

    r_pd_np = name2demo.predict_race(
        pd.Series(["Ada"]),
        pd.Series(["Lovelace"]),
        zip=np.int64(2138),
        include_geo_level=True,
    )
    assert r_pd_np["geo_level"].tolist() == ["zip"]
    assert r_pd_np["prob_white"].iloc[0] == pytest.approx(
        r_np_scalar["prob_white"], abs=1e-5
    )

    # 1-D NumPy array still works as sequence
    g_arr = name2demo.lookup_geo(zip=np.array([2138, 90210]))
    assert [r["geo_code"] for r in g_arr] == ["02138", "90210"]

    # Mixed-type lists & pd.NA / pd.Series passed alongside pl.Series
    r_mixed_list = name2demo.predict_race(
        pl.Series("first", ["Maria", "Wei", "Ada"]),
        zip=[2138, "99999", None],
        include_geo_level=True,
    )
    assert r_mixed_list.struct.field("geo_level").to_list() == ["zip", "none", "none"]

    r_pd_na_list = name2demo.predict_race(
        pl.Series("first", ["Maria", "Wei"]),
        last=[pd.NA, "Chen"],
        zip=[2138, pd.NA],
        include_geo_level=True,
    )
    assert r_pd_na_list.struct.field("geo_level").to_list() == ["zip", "none"]

    r_pd_series_geo = name2demo.predict_race(
        pl.Series("first", ["Maria", "Wei"]),
        zip=pd.Series([2138, pd.NA], dtype="Int64"),
        include_geo_level=True,
    )
    assert r_pd_series_geo.struct.field("geo_level").to_list() == ["zip", "none"]


def test_hierarchical_parent_geo_smoothing_tiny_tracts_and_zips() -> None:
    # Tiny Puerto Rico tract (72033980001, pop18=2, 100% Hispanic) shrinks toward Cataño Municipio
    # (72033, ~98.9% Hispanic) rather than the national 18+ average.
    r_pr = name2demo.predict_race(tract="72033980001", include_geo_level=True)
    assert r_pr["geo_level"] == "tract"
    _assert_probs_valid(r_pr)
    assert r_pr["prob_hispanic"] > 0.99
    assert r_pr["prob_white"] < 0.01

    # Tiny Tunica County, MS tract (28143980000, pop18=2, 0 White, 0 Black) shrinks toward
    # 73.4%-Black Tunica County (28143) rather than the majority-White national mean.
    r_ms = name2demo.predict_race(tract="28143980000", include_geo_level=True)
    assert r_ms["geo_level"] == "tract"
    _assert_probs_valid(r_ms)
    assert r_ms["prob_black"] > r_ms["prob_white"]

    # Zip with state hint shrinks toward its state prior, whereas ZIP-only falls back to US prior.
    r_zip_pr = name2demo.predict_race(zip="00601", state="PR", smoothing=100.0)
    r_zip_us = name2demo.predict_race(zip="00601", smoothing=100.0)
    _assert_probs_valid(r_zip_pr)
    _assert_probs_valid(r_zip_us)
    assert r_zip_pr["prob_hispanic"] > r_zip_us["prob_hispanic"]
    assert r_zip_pr["prob_white"] < r_zip_us["prob_white"]
