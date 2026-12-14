"""Tests for Pandas integration, scalar/list wrappers, file I/O, and CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import name2demo
from name2demo.cli import main as cli_main


def _assert_records_close(got: list[dict], expected: list[dict], abs_tol: float = 1e-6) -> None:
    assert len(got) == len(expected)
    for row_g, row_e in zip(got, expected):
        assert row_g.keys() == row_e.keys()
        for k, ve in row_e.items():
            vg = row_g[k]
            if isinstance(ve, float):
                assert vg == pytest.approx(ve, abs=abs_tol), f"mismatch on key {k!r}: {vg} != {ve}"
            else:
                assert vg == ve


def test_scalar_list_polars_pandas_exact_parity() -> None:
    firsts = ["Dr. José", "Mary", "Ada", None, ""]
    lasts = ["Nuñez", "O'Connor", "Lovelace", None, ""]

    # Scalar
    g_scalar = [name2demo.predict_gender(f) for f in firsts]
    r_scalar = [name2demo.predict_race(f, l) for f, l in zip(firsts, lasts)]

    # List
    g_list = name2demo.predict_gender(firsts)
    r_list = name2demo.predict_race(firsts, lasts)
    _assert_records_close(g_list, g_scalar)
    _assert_records_close(r_list, r_scalar)

    # Polars Series
    g_pl = name2demo.predict_gender(pl.Series("first", firsts)).to_list()
    r_pl = name2demo.predict_race(
        pl.Series("first", firsts), pl.Series("last", lasts)
    ).to_list()
    _assert_records_close(g_pl, g_scalar)
    _assert_records_close(r_pl, r_scalar)

    # Pandas Series with custom index and NaN / pd.NA
    idx = [101, 102, 103, 104, 105]
    s_f = pd.Series(["Dr. José", "Mary", "Ada", float("nan"), ""], index=idx)
    s_l = pd.Series(["Nuñez", "O'Connor", "Lovelace", pd.NA, ""], index=idx)

    g_pd = name2demo.predict_gender(s_f)
    r_pd = name2demo.predict_race(s_f, s_l)
    assert list(g_pd.index) == idx
    assert list(r_pd.index) == idx

    for i in range(3):
        assert g_pd.iloc[i]["gender"] == g_scalar[i]["gender"]
        assert g_pd.iloc[i]["prob_female"] == pytest.approx(g_scalar[i]["prob_female"], abs=1e-6)
        assert r_pd.iloc[i]["race"] == r_scalar[i]["race"]
        assert r_pd.iloc[i]["prob_hispanic"] == pytest.approx(
            r_scalar[i]["prob_hispanic"], abs=1e-6
        )

    assert pd.isna(g_pd.iloc[3]["gender"])
    assert pd.isna(g_pd.iloc[4]["gender"])
    assert pd.isna(r_pd.iloc[3]["race"])
    assert pd.isna(r_pd.iloc[4]["race"])


def test_pandas_accessors_series_and_dataframe() -> None:
    pdf = pd.DataFrame(
        {
            "fname": ["Ada", "José", "Wei"],
            "lname": ["Lovelace", "Nuñez", "Chen"],
            "author": ["Ada Lovelace", "Nuñez, Dr. José", "Chen, Wei"],
        },
        index=["r1", "r2", "r3"],
    )

    # Series accessors
    g_s = pdf["fname"].name2demo.predict_gender()
    assert list(g_s.index) == ["r1", "r2", "r3"]
    assert list(g_s.columns) == ["gender", "prob_female", "prob_male", "confidence"]

    r_s = pdf["fname"].name2demo.predict_race(pdf["lname"])
    assert list(r_s.index) == ["r1", "r2", "r3"]
    assert "prob_api" in r_s.columns

    both_full = pdf["author"].name2demo.predict()
    assert "gender" in both_full.columns and "race" in both_full.columns

    # DataFrame accessors (auto-detects fname/lname!)
    out_auto = pdf.name2demo.predict()
    assert list(out_auto.index) == ["r1", "r2", "r3"]
    assert "gender" in out_auto.columns
    assert "race" in out_auto.columns
    assert "fname" in out_auto.columns  # preserves original columns

    # DataFrame accessor with full_name matches separate first/last!
    out_full = pdf.name2demo.predict(full_name="author")
    assert out_full["gender"].tolist() == out_auto["gender"].tolist()
    assert out_full["race"].tolist() == out_auto["race"].tolist()


def test_predict_file_csv_tsv_parquet_ndjson(tmp_path: Path) -> None:
    src = pl.DataFrame(
        {
            "respondent_id": [1, 2, 3],
            "first_name": ["Ada", "Dr. José", "Wei"],
            "last_name": ["Lovelace", "De La Cruz", "Chen"],
        }
    )

    csv_in = tmp_path / "people.csv"
    csv_out = tmp_path / "people_out.csv"
    src.write_csv(csv_in)

    # Auto-detect first_name / last_name and write output CSV
    df_csv = name2demo.predict_file(csv_in, output=csv_out)
    assert csv_out.exists()
    reloaded = pl.read_csv(csv_out)
    assert len(reloaded) == 3
    assert "prob_female" in reloaded.columns
    assert "prob_hispanic" in reloaded.columns
    assert df_csv["gender"].to_list() == reloaded["gender"].to_list()

    # Parquet + return_pandas=True
    pq_in = tmp_path / "people.parquet"
    pq_out = tmp_path / "people_out.parquet"
    src.write_parquet(pq_in)
    pdf = name2demo.predict_file(pq_in, output=pq_out, return_pandas=True)
    assert isinstance(pdf, pd.DataFrame)
    assert pq_out.exists()
    assert len(pl.read_parquet(pq_out)) == 3

    # TSV + full_name auto-detect (including space-separated Excel-style headers)
    tsv_in = tmp_path / "authors.tsv"
    pl.DataFrame(
        {"Full Name": ["Smith, John A.", "De La Cruz, Dr. María Elena Jr."]}
    ).write_csv(tsv_in, separator="\t")
    df_tsv = name2demo.predict_file(tsv_in)
    assert len(df_tsv) == 2
    assert df_tsv["race"].null_count() == 0

    # NDJSON
    nd_in = tmp_path / "people.ndjson"
    src.write_ndjson(nd_in)
    df_nd = name2demo.predict_file(nd_in, tasks=("gender",))
    assert "gender" in df_nd.columns
    assert "race" not in df_nd.columns


def test_predict_file_helpful_error_on_unknown_columns(tmp_path: Path) -> None:
    bad_csv = tmp_path / "mystery.csv"
    pl.DataFrame({"col_a": ["Ada"], "col_b": ["Lovelace"]}).write_csv(bad_csv)
    with pytest.raises(ValueError, match="Available columns"):
        name2demo.predict_file(bad_csv)


def test_cli_single_name_and_file_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["Ada Lovelace"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Gender:" in captured
    assert "US Race:" in captured

    rc2 = cli_main(["--first", "Maria", "--last", "Garcia", "--tasks", "race"])
    assert rc2 == 0
    captured2 = capsys.readouterr().out
    assert "US Race:" in captured2
    assert "Gender:" not in captured2

    csv_in = tmp_path / "in.csv"
    csv_out = tmp_path / "out.csv"
    pl.DataFrame({"fname": ["Ada", "José"], "lname": ["Lovelace", "Nuñez"]}).write_csv(csv_in)
    rc3 = cli_main([str(csv_in), "--first", "fname", "--last", "lname", "-o", str(csv_out)])
    assert rc3 == 0
    assert csv_out.exists()
    out_df = pl.read_csv(csv_out)
    assert len(out_df) == 2
    assert "gender" in out_df.columns and "race" in out_df.columns
