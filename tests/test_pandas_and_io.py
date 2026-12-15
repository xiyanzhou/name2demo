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


def test_predict_file_xlsx_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")

    src_pdf = pd.DataFrame(
        {
            "respondent_id": [1, 2, 3, 4],
            "first_name": ["Ada", "Dr. José", "Wei", None],
            "last_name": ["Lovelace", "De La Cruz", "Chen", None],
            "score": [1.5, float("nan"), 2.0, float("nan")],
            "empty_note": [None, None, None, None],
        }
    )
    xlsx_in = tmp_path / "people.xlsx"
    xlsx_out = tmp_path / "people_out.xlsx"
    src_pdf.to_excel(xlsx_in, index=False)

    df_xlsx = name2demo.predict_file(xlsx_in, output=xlsx_out)
    assert isinstance(df_xlsx, pl.DataFrame)
    assert xlsx_out.exists()
    assert len(df_xlsx) == 4
    assert df_xlsx["gender"].to_list()[:3] == ["female", "male", "male"]
    assert df_xlsx["gender"][3] is None
    assert df_xlsx["race"][1] == "hispanic"
    assert df_xlsx["race"][3] is None

    reloaded = pd.read_excel(xlsx_out)
    assert len(reloaded) == 4
    assert reloaded["gender"].iloc[0] == "female"
    assert pd.isna(reloaded["gender"].iloc[3])
    assert "prob_hispanic" in reloaded.columns

    pdf_out = name2demo.predict_file(xlsx_in, return_pandas=True)
    assert isinstance(pdf_out, pd.DataFrame)
    assert len(pdf_out) == 4
    assert pdf_out["gender"].iloc[:3].tolist() == ["female", "male", "male"]
    assert pd.isna(pdf_out["gender"].iloc[3])


def test_predict_file_dta_roundtrip(tmp_path: Path) -> None:
    src_pdf = pd.DataFrame(
        {
            "respondent_id": [1, 2, 3, 4],
            "first_name": ["Ada", "Dr. José", "Wei", ""],
            "last_name": ["Lovelace", "De La Cruz", "Chen", ""],
            "age": [36.0, float("nan"), 41.0, 29.0],
            "group": pd.Categorical(["a", "b", "a", None]),
        }
    )
    dta_in = tmp_path / "people.dta"
    dta_out = tmp_path / "people_out.dta"
    src_pdf.to_stata(dta_in, write_index=False, version=118)

    df_dta = name2demo.predict_file(dta_in, output=dta_out)
    assert isinstance(df_dta, pl.DataFrame)
    assert dta_out.exists()
    assert len(df_dta) == 4
    assert df_dta["gender"].to_list()[:3] == ["female", "male", "male"]
    assert df_dta["gender"][3] is None
    assert df_dta["race"][1] == "hispanic"
    assert df_dta["race"][3] is None

    reloaded = pd.read_stata(dta_out)
    assert len(reloaded) == 4
    assert reloaded["gender"].iloc[:3].tolist() == ["female", "male", "male"]
    assert reloaded["gender"].iloc[3] == ""
    assert "prob_female" in reloaded.columns
    assert "prob_hispanic" in reloaded.columns

    # All-empty name columns should still round-trip cleanly to Stata
    empty_names_in = tmp_path / "empty_names.dta"
    empty_names_out = tmp_path / "empty_names_out.dta"
    pd.DataFrame({"first_name": ["", ""], "last_name": ["", ""]}).to_stata(
        empty_names_in, write_index=False, version=118
    )
    empty_res = name2demo.predict_file(empty_names_in, output=empty_names_out)
    assert empty_names_out.exists()
    assert empty_res["gender"].null_count() == 2
    assert empty_res["race"].null_count() == 2


def test_io_pandas_polars_fallback_dtypes() -> None:
    from name2demo._io import _pandas_to_pl, _pl_to_pandas

    pdf = pd.DataFrame(
        {
            "str_nan": pd.Series(["Ada", None], dtype="str"),
            "str_na": pd.Series(["José", pd.NA], dtype="string"),
            "nullable_int": pd.Series([1, pd.NA], dtype="Int64"),
            "nullable_float": pd.Series([1.5, pd.NA], dtype="Float64"),
            "nullable_bool": pd.Series([True, pd.NA], dtype="boolean"),
            "mixed_zip": pd.Series([20001, "02138"], dtype=object),
            "all_nan_float": pd.Series([float("nan"), float("nan")], dtype="float64"),
        }
    )
    pl_df = _pandas_to_pl(pdf)
    assert pl_df.schema["str_nan"] == pl.String
    assert pl_df["str_nan"].to_list() == ["Ada", None]
    assert pl_df["str_na"].to_list() == ["José", None]
    assert pl_df.schema["nullable_int"] == pl.Int64
    assert pl_df["nullable_int"].to_list() == [1, None]
    assert pl_df.schema["nullable_float"] == pl.Float64
    assert pl_df["nullable_float"].to_list() == [1.5, None]
    assert pl_df.schema["nullable_bool"] == pl.Boolean
    assert pl_df["nullable_bool"].to_list() == [True, None]
    assert pl_df.schema["mixed_zip"] == pl.String
    assert pl_df["mixed_zip"].to_list() == ["20001", "02138"]
    assert pl_df.schema["all_nan_float"] == pl.Float64
    assert pl_df["all_nan_float"].to_list() == [None, None]

    roundtrip_pdf = _pl_to_pandas(pl_df)
    assert list(roundtrip_pdf.columns) == list(pdf.columns)
    assert roundtrip_pdf["mixed_zip"].tolist() == ["20001", "02138"]

    # Empty DataFrame preservation
    empty_pl = _pandas_to_pl(pdf.iloc[0:0])
    assert len(empty_pl) == 0
    assert empty_pl.schema["nullable_bool"] == pl.Boolean
    assert empty_pl.schema["nullable_int"] == pl.Int64
    assert empty_pl.schema["nullable_float"] == pl.Float64
    assert empty_pl.schema["str_na"] == pl.String
    empty_pdf = _pl_to_pandas(empty_pl)
    assert len(empty_pdf) == 0
    assert list(empty_pdf.columns) == list(pdf.columns)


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
