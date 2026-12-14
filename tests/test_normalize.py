"""Tests for Rust Unicode normalization and smart full-name splitting."""

from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

import name2demo


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("José", "jose"),
        ("Nuñez", "nunez"),
        ("François", "francois"),
        ("Müller", "muller"),
        ("Zoë", "zoe"),
        ("Łukasz", "lukasz"),
        ("Øystein", "oystein"),
        ("Weiß", "weiss"),
        ("Æthelred", "aethelred"),
        ("Cœur", "coeur"),
        ("Đorđe", "dorde"),
        ("İstanbul", "istanbul"),
        ("O'Connor", "o'connor"),
        ("O\u2019Connor", "o'connor"),
        ("D'Angelo", "d'angelo"),
        ("Jean-Luc", "jean-luc"),
        ("García\u2013López", "garcia-lopez"),
        ("De La Cruz", "de la cruz"),
        ("  van   der   Berg  ", "van der berg"),
        ("St. Clair", "st clair"),
        ("--Smith--", "smith"),
        ("Jean--Luc", "jean-luc"),
        ("Dr. José Nuñez", "jose nunez"),
        ("Dr.John", "john"),
        ("Mr. Robert Downey Jr.", "robert downey"),
        ("Mrs. Jane Smith, Ph.D.", "jane smith"),
        ("Ms. Emily Chen, M.D.", "emily chen"),
        ("Prof. Dr. María De La Cruz III", "maria de la cruz"),
        ("John Smith, Jr., M.D.", "john smith"),
        ("William Gates IV", "william gates"),
        ("Henry Ford II", "henry ford"),
        ("Martin Luther King Sr.", "martin luther king"),
        # Real surnames/names that must NOT be stripped
        ("Do", "do"),
        ("Ma", "ma"),
        ("Li", "li"),
        ("Nguyen", "nguyen"),
        ("JD", "jd"),
        ("J.R. Smith", "jr smith"),
        # Empty / punctuation / non-Latin
        ("", ""),
        ("   \t\n  ", ""),
        ("---", ""),
        ("12345", ""),
        ("Dr.", ""),
        ("Ph.D.", ""),
        ("Mr. Jr.", ""),
        ("张伟", ""),
    ],
)
def test_normalize_name_edge_cases(raw: str, expected: str) -> None:
    assert name2demo.normalize_name(raw) == expected


def test_normalize_name_polars_and_pandas_parity() -> None:
    raw = ["Dr. José Nuñez Ph.D.", "O'Connor", "De La Cruz, III", None, "", "   "]
    df = pl.DataFrame({"name": raw})
    out_pl = df.select(pl.col("name").name2demo.normalize())["name"].to_list()
    assert out_pl == ["jose nunez", "o'connor", "de la cruz", None, "", ""]

    s_pl = pl.Series("name", raw).name2demo.normalize()
    assert s_pl.to_list() == out_pl

    s_pd = pd.Series(raw, index=[10, 20, 30, 40, 50, 60], name="name")
    out_pd = s_pd.name2demo.normalize()
    assert list(out_pd.index) == [10, 20, 30, 40, 50, 60]
    assert out_pd.iloc[0] == "jose nunez"
    assert out_pd.iloc[1] == "o'connor"
    assert out_pd.iloc[2] == "de la cruz"
    assert pd.isna(out_pd.iloc[3])
    assert out_pd.iloc[4] == ""
    assert out_pd.iloc[5] == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Ada Lovelace", ("ada", "lovelace")),
        ("Smith, John A.", ("john", "smith")),
        ("Smith, John A., Jr.", ("john", "smith")),
        ("John Smith, Jr., Ph.D.", ("john", "smith")),
        ("Dr. María Elena De La Cruz Jr.", ("maria", "de la cruz")),
        ("J. Robert Oppenheimer", ("robert", "oppenheimer")),
        ("Oppenheimer, J. Robert", ("robert", "oppenheimer")),
        ("Ludwig van Beethoven", ("ludwig", "van beethoven")),
        ("Madonna", ("madonna", "")),
        ("   ", ("", "")),
    ],
)
def test_split_full_name_edge_cases(raw: str, expected: tuple[str, str]) -> None:
    assert name2demo.split_full_name(raw) == expected


def test_split_full_name_polars_and_pandas() -> None:
    names = ["Smith, John A.", "Dr. María Elena De La Cruz Jr.", "Madonna", None, ""]
    df = pl.DataFrame({"full": names})
    res = df.select(split=pl.col("full").name2demo.split_full_name()).unnest("split")
    assert res["first"].to_list() == ["john", "maria", "madonna", None, None]
    assert res["last"].to_list() == ["smith", "de la cruz", None, None, None]

    pdf = pd.Series(names, index=["a", "b", "c", "d", "e"]).name2demo.split_full_name()
    assert list(pdf.index) == ["a", "b", "c", "d", "e"]
    assert pdf["first"].iloc[:3].tolist() == ["john", "maria", "madonna"]
    assert pd.isna(pdf["first"].iloc[3]) and pd.isna(pdf["first"].iloc[4])
    assert pdf["last"].iloc[:2].tolist() == ["smith", "de la cruz"]
    assert all(pd.isna(pdf["last"].iloc[i]) for i in (2, 3, 4))
