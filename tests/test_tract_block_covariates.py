"""Tests for Census 2020 Tract/Block-Group/Block lookups, N2DBLK01 cache, P12 age/sex, and party priors."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

import name2demo
from name2demo import _fetch
from name2demo import _name2demo as _rust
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


@pytest.fixture
def isolated_geo_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point NAME2DEMO_GEO_CACHE at a fresh temp dir and restore Rust cache state afterward."""
    cache_dir = tmp_path / "geo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("NAME2DEMO_GEO_CACHE", str(cache_dir))
    _fetch.set_geo_cache_dir(None)
    yield cache_dir
    _fetch.set_geo_cache_dir(None)


def test_geo_info_and_new_top_level_exports(isolated_geo_cache: Path) -> None:
    info = name2demo.geo_info()
    assert info["states"] == 52
    assert info["counties"] == 3221
    assert info["zctas"] == 33615
    assert info["tracts"] == 84761
    assert info["cached_block_states"] == []

    for attr in ("fetch_geo", "geo_cache_info", "register_geo_table"):
        assert attr in name2demo.__all__
        assert callable(getattr(name2demo, attr))


def test_tract_lookups_and_bifsg_offline() -> None:
    # 11-digit string, integer, float, Census GEOID, and wru-style 6-digit + county/state
    t_durham = name2demo.lookup_geo(tract="37063000101")
    t_geoid = name2demo.lookup_geo(tract="1400000US37063000101")
    t_split_county = name2demo.lookup_geo(tract="000101", county="37063")
    t_split_wru = name2demo.lookup_geo(tract="000101", county="063", state="NC")
    assert t_durham == t_geoid == t_split_county == t_split_wru
    assert t_durham["geo_level"] == "tract"
    assert t_durham["geo_code"] == "37063000101"
    assert t_durham["pop18"] == 2488
    assert t_durham["prob_black"] == pytest.approx(0.404334, abs=1e-4)
    _assert_probs_valid(t_durham)

    # Leading-zero-stripped integer/float tract in LA County (06037207303)
    t_la_str = name2demo.lookup_geo(tract="06037207303")
    t_la_int = name2demo.lookup_geo(tract=6037207303)
    t_la_flt = name2demo.lookup_geo(tract=6037207303.0)
    assert t_la_str == t_la_int == t_la_flt
    assert t_la_str["geo_level"] == "tract"
    assert t_la_str["geo_code"] == "06037207303"
    assert t_la_str["pop18"] == 2253
    assert t_la_str["prob_api"] == pytest.approx(0.266316, abs=1e-4)

    # Manhattan tract (36061013700)
    t_nyc = name2demo.lookup_geo(tract="36061013700")
    assert t_nyc["geo_level"] == "tract"
    assert t_nyc["pop18"] == 6536
    assert t_nyc["prob_white"] == pytest.approx(0.657435, abs=1e-4)

    # Hierarchical fallback: invalid tract -> zip -> county -> state -> none
    fb_zip = name2demo.lookup_geo(tract="37063999999", zip="02138", county="37063", state="NC")
    assert fb_zip["geo_level"] == "zip"
    assert fb_zip["geo_code"] == "02138"

    fb_county = name2demo.lookup_geo(tract="37063999999", zip="99999", county="37063", state="NC")
    assert fb_county["geo_level"] == "county"
    assert fb_county["geo_code"] == "37063"

    fb_state = name2demo.lookup_geo(tract="37063999999", zip="99999", county="99999", state="NC")
    assert fb_state["geo_level"] == "state"
    assert fb_state["geo_code"] == "37"

    # BIFSG tract shifts: Duke/Central Durham (85% Black) vs Manhattan vs LA
    r_duke = name2demo.predict_race("Jordan", "Taylor", tract="37063001501", include_geo_level=True)
    r_nyc = name2demo.predict_race("Jordan", "Taylor", tract="36061013700", include_geo_level=True)
    r_la = name2demo.predict_race("Jordan", "Taylor", tract="06037207303", include_geo_level=True)
    assert r_duke["geo_level"] == r_nyc["geo_level"] == r_la["geo_level"] == "tract"
    assert r_duke["prob_black"] > r_nyc["prob_black"]
    assert r_nyc["prob_white"] > r_duke["prob_white"]
    assert r_la["prob_api"] > r_duke["prob_api"]


def test_register_geo_table_and_six_level_hierarchy(isolated_geo_cache: Path) -> None:
    # 1. Build NC N2DBLK01 from Polars DataFrame with integer race counts
    nc_df = pl.DataFrame(
        {
            "geoid": [
                "370630001011",       # Block Group 1 (12 digits)
                "370630001012",       # Block Group 2 (12 digits)
                "370630001011001",    # Block 1001 in BG 1 (15 digits)
                "370630001012005",    # Block 2005 in BG 2 (15 digits)
            ],
            "white": [80, 10, 5, 10],
            "black": [10, 80, 5, 10],
            "hispanic": [5, 5, 85, 10],
            "api": [3, 3, 3, 65],
            "other": [2, 2, 2, 5],
        }
    )
    nc_path = name2demo.register_geo_table("NC", nc_df)
    assert nc_path == isolated_geo_cache / "37.n2dblk"
    assert nc_path.exists()

    # Verify exact N2DBLK01 header (<8sIIII = 24B) + records (<QI4H = 20B)
    raw = nc_path.read_bytes()
    magic, ver, st_fips, n_bgs, n_blocks = struct.unpack_from("<8sIIII", raw, 0)
    assert magic == b"N2DBLK01"
    assert ver == 1
    assert st_fips == 37
    assert n_bgs == 2
    assert n_blocks == 2
    assert len(raw) == 24 + 20 * (n_bgs + n_blocks)

    # 2. Build CA N2DBLK01 from Pandas DataFrame with probs + pop18 & unpadded ints
    ca_pdf = pd.DataFrame(
        {
            "geoid": [60372073031, 60372073031002],  # 11-digit & 14-digit CA codes
            "prob_white": [0.10, 0.05],
            "prob_black": [0.05, 0.05],
            "prob_hispanic": [0.20, 0.10],
            "prob_api": [0.60, 0.75],
            "prob_other": [0.05, 0.05],
            "pop18": [400, 120],
        }
    )
    ca_path = name2demo.register_geo_table("California", ca_pdf)
    assert ca_path == isolated_geo_cache / "06.n2dblk"

    cinfo = name2demo.geo_cache_info()
    assert cinfo["n_states"] == 2
    assert set(cinfo["states"].keys()) == {"CA", "NC"}
    assert cinfo["states"]["NC"]["block_groups"] == 2
    assert cinfo["states"]["NC"]["blocks"] == 2
    assert cinfo["states"]["NC"]["size_bytes"] == 24 + 20 * 4
    assert name2demo.geo_info()["cached_block_states"] == ["CA", "NC"]

    # Full 6-level fallback: block -> block_group -> tract -> zip -> county -> state -> none
    g_blk = name2demo.lookup_geo(
        block="370630001011001",
        block_group="370630001011",
        tract="37063000101",
        zip="27701",
        county="37063",
        state="NC",
    )
    assert g_blk["geo_level"] == "block"
    assert g_blk["geo_code"] == "370630001011001"
    assert g_blk["pop18"] == 100
    assert g_blk["prob_hispanic"] == pytest.approx(0.85, abs=1e-4)

    # Split wru-style block & block_group + tract
    g_blk_split = name2demo.lookup_geo(block="1001", tract="37063000101")
    assert g_blk_split == g_blk

    g_bg = name2demo.lookup_geo(
        block="370630001019999",
        block_group="370630001011",
        tract="37063000101",
        zip="27701",
        county="37063",
        state="NC",
    )
    assert g_bg["geo_level"] == "block_group"
    assert g_bg["geo_code"] == "370630001011"
    assert g_bg["prob_white"] == pytest.approx(0.80, abs=1e-4)

    g_bg_split = name2demo.lookup_geo(block_group="1", tract="37063000101")
    assert g_bg_split == g_bg

    g_trk = name2demo.lookup_geo(
        block="370630001019999",
        block_group="370630001019",
        tract="37063000101",
        zip="27701",
        county="37063",
        state="NC",
    )
    assert g_trk["geo_level"] == "tract"
    assert g_trk["geo_code"] == "37063000101"

    g_zip = name2demo.lookup_geo(
        block="999999999999999",
        block_group="999999999999",
        tract="99999999999",
        zip="27701",
        county="37063",
        state="NC",
    )
    assert g_zip["geo_level"] == "zip"
    assert g_zip["geo_code"] == "27701"

    g_cty = name2demo.lookup_geo(
        block="999999999999999",
        block_group="999999999999",
        tract="99999999999",
        zip="99999",
        county="37063",
        state="NC",
    )
    assert g_cty["geo_level"] == "county"
    assert g_cty["geo_code"] == "37063"

    g_st = name2demo.lookup_geo(
        block="999999999999999",
        block_group="999999999999",
        tract="99999999999",
        zip="99999",
        county="99999",
        state="NC",
    )
    assert g_st["geo_level"] == "state"
    assert g_st["geo_code"] == "37"

    # Unpadded CA block lookup works too
    g_ca = name2demo.lookup_geo(block=60372073031002)
    assert g_ca["geo_level"] == "block"
    assert g_ca["geo_code"] == "060372073031002"
    assert g_ca["prob_api"] == pytest.approx(0.75, abs=1e-4)

    # BIFSG shifts cleanly between Hispanic-heavy Block 1001 and API-heavy Block 2005
    r_b1 = name2demo.predict_race(
        "Jordan", "Taylor", block="370630001011001", include_geo_level=True
    )
    r_b2 = name2demo.predict_race(
        "Jordan", "Taylor", block="370630001012005", include_geo_level=True
    )
    assert r_b1["geo_level"] == "block"
    assert r_b2["geo_level"] == "block"
    assert r_b1["prob_hispanic"] > r_b2["prob_hispanic"]
    assert r_b2["prob_api"] > r_b1["prob_api"]


def test_explicit_cache_dir_and_set_geo_cache_dir_py(tmp_path: Path) -> None:
    custom_dir = tmp_path / "explicit_cache"
    try:
        df = pl.DataFrame(
            {
                "geoid": ["440070001011000"],
                "white": [10],
                "black": [70],
                "hispanic": [10],
                "api": [5],
                "other": [5],
            }
        )
        p = name2demo.register_geo_table("RI", df, cache_dir=custom_dir)
        assert p == custom_dir / "44.n2dblk"
        assert "RI" in name2demo.geo_cache_info(cache_dir=custom_dir)["states"]
        assert "RI" in name2demo.geo_info()["cached_block_states"]

        res = name2demo.lookup_geo(block="440070001011000")
        assert res["geo_level"] == "block"
        assert res["prob_black"] == pytest.approx(0.70, abs=1e-4)

        # Resetting cache dir clears visibility of explicit custom_dir
        _rust.set_geo_cache_dir_py(str(tmp_path / "empty_dir"))
        _rust.clear_geo_cache_py()
        miss = name2demo.lookup_geo(block="440070001011000")
        assert miss["geo_level"] is None
    finally:
        _fetch.set_geo_cache_dir(None)


def test_fetch_geo_pl94_stream_parser_and_auto_fetch_offline(
    isolated_geo_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mock HTTP Range directory + line streams for DC (FIPS 11) completely offline
    geo_lines = [
        "PLST|DC|040|00|00|000|00|0000001|0400000US11|11",
        "PLST|DC|150|00|00|000|00|0000010|1500000US110010001011|110010001011",
        "PLST|DC|150|00|99|000|00|0000011|1500000US110010001012|110010001012",  # non-00 geocomp ignored
        "PLST|DC|750|00|00|000|00|0000020|7500000US110010001011000|110010001011000",
        "PLST|DC|750|00|00|000|00|0000021|7500000US110010001011001|110010001011001",  # pop18=0 excluded
    ]
    def _seg2_row(lrn: str, w: int, b: int, h: int, asian: int, nhpi: int, aian: int, sor: int, two: int) -> str:
        cols = ["0"] * 90
        cols[0], cols[1], cols[2], cols[3], cols[4] = "PLST", "DC", "000", "02", lrn
        tot = w + b + h + asian + nhpi + aian + sor + two
        cols[76] = str(tot)
        cols[77] = str(h)
        cols[78] = str(tot - h)
        cols[79] = str(tot - h - two)
        cols[80] = str(w)
        cols[81] = str(b)
        cols[82] = str(aian)
        cols[83] = str(asian)
        cols[84] = str(nhpi)
        cols[85] = str(sor)
        cols[86] = str(two)
        return "|".join(cols)

    seg2_lines = [
        _seg2_row("0000010", 300, 100, 50, 40, 0, 5, 0, 5),   # BG pop18=500
        _seg2_row("0000011", 10, 10, 10, 0, 0, 0, 0, 0),      # filtered geocomp
        _seg2_row("0000020", 10, 70, 10, 5, 0, 2, 1, 2),      # Block pop18=100
        _seg2_row("0000021", 0, 0, 0, 0, 0, 0, 0, 0),         # Uninhabited block
    ]

    monkeypatch.setattr(
        _fetch,
        "_read_remote_zip_directory",
        lambda url: {"dcgeo2020.pl": (8, 0, 10, 10), "dc000022020.pl": (8, 0, 10, 10)},
    )
    monkeypatch.setattr(
        _fetch,
        "_stream_remote_zip_lines",
        lambda url, entries, member: iter(geo_lines if member == "dcgeo2020.pl" else seg2_lines),
    )

    # Verify auto_fetch=False does NOT fetch
    miss = name2demo.lookup_geo(block="110010001011000", auto_fetch=False)
    assert miss["geo_level"] is None

    # Now auto_fetch=True on LazyFrame triggers fetch_geo cleanly on collect()
    lf = pl.LazyFrame({"first": ["Ada"], "last": ["Lovelace"], "block": ["110010001011000"]})
    out_lf = lf.name2demo.predict(auto_geo=True, auto_fetch=True, include_geo_level=True).collect()
    assert out_lf["geo_level"].to_list() == ["block"]
    assert (isolated_geo_cache / "11.n2dblk").exists()

    # Check exact parsed BG + Block values via lookup_geo
    bg = name2demo.lookup_geo(block_group="110010001011")
    assert bg["geo_level"] == "block_group"
    assert bg["pop18"] == 500
    assert bg["prob_white"] == pytest.approx(0.60, abs=1e-4)

    blk = name2demo.lookup_geo(block="110010001011000")
    assert blk["geo_level"] == "block"
    assert blk["pop18"] == 100
    assert blk["prob_black"] == pytest.approx(0.70, abs=1e-4)

    uninhabited = name2demo.lookup_geo(block="110010001011001")
    assert uninhabited["geo_level"] is None

    # CLI standalone `--fetch-geo` & `--fetch-geo` in file mode
    (isolated_geo_cache / "11.n2dblk").unlink()
    assert cli_main(["--fetch-geo", "DC"]) == 0
    assert (isolated_geo_cache / "11.n2dblk").exists()

    (isolated_geo_cache / "11.n2dblk").unlink()
    dc_csv = isolated_geo_cache.parent / "dc_blocks.csv"
    pl.DataFrame({"first": ["Ada"], "last": ["Lovelace"], "block": ["110010001011000"]}).write_csv(
        dc_csv
    )
    dc_res = name2demo.predict_file(
        dc_csv, auto_geo=True, auto_fetch=True, include_geo_level=True
    )
    assert dc_res["geo_level"].to_list() == ["block"]


def test_age_and_sex_p12_covariates() -> None:
    # Young vs elderly age shifts (Hispanic/Black younger on average, White older on average)
    r_young = name2demo.predict_race("Jordan", "Taylor", county="37063", age=22, sex="F")
    r_old = name2demo.predict_race("Jordan", "Taylor", county="37063", age=78, sex="F")
    _assert_probs_valid(r_young)
    _assert_probs_valid(r_old)
    assert r_old["prob_white"] > r_young["prob_white"]
    assert r_young["prob_hispanic"] > r_old["prob_hispanic"]

    # Sex representations parity: F / female / 1 / 1.0 and M / male / 0 / 0.0; U matches omitted
    f_variants = [
        name2demo.predict_race("Jordan", "Taylor", state="NC", age=30, sex=s)
        for s in ("F", "female", "Female", "1", 1, 1.0)
    ]
    for v in f_variants[1:]:
        for c in RACE_PROB_COLS:
            assert v[c] == pytest.approx(f_variants[0][c], abs=1e-6)

    m_variants = [
        name2demo.predict_race("Jordan", "Taylor", state="NC", age=30, sex=s)
        for s in ("M", "male", "Male", "0", 0, 0.0)
    ]
    for v in m_variants[1:]:
        for c in RACE_PROB_COLS:
            assert v[c] == pytest.approx(m_variants[0][c], abs=1e-6)

    r_base = name2demo.predict_race("Jordan", "Taylor", state="NC", age=30)
    r_u = name2demo.predict_race("Jordan", "Taylor", state="NC", age=30, sex="U")
    for c in RACE_PROB_COLS:
        assert r_u[c] == pytest.approx(r_base[c], abs=1e-6)

    # Works without geo (National P12) and even covariates-only (no name, no geo)
    r_nat = name2demo.predict_race("Jordan", "Taylor", age=22, sex="F")
    _assert_probs_valid(r_nat)
    r_cov_only = name2demo.predict_race(age=78, sex="M", include_geo_level=True)
    assert r_cov_only["geo_level"] == "none"
    _assert_probs_valid(r_cov_only)


def test_party_and_custom_party_priors_and_validation() -> None:
    r_none = name2demo.predict_race("Jordan", "Taylor", state="NC")
    r_dem = name2demo.predict_race("Jordan", "Taylor", state="NC", party="DEM")
    r_rep = name2demo.predict_race("Jordan", "Taylor", state="NC", party="REP")
    r_una = name2demo.predict_race("Jordan", "Taylor", state="NC", party="UNA")
    for r in (r_dem, r_rep, r_una):
        _assert_probs_valid(r)

    assert r_dem["prob_black"] > r_none["prob_black"] > r_rep["prob_black"]
    assert r_rep["prob_white"] > r_dem["prob_white"]

    # Party aliases match
    r_dem_alias = name2demo.predict_race("Jordan", "Taylor", state="NC", party="Democrat")
    r_rep_alias = name2demo.predict_race("Jordan", "Taylor", state="NC", party="Republican")
    r_una_alias = name2demo.predict_race("Jordan", "Taylor", state="NC", party="Independent")
    for c in RACE_PROB_COLS:
        assert r_dem_alias[c] == pytest.approx(r_dem[c], abs=1e-6)
        assert r_rep_alias[c] == pytest.approx(r_rep[c], abs=1e-6)
        assert r_una_alias[c] == pytest.approx(r_una[c], abs=1e-6)

    # Custom party_priors: list vs race dict, case-insensitive party key normalization
    custom_list = {"DEM": [0.05, 0.05, 0.80, 0.05, 0.05]}
    custom_dict = {
        "dem": {"white": 0.05, "black": 0.05, "hispanic": 0.80, "api": 0.05, "other": 0.05}
    }
    r_cust1 = name2demo.predict_race(
        "Jordan", "Taylor", state="NC", party="DEM", party_priors=custom_list
    )
    r_cust2 = name2demo.predict_race(
        "Jordan", "Taylor", state="NC", party="dem", party_priors=custom_dict
    )
    for c in RACE_PROB_COLS:
        assert r_cust1[c] == pytest.approx(r_cust2[c], abs=1e-6)
    assert r_cust1["prob_hispanic"] > r_dem["prob_hispanic"]

    # Validation checks on party_priors
    with pytest.raises(TypeError, match="party_priors"):
        name2demo.predict_race("Ada", "Lovelace", party="DEM", party_priors=["bad"])
    with pytest.raises(ValueError, match="empty"):
        name2demo.predict_race("Ada", "Lovelace", party="DEM", party_priors={})
    with pytest.raises(ValueError, match="5 elements"):
        name2demo.predict_race("Ada", "Lovelace", party="DEM", party_priors={"dem": [0.5, 0.5]})
    with pytest.raises(ValueError, match="> 0"):
        name2demo.predict_race(
            "Ada", "Lovelace", party="DEM", party_priors={"dem": [0.0, 0.5, 0.2, 0.2, 0.1]}
        )
    with pytest.raises(ValueError, match="Duplicate"):
        name2demo.predict_race(
            "Ada",
            "Lovelace",
            party="DEM",
            party_priors={"dem": [0.2] * 5, "DEM": [0.3] * 5},
        )


def test_cross_backend_parity_and_no_silent_party(
    isolated_geo_cache: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name2demo.register_geo_table(
        "NC",
        pl.DataFrame(
            {
                "geoid": ["370630001011001"],
                "white": [10],
                "black": [70],
                "hispanic": [10],
                "api": [5],
                "other": [5],
            }
        ),
    )

    firsts = ["Jordan", "Maria", "Wei"]
    lasts = ["Taylor", "Garcia", "Chen"]
    tracts = ["37063000101", "37063001501", "06037207303"]
    blocks = ["370630001011001", None, None]
    ages = [22, 78, 35]
    sexes_mixed = ["F", "M", 1]
    sexes_str = ["F", "M", "1"]
    parties = ["DEM", "REP", "UNA"]
    party_priors = {"dem": [0.2, 0.7, 0.4, 0.4, 0.4]}

    # 1. Scalar vs List (including mixed str/int sexes)
    scalar_race = [
        name2demo.predict_race(
            f,
            l,
            tract=t,
            block=b,
            age=a,
            sex=sx,
            party=pt,
            party_priors=party_priors,
            include_geo_level=True,
        )
        for f, l, t, b, a, sx, pt in zip(firsts, lasts, tracts, blocks, ages, sexes_mixed, parties)
    ]
    list_race = name2demo.predict_race(
        firsts,
        lasts,
        tract=tracts,
        block=blocks,
        age=ages,
        sex=sexes_mixed,
        party=parties,
        party_priors=party_priors,
        include_geo_level=True,
    )
    list_both = name2demo.predict(
        firsts,
        lasts,
        tract=tracts,
        block=blocks,
        age=ages,
        sex=sexes_mixed,
        party=parties,
        party_priors=party_priors,
        include_geo_level=True,
    )
    assert [r["geo_level"] for r in scalar_race] == ["block", "tract", "tract"]
    for got, exp in zip(list_race, scalar_race):
        assert got["race"] == exp["race"]
        assert got["geo_level"] == exp["geo_level"]
        for c in RACE_PROB_COLS:
            assert got[c] == pytest.approx(exp[c], abs=1e-5)
    for got_b, exp in zip(list_both, scalar_race):
        assert got_b["race"] == exp["race"]
        assert got_b["geo_level"] == exp["geo_level"]
        for c in RACE_PROB_COLS:
            assert got_b[c] == pytest.approx(exp[c], abs=1e-5)

    # 2. Polars DataFrame / LazyFrame / Series / expr namespace (plus 0-row & int sex column)
    df = pl.DataFrame(
        {
            "first_name": firsts,
            "last_name": lasts,
            "census_tract": tracts,
            "block_fips": blocks,
            "age": ages,
            "sex": sexes_str,
            "party": parties,
        }
    )
    pl_out = (
        df.lazy()
        .with_columns(
            r=name2demo.predict_race(
                pl.col("first_name"),
                pl.col("last_name"),
                tract=pl.col("census_tract"),
                block=pl.col("block_fips"),
                age=pl.col("age"),
                sex=pl.col("sex"),
                party=pl.col("party"),
                party_priors=party_priors,
                include_geo_level=True,
            ),
            r_expr=name2demo.expr.predict_race(
                "first_name",
                "last_name",
                tract="census_tract",
                block="block_fips",
                age="age",
                sex="sex",
                party="party",
                party_priors=party_priors,
                include_geo_level=True,
            ),
            b_ns=pl.col("first_name").name2demo.predict(
                "last_name",
                tract="census_tract",
                block="block_fips",
                age="age",
                sex="sex",
                party="party",
                party_priors=party_priors,
                include_geo_level=True,
            ),
        )
        .collect()
    )
    assert pl_out["r"].equals(pl_out["r_expr"])
    for i, exp in enumerate(scalar_race):
        got = pl_out["r"].to_list()[i]
        got_b = pl_out["b_ns"].to_list()[i]
        assert got["geo_level"] == exp["geo_level"]
        assert got_b["geo_level"] == exp["geo_level"]
        for c in RACE_PROB_COLS:
            assert got[c] == pytest.approx(exp[c], abs=1e-5)
            assert got_b[c] == pytest.approx(exp[c], abs=1e-5)

    # Polars Series + numeric Int64 sex Series + 0-row LazyFrame + full_name
    s_out = name2demo.predict_race(
        df["first_name"],
        df["last_name"],
        tract=df["census_tract"],
        block=df["block_fips"],
        age=df["age"],
        sex=df["sex"],
        party=df["party"],
        party_priors=party_priors,
        include_geo_level=True,
    )
    assert s_out.equals(pl_out["r"])

    s_int_sex = name2demo.predict_race(
        df["first_name"],
        df["last_name"],
        tract=df["census_tract"],
        age=pl.Series("age", [22, 78, 35], dtype=pl.Int64),
        sex=pl.Series("sex", [1, 0, 1], dtype=pl.Int64),
        party=df["party"],
        include_geo_level=True,
    )
    assert s_int_sex.struct.field("geo_level").to_list() == ["tract", "tract", "tract"]

    zero_out = df.head(0).lazy().name2demo.predict(
        auto_geo=True, age="age", sex="sex", party="party", include_geo_level=True
    ).collect()
    assert zero_out.height == 0
    assert "geo_level" in zero_out.columns

    full_r = name2demo.predict(
        full_name="Jordan Taylor",
        tract="37063000101",
        block="370630001011001",
        age=22,
        sex="F",
        party="DEM",
        party_priors=party_priors,
        include_geo_level=True,
    )
    assert full_r["geo_level"] == "block"
    assert full_r["prob_black"] == pytest.approx(scalar_race[0]["prob_black"], abs=1e-5)

    # 3. Pandas Series & DataFrame accessor (auto_geo detects census_tract & block_fips, NOT party)
    pdf = pd.DataFrame(
        {
            "first_name": firsts,
            "last_name": lasts,
            "census_tract": tracts,
            "block_fips": blocks,
            "age": ages,
            "sex": sexes_mixed,
            "party": parties,
        }
    )
    pdf_no_party = pdf.name2demo.predict(auto_geo=True, include_geo_level=True)
    pdf_with_party = pdf.name2demo.predict(
        auto_geo=True,
        age="age",
        sex="sex",
        party="party",
        party_priors=party_priors,
        include_geo_level=True,
    )
    assert pdf_no_party["geo_level"].tolist() == ["block", "tract", "tract"]
    assert pdf_with_party["geo_level"].tolist() == ["block", "tract", "tract"]
    # Explicit party/age/sex changed predictions vs auto_geo alone (party was NOT silently used!)
    assert not np.allclose(pdf_no_party["prob_black"], pdf_with_party["prob_black"])
    for i, exp in enumerate(scalar_race):
        for c in RACE_PROB_COLS:
            assert pdf_with_party.iloc[i][c] == pytest.approx(exp[c], abs=1e-5)

    # 4. predict_file (auto_geo=True detects tract & block, never silently conditions on party)
    csv_in = tmp_path / "voters.csv"
    csv_out = tmp_path / "voters_out.csv"
    df.write_csv(csv_in)
    f_auto_only = name2demo.predict_file(csv_in, auto_geo=True, include_geo_level=True)
    f_explicit = name2demo.predict_file(
        csv_in,
        output=csv_out,
        auto_geo=True,
        age="age",
        sex="sex",
        party="party",
        party_priors=party_priors,
        include_geo_level=True,
    )
    assert csv_out.exists()
    assert f_auto_only["geo_level"].to_list() == ["block", "tract", "tract"]
    assert f_auto_only["prob_black"][0] != pytest.approx(f_explicit["prob_black"][0], abs=1e-4)
    for i, exp in enumerate(scalar_race):
        for c in RACE_PROB_COLS:
            assert f_explicit[c][i] == pytest.approx(exp[c], abs=1e-5)

    # 5. CLI single-name, single-record, and file mode
    rc1 = cli_main(
        [
            "Jordan Taylor",
            "--block",
            "370630001011001",
            "--age",
            "22",
            "--sex",
            "F",
            "--party",
            "DEM",
            "--party-priors",
            json.dumps(party_priors),
            "--include-geo-level",
        ]
    )
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "geo_level=block" in out1
    assert "US Race:" in out1

    rc2 = cli_main(
        [
            "--first",
            "Maria",
            "--last",
            "Garcia",
            "--tract",
            "37063001501",
            "--age",
            "78",
            "--sex",
            "M",
            "--party",
            "REP",
            "--tasks",
            "race",
            "--include-geo-level",
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "geo_level=tract" in out2
    assert "Gender:" not in out2

    cli_csv_out = tmp_path / "cli_out.csv"
    rc3 = cli_main(
        [
            str(csv_in),
            "--auto-geo",
            "--age",
            "age",
            "--sex",
            "sex",
            "--party",
            "party",
            "--party-priors",
            json.dumps(party_priors),
            "--include-geo-level",
            "-o",
            str(cli_csv_out),
        ]
    )
    assert rc3 == 0
    reloaded = pl.read_csv(cli_csv_out)
    assert reloaded["geo_level"].to_list() == ["block", "tract", "tract"]
    for i, exp in enumerate(scalar_race):
        assert reloaded["prob_black"][i] == pytest.approx(exp["prob_black"], abs=1e-4)


def test_p12_18plus_conditioning_marginalization_and_minor_ages() -> None:
    import zlib

    # Load P12 18+ cell weights for California (state FIPS 06) and Durham County (37063)
    p12_path = Path(__file__).resolve().parents[1] / "assets" / "geo_p12_2020.bin.zlib"
    raw = zlib.decompress(p12_path.read_bytes())
    _, _, n_states, n_counties = struct.unpack_from("<8sIII", raw, 0)

    off = 20
    ca_cells = None
    for _ in range(n_states):
        vals = struct.unpack_from("<II230H", raw, off)
        off += 468
        if vals[0] == 6:
            ca_cells = vals[2:]
    durham_cells = None
    for _ in range(n_counties):
        vals = struct.unpack_from("<II100H", raw, off)
        off += 208
        if vals[0] == 37063:
            durham_cells = vals[2:]
    assert ca_cells is not None and durham_cells is not None

    # 1. State (CA): marginalizing adult (age_bin, sex) posteriors recovers exact 18+ state prior
    ca_base = name2demo.predict_race(state="CA")
    ca_base_vec = [ca_base[c] for c in RACE_PROB_COLS]
    ca_mass18 = [
        sum(ca_cells[r * 46 + 4 : r * 46 + 23]) + sum(ca_cells[r * 46 + 27 : r * 46 + 46])
        for r in range(5)
    ]
    adult_ages_23 = [
        18, 20, 21, 22, 25, 30, 35, 40, 45, 50, 55, 60, 62, 65, 67, 70, 75, 80, 85,
    ]
    marg_ca = [0.0] * 5
    for idx, age in enumerate(adult_ages_23):
        b = idx + 4
        for s_idx, sex in enumerate(("M", "F")):
            s_off = 0 if s_idx == 0 else 23
            p_cell = sum(
                ca_base_vec[r] * (ca_cells[r * 46 + s_off + b] / ca_mass18[r])
                for r in range(5)
            )
            post = name2demo.predict_race(state="CA", age=age, sex=sex)
            for r, c in enumerate(RACE_PROB_COLS):
                marg_ca[r] += p_cell * post[c]
    for r in range(5):
        assert marg_ca[r] == pytest.approx(ca_base_vec[r], abs=3e-4)

    # 2. County (Durham NC 37063): marginalizing adult (age_bin, sex) recovers exact 18+ county prior
    dur_base = name2demo.predict_race(county="37063", state="NC")
    dur_base_vec = [dur_base[c] for c in RACE_PROB_COLS]
    dur_mass18 = [
        sum(durham_cells[r * 20 + 1 : r * 20 + 10]) + sum(durham_cells[r * 20 + 11 : r * 20 + 20])
        for r in range(5)
    ]
    adult_ages_10 = [20, 25, 30, 35, 45, 55, 65, 75, 85]
    marg_dur = [0.0] * 5
    for idx, age in enumerate(adult_ages_10):
        b = idx + 1
        for s_idx, sex in enumerate(("M", "F")):
            s_off = 0 if s_idx == 0 else 10
            p_cell = sum(
                dur_base_vec[r] * (durham_cells[r * 20 + s_off + b] / dur_mass18[r])
                for r in range(5)
            )
            post = name2demo.predict_race(county="37063", state="NC", age=age, sex=sex)
            for r, c in enumerate(RACE_PROB_COLS):
                marg_dur[r] += p_cell * post[c]
    for r in range(5):
        assert marg_dur[r] == pytest.approx(dur_base_vec[r], abs=3e-4)

    # 3. Minor ages (<18) with 18+ geo produce valid probabilities with younger Hispanic shift
    ca_child = name2demo.predict_race(state="CA", age=10, sex="F")
    ca_elder = name2demo.predict_race(state="CA", age=75, sex="F")
    _assert_probs_valid(ca_child)
    _assert_probs_valid(ca_elder)
    assert ca_child["prob_hispanic"] > ca_elder["prob_hispanic"]
    assert ca_elder["prob_white"] > ca_child["prob_white"]

    # 4. Sparse rural county with 0 Black adults (Searcy County, AR 05129) falls back cleanly
    for kwargs in ({"age": 30, "sex": "F"}, {"age": 10, "sex": "M"}, {"sex": "F"}):
        res = name2demo.predict_race(county="05129", state="AR", **kwargs)
        _assert_probs_valid(res)


def test_hierarchical_block_to_block_group_smoothing(isolated_geo_cache: Path) -> None:
    # Block Group (pop18=500, 84% Black) containing a tiny Block (pop18=2, 100% White)
    nc_df = pl.DataFrame(
        {
            "geoid": ["370630001011", "370630001011001"],
            "white": [40, 2],
            "black": [420, 0],
            "hispanic": [20, 0],
            "api": [10, 0],
            "other": [10, 0],
        }
    )
    name2demo.register_geo_table("NC", nc_df)

    # Hierarchical Empirical Bayes shrinks the tiny block toward its 84%-Black Block Group
    r_blk = name2demo.predict_race(
        block="370630001011001", smoothing=2.0, include_geo_level=True
    )
    assert r_blk["geo_level"] == "block"
    _assert_probs_valid(r_blk)
    assert r_blk["prob_black"] > 0.35
