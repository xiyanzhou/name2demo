"""Tests for native Polars expression plugins (DataFrame, LazyFrame, and 1M-row smoke test)."""

from __future__ import annotations

import math
import time

import polars as pl
import pytest

import name2demo

RACE_PROB_COLS = [
    "prob_white",
    "prob_black",
    "prob_hispanic",
    "prob_api",
    "prob_other",
]
RACE_LABELS = {"white", "black", "hispanic", "api", "other"}


def test_polars_predict_gender_dataframe_and_lazyframe() -> None:
    df = pl.DataFrame(
        {
            "first": ["Dr. José", "jose", "JOSÉ", "Mary", None, "", "   ", "Dr."],
            "last": ["Nuñez", "Nunez", "NUNEZ", "O'Connor", None, "", "   ", "Ph.D."],
        }
    )

    out_eager = df.with_columns(
        g=name2demo.predict_gender(pl.col("first")),
        g_ns=pl.col("first").name2demo.predict_gender(),
        g_pair=name2demo.predict_gender(pl.col("first"), pl.col("last")),
    )
    out_lazy = (
        df.lazy()
        .with_columns(
            g=name2demo.predict_gender(pl.col("first")),
            g_ns=pl.col("first").name2demo.predict_gender(),
            g_pair=name2demo.predict_gender(pl.col("first"), pl.col("last")),
        )
        .collect()
    )
    assert out_eager.equals(out_lazy)

    g_rows = out_eager["g"].to_list()
    # Normalized variants must produce identical predictions via deduplication
    assert g_rows[0] == g_rows[1] == g_rows[2]
    assert g_rows[0]["gender"] in {"female", "male"}
    assert math.isclose(
        g_rows[0]["prob_female"] + g_rows[0]["prob_male"], 1.0, rel_tol=1e-5, abs_tol=1e-5
    )
    assert math.isclose(
        g_rows[0]["confidence"],
        max(g_rows[0]["prob_female"], g_rows[0]["prob_male"]),
        rel_tol=1e-6,
    )

    # Null / empty / title-only rows yield null struct fields cleanly
    for idx in (4, 5, 6, 7):
        assert g_rows[idx]["gender"] is None
        assert g_rows[idx]["confidence"] is None
        assert g_rows[idx]["prob_female"] is None
        assert g_rows[idx]["prob_male"] is None

    # Pair dedup equivalence
    gp = out_eager["g_pair"].to_list()
    assert gp[0] == gp[1] == gp[2]


def test_polars_predict_race_single_and_pair_and_broadcast() -> None:
    df = pl.DataFrame(
        {
            "first": ["José", "Dr. Jose", None, ""],
            "last": ["De La Cruz", "de la cruz Jr.", "García", ""],
        }
    )

    out = (
        df.lazy()
        .with_columns(
            r_last=name2demo.predict_race(pl.col("last")),
            r_pair=name2demo.predict_race(pl.col("first"), pl.col("last")),
            r_ns=pl.col("first").name2demo.predict_race("last"),
            r_bcast=name2demo.predict_race(pl.col("first"), pl.lit("Smith")),
            r_expr_ns=name2demo.expr.predict_race("first", "last"),
        )
        .collect()
    )

    assert out["r_pair"].equals(out["r_ns"])
    assert out["r_pair"].equals(out["r_expr_ns"])

    pair_rows = out["r_pair"].to_list()
    assert pair_rows[0] == pair_rows[1]
    assert pair_rows[2]["race"] in RACE_LABELS  # last-only still valid when first is None
    assert pair_rows[3]["race"] is None  # both empty -> null

    for row in pair_rows[:3]:
        probs = [row[c] for c in RACE_PROB_COLS]
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert math.isclose(sum(probs), 1.0, rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(row["confidence"], max(probs), rel_tol=1e-6)

    # Broadcast check: row 0 & 1 have same normalized first ("jose") + lit("Smith")
    bcast_rows = out["r_bcast"].to_list()
    assert bcast_rows[0] == bcast_rows[1]
    assert bcast_rows[2]["race"] in RACE_LABELS


def test_polars_dataframe_and_lazyframe_flat_namespaces() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "full_name": [
                "Dr. María Elena De La Cruz Jr.",
                "Smith, John A.",
                "Ada Lovelace",
            ],
        }
    )

    flat_eager = df.name2demo.predict(full_name="full_name")
    flat_lazy = df.lazy().name2demo.predict(full_name="full_name").collect()
    assert flat_eager.equals(flat_lazy)

    expected_cols = [
        "id",
        "full_name",
        "gender",
        "prob_female",
        "prob_male",
        "gender_confidence",
        "race",
        "prob_white",
        "prob_black",
        "prob_hispanic",
        "prob_api",
        "prob_other",
        "race_confidence",
    ]
    assert flat_eager.columns == expected_cols
    assert flat_eager["gender"].null_count() == 0
    assert flat_eager["race"].null_count() == 0

    # Auto-detect columns on DataFrame with `first_name` / `last_name`
    df2 = pl.DataFrame({"first_name": ["Ada", "José"], "last_name": ["Lovelace", "Nuñez"]})
    out2 = df2.name2demo.predict(prefix="pred_")
    assert "pred_gender" in out2.columns
    assert "pred_prob_hispanic" in out2.columns

    # Threshold -> "unknown" when confidence < threshold while preserving probabilities
    thr = df2.select(
        g=pl.col("first_name").name2demo.predict_gender(threshold=1.01),
        r=pl.col("first_name").name2demo.predict_race("last_name", threshold=1.01),
    )
    assert thr["g"].struct.field("gender").to_list() == ["unknown", "unknown"]
    assert thr["r"].struct.field("race").to_list() == ["unknown", "unknown"]
    assert thr["g"].struct.field("prob_female").null_count() == 0


def test_polars_1m_row_throughput_smoke() -> None:
    """1,000,000-row Polars DataFrame & LazyFrame throughput + dedup smoke test."""
    n = 1_000_000
    first_pool = [
        "José",
        "Mary",
        "James",
        "María",
        "Wei",
        "Aisha",
        "John",
        "Emily",
        "Carlos",
        "Priya",
        "Dr. Robert",
        "Ms. Jennifer",
        "Jean-Luc",
        "O'Neil",
        "Liam",
        "Sofia",
        "Noah",
        "Chloe",
        "Mateo",
        "Hannah",
    ]
    last_pool = [
        "Smith",
        "García",
        "De La Cruz",
        "O'Connor",
        "Nguyen",
        "Patel",
        "Kim",
        "Williams",
        "Nuñez",
        "Müller",
        "Johnson Jr.",
        "Brown",
        "Jones",
        "Miller",
        "Davis",
        "Rodriguez",
        "Martinez",
        "Hernandez",
        "Lopez",
        "Wilson",
        "Anderson",
        "Thomas",
        "Taylor",
        "Moore",
        "Jackson",
    ]

    # Create 1M rows with realistic combinations (20 * 25 = 500 unique pairs, plus variants)
    firsts = [first_pool[i % len(first_pool)] for i in range(n)]
    lasts = [last_pool[(i * 7) % len(last_pool)] for i in range(n)]
    df = pl.DataFrame({"first": firsts, "last": lasts})

    t0 = time.perf_counter()
    res = (
        df.lazy()
        .select(
            gender=name2demo.predict_gender(pl.col("first")),
            race=name2demo.predict_race(pl.col("first"), pl.col("last")),
        )
        .collect()
    )
    elapsed = time.perf_counter() - t0

    assert len(res) == n
    assert res["gender"].struct.field("gender").null_count() == 0
    assert res["race"].struct.field("race").null_count() == 0

    # Verify probability conservation across all 1M rows in vectorized Polars
    g_sum = res.select(
        (
            pl.col("gender").struct.field("prob_female")
            + pl.col("gender").struct.field("prob_male")
            - 1.0
        )
        .abs()
        .max()
    ).item()
    assert g_sum < 1e-5

    r_sum = res.select(
        (
            pl.col("race").struct.field("prob_white")
            + pl.col("race").struct.field("prob_black")
            + pl.col("race").struct.field("prob_hispanic")
            + pl.col("race").struct.field("prob_api")
            + pl.col("race").struct.field("prob_other")
            - 1.0
        )
        .abs()
        .max()
    ).item()
    assert r_sum < 1e-5

    # Must complete well under 3 seconds for 1M rows on Phase 1 engine
    assert elapsed < 3.0, f"1M-row Polars smoke test took too long: {elapsed:.3f}s"
