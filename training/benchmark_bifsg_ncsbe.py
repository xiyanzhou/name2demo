"""Strictly out-of-sample & population real-world Neural-BIFSG / BISG benchmark on NCSBE voter rolls.

Downloads Durham County (`ncvoter32.zip`, 17.1 MB) and Alamance County (`ncvoter1.zip`,
7.7 MB) from the NC State Board of Elections public S3 bucket and evaluates:
  1. Strictly unseen held-out names (`split_name_pair(nf, nl) == "test"`, with zero overlap against
     `name2demo-v1` training/validation names).
  2. Stratified population sample across all eligible Durham + Alamance voters
     (`--all-voters-sample N`, default 50,000; pass `0` to skip or `<0` for all voters).

Compares all 11 baselines / fusion configurations:
  - `geo_only_county`, `geo_only_zip`
  - `name_only_last`, `name_only_first_last`
  - `neural_bisg_last_zip`
  - `neural_bifsg_county`, `neural_bifsg_zip`
  - `neural_bifsg_zip_sex`, `neural_bifsg_zip_age`
  - `neural_bifsg_zip_age_sex`, `neural_bifsg_zip_age_sex_party`
including per-class true vs predicted shares, geo-match breakdown (`zip` vs `county` fallback),
and CFPB weighted-probability vs argmax vs 0.80-threshold aggregate share MAE.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import name2demo
from training.tokenizer import normalize_name, split_name_pair

RACE_LABELS = ("white", "black", "hispanic", "api", "other")
PROB_COLS = [f"prob_{r}" for r in RACE_LABELS]
GEO_LEVELS = ("zip", "county", "state", "none")
NCSBE_COUNTIES = (
    (32, "Durham", "37063"),
    (1, "Alamance", "37001"),
)
RACE_MAP_NL = {"W": 0, "B": 1, "A": 3, "P": 3, "I": 4, "M": 4, "O": 4}


def download_county_zip(county_id: int, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"ncvoter{county_id}.zip"
    if dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    url = f"https://s3.amazonaws.com/dl.ncsbe.gov/data/ncvoter{county_id}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "name2demo-benchmark/0.1"})
    print(f"[bench] Downloading {url}...")
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())
    return dest


def _empty_voter_buckets() -> dict[str, list[Any]]:
    return {
        "first": [],
        "last": [],
        "zip": [],
        "county": [],
        "state": [],
        "sex": [],
        "age": [],
        "party": [],
        "y_true": [],
    }


def _append_voter(
    buckets: dict[str, list[Any]],
    first: str,
    last: str,
    zip_code: str,
    fips: str,
    sex: str | None,
    age: int | None,
    party: str | None,
    y: int,
) -> None:
    buckets["first"].append(first)
    buckets["last"].append(last)
    buckets["zip"].append(zip_code)
    buckets["county"].append(fips)
    buckets["state"].append("NC")
    buckets["sex"].append(sex)
    buckets["age"].append(age)
    buckets["party"].append(party)
    buckets["y_true"].append(y)


def load_ncsbe_voters(
    cache_dir: Path, *, include_all: bool = True
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Load strictly unseen test voters and (optionally) all eligible Durham+Alamance voters."""
    unseen_rows = _empty_voter_buckets()
    all_rows = _empty_voter_buckets() if include_all else None

    for cid, cname, fips in NCSBE_COUNTIES:
        zpath = download_county_zip(cid, cache_dir)
        kept_unseen = 0
        kept_all = 0
        with zipfile.ZipFile(zpath, "r") as zf:
            member = max(zf.namelist(), key=lambda m: zf.getinfo(m).file_size)
            with zf.open(member, "r") as raw_f:
                tf = io.TextIOWrapper(raw_f, encoding="latin-1", errors="replace")
                headers = [
                    h.strip().strip('"').strip().lower()
                    for h in tf.readline().lstrip("\ufeff").split("\t")
                ]
                col = {h: i for i, h in enumerate(headers)}
                i_f = col["first_name"]
                i_l = col["last_name"]
                i_r = col["race_code"]
                i_e = col["ethnic_code"]
                i_z = col["zip_code"]
                i_c = col.get("confidential_ind", -1)
                i_sex = col.get("gender_code", -1)
                i_age = col.get("age_at_year_end", -1)
                i_party = col.get("party_cd", -1)
                max_i = max(i_f, i_l, i_r, i_e, i_z, i_c)

                for line in tf:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) <= max_i:
                        continue
                    if i_c >= 0 and parts[i_c].strip().strip('"').upper() == "Y":
                        continue
                    eth = parts[i_e].strip().strip('"').upper()
                    rc = parts[i_r].strip().strip('"').upper()
                    if eth == "HL":
                        y = 2
                    elif eth == "NL":
                        y = RACE_MAP_NL.get(rc, -1)
                    else:
                        y = -1
                    if y < 0:
                        continue

                    raw_f_name = parts[i_f].strip().strip('"').strip()
                    raw_l_name = parts[i_l].strip().strip('"').strip()
                    raw_zip = parts[i_z].strip().strip('"').strip()
                    if (
                        not raw_f_name
                        or not raw_l_name
                        or "#" in raw_f_name
                        or "#" in raw_l_name
                    ):
                        continue
                    nf = normalize_name(raw_f_name)
                    nl = normalize_name(raw_l_name)
                    if not nf or not nl:
                        continue

                    raw_sex = (
                        parts[i_sex].strip().strip('"').strip()
                        if 0 <= i_sex < len(parts)
                        else ""
                    )
                    raw_age = (
                        parts[i_age].strip().strip('"').strip()
                        if 0 <= i_age < len(parts)
                        else ""
                    )
                    raw_party = (
                        parts[i_party].strip().strip('"').strip()
                        if 0 <= i_party < len(parts)
                        else ""
                    )
                    sex_val = raw_sex or None
                    age_val = int(raw_age) if raw_age.isdigit() else None
                    party_val = raw_party or None

                    if all_rows is not None:
                        _append_voter(
                            all_rows,
                            raw_f_name,
                            raw_l_name,
                            raw_zip,
                            fips,
                            sex_val,
                            age_val,
                            party_val,
                            y,
                        )
                        kept_all += 1

                    # Strict unseen-name test split (zero overlap with name2demo-v1 train/val!)
                    if split_name_pair(nf, nl) == "test":
                        _append_voter(
                            unseen_rows,
                            raw_f_name,
                            raw_l_name,
                            raw_zip,
                            fips,
                            sex_val,
                            age_val,
                            party_val,
                            y,
                        )
                        kept_unseen += 1

        if include_all:
            print(
                f"[bench] {cname} ({fips}): {kept_unseen:,} strictly unseen test voters | {kept_all:,} total eligible voters"
            )
        else:
            print(f"[bench] {cname} ({fips}): {kept_unseen:,} strictly unseen test voters")

    df_unseen = pl.DataFrame(unseen_rows)
    df_all = pl.DataFrame(all_rows) if all_rows is not None else None
    return df_unseen, df_all


def load_strict_unseen_voters(cache_dir: Path) -> pl.DataFrame:
    df_unseen, _ = load_ncsbe_voters(cache_dir, include_all=False)
    return df_unseen


def stratified_sample_df(
    df: pl.DataFrame, sample_size: int, *, seed: int = 42
) -> pl.DataFrame:
    """Proportional stratified sample over `(county, y_true)` using Hamilton rounding."""
    total = df.height
    if sample_size < 0 or sample_size >= total:
        return df
    if sample_size == 0 or total == 0:
        return df.head(0)

    counties = df["county"].to_list()
    ys = df["y_true"].to_numpy()
    strata: dict[tuple[str, int], list[int]] = {}
    for idx, (cty, y_val) in enumerate(zip(counties, ys)):
        strata.setdefault((cty, int(y_val)), []).append(idx)

    keys = sorted(strata.keys())
    quotas = [(sample_size * len(strata[k])) / total for k in keys]
    counts = [int(math.floor(q)) for q in quotas]
    remainder = sample_size - sum(counts)
    if remainder > 0:
        order = sorted(
            range(len(keys)),
            key=lambda i: (-(quotas[i] - counts[i]), keys[i]),
        )
        for i in order[:remainder]:
            counts[i] += 1

    rng = np.random.default_rng(seed)
    chosen_parts: list[np.ndarray] = []
    for k, take in zip(keys, counts):
        if take <= 0:
            continue
        pool = np.asarray(strata[k], dtype=np.int64)
        if take >= len(pool):
            chosen_parts.append(pool)
        else:
            chosen_parts.append(rng.choice(pool, size=take, replace=False))
    chosen = (
        np.sort(np.concatenate(chosen_parts))
        if chosen_parts
        else np.empty(0, dtype=np.int64)
    )
    return df[chosen.tolist()]


def summarize_geo_levels(
    geo_levels: Sequence[str | None] | pl.Series, n: int
) -> dict[str, Any]:
    counts = {lvl: 0 for lvl in GEO_LEVELS}
    seq = geo_levels.to_list() if isinstance(geo_levels, pl.Series) else geo_levels
    for raw in seq:
        lvl = raw if raw in counts else "none"
        counts[lvl] += 1
    shares = {
        lvl: round(counts[lvl] / n, 4) if n > 0 else 0.0 for lvl in GEO_LEVELS
    }
    return {"counts": counts, "shares": shares}


def format_geo_brief(geo_match: dict[str, Any]) -> str:
    counts = geo_match["counts"]
    shares = geo_match["shares"]
    short = {"zip": "zip", "county": "cty", "state": "st", "none": "none"}
    parts = [
        f"{short[lvl]}={shares[lvl]:.1%}"
        for lvl in GEO_LEVELS
        if counts.get(lvl, 0) > 0
    ]
    return ",".join(parts) if parts else "none=100.0%"


def eval_probs(probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    n = len(y_true)
    eps = 1e-7
    p_clip = np.clip(probs, eps, 1.0)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    y_pred = np.argmax(p_clip, axis=1)

    acc = float(np.mean(y_pred == y_true))
    nll = float(-np.mean(np.log(p_clip[np.arange(n), y_true])))
    one_hot = np.zeros_like(p_clip)
    one_hot[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((p_clip - one_hot) ** 2, axis=1)))

    # Macro F1
    f1s = []
    for c in range(5):
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))

    # Macro OvR AUROC (exact rank formula, no sklearn dep)
    aurocs = []
    for c in range(5):
        pos = y_true == c
        n_pos = int(np.sum(pos))
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        scores = p_clip[:, c]
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        # Average tied ranks
        s_sorted = scores[order]
        diffs = np.nonzero(np.diff(s_sorted))[0]
        starts = np.concatenate(([0], diffs + 1))
        ends = np.concatenate((diffs + 1, [n]))
        for st, en in zip(starts, ends):
            if en - st > 1:
                ranks[order[st:en]] = 0.5 * (st + 1 + en)
        u = float(np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0)
        aurocs.append(u / (n_pos * n_neg))
    macro_auroc = float(np.mean(aurocs)) if aurocs else 0.0

    # True vs estimated group shares: weighted (CFPB) vs argmax vs threshold=0.80
    true_shares = np.array([np.mean(y_true == c) for c in range(5)])
    weighted_shares = np.mean(p_clip, axis=0)
    argmax_shares = np.array([np.mean(y_pred == c) for c in range(5)])
    max_p = np.max(p_clip, axis=1)
    keep80 = max_p >= 0.80
    cov80 = float(np.mean(keep80))
    thresh80_shares = (
        np.array([np.mean(y_pred[keep80] == c) for c in range(5)])
        if np.any(keep80)
        else np.zeros(5)
    )

    per_class: dict[str, dict[str, Any]] = {}
    for c, label in enumerate(RACE_LABELS):
        per_class[label] = {
            "support": int(np.sum(y_true == c)),
            "true_share": round(float(true_shares[c]), 4),
            "weighted_share": round(float(weighted_shares[c]), 4),
            "argmax_share": round(float(argmax_shares[c]), 4),
            "thresh80_share": round(float(thresh80_shares[c]), 4),
            "weighted_diff": round(float(weighted_shares[c] - true_shares[c]), 4),
            "argmax_diff": round(float(argmax_shares[c] - true_shares[c]), 4),
            "f1": round(float(f1s[c]), 4),
        }

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_auroc": round(macro_auroc, 4),
        "log_loss": round(nll, 4),
        "brier": round(brier, 4),
        "share_mae_weighted_cfpb": round(
            float(np.mean(np.abs(weighted_shares - true_shares))), 4
        ),
        "share_mae_argmax": round(
            float(np.mean(np.abs(argmax_shares - true_shares))), 4
        ),
        "share_mae_thresh80": round(
            float(np.mean(np.abs(thresh80_shares - true_shares))), 4
        ),
        "thresh80_coverage": round(cov80, 4),
        "per_class": per_class,
    }


def build_benchmark_configs() -> list[tuple[str, Callable[[pl.DataFrame], pl.DataFrame]]]:
    return [
        (
            "geo_only_county",
            lambda d: d.select(
                r=name2demo.predict_race(
                    county=pl.col("county"), include_geo_level=True
                )
            ),
        ),
        (
            "geo_only_zip",
            lambda d: d.select(
                r=name2demo.predict_race(
                    zip=pl.col("zip"),
                    county=pl.col("county"),
                    include_geo_level=True,
                )
            ),
        ),
        (
            "name_only_last",
            lambda d: d.select(r=name2demo.predict_race(last=pl.col("last"))),
        ),
        (
            "name_only_first_last",
            lambda d: d.select(
                r=name2demo.predict_race(pl.col("first"), pl.col("last"))
            ),
        ),
        (
            "neural_bisg_last_zip",
            lambda d: d.select(
                r=name2demo.predict_race(
                    last=pl.col("last"),
                    zip=pl.col("zip"),
                    county=pl.col("county"),
                    include_geo_level=True,
                )
            ),
        ),
        (
            "neural_bifsg_county",
            lambda d: d.select(
                r=name2demo.predict_race(
                    pl.col("first"),
                    pl.col("last"),
                    county=pl.col("county"),
                    include_geo_level=True,
                )
            ),
        ),
        (
            "neural_bifsg_zip",
            lambda d: d.select(
                r=name2demo.predict_race(
                    pl.col("first"),
                    pl.col("last"),
                    zip=pl.col("zip"),
                    county=pl.col("county"),
                    include_geo_level=True,
                )
            ),
        ),
        (
            "neural_bifsg_zip_sex",
            lambda d: d.select(
                r=name2demo.predict_race(
                    pl.col("first"),
                    pl.col("last"),
                    zip=pl.col("zip"),
                    county=pl.col("county"),
                    sex=pl.col("sex"),
                    include_geo_level=True,
                )
            ),
        ),
        (
            "neural_bifsg_zip_age",
            lambda d: d.select(
                r=name2demo.predict_race(
                    pl.col("first"),
                    pl.col("last"),
                    zip=pl.col("zip"),
                    county=pl.col("county"),
                    age=pl.col("age"),
                    include_geo_level=True,
                )
            ),
        ),
        (
            "neural_bifsg_zip_age_sex",
            lambda d: d.select(
                r=name2demo.predict_race(
                    pl.col("first"),
                    pl.col("last"),
                    zip=pl.col("zip"),
                    county=pl.col("county"),
                    age=pl.col("age"),
                    sex=pl.col("sex"),
                    include_geo_level=True,
                )
            ),
        ),
        (
            "neural_bifsg_zip_age_sex_party",
            lambda d: d.select(
                r=name2demo.predict_race(
                    pl.col("first"),
                    pl.col("last"),
                    zip=pl.col("zip"),
                    county=pl.col("county"),
                    age=pl.col("age"),
                    sex=pl.col("sex"),
                    party=pl.col("party"),
                    include_geo_level=True,
                )
            ),
        ),
    ]


def print_per_class_table(
    true_dist: dict[str, float], results: dict[str, dict[str, Any]]
) -> None:
    print("\nPer-class shares: CFPB weighted (argmax) vs True:")
    header = f"{'Model':30s} | " + " | ".join(f"{r:15s}" for r in RACE_LABELS)
    print(header)
    print("-" * len(header))
    true_cells = " | ".join(f"{true_dist[r]:<15.4f}" for r in RACE_LABELS)
    print(f"{'TRUE (ground truth)':30s} | {true_cells}")
    for label, m in results.items():
        pc = m["per_class"]
        cells = " | ".join(
            f"{pc[r]['weighted_share']:.4f} ({pc[r]['argmax_share']:.4f})"
            for r in RACE_LABELS
        )
        print(f"{label:30s} | {cells}")


def evaluate_split(title: str, df: pl.DataFrame) -> dict[str, Any]:
    n = df.height
    y_true = df["y_true"].to_numpy()
    true_dist = {
        RACE_LABELS[c]: round(float(np.mean(y_true == c)), 4) for c in range(5)
    }

    geo_lookup_df = df.select(
        g=name2demo.lookup_geo(
            zip=pl.col("zip"),
            county=pl.col("county"),
            state=pl.col("state"),
        )
    ).unnest("g")
    dataset_geo_match = summarize_geo_levels(geo_lookup_df["geo_level"], n)

    print(f"\n=== {title} (n={n:,}) ===")
    print(f"Ground-truth self-reported shares: {true_dist}")
    print(
        "Dataset geo match (zip -> county -> state -> none): "
        f"{dataset_geo_match['counts']} ({format_geo_brief(dataset_geo_match)})\n"
    )

    results: dict[str, dict[str, Any]] = {}
    for label, fn in build_benchmark_configs():
        t0 = time.perf_counter()
        out = fn(df).unnest("r")
        elapsed = time.perf_counter() - t0

        probs = np.column_stack([out[c].to_numpy() for c in PROB_COLS])
        if probs.shape != (n, 5) or not np.all(np.isfinite(probs)):
            raise ValueError(
                f"Invalid or non-finite probabilities for {label} on {title}"
            )

        m = eval_probs(probs, y_true)
        if "geo_level" in out.columns:
            geo_match = summarize_geo_levels(out["geo_level"], n)
        else:
            geo_match = summarize_geo_levels(["none"] * n, n)
        m["geo_match"] = geo_match
        m["elapsed_s"] = round(elapsed, 3)
        results[label] = m

        print(
            f"{label:30s} | Acc={m['accuracy']:.4f} MacroF1={m['macro_f1']:.4f} "
            f"AUROC={m['macro_auroc']:.4f} NLL={m['log_loss']:.4f} Brier={m['brier']:.4f} | "
            f"ShareMAE(CFPB={m['share_mae_weighted_cfpb']:.4f}, argmax={m['share_mae_argmax']:.4f}, "
            f"t80={m['share_mae_thresh80']:.4f}@{m['thresh80_coverage']:.1%}) | "
            f"Geo({format_geo_brief(geo_match)}) [{elapsed:.2f}s]"
        )

    print_per_class_table(true_dist, results)
    return {
        "n": n,
        "true_shares": true_dist,
        "dataset_geo_match": dataset_geo_match,
        "models": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark name2demo Neural-BIFSG / BISG on NCSBE Durham + Alamance voter rolls."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "ncsbe_cache",
        help="Directory to cache downloaded NCSBE county zip files and JSON results.",
    )
    parser.add_argument(
        "--all-voters-sample",
        type=int,
        default=50_000,
        help=(
            "Stratified sample size across all eligible Durham+Alamance voters alongside "
            "the strictly unseen holdout (0 to skip, <0 for all voters; default: 50000)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for --all-voters-sample stratified sampling.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output JSON path (default: <cache-dir>/bifsg_benchmark_results.json).",
    )
    args = parser.parse_args(argv)

    include_all = args.all_voters_sample != 0
    df_unseen, df_all = load_ncsbe_voters(args.cache_dir, include_all=include_all)

    splits_payload: dict[str, dict[str, Any]] = {}
    strict_res = evaluate_split(
        "Strictly Unseen Names Holdout (Durham + Alamance)", df_unseen
    )
    splits_payload["strict_unseen"] = strict_res

    if include_all and df_all is not None:
        df_sample = stratified_sample_df(
            df_all, args.all_voters_sample, seed=args.seed
        )
        all_title = (
            f"All Eligible Voters Stratified Sample (Durham + Alamance, target={args.all_voters_sample:,})"
            if args.all_voters_sample > 0
            else "All Eligible Voters Full Population (Durham + Alamance)"
        )
        splits_payload["all_voters"] = evaluate_split(all_title, df_sample)

    out_json = args.out_json or (args.cache_dir / "bifsg_benchmark_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "counties": [
            {"id": cid, "name": cname, "fips": fips}
            for cid, cname, fips in NCSBE_COUNTIES
        ],
        "all_voters_sample": args.all_voters_sample,
        "seed": args.seed,
        "true_shares": strict_res["true_shares"],
        "models": strict_res["models"],
        "splits": splits_payload,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark summary to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
