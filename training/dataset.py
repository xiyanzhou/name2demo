"""Leak-free dataset loader with Kish ESS weighting and holdout vs full-data modes.

Supports two data loading regimes:
1. Held-out evaluation mode (`full_data=False`, default):
   - Name-disjoint blake2b hash split (matching `training/normalize.py`):
     * train: h < 85  (pairs: hf < 85 and hl < 85)
     * val:   85 <= h < 92 (pairs: 85 <= hf < 92 and 85 <= hl < 92)
     * test:  h >= 92 (pairs: hf >= 92 and hl >= 92)
   - NCSBE excludes `county_id in {1, 32}` (Alamance and Durham) from all training,
     validation, and marginal tables so there is zero overlap with the Durham +
     Alamance voter benchmarks.
   - Rosenman et al. (2023) is excluded by default when `full_data=False` (since NC
     is one of its six source states) to guarantee zero Durham + Alamance overlap.
   - External OOD benchmarks (`nomquamgender` + `nomquamgender_unseen` `h >= 92`,
     and `tzioumis_2018` + `tzioumis_2018_unseen` `h >= 92`) are evaluation-only.
2. Full-data production mode (`full_data=True`):
   - Uses 100% of names across all hash buckets (`0..99`), all 100 NC counties
     (no county exclusion, no 2% val holdout), plus Rosenman 2023 (exact Bayes
     prior-shifted to 2020 US national priors).
   - Cached separately (`ncsbe_full_*.npz`) from held-out caches (`ncsbe_clean_*.npz`).

Prior-shifted voter marginals & pairs use exact Kish Effective Sample Size (ESS):
    ESS = (sum_r c_r * w_r)^2 / sum_r (c_r * w_r^2)
"""

from __future__ import annotations

import io
import json
import random
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from training.data import (
    URLS,
    JointTable,
    MarginalTable,
    US_PI,
    download_file,
    parse_brazil_ibge_gz,
    parse_census_2000_last_zip,
    parse_census_2010_last_zip,
    parse_census_2020_race_xlsx,
    parse_census_2020_sex_xlsx,
    parse_insee_gender,
    parse_nomquamgender_ood,
    parse_nyc_baby_names_csv,
    parse_persian_gender_csv,
    parse_rosenman_parquet_prior_shifted,
    parse_spain_ine_csvs,
    parse_ssa_babynames,
    parse_tzioumis_2018_ood,
    parse_uci_gender_zip,
    parse_wgnd2_d1_csv_gz,
)
from training.normalize import normalize_name, split_name_pair, split_name_single

EXCLUDED_NCSBE_COUNTY_IDS: frozenset[int] = frozenset({1, 32})  # Alamance (1), Durham (32)

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "artifacts" / "data_cache"


def kish_ess_prior_shift(
    raw_counts: np.ndarray,
    class_imp: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Apply exact Bayes prior-shift and compute exact Kish Effective Sample Size (ESS).

    Given raw class counts `c_r` and importance weights `w_r`:
        p_adj[r] = (c_r * w_r) / sum_k(c_k * w_k)
        ESS      = (sum_r c_r * w_r)^2 / sum_r(c_r * w_r^2)
    """
    c = np.asarray(raw_counts, dtype=np.float64)
    w = np.asarray(class_imp, dtype=np.float64)
    cw = c * w
    s1 = float(cw.sum())
    if s1 <= 0.0:
        return np.zeros_like(c, dtype=np.float32), 0.0
    s2 = float(np.sum(c * (w * w)))
    ess = (s1 * s1) / max(s2, 1e-12)
    probs = (cw / s1).astype(np.float32)
    return probs, float(ess)


def _empty_joint(source: str) -> JointTable:
    return JointTable(
        firsts=[],
        lasts=[],
        race_probs=np.zeros((0, 5), dtype=np.float32),
        has_race=np.zeros((0,), dtype=np.bool_),
        gender_probs=np.zeros((0, 2), dtype=np.float32),
        has_gender=np.zeros((0,), dtype=np.bool_),
        weights=np.zeros((0,), dtype=np.float32),
        source=source,
    )


def _empty_marginal(source: str, field_kind: str, task: str) -> MarginalTable:
    dim = 5 if task == "race" else 2
    return MarginalTable(
        names=[],
        probs=np.zeros((0, dim), dtype=np.float32),
        counts=np.zeros((0,), dtype=np.float32),
        source=source,
        field_kind=field_kind,
        task=task,
    )


def _parse_ncsbe(
    zip_path: Path,
    *,
    exclude_county_ids: frozenset[int],
    full_data: bool,
    val_rw_target: int = 50_000,
    middle_min_count: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream-parse `ncvoter_Statewide.zip` with exact Kish ESS prior-shifted weights.

    When `full_data=False`:
      - Excludes `exclude_county_ids` (default `{1, 32}` = Alamance, Durham).
      - Reserves 2% uniform individual-voter holdout (`val_realworld`, non-test names).
      - Enforces strict `blake2b` split (`train`, `val`, `test_unseen`).
      - Produces train marginals (`first_race_train`, `last_race_train`,
        `middle_race_train` with `len>=2, c>=3`, `first_sex_train`, `first_sex_val`).

    When `full_data=True`:
      - Includes all 100 NC counties (`exclude_county_ids` empty) and 100% of names
        across all hash buckets into `train` and `*_train` marginals.
      - Leaves `val`, `val_raw`, `val_realworld`, `test_unseen`, `first_sex_val` empty.
    """
    norm_cache: dict[str, str] = {}

    def _norm(s: str) -> str:
        res = norm_cache.get(s)
        if res is None:
            res = normalize_name(s)
            norm_cache[s] = res
        return res

    agg_train: dict[tuple[str, str], list[int]] = {}
    agg_val: dict[tuple[str, str], list[int]] = {}
    agg_test: dict[tuple[str, str], list[int]] = {}

    first_race_tr: dict[str, list[int]] = {}
    last_race_tr: dict[str, list[int]] = {}
    middle_race_tr: dict[str, list[int]] = {}
    first_sex_tr: dict[str, list[int]] = {}
    first_sex_va: dict[str, list[int]] = {}

    rw_firsts: list[str] = []
    rw_lasts: list[str] = []
    rw_race: list[int] = []
    rw_gender: list[int] = []
    rw_seen = 0

    race_map_nl = {"W": 0, "B": 1, "A": 3, "P": 3, "I": 4, "M": 4, "O": 4}
    rng = random.Random(seed)

    n_seen = 0
    n_excl_county = 0
    n_kept = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_members = [m for m in zf.namelist() if m.lower().endswith((".txt", ".tsv", ".csv"))]
        target_member = max(txt_members, key=lambda m: zf.getinfo(m).file_size)

        with zf.open(target_member, "r") as raw_f:
            tf = io.TextIOWrapper(raw_f, encoding="latin-1", errors="replace")
            header_line = tf.readline().lstrip("\ufeff")
            headers = [h.strip().strip('"').strip().lower() for h in header_line.split("\t")]
            col = {h: i for i, h in enumerate(headers)}

            idx_cty = col["county_id"]
            idx_first = col["first_name"]
            idx_mid = col.get("middle_name", -1)
            idx_last = col["last_name"]
            idx_race = col["race_code"]
            idx_eth = col["ethnic_code"]
            idx_gen = col["gender_code"]
            idx_conf = col.get("confidential_ind", -1)
            max_idx = max(idx_cty, idx_first, idx_mid, idx_last, idx_race, idx_eth, idx_gen, idx_conf)

            for line in tf:
                n_seen += 1
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max_idx:
                    continue

                if exclude_county_ids:
                    raw_cty = parts[idx_cty].strip().strip('"').strip()
                    if raw_cty.isdigit() and int(raw_cty) in exclude_county_ids:
                        n_excl_county += 1
                        continue

                if idx_conf >= 0 and parts[idx_conf].strip().strip('"').strip().upper() == "Y":
                    continue

                raw_f = parts[idx_first].strip().strip('"').strip()
                raw_l = parts[idx_last].strip().strip('"').strip()
                if "#" in raw_f or "#" in raw_l:
                    continue

                eth = parts[idx_eth].strip().strip('"').strip().upper()
                rc = parts[idx_race].strip().strip('"').strip().upper()
                gc = parts[idx_gen].strip().strip('"').strip().upper()

                if eth == "HL":
                    race_id = 2
                elif eth == "NL":
                    race_id = race_map_nl.get(rc, -1)
                else:
                    race_id = -1

                gender_id = 0 if gc == "F" else (1 if gc == "M" else -1)
                if race_id == -1 and gender_id == -1:
                    continue

                nf = _norm(raw_f)
                nl = _norm(raw_l)
                if not nf or not nl:
                    continue

                n_kept += 1

                # Real-world 2% individual voter holdout (held-out mode only)
                if not full_data and val_rw_target > 0 and race_id >= 0 and rng.random() < 0.02:
                    sf_sp = split_name_single(nf)
                    sl_sp = split_name_single(nl)
                    if sf_sp != "test" and sl_sp != "test":
                        rw_seen += 1
                        if len(rw_firsts) < val_rw_target:
                            rw_firsts.append(nf)
                            rw_lasts.append(nl)
                            rw_race.append(race_id)
                            rw_gender.append(gender_id)
                        else:
                            j = rng.randrange(rw_seen)
                            if j < val_rw_target:
                                rw_firsts[j] = nf
                                rw_lasts[j] = nl
                                rw_race[j] = race_id
                                rw_gender[j] = gender_id
                    continue

                if full_data:
                    sf = sl = sp = "train"
                else:
                    sf = split_name_single(nf)
                    sl = split_name_single(nl)
                    sp = split_name_pair(nf, nl)

                if sf == "train":
                    if race_id >= 0:
                        rec = first_race_tr.get(nf)
                        if rec is None:
                            rec = [0, 0, 0, 0, 0]
                            first_race_tr[nf] = rec
                        rec[race_id] += 1
                    if gender_id >= 0:
                        rec = first_sex_tr.get(nf)
                        if rec is None:
                            rec = [0, 0]
                            first_sex_tr[nf] = rec
                        rec[gender_id] += 1
                elif sf == "val" and gender_id >= 0:
                    rec = first_sex_va.get(nf)
                    if rec is None:
                        rec = [0, 0]
                        first_sex_va[nf] = rec
                    rec[gender_id] += 1

                if sl == "train" and race_id >= 0:
                    rec = last_race_tr.get(nl)
                    if rec is None:
                        rec = [0, 0, 0, 0, 0]
                        last_race_tr[nl] = rec
                    rec[race_id] += 1

                # Middle name (race marginal only; len >= 2 to exclude single-letter initials)
                if idx_mid >= 0 and race_id >= 0:
                    raw_m = parts[idx_mid].strip().strip('"').strip()
                    if raw_m and "#" not in raw_m:
                        nm = _norm(raw_m)
                        if len(nm) >= 2 and (full_data or split_name_single(nm) == "train"):
                            rec = middle_race_tr.get(nm)
                            if rec is None:
                                rec = [0, 0, 0, 0, 0]
                                middle_race_tr[nm] = rec
                            rec[race_id] += 1

                if sp == "train":
                    bucket = agg_train
                elif sp == "val":
                    bucket = agg_val
                elif sp == "test":
                    bucket = agg_test
                else:
                    continue

                key = (nf, nl)
                rec = bucket.get(key)
                if rec is None:
                    rec = [0, 0, 0, 0, 0, 0, 0]
                    bucket[key] = rec
                if race_id >= 0:
                    rec[race_id] += 1
                if gender_id >= 0:
                    rec[5 + gender_id] += 1

    # Filter middle names by minimum raw count (`c >= 3`) to remove noisy one-off typos
    if middle_min_count > 1:
        middle_race_tr = {k: v for k, v in middle_race_tr.items() if sum(v) >= middle_min_count}

    tag = "full" if full_data else "clean"
    print(
        f"[dataset] NCSBE {tag} parsed {n_seen:,} rows (excluded {n_excl_county:,} rows) -> "
        f"kept {n_kept:,} | pairs: train={len(agg_train):,}, val={len(agg_val):,}, "
        f"test={len(agg_test):,}, val_rw={len(rw_firsts):,} | marginals(tr): "
        f"first_race={len(first_race_tr):,}, last_race={len(last_race_tr):,}, "
        f"middle_race(c>={middle_min_count})={len(middle_race_tr):,}, first_sex={len(first_sex_tr):,}",
        flush=True,
    )

    nc_totals = np.zeros(5, dtype=np.float64)
    for rec in agg_train.values():
        nc_totals += np.asarray(rec[:5], dtype=np.float64)
    nc_pi = nc_totals / max(float(nc_totals.sum()), 1.0)
    class_imp = np.clip(US_PI / np.maximum(nc_pi, 1e-6), 0.3, 4.0)
    print(
        f"[dataset] NC {tag} prior={np.round(nc_pi, 4).tolist()} -> NC->US weights={np.round(class_imp, 3).tolist()}",
        flush=True,
    )

    np_rng = np.random.default_rng(seed)

    def _agg_to_joint(
        agg: dict[tuple[str, str], list[int]],
        *,
        source: str,
        apply_prior_reweight: bool,
        sublinear_power: float,
    ) -> JointTable:
        if not agg:
            return _empty_joint(source)
        items = list(agg.items())
        n = len(items)
        perm = np_rng.permutation(n)
        firsts: list[str] = []
        lasts: list[str] = []
        race_probs = np.zeros((n, 5), dtype=np.float32)
        has_race = np.zeros(n, dtype=np.bool_)
        gender_probs = np.zeros((n, 2), dtype=np.float32)
        has_gender = np.zeros(n, dtype=np.bool_)
        weights = np.ones(n, dtype=np.float32)

        for out_i, src_i in enumerate(perm):
            (f, l), rec = items[int(src_i)]
            firsts.append(f)
            lasts.append(l)
            r_cnt = np.asarray(rec[:5], dtype=np.float64)
            r_sum = float(r_cnt.sum())
            g_cnt = np.asarray(rec[5:7], dtype=np.float64)
            g_sum = float(g_cnt.sum())

            if r_sum > 0.0:
                if apply_prior_reweight:
                    p_adj, ess = kish_ess_prior_shift(r_cnt, class_imp)
                    race_probs[out_i] = p_adj
                    # Scale sublinear ESS weight by mean importance ratio so US-prior balance holds
                    r_adj_mean = float(np.sum(r_cnt * class_imp)) / r_sum
                    w = (max(ess, 1.0) ** sublinear_power) * r_adj_mean
                else:
                    race_probs[out_i] = (r_cnt / r_sum).astype(np.float32)
                    w = max(r_sum, g_sum, 1.0) ** sublinear_power
                has_race[out_i] = True
            else:
                w = max(g_sum, 1.0) ** sublinear_power

            if g_sum > 0.0:
                gender_probs[out_i] = (g_cnt / g_sum).astype(np.float32)
                has_gender[out_i] = True
            weights[out_i] = float(w)

        return JointTable(
            firsts=firsts,
            lasts=lasts,
            race_probs=race_probs,
            has_race=has_race,
            gender_probs=gender_probs,
            has_gender=has_gender,
            weights=weights,
            source=source,
        )

    def _dict_to_marginal_race_kish(
        d: dict[str, list[int]], field_kind: str, source: str
    ) -> MarginalTable:
        if not d:
            return _empty_marginal(source, field_kind, "race")
        names = sorted(d.keys())
        probs = np.zeros((len(names), 5), dtype=np.float32)
        counts = np.zeros(len(names), dtype=np.float32)
        for i, name in enumerate(names):
            p_adj, ess = kish_ess_prior_shift(np.asarray(d[name], dtype=np.float64), class_imp)
            probs[i] = p_adj
            counts[i] = ess
        return MarginalTable(
            names=names, probs=probs, counts=counts, source=source, field_kind=field_kind, task="race"
        )

    def _dict_to_marginal_sex(d: dict[str, list[int]], source: str) -> MarginalTable:
        if not d:
            return _empty_marginal(source, "first", "gender")
        names = sorted(d.keys())
        probs = np.zeros((len(names), 2), dtype=np.float32)
        counts = np.zeros(len(names), dtype=np.float32)
        for i, name in enumerate(names):
            raw_c = np.asarray(d[name], dtype=np.float64)
            s = float(raw_c.sum())
            probs[i] = (raw_c / max(s, 1e-12)).astype(np.float32)
            counts[i] = float(s)
        return MarginalTable(
            names=names, probs=probs, counts=counts, source=source, field_kind="first", task="gender"
        )

    n_rw = len(rw_firsts)
    if n_rw > 0:
        rw_perm = np_rng.permutation(n_rw)
        rw_f_shuf = [rw_firsts[int(i)] for i in rw_perm]
        rw_l_shuf = [rw_lasts[int(i)] for i in rw_perm]
        rw_r_probs = np.zeros((n_rw, 5), dtype=np.float32)
        rw_has_r = np.zeros(n_rw, dtype=np.bool_)
        rw_g_probs = np.zeros((n_rw, 2), dtype=np.float32)
        rw_has_g = np.zeros(n_rw, dtype=np.bool_)
        rw_weights = np.ones(n_rw, dtype=np.float32)
        for out_i, src_i in enumerate(rw_perm):
            si = int(src_i)
            r_id = rw_race[si]
            g_id = rw_gender[si]
            if r_id >= 0:
                rw_r_probs[out_i, r_id] = 1.0
                rw_has_r[out_i] = True
                rw_weights[out_i] = float(class_imp[r_id])
            if g_id >= 0:
                rw_g_probs[out_i, g_id] = 1.0
                rw_has_g[out_i] = True
        val_rw_tbl = JointTable(
            firsts=rw_f_shuf,
            lasts=rw_l_shuf,
            race_probs=rw_r_probs,
            has_race=rw_has_r,
            gender_probs=rw_g_probs,
            has_gender=rw_has_g,
            weights=rw_weights,
            source=f"ncsbe_{tag}_val_realworld",
        )
    else:
        val_rw_tbl = _empty_joint(f"ncsbe_{tag}_val_realworld")

    return {
        "train": _agg_to_joint(agg_train, source=f"ncsbe_{tag}_train", apply_prior_reweight=True, sublinear_power=0.5),
        "val": _agg_to_joint(agg_val, source=f"ncsbe_{tag}_val", apply_prior_reweight=True, sublinear_power=1.0),
        "val_raw": _agg_to_joint(agg_val, source=f"ncsbe_{tag}_val_raw", apply_prior_reweight=False, sublinear_power=1.0),
        "val_realworld": val_rw_tbl,
        "test_unseen": _agg_to_joint(agg_test, source=f"ncsbe_{tag}_test_unseen", apply_prior_reweight=True, sublinear_power=1.0),
        "first_race_train": _dict_to_marginal_race_kish(first_race_tr, "first", f"ncsbe_{tag}_first_race_tr"),
        "last_race_train": _dict_to_marginal_race_kish(last_race_tr, "last", f"ncsbe_{tag}_last_race_tr"),
        "middle_race_train": _dict_to_marginal_race_kish(middle_race_tr, "first", f"ncsbe_{tag}_middle_race_tr"),
        "first_sex_train": _dict_to_marginal_sex(first_sex_tr, f"ncsbe_{tag}_first_sex_tr"),
        "first_sex_val": _dict_to_marginal_sex(first_sex_va, f"ncsbe_{tag}_first_sex_va"),
    }


def parse_ncsbe_clean(
    zip_path: Path,
    *,
    exclude_county_ids: frozenset[int] = EXCLUDED_NCSBE_COUNTY_IDS,
    val_rw_target: int = 50_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Held-out NCSBE parser (excludes benchmark counties `{1, 32}`, strict hash splits, Kish ESS)."""
    return _parse_ncsbe(
        zip_path,
        exclude_county_ids=exclude_county_ids,
        full_data=False,
        val_rw_target=val_rw_target,
        seed=seed,
    )


def parse_ncsbe_full(
    zip_path: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Full-data NCSBE parser (all 100 NC counties, 100% of names, Kish ESS)."""
    return _parse_ncsbe(
        zip_path,
        exclude_county_ids=frozenset(),
        full_data=True,
        val_rw_target=0,
        seed=seed,
    )


@dataclass
class DatasetBundle:
    # Core US Census 2020 & 2010 + SSA
    c20_last_train: MarginalTable
    c20_last_val: MarginalTable
    c20_last_test: MarginalTable
    c20_first_train: MarginalTable
    c20_first_val: MarginalTable
    c20_first_test: MarginalTable
    c20_sex_train: MarginalTable
    c20_sex_val: MarginalTable
    c20_sex_test: MarginalTable

    c10_last_train: MarginalTable
    ssa_sex_train: MarginalTable
    ssa_sex_val: MarginalTable
    ssa_sex_test: MarginalTable

    # NCSBE joint & marginal tables (Kish ESS weighted for race)
    ncsbe_train: JointTable
    ncsbe_val: JointTable
    ncsbe_val_raw: JointTable
    ncsbe_val_realworld: JointTable
    ncsbe_test_unseen: JointTable
    ncsbe_first_race_train: MarginalTable
    ncsbe_last_race_train: MarginalTable
    ncsbe_first_sex_train: MarginalTable
    ncsbe_first_sex_val: MarginalTable

    # External OOD evaluation sets (evaluation-only)
    ood_nomquamgender: MarginalTable

    # Additional US race & gender tables
    c00_last_train: MarginalTable
    ncsbe_middle_race_train: MarginalTable
    nyc_first_race_train: MarginalTable
    nyc_sex_train: MarginalTable

    # Rosenman 2023 (excluded when full_data=False by default; included when full_data=True)
    rosenman_first_train: MarginalTable | None = None
    rosenman_last_train: MarginalTable | None = None

    # International / Multi-Country Gender Tables (zero NC voter overlap)
    wgnd_sex_train: MarginalTable = field(default_factory=lambda: _empty_marginal("wipo_wgnd2", "first", "gender"))
    brazil_sex_train: MarginalTable = field(default_factory=lambda: _empty_marginal("brazil_ibge_2010", "first", "gender"))
    spain_sex_train: MarginalTable = field(default_factory=lambda: _empty_marginal("spain_ine_sex", "first", "gender"))
    insee_sex_train: MarginalTable = field(default_factory=lambda: _empty_marginal("france_insee_sex", "first", "gender"))
    uci_sex_train: MarginalTable = field(default_factory=lambda: _empty_marginal("uci_gender_by_name", "first", "gender"))
    persian_sex_train: MarginalTable = field(default_factory=lambda: _empty_marginal("persian_romanized_sex", "first", "gender"))

    # Strict unseen-hash OOD evaluation sets (h >= 92 -> zero name overlap with any training source)
    ood_nomquamgender_unseen: MarginalTable = field(
        default_factory=lambda: _empty_marginal("nomquamgender_ood:test", "first", "gender")
    )
    ood_tzioumis_race: MarginalTable = field(
        default_factory=lambda: _empty_marginal("tzioumis_2018_ood", "first", "race")
    )
    ood_tzioumis_race_unseen: MarginalTable = field(
        default_factory=lambda: _empty_marginal("tzioumis_2018_ood:test", "first", "race")
    )

    # Pre-configured calibrated down-weighting schedules: list of (table, count_scale, max_count_cap)
    extra_race_first_train: list[tuple[MarginalTable, float, float]] = field(default_factory=list)
    extra_race_last_train: list[tuple[MarginalTable, float, float]] = field(default_factory=list)
    extra_gender_train: list[tuple[MarginalTable, float, float]] = field(default_factory=list)

    full_data: bool = False


def _ensure_marginal(proc_dir: Path, cache_name: str, builder) -> MarginalTable:
    p = proc_dir / f"{cache_name}.npz"
    if p.is_file():
        return MarginalTable.load_npz(p)
    tbl = builder()
    tbl.save_npz(p)
    return tbl


def load_datasets(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    full_data: bool = False,
    include_rosenman: bool | None = None,
    seed: int = 42,
) -> DatasetBundle:
    """Download (if missing), cache, and load all verified race & gender datasets.

    Args:
        cache_dir: Directory containing `raw/` and `processed/`.
        full_data: If `False`, enforces strict `h < 85` / `85..91` / `92..99` splits,
            excludes NCSBE Durham (32) + Alamance (1), and defaults
            `include_rosenman=False`. If `True`, loads 100% of names across all hash
            buckets, all 100 NC counties, and includes Rosenman 2023.
        include_rosenman: Override whether to load Rosenman 2023 (defaults to `full_data`).
        seed: Random seed for deterministic NCSBE shuffling / 2% real-world holdout.
    """
    proc = cache_dir / "processed"
    raw = cache_dir / "raw"
    proc.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    use_rosenman = full_data if include_rosenman is None else include_rosenman

    # --- Core US Census 2020 / 2010 / 2000 ---
    c20_last = _ensure_marginal(
        proc,
        "census2020_last_race",
        lambda: parse_census_2020_race_xlsx(
            download_file(URLS["census2020_last_race"], raw / "Names2020_LastNames_RaceHispanic.xlsx"),
            field_kind="last",
            source_name="census2020_last_race",
        ),
    )
    c20_first = _ensure_marginal(
        proc,
        "census2020_first_race",
        lambda: parse_census_2020_race_xlsx(
            download_file(URLS["census2020_first_race"], raw / "Names2020_FirstNames_RaceHispanic.xlsx"),
            field_kind="first",
            source_name="census2020_first_race",
        ),
    )
    c20_sex = _ensure_marginal(
        proc,
        "census2020_first_sex",
        lambda: parse_census_2020_sex_xlsx(
            download_file(URLS["census2020_first_sex"], raw / "Names2020_FirstNames_Sex.xlsx")
        ),
    )
    c10_last = _ensure_marginal(
        proc,
        "census2010_last_race",
        lambda: parse_census_2010_last_zip(
            download_file(URLS["census2010_last_zip"], raw / "census2010_names.zip")
        ),
    )
    c00_last = _ensure_marginal(
        proc,
        "census2000_last_race",
        lambda: parse_census_2000_last_zip(
            download_file(URLS["census2000_last_zip"], raw / "census2000_names.zip")
        ),
    )

    # --- SSA Baby Names (1880-2024, actuarial living-cohort weighted) ---
    def _build_ssa() -> MarginalTable:
        primary_p: Path | None = None
        fallback_p: Path | None = None
        try:
            primary_p = download_file(URLS["ssa_primary_zip"], raw / "ssa_babynames_dxdc.zip")
        except Exception:
            fallback_p = download_file(URLS["ssa_fallback_txt"], raw / "ssa_alldata.txt")
        return parse_ssa_babynames(primary_p, fallback_txt_path=fallback_p)

    ssa_sex = _ensure_marginal(proc, "ssa_1880_2024_living", _build_ssa)

    # --- NYC Popular Baby Names (Ethnicity + Sex) ---
    nyc_race_p = proc / "nyc_baby_names_race.npz"
    nyc_sex_p = proc / "nyc_baby_names_sex.npz"
    if nyc_race_p.is_file() and nyc_sex_p.is_file():
        nyc_race = MarginalTable.load_npz(nyc_race_p)
        nyc_sex = MarginalTable.load_npz(nyc_sex_p)
    else:
        nyc_csv = download_file(URLS["nyc_baby_names_csv"], raw / "nyc_popular_baby_names.csv")
        nyc_race, nyc_sex = parse_nyc_baby_names_csv(nyc_csv)
        nyc_race.save_npz(nyc_race_p)
        nyc_sex.save_npz(nyc_sex_p)

    # --- Rosenman 2023 (full-data / opt-in) ---
    ros_first_full: MarginalTable | None = None
    ros_last_full: MarginalTable | None = None
    if use_rosenman:
        ros_stats_p = download_file(URLS["rosenman_stats_json"], raw / "rosenman_stats.json", min_bytes=100)
        ros_first_full = _ensure_marginal(
            proc,
            "rosenman_first_us",
            lambda: parse_rosenman_parquet_prior_shifted(
                download_file(URLS["rosenman_first_parquet"], raw / "rosenman_first_name_race.parquet"),
                ros_stats_p,
                field_kind="first",
                source_name="rosenman_first_us",
            ),
        )
        ros_last_full = _ensure_marginal(
            proc,
            "rosenman_last_us",
            lambda: parse_rosenman_parquet_prior_shifted(
                download_file(URLS["rosenman_last_parquet"], raw / "rosenman_last_name_race.parquet"),
                ros_stats_p,
                field_kind="last",
                source_name="rosenman_last_us",
            ),
        )

    # --- International Gender Sources (zero NC voter overlap) ---
    wgnd_sex = _ensure_marginal(
        proc,
        "wipo_wgnd2_d1",
        lambda: parse_wgnd2_d1_csv_gz(
            download_file(URLS["wgnd2_d1_csv_gz"], raw / "wgnd_2_0_d1.csv.gz"),
            max_names=500_000,
        ),
    )
    brazil_sex = _ensure_marginal(
        proc,
        "brazil_ibge_2010",
        lambda: parse_brazil_ibge_gz(
            download_file(URLS["brazil_ibge_gz"], raw / "brazil_ibge_grupos.csv.gz")
        ),
    )
    spain_sex = _ensure_marginal(
        proc,
        "spain_ine_sex",
        lambda: parse_spain_ine_csvs(
            download_file(URLS["spain_ine_female_csv"], raw / "spain_ine_mujeres.csv"),
            download_file(URLS["spain_ine_male_csv"], raw / "spain_ine_hombres.csv"),
        ),
    )
    insee_sex = _ensure_marginal(
        proc,
        "france_insee_sex",
        lambda: parse_insee_gender(
            download_file(URLS["insee_births_2023_zip"], raw / "insee_prenoms_2023.zip"),
            download_file(URLS["insee_deaths_2024_csv"], raw / "insee_deaths_2024.csv"),
        ),
    )
    uci_sex = _ensure_marginal(
        proc,
        "uci_gender_by_name",
        lambda: parse_uci_gender_zip(
            download_file(URLS["uci_gender_zip"], raw / "uci_gender_by_name.zip")
        ),
    )
    persian_sex = _ensure_marginal(
        proc,
        "persian_romanized_sex",
        lambda: parse_persian_gender_csv(
            download_file(URLS["persian_gender_csv"], raw / "persian_gender_by_name.csv")
        ),
    )

    # --- External Zero-Shot OOD Evaluation Benchmarks ---
    ood_nqg = _ensure_marginal(
        proc,
        "nomquamgender_ood",
        lambda: parse_nomquamgender_ood(
            download_file(URLS["nomquamgender_json"], raw / "nomquamgender_name_data.json")
        ),
    )
    ood_tz = _ensure_marginal(
        proc,
        "tzioumis_2018_ood",
        lambda: parse_tzioumis_2018_ood(
            download_file(URLS["tzioumis_2018_xlsx"], raw / "tzioumis_2018.xlsx")
        ),
    )

    # --- NCSBE Statewide Voter File (Kish ESS + middle_race_train) ---
    nc_prefix = "ncsbe_full" if full_data else "ncsbe_clean"
    ncsbe_files = {
        "train": proc / f"{nc_prefix}_train.npz",
        "val": proc / f"{nc_prefix}_val.npz",
        "val_raw": proc / f"{nc_prefix}_val_raw.npz",
        "val_realworld": proc / f"{nc_prefix}_val_realworld.npz",
        "test_unseen": proc / f"{nc_prefix}_test_unseen.npz",
        "first_race_train": proc / f"{nc_prefix}_first_race_tr.npz",
        "last_race_train": proc / f"{nc_prefix}_last_race_tr.npz",
        "middle_race_train": proc / f"{nc_prefix}_middle_race_tr.npz",
        "first_sex_train": proc / f"{nc_prefix}_first_sex_tr.npz",
        "first_sex_val": proc / f"{nc_prefix}_first_sex_va.npz",
    }
    joint_keys = frozenset({"train", "val", "val_raw", "val_realworld", "test_unseen"})

    if all(p.is_file() for p in ncsbe_files.values()):
        ncsbe = {
            k: (JointTable.load_npz(p) if k in joint_keys else MarginalTable.load_npz(p))
            for k, p in ncsbe_files.items()
        }
    else:
        ncsbe_zip = download_file(
            URLS["ncsbe_statewide_zip"],
            raw / "ncvoter_Statewide.zip",
            timeout=300,
            min_bytes=10_000_000,
        )
        ncsbe = parse_ncsbe_full(ncsbe_zip, seed=seed) if full_data else parse_ncsbe_clean(ncsbe_zip, seed=seed)
        for k, p in ncsbe_files.items():
            ncsbe[k].save_npz(p)

    # Helper: select 100% of names in full-data mode, or strict hash split otherwise
    def _tr(tbl: MarginalTable) -> MarginalTable:
        return tbl if full_data else tbl.subset_by_split("train")

    def _va(tbl: MarginalTable) -> MarginalTable:
        return _empty_marginal(f"{tbl.source}:val", tbl.field_kind, tbl.task) if full_data else tbl.subset_by_split("val")

    def _te(tbl: MarginalTable) -> MarginalTable:
        return _empty_marginal(f"{tbl.source}:test", tbl.field_kind, tbl.task) if full_data else tbl.subset_by_split("test")

    c00_last_tr = _tr(c00_last)
    c10_last_tr = _tr(c10_last)
    nyc_race_tr = _tr(nyc_race)
    nyc_sex_tr = _tr(nyc_sex)
    ros_f_tr = _tr(ros_first_full) if ros_first_full is not None else None
    ros_l_tr = _tr(ros_last_full) if ros_last_full is not None else None

    wgnd_tr = _tr(wgnd_sex)
    brazil_tr = _tr(brazil_sex)
    spain_tr = _tr(spain_sex)
    insee_tr = _tr(insee_sex)
    uci_tr = _tr(uci_sex)
    persian_tr = _tr(persian_sex)

    # Pre-configured calibrated auxiliary schedules: (table, count_scale, max_count_cap)
    # Foreign gender registries are deliberately down-weighted & capped relative to US Census 2020/SSA
    # so US gender calibration remains sharp while international/non-Western OOV drops sharply.
    extra_race_first: list[tuple[MarginalTable, float, float]] = [
        (ncsbe["first_race_train"], 0.75, 500.0),
        (ncsbe["middle_race_train"], 0.35, 150.0),
        (nyc_race_tr, 0.40, 120.0),
    ]
    if ros_f_tr is not None:
        extra_race_first.append((ros_f_tr, 0.65, 40.0))

    extra_race_last: list[tuple[MarginalTable, float, float]] = [
        (c10_last_tr, 0.55, 50_000.0),
        (c00_last_tr, 0.35, 25_000.0),
        (ncsbe["last_race_train"], 0.65, 500.0),
    ]
    if ros_l_tr is not None:
        extra_race_last.append((ros_l_tr, 0.65, 40.0))

    extra_gender: list[tuple[MarginalTable, float, float]] = [
        (ncsbe["first_sex_train"], 0.65, 500.0),
        (nyc_sex_tr, 0.35, 100.0),
        (uci_tr, 0.25, 80.0),
        (spain_tr, 0.15, 35.0),
        (insee_tr, 0.12, 30.0),
        (brazil_tr, 0.10, 25.0),
        (wgnd_tr, 3.00, 20.0),
        (persian_tr, 0.50, 5.0),
    ]

    return DatasetBundle(
        c20_last_train=_tr(c20_last),
        c20_last_val=_va(c20_last),
        c20_last_test=_te(c20_last),
        c20_first_train=_tr(c20_first),
        c20_first_val=_va(c20_first),
        c20_first_test=_te(c20_first),
        c20_sex_train=_tr(c20_sex),
        c20_sex_val=_va(c20_sex),
        c20_sex_test=_te(c20_sex),
        c10_last_train=c10_last_tr,
        ssa_sex_train=_tr(ssa_sex),
        ssa_sex_val=_va(ssa_sex),
        ssa_sex_test=_te(ssa_sex),
        ncsbe_train=ncsbe["train"],
        ncsbe_val=ncsbe["val"],
        ncsbe_val_raw=ncsbe["val_raw"],
        ncsbe_val_realworld=ncsbe["val_realworld"],
        ncsbe_test_unseen=ncsbe["test_unseen"],
        ncsbe_first_race_train=ncsbe["first_race_train"],
        ncsbe_last_race_train=ncsbe["last_race_train"],
        ncsbe_first_sex_train=ncsbe["first_sex_train"],
        ncsbe_first_sex_val=ncsbe["first_sex_val"],
        ood_nomquamgender=ood_nqg,
        c00_last_train=c00_last_tr,
        ncsbe_middle_race_train=ncsbe["middle_race_train"],
        nyc_first_race_train=nyc_race_tr,
        nyc_sex_train=nyc_sex_tr,
        rosenman_first_train=ros_f_tr,
        rosenman_last_train=ros_l_tr,
        wgnd_sex_train=wgnd_tr,
        brazil_sex_train=brazil_tr,
        spain_sex_train=spain_tr,
        insee_sex_train=insee_tr,
        uci_sex_train=uci_tr,
        persian_sex_train=persian_tr,
        ood_nomquamgender_unseen=ood_nqg.subset_by_split("test"),
        ood_tzioumis_race=ood_tz,
        ood_tzioumis_race_unseen=ood_tz.subset_by_split("test"),
        extra_race_first_train=extra_race_first,
        extra_race_last_train=extra_race_last,
        extra_gender_train=extra_gender,
        full_data=full_data,
    )


def summarize_bundle(b: DatasetBundle) -> dict[str, Any]:
    """Return exact row & unique-name summary dict for logging/verification."""
    return {
        "full_data": b.full_data,
        "race_marginals": {
            "c20_last": (len(b.c20_last_train), len(b.c20_last_val), len(b.c20_last_test)),
            "c20_first": (len(b.c20_first_train), len(b.c20_first_val), len(b.c20_first_test)),
            "c10_last_tr": len(b.c10_last_train),
            "c00_last_tr": len(b.c00_last_train),
            "ncsbe_first_race_tr": len(b.ncsbe_first_race_train),
            "ncsbe_last_race_tr": len(b.ncsbe_last_race_train),
            "ncsbe_middle_race_tr": len(b.ncsbe_middle_race_train),
            "nyc_first_race_tr": len(b.nyc_first_race_train),
            "rosenman_first_tr": len(b.rosenman_first_train) if b.rosenman_first_train is not None else 0,
            "rosenman_last_tr": len(b.rosenman_last_train) if b.rosenman_last_train is not None else 0,
        },
        "gender_marginals": {
            "c20_sex": (len(b.c20_sex_train), len(b.c20_sex_val), len(b.c20_sex_test)),
            "ssa_sex": (len(b.ssa_sex_train), len(b.ssa_sex_val), len(b.ssa_sex_test)),
            "ncsbe_first_sex_tr": len(b.ncsbe_first_sex_train),
            "ncsbe_first_sex_val": len(b.ncsbe_first_sex_val),
            "nyc_sex_tr": len(b.nyc_sex_train),
            "wgnd_sex_tr": len(b.wgnd_sex_train),
            "brazil_sex_tr": len(b.brazil_sex_train),
            "spain_sex_tr": len(b.spain_sex_train),
            "insee_sex_tr": len(b.insee_sex_train),
            "uci_sex_tr": len(b.uci_sex_train),
            "persian_sex_tr": len(b.persian_sex_train),
        },
        "ncsbe_pairs": {
            "train": len(b.ncsbe_train),
            "val": len(b.ncsbe_val),
            "val_rw": len(b.ncsbe_val_realworld),
            "test_unseen": len(b.ncsbe_test_unseen),
        },
        "ood_benchmarks": {
            "nomquamgender_full": len(b.ood_nomquamgender),
            "nomquamgender_unseen_h92": len(b.ood_nomquamgender_unseen),
            "tzioumis_2018_full": len(b.ood_tzioumis_race),
            "tzioumis_2018_unseen_h92": len(b.ood_tzioumis_race_unseen),
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download, cache, and inspect name2demo datasets.")
    parser.add_argument("--full-data", action="store_true", help="Load 100% full-data bundle.")
    args = parser.parse_args()
    bundle = load_datasets(full_data=args.full_data)
    print(json.dumps(summarize_bundle(bundle), indent=2))
