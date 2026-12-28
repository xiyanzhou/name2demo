"""Leak-free dataset loader and NCSBE county-excluded parser.

Enforces the training split protocol:
1. Name-disjoint blake2b hash split (matching `training/normalize.py`):
   - train: h < 85  (pairs: hf < 85 and hl < 85)
   - val:   85 <= h < 92 (pairs: 85 <= hf < 92 and 85 <= hl < 92)
   - test:  h >= 92 (pairs: hf >= 92 and hl >= 92)
2. NCSBE county exclusion:
   - Excludes county_id in {1, 32} (Alamance and Durham) from all NCSBE training,
     validation, and marginal tables so there is no overlap with the Durham +
     Alamance voter benchmarks.
3. External OOD (`nomquamgender`) is evaluation-only.
"""

from __future__ import annotations

import io
import json
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from training.data import JointTable, MarginalTable, US_PI
from training.normalize import normalize_name, split_name_pair, split_name_single

EXCLUDED_NCSBE_COUNTY_IDS: frozenset[int] = frozenset({1, 32})  # Alamance (1), Durham (32)

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "artifacts" / "data_cache"


def parse_ncsbe_clean(
    zip_path: Path,
    *,
    exclude_county_ids: frozenset[int] = EXCLUDED_NCSBE_COUNTY_IDS,
    val_rw_target: int = 50_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream-parse `ncvoter_Statewide.zip` excluding benchmark counties {1, 32}.

    Produces:
      - `train`: JointTable (hf < 85 and hl < 85, excluding counties 1, 32 & 2% val_rw holdout)
      - `val`: JointTable (85 <= hf < 92 and 85 <= hl < 92, excluding counties 1, 32)
      - `val_realworld`: JointTable (uniform 2% individual voter holdout from non-benchmark
        counties, excluded from train counts, for calibrating the seen+unseen mixture)
      - `test_unseen`: JointTable (hf >= 92 and hl >= 92, excluding counties 1, 32)
      - `first_race_train`: MarginalTable (h < 85, NC->US prior-shifted, excluding counties 1, 32)
      - `last_race_train`: MarginalTable (h < 85, NC->US prior-shifted, excluding counties 1, 32)
      - `first_sex_train`: MarginalTable (h < 85, excluding counties 1, 32)
      - `first_sex_val`: MarginalTable (85 <= h < 92, excluding counties 1, 32)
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
            idx_last = col["last_name"]
            idx_race = col["race_code"]
            idx_eth = col["ethnic_code"]
            idx_gen = col["gender_code"]
            idx_conf = col.get("confidential_ind", -1)
            max_idx = max(idx_cty, idx_first, idx_last, idx_race, idx_eth, idx_gen, idx_conf)

            for line in tf:
                n_seen += 1
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max_idx:
                    continue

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

                if race_id >= 0 and rng.random() < 0.02:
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

                sf = split_name_single(nf)
                sl = split_name_single(nl)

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

                sp = split_name_pair(nf, nl)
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

    print(
        f"[dataset] NCSBE clean parsed {n_seen:,} rows (excluded {n_excl_county:,} Durham+Alamance rows) -> "
        f"kept {n_kept:,} | pairs: train={len(agg_train):,}, val={len(agg_val):,}, test={len(agg_test):,}, "
        f"val_rw={len(rw_firsts):,} | marginals(tr): first_race={len(first_race_tr):,}, "
        f"last_race={len(last_race_tr):,}, first_sex={len(first_sex_tr):,}",
        flush=True,
    )

    nc_totals = np.zeros(5, dtype=np.float64)
    for rec in agg_train.values():
        nc_totals += np.asarray(rec[:5], dtype=np.float64)
    nc_pi = nc_totals / max(float(nc_totals.sum()), 1.0)
    class_imp = np.clip(US_PI / np.maximum(nc_pi, 1e-6), 0.3, 4.0)
    print(
        f"[dataset] NC clean prior={np.round(nc_pi, 4).tolist()} -> NC->US weights={np.round(class_imp, 3).tolist()}",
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

            base_cnt = max(r_sum, g_sum, 1.0)
            w = base_cnt ** sublinear_power

            if r_sum > 0.0:
                if apply_prior_reweight:
                    r_adj = r_cnt * class_imp
                    r_adj_sum = float(r_adj.sum())
                    race_probs[out_i] = (r_adj / max(r_adj_sum, 1e-12)).astype(np.float32)
                    w *= r_adj_sum / r_sum
                else:
                    race_probs[out_i] = (r_cnt / r_sum).astype(np.float32)
                has_race[out_i] = True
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

    def _dict_to_marginal_race(d: dict[str, list[int]], field_kind: str, source: str) -> MarginalTable:
        names = sorted(d.keys())
        probs = np.zeros((len(names), 5), dtype=np.float32)
        counts = np.zeros(len(names), dtype=np.float32)
        for i, name in enumerate(names):
            raw_c = np.asarray(d[name], dtype=np.float64)
            adj = raw_c * class_imp
            s = float(adj.sum())
            probs[i] = (adj / max(s, 1e-12)).astype(np.float32)
            counts[i] = float(raw_c.sum())
        return MarginalTable(
            names=names, probs=probs, counts=counts, source=source, field_kind=field_kind, task="race"
        )

    def _dict_to_marginal_sex(d: dict[str, list[int]], source: str) -> MarginalTable:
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

    return {
        "train": _agg_to_joint(agg_train, source="ncsbe_clean_train", apply_prior_reweight=True, sublinear_power=0.5),
        "val": _agg_to_joint(agg_val, source="ncsbe_clean_val", apply_prior_reweight=True, sublinear_power=1.0),
        "val_raw": _agg_to_joint(agg_val, source="ncsbe_clean_val_raw", apply_prior_reweight=False, sublinear_power=1.0),
        "val_realworld": JointTable(
            firsts=rw_f_shuf,
            lasts=rw_l_shuf,
            race_probs=rw_r_probs,
            has_race=rw_has_r,
            gender_probs=rw_g_probs,
            has_gender=rw_has_g,
            weights=rw_weights,
            source="ncsbe_clean_val_realworld",
        ),
        "test_unseen": _agg_to_joint(agg_test, source="ncsbe_clean_test_unseen", apply_prior_reweight=True, sublinear_power=1.0),
        "first_race_train": _dict_to_marginal_race(first_race_tr, "first", "ncsbe_clean_first_race_tr"),
        "last_race_train": _dict_to_marginal_race(last_race_tr, "last", "ncsbe_clean_last_race_tr"),
        "first_sex_train": _dict_to_marginal_sex(first_sex_tr, "ncsbe_clean_first_sex_tr"),
        "first_sex_val": _dict_to_marginal_sex(first_sex_va, "ncsbe_clean_first_sex_va"),
    }


@dataclass
class DatasetBundle:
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

    ncsbe_train: JointTable
    ncsbe_val: JointTable
    ncsbe_val_raw: JointTable
    ncsbe_val_realworld: JointTable
    ncsbe_test_unseen: JointTable
    ncsbe_first_race_train: MarginalTable
    ncsbe_last_race_train: MarginalTable
    ncsbe_first_sex_train: MarginalTable
    ncsbe_first_sex_val: MarginalTable

    ood_nomquamgender: MarginalTable


def load_datasets(cache_dir: Path = DEFAULT_CACHE_DIR, *, seed: int = 42) -> DatasetBundle:
    proc = cache_dir / "processed"
    raw = cache_dir / "raw"

    c20_last = MarginalTable.load_npz(proc / "census2020_last_race.npz")
    c20_first = MarginalTable.load_npz(proc / "census2020_first_race.npz")
    c20_sex = MarginalTable.load_npz(proc / "census2020_first_sex.npz")
    c10_last = MarginalTable.load_npz(proc / "census2010_last_race.npz")
    ssa_sex = MarginalTable.load_npz(proc / "ssa_1880_2024_living.npz")
    ood_nqg = MarginalTable.load_npz(proc / "nomquamgender_ood.npz")

    ncsbe_files = {
        "train": proc / "ncsbe_clean_train.npz",
        "val": proc / "ncsbe_clean_val.npz",
        "val_raw": proc / "ncsbe_clean_val_raw.npz",
        "val_realworld": proc / "ncsbe_clean_val_realworld.npz",
        "test_unseen": proc / "ncsbe_clean_test_unseen.npz",
        "first_race_train": proc / "ncsbe_clean_first_race_tr.npz",
        "last_race_train": proc / "ncsbe_clean_last_race_tr.npz",
        "first_sex_train": proc / "ncsbe_clean_first_sex_tr.npz",
        "first_sex_val": proc / "ncsbe_clean_first_sex_va.npz",
    }

    if all(p.is_file() for p in ncsbe_files.values()):
        ncsbe = {
            k: (JointTable.load_npz(p) if k in ("train", "val", "val_raw", "val_realworld", "test_unseen") else MarginalTable.load_npz(p))
            for k, p in ncsbe_files.items()
        }
    else:
        ncsbe = parse_ncsbe_clean(raw / "ncvoter_Statewide.zip", seed=seed)
        for k, p in ncsbe_files.items():
            ncsbe[k].save_npz(p)

    return DatasetBundle(
        c20_last_train=c20_last.subset_by_split("train"),
        c20_last_val=c20_last.subset_by_split("val"),
        c20_last_test=c20_last.subset_by_split("test"),
        c20_first_train=c20_first.subset_by_split("train"),
        c20_first_val=c20_first.subset_by_split("val"),
        c20_first_test=c20_first.subset_by_split("test"),
        c20_sex_train=c20_sex.subset_by_split("train"),
        c20_sex_val=c20_sex.subset_by_split("val"),
        c20_sex_test=c20_sex.subset_by_split("test"),
        c10_last_train=c10_last.subset_by_split("train"),
        ssa_sex_train=ssa_sex.subset_by_split("train"),
        ssa_sex_val=ssa_sex.subset_by_split("val"),
        ssa_sex_test=ssa_sex.subset_by_split("test"),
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
    )


if __name__ == "__main__":
    b = load_datasets()
    stats = {
        "c20_last": (len(b.c20_last_train), len(b.c20_last_val), len(b.c20_last_test)),
        "c20_first": (len(b.c20_first_train), len(b.c20_first_val), len(b.c20_first_test)),
        "c20_sex": (len(b.c20_sex_train), len(b.c20_sex_val), len(b.c20_sex_test)),
        "c10_last_tr": len(b.c10_last_train),
        "ssa_sex": (len(b.ssa_sex_train), len(b.ssa_sex_val), len(b.ssa_sex_test)),
        "ncsbe_clean_pairs": {
            "train": len(b.ncsbe_train),
            "val": len(b.ncsbe_val),
            "val_rw": len(b.ncsbe_val_realworld),
            "test_unseen": len(b.ncsbe_test_unseen),
        },
        "ncsbe_clean_marginals_tr": {
            "first_race": len(b.ncsbe_first_race_train),
            "last_race": len(b.ncsbe_last_race_train),
            "first_sex": len(b.ncsbe_first_sex_train),
            "first_sex_val": len(b.ncsbe_first_sex_val),
        },
        "ood_nomquamgender": len(b.ood_nomquamgender),
    }
    print(json.dumps(stats, indent=2))
