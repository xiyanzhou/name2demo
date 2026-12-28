"""End-to-end training, 3-fold OOF Stage-2 GBDT, calibration, and binary export.

Split and anti-leakage protocol:
- All lexicons, Stage-1 morphological models, 3-fold OOF predictions, and Stage-2 GBDTs
  train strictly on `train` (`h < 85`, excluding NCSBE Durham=32 and Alamance=1).
- Calibration fits scalar temperatures strictly on `val` (`85 <= h < 92`, excluding
  Durham and Alamance).
- `test` (`h >= 92`), Durham + Alamance, and `nomquamgender` are never read here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from training.data import CensusBayesJointSampler, MarginalTable, US_PI
from training.dataset import DatasetBundle, load_datasets
from training.features import (
    DENSE_NAME_DIM,
    batch_extract_name_features,
    extract_dense_name_features,
    extract_sparse_name_features,
    hash64,
)
from training.metrics import (
    TemperatureScaler,
    evaluate_hard_labels,
    evaluate_soft_labels,
)
from training.model_io import (
    FORMAT_VERSION,
    MAGIC,
    META_GENDER_DIM,
    META_RACE_DIM,
    PI_MODEL_DEFAULT,
    NameModel,
    build_gender_lexicon,
    build_meta_gender_features,
    build_meta_race_features,
    build_race_lexicon,
    quantize_morph_gender,
    quantize_morph_race,
)
from training.normalize import GENDER_LABELS, RACE_LABELS, normalize_name
from training.solvers import (
    fit_residual_gbdt,
    fit_sparse_dense_logreg,
    sigmoid_f64,
    softmax_f64,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = REPO_ROOT / "training" / "artifacts"

MODEL_NAME = "name2demo-eb-gbdt"
ARCHITECTURE = "EmpiricalBayesGBDT"
MODEL_VERSION = "1.0.0"


def _align_weights_to_prior(
    probs: np.ndarray,
    weights: np.ndarray,
    target_prior: np.ndarray,
    *,
    iters: int = 12,
    clip_lo: float = 0.20,
    clip_hi: float = 5.0,
) -> np.ndarray:
    w = weights.astype(np.float64).copy()
    p64 = probs.astype(np.float64)
    for _ in range(iters):
        emp = (p64 * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-12)
        ratio = np.clip(target_prior / np.maximum(emp, 1e-6), clip_lo, clip_hi)
        w *= np.clip(p64 @ ratio, clip_lo, clip_hi)
    return w


def _merge_race_tables_for_morph(
    primary: MarginalTable,
    secondary_list: Sequence[tuple[MarginalTable, float, float]],
    *,
    count_power: float = 0.38,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    names: list[str] = list(primary.names)
    probs_list: list[np.ndarray] = [primary.probs.astype(np.float64)]
    weights_list: list[np.ndarray] = [np.power(np.maximum(primary.counts.astype(np.float64), 1.0), count_power)]
    seen: set[str] = set(primary.names)

    for tbl, min_cnt, scale in secondary_list:
        keep = [i for i, (n, c) in enumerate(zip(tbl.names, tbl.counts)) if c >= min_cnt and n not in seen]
        if not keep:
            continue
        for i in keep:
            seen.add(tbl.names[i])
            names.append(tbl.names[i])
        sub_p = tbl.probs[keep].astype(np.float64)
        sub_c = tbl.counts[keep].astype(np.float64)
        alpha = sub_c / (sub_c + 4.0)
        probs_list.append(alpha[:, None] * sub_p + (1.0 - alpha[:, None]) * US_PI[None, :])
        weights_list.append(np.power(np.maximum(sub_c, 1.0), count_power) * scale)

    all_probs = np.concatenate(probs_list, axis=0)
    all_w = _align_weights_to_prior(all_probs, np.concatenate(weights_list, axis=0), US_PI)
    return names, all_probs, all_w


def _merge_gender_tables_for_morph(
    c20_sex: MarginalTable,
    ssa_sex: MarginalTable,
    ncsbe_sex: MarginalTable,
    *,
    count_power: float = 0.38,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    agg: dict[str, list[float]] = {}
    for name, pr, cnt in zip(c20_sex.names, c20_sex.probs, c20_sex.counts):
        c = float(cnt)
        agg[name] = [float(pr[0]) * c, float(pr[1]) * c, c]
    for name, pr, cnt in zip(ssa_sex.names, ssa_sex.probs, ssa_sex.counts):
        c = float(cnt) * 0.35
        if name in agg:
            agg[name][0] += float(pr[0]) * c
            agg[name][1] += float(pr[1]) * c
            agg[name][2] += c
        else:
            agg[name] = [float(pr[0]) * c, float(pr[1]) * c, c]
    for name, pr, cnt in zip(ncsbe_sex.names, ncsbe_sex.probs, ncsbe_sex.counts):
        if cnt < 2.0 or name in agg:
            continue
        c = float(cnt) * 0.5
        agg[name] = [float(pr[0]) * c + 0.5, float(pr[1]) * c + 0.5, c]

    names = sorted(agg.keys())
    pf = np.array([agg[n][0] / max(agg[n][0] + agg[n][1], 1e-12) for n in names], dtype=np.float64)
    w = np.array([max(agg[n][2], 1.0) ** count_power for n in names], dtype=np.float64)
    w = _align_weights_to_prior(np.stack([pf, 1.0 - pf], axis=-1), w, np.array([0.5, 0.5]))
    return names, pf, w


def build_train_lexicons(
    bundle: DatasetBundle,
    *,
    max_rf: int = 95_000,
    max_rl: int = 210_000,
    max_gf: int = 110_000,
):
    rf_map: dict[str, tuple[np.ndarray, float]] = {}
    for n, p, c in zip(bundle.c20_first_train.names, bundle.c20_first_train.probs, bundle.c20_first_train.counts):
        rf_map[n] = (p.astype(np.float64), float(c))
    for n, p, c in zip(bundle.ncsbe_first_race_train.names, bundle.ncsbe_first_race_train.probs, bundle.ncsbe_first_race_train.counts):
        if c >= 2.0:
            if n not in rf_map:
                rf_map[n] = (p.astype(np.float64), min(float(c) * 0.55, 300.0))
            else:
                p0, c0 = rf_map[n]
                w_nc = min(float(c) * 0.25, 0.20 * c0, 400.0)
                rf_map[n] = ((p0 * c0 + p.astype(np.float64) * w_nc) / (c0 + w_nc), c0 + w_nc)
    rf_items = sorted(rf_map.items(), key=lambda kv: -kv[1][1])[:max_rf]
    lex_rf = build_race_lexicon(
        [k for k, _ in rf_items],
        np.stack([v[0] for _, v in rf_items], axis=0),
        np.array([v[1] for _, v in rf_items], dtype=np.float64),
    )

    rl_map: dict[str, tuple[np.ndarray, float]] = {}
    for n, p, c in zip(bundle.c20_last_train.names, bundle.c20_last_train.probs, bundle.c20_last_train.counts):
        rl_map[n] = (p.astype(np.float64), float(c))
    for n, p, c in zip(bundle.c10_last_train.names, bundle.c10_last_train.probs, bundle.c10_last_train.counts):
        if n not in rl_map:
            rl_map[n] = (p.astype(np.float64), float(c) * 0.55)
    for n, p, c in zip(bundle.ncsbe_last_race_train.names, bundle.ncsbe_last_race_train.probs, bundle.ncsbe_last_race_train.counts):
        if c >= 2.0:
            if n not in rl_map:
                rl_map[n] = (p.astype(np.float64), min(float(c) * 0.55, 300.0))
            else:
                p0, c0 = rl_map[n]
                w_nc = min(float(c) * 0.25, 0.20 * c0, 400.0)
                rl_map[n] = ((p0 * c0 + p.astype(np.float64) * w_nc) / (c0 + w_nc), c0 + w_nc)
    rl_items = sorted(rl_map.items(), key=lambda kv: -kv[1][1])[:max_rl]
    lex_rl = build_race_lexicon(
        [k for k, _ in rl_items],
        np.stack([v[0] for _, v in rl_items], axis=0),
        np.array([v[1] for _, v in rl_items], dtype=np.float64),
    )

    gf_map: dict[str, list[float]] = {}
    for n, p, c in zip(bundle.c20_sex_train.names, bundle.c20_sex_train.probs, bundle.c20_sex_train.counts):
        cc = float(c)
        gf_map[n] = [float(p[0]) * cc, cc]
    for n, p, c in zip(bundle.ssa_sex_train.names, bundle.ssa_sex_train.probs, bundle.ssa_sex_train.counts):
        cc = float(c) * 0.25
        if n in gf_map:
            gf_map[n][0] += float(p[0]) * cc
            gf_map[n][1] += cc
        else:
            gf_map[n] = [float(p[0]) * cc, cc]
    for n, p, c in zip(bundle.ncsbe_first_sex_train.names, bundle.ncsbe_first_sex_train.probs, bundle.ncsbe_first_sex_train.counts):
        if c >= 2.0 and n not in gf_map:
            cc = min(float(c) * 0.65, 500.0)
            gf_map[n] = [float(p[0]) * cc, cc]
    gf_items = sorted(gf_map.items(), key=lambda kv: -kv[1][1])[:max_gf]
    lex_gf = build_gender_lexicon(
        [k for k, _ in gf_items],
        np.array([v[0] / max(v[1], 1e-12) for _, v in gf_items], dtype=np.float64),
        np.array([v[1] for _, v in gf_items], dtype=np.float64),
    )
    print(f"[lexicon] race_first={len(lex_rf.keys):,}, race_last={len(lex_rl.keys):,}, gender_first={len(lex_gf.keys):,}", flush=True)
    return lex_rf, lex_rl, lex_gf


def _subset_csr(offsets, indices, values, dense, rows):
    lens = offsets[rows + 1] - offsets[rows]
    new_off = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(lens, out=new_off[1:])
    tot = int(new_off[-1])
    new_idx = np.empty(tot, dtype=indices.dtype)
    new_val = np.empty(tot, dtype=values.dtype)
    pos = 0
    for r in rows:
        s, e = int(offsets[r]), int(offsets[r + 1])
        L = e - s
        if L > 0:
            new_idx[pos : pos + L] = indices[s:e]
            new_val[pos : pos + L] = values[s:e]
            pos += L
    return new_off, new_idx, new_val, dense[rows]


def _compute_oof_stage1(names, off, idx, val, den, targets, weights, *, num_buckets, l2_sparse, temp, is_gender, label, n_folds=3):
    folds = np.array([hash64(n.encode("ascii")) % n_folds for n in names], dtype=np.int32)
    oof: dict[str, Any] = {}
    for k in range(n_folds):
        tr_rows = np.flatnonzero(folds != k)
        va_rows = np.flatnonzero(folds == k)
        off_tr, idx_tr, val_tr, den_tr = _subset_csr(off, idx, val, den, tr_rows)
        off_va, idx_va, val_va, den_va = _subset_csr(off, idx, val, den, va_rows)
        mk = fit_sparse_dense_logreg(
            off_tr, idx_tr, val_tr, den_tr, targets[tr_rows], weights[tr_rows],
            num_buckets=num_buckets, l2_sparse=l2_sparse, l2_dense=2e-4, max_iter=120, verbose=False,
        )
        zk = mk.predict_logits(off_va, idx_va, val_va, den_va) / temp
        if is_gender:
            for j, r in enumerate(va_rows):
                oof[names[int(r)]] = float(zk[j])
        else:
            pk = softmax_f64(zk)
            for j, r in enumerate(va_rows):
                oof[names[int(r)]] = [float(pk[j, c]) for c in range(5)]
    print(f"[{label}] Computed {n_folds}-fold OOF for {len(oof):,} train names", flush=True)
    return oof


def train_stage1_morphological(
    bundle: DatasetBundle,
    *,
    b_rf: int = 131_072,
    b_rl: int = 262_144,
    b_gf: int = 131_072,
    l2_rf: float = 1.2e-5,
    l2_rl: float = 5.0e-6,
    l2_gf: float = 4.0e-6,
):
    t0 = time.perf_counter()
    diag: dict[str, Any] = {}

    print("\n=== Stage-1a: MorphRaceFirst ===", flush=True)
    rf_names, rf_probs, rf_w = _merge_race_tables_for_morph(
        bundle.c20_first_train, [(bundle.ncsbe_first_race_train, 1.0, 0.75)], count_power=0.38
    )
    print(f"[MorphRaceFirst] Extracting features for {len(rf_names):,} train names (B={b_rf:,}, l2={l2_rf:.1e})...", flush=True)
    off, idx, val, den = batch_extract_name_features(rf_names, b_rf)
    m_rf = fit_sparse_dense_logreg(off, idx, val, den, rf_probs, rf_w, num_buckets=b_rf, l2_sparse=l2_rf, l2_dense=2e-4, max_iter=200, name="MorphRaceFirst")
    off_v, idx_v, val_v, den_v = batch_extract_name_features(bundle.c20_first_val.names, b_rf)
    z_v = m_rf.predict_logits(off_v, idx_v, val_v, den_v)
    cal_rf = TemperatureScaler().fit(z_v, bundle.c20_first_val.probs, soft_targets=True, sample_weights=bundle.c20_first_val.counts)
    q_rf = quantize_morph_race(m_rf, temp=cal_rf.temperature)
    rep_rf = evaluate_soft_labels(z_v / cal_rf.temperature, bundle.c20_first_val.probs, RACE_LABELS, from_logits=True, sample_weights=bundle.c20_first_val.counts)
    diag["morph_race_first_val"] = {"T": cal_rf.temperature, "kl": rep_rf["kl_divergence"], "ce": rep_rf["cross_entropy"], "brier": rep_rf["brier_soft"], "top1": rep_rf["top1_agreement"]}
    print(f"[MorphRaceFirst VAL OOV] T={cal_rf.temperature:.4f} KL={rep_rf['kl_divergence']:.4f} Brier={rep_rf['brier_soft']:.4f} Top1={rep_rf['top1_agreement']:.4f}", flush=True)
    oof_rf = _compute_oof_stage1(rf_names, off, idx, val, den, rf_probs, rf_w, num_buckets=b_rf, l2_sparse=l2_rf, temp=cal_rf.temperature, is_gender=False, label="OOF_RF")

    print("\n=== Stage-1b: MorphRaceLast ===", flush=True)
    rl_names, rl_probs, rl_w = _merge_race_tables_for_morph(
        bundle.c20_last_train, [(bundle.c10_last_train, 1.0, 0.55), (bundle.ncsbe_last_race_train, 1.0, 0.65)], count_power=0.38
    )
    print(f"[MorphRaceLast] Extracting features for {len(rl_names):,} train names (B={b_rl:,}, l2={l2_rl:.1e})...", flush=True)
    off, idx, val, den = batch_extract_name_features(rl_names, b_rl)
    m_rl = fit_sparse_dense_logreg(off, idx, val, den, rl_probs, rl_w, num_buckets=b_rl, l2_sparse=l2_rl, l2_dense=2e-4, max_iter=200, name="MorphRaceLast")
    off_v, idx_v, val_v, den_v = batch_extract_name_features(bundle.c20_last_val.names, b_rl)
    z_v = m_rl.predict_logits(off_v, idx_v, val_v, den_v)
    cal_rl = TemperatureScaler().fit(z_v, bundle.c20_last_val.probs, soft_targets=True, sample_weights=bundle.c20_last_val.counts)
    q_rl = quantize_morph_race(m_rl, temp=cal_rl.temperature)
    rep_rl = evaluate_soft_labels(z_v / cal_rl.temperature, bundle.c20_last_val.probs, RACE_LABELS, from_logits=True, sample_weights=bundle.c20_last_val.counts)
    diag["morph_race_last_val"] = {"T": cal_rl.temperature, "kl": rep_rl["kl_divergence"], "ce": rep_rl["cross_entropy"], "brier": rep_rl["brier_soft"], "top1": rep_rl["top1_agreement"]}
    print(f"[MorphRaceLast VAL OOV] T={cal_rl.temperature:.4f} KL={rep_rl['kl_divergence']:.4f} Brier={rep_rl['brier_soft']:.4f} Top1={rep_rl['top1_agreement']:.4f}", flush=True)
    oof_rl = _compute_oof_stage1(rl_names, off, idx, val, den, rl_probs, rl_w, num_buckets=b_rl, l2_sparse=l2_rl, temp=cal_rl.temperature, is_gender=False, label="OOF_RL")

    print("\n=== Stage-1c: MorphGenderFirst ===", flush=True)
    gf_names, gf_pf, gf_w = _merge_gender_tables_for_morph(bundle.c20_sex_train, bundle.ssa_sex_train, bundle.ncsbe_first_sex_train, count_power=0.38)
    print(f"[MorphGenderFirst] Extracting features for {len(gf_names):,} train names (B={b_gf:,}, l2={l2_gf:.1e})...", flush=True)
    off, idx, val, den = batch_extract_name_features(gf_names, b_gf)
    m_gf = fit_sparse_dense_logreg(off, idx, val, den, gf_pf, gf_w, num_buckets=b_gf, l2_sparse=l2_gf, l2_dense=2e-4, max_iter=200, name="MorphGenderFirst")

    val_g_names = list(bundle.c20_sex_val.names) + list(bundle.ncsbe_first_sex_val.names)
    val_g_probs = np.concatenate([bundle.c20_sex_val.probs, bundle.ncsbe_first_sex_val.probs], axis=0)
    w_c20 = bundle.c20_sex_val.counts.astype(np.float64)
    w_c20 /= max(float(w_c20.sum()), 1e-12)
    w_nc = np.power(np.maximum(bundle.ncsbe_first_sex_val.counts.astype(np.float64), 1.0), 0.7)
    w_nc = 0.5 * (w_nc / max(float(w_nc.sum()), 1e-12))
    val_g_w = _align_weights_to_prior(val_g_probs, np.concatenate([w_c20, w_nc], axis=0), np.array([0.5, 0.5]))

    off_v, idx_v, val_v, den_v = batch_extract_name_features(val_g_names, b_gf)
    z_v = m_gf.predict_logits(off_v, idx_v, val_v, den_v)
    z2_v = np.stack([z_v, np.zeros_like(z_v)], axis=-1)
    cal_gf = TemperatureScaler().fit(z2_v, val_g_probs, soft_targets=True, sample_weights=val_g_w)
    q_gf = quantize_morph_gender(m_gf, temp=cal_gf.temperature)
    n_c20 = len(bundle.c20_sex_val)
    rep_gf = evaluate_soft_labels(z2_v[:n_c20] / cal_gf.temperature, bundle.c20_sex_val.probs, GENDER_LABELS, from_logits=True, sample_weights=bundle.c20_sex_val.counts)
    diag["morph_gender_first_val"] = {"T": cal_gf.temperature, "kl": rep_gf["kl_divergence"], "ce": rep_gf["cross_entropy"], "brier": rep_gf["brier_soft"], "top1": rep_gf["top1_agreement"]}
    print(f"[MorphGenderFirst VAL OOV] T={cal_gf.temperature:.4f} KL={rep_gf['kl_divergence']:.4f} Brier={rep_gf['brier_soft']:.4f} Top1={rep_gf['top1_agreement']:.4f}", flush=True)
    oof_gf = _compute_oof_stage1(gf_names, off, idx, val, den, gf_pf, gf_w, num_buckets=b_gf, l2_sparse=l2_gf, temp=cal_gf.temperature, is_gender=True, label="OOF_GF")

    print(f"[Stage-1 + 3-Fold OOF] Finished in {time.perf_counter() - t0:.1f}s", flush=True)
    return q_rf, q_rl, q_gf, oof_rf, oof_rl, oof_gf, diag


class Stage1Cache:
    def __init__(self, morph_rf, morph_rl, morph_gf, lex_rf, lex_rl, lex_gf, oof_rf, oof_rl, oof_gf) -> None:
        self.morph_rf, self.morph_rl, self.morph_gf = morph_rf, morph_rl, morph_gf
        self.lex_rf, self.lex_rl, self.lex_gf = lex_rf, lex_rl, lex_gf
        self.oof_rf, self.oof_rl, self.oof_gf = oof_rf, oof_rl, oof_gf
        self._fc: dict[tuple[str, bool], Any] = {}
        self._lc: dict[tuple[str, bool], Any] = {}

    def get_first(self, name: str, *, use_oof: bool):
        key = (name, use_oof)
        res = self._fc.get(key)
        if res is not None:
            return res
        fh = hash64(name.encode("ascii"))
        hit_rf, hit_gf = self.lex_rf.lookup(fh), self.lex_gf.lookup(fh)
        pmf = self.oof_rf.get(name) if use_oof else None
        lmg = self.oof_gf.get(name) if use_oof else None
        if pmf is None or lmg is None:
            dense = extract_dense_name_features(name)
            sp_rf = extract_sparse_name_features(name, self.morph_rf.num_buckets)
            if pmf is None:
                pmf = self.morph_rf.predict_probs_from_feats(sp_rf, dense)
            if lmg is None:
                sp_gf = sp_rf if self.morph_gf.num_buckets == self.morph_rf.num_buckets else extract_sparse_name_features(name, self.morph_gf.num_buckets)
                lmg = self.morph_gf.predict_logit_from_feats(sp_gf, dense)
        res = (pmf, lmg, hit_rf, hit_gf)
        self._fc[key] = res
        return res

    def get_last(self, name: str, *, use_oof: bool):
        key = (name, use_oof)
        res = self._lc.get(key)
        if res is not None:
            return res
        lh = hash64(name.encode("ascii"))
        hit_rl = self.lex_rl.lookup(lh)
        pml = self.oof_rl.get(name) if use_oof else None
        if pml is None:
            dense = extract_dense_name_features(name)
            sp_rl = extract_sparse_name_features(name, self.morph_rl.num_buckets)
            pml = self.morph_rl.predict_probs_from_feats(sp_rl, dense)
        res = (pml, hit_rl)
        self._lc[key] = res
        return res


def _blend_race(pm: list[float], hit, kappa: float, drop_lex: bool):
    if hit is None or drop_lex:
        return pm, 0.0, 0.0
    p_lex, cnt = hit
    a = cnt / (cnt + kappa)
    return [a * p_lex[r] + (1.0 - a) * pm[r] for r in range(5)], 1.0, math.log1p(cnt)


def _blend_gender(lm: float, hit, kappa: float, drop_lex: bool):
    pm = float(sigmoid_f64(np.array(lm)))
    if hit is None or drop_lex:
        pc = min(max(pm, 1e-6), 1.0 - 1e-6)
        return math.log(pc / (1.0 - pc)), 0.0, 0.0
    pf_lex, cnt = hit
    a = cnt / (cnt + kappa)
    p = min(max(a * pf_lex + (1.0 - a) * pm, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p)), 1.0, math.log1p(cnt)


def fit_scalar_temp_race(raw_logits: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> tuple[float, list[float]]:
    w = _align_weights_to_prior(targets, weights, US_PI)
    cal = TemperatureScaler().fit(raw_logits, targets, soft_targets=True, sample_weights=w)
    return float(cal.temperature), [0.0, 0.0, 0.0, 0.0, 0.0]


def fit_scalar_temp_gender(raw_logits: np.ndarray, targets_pf: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    p2 = np.stack([targets_pf, 1.0 - targets_pf], axis=-1)
    w = _align_weights_to_prior(p2, weights, np.array([0.5, 0.5]))
    z2 = np.stack([raw_logits, np.zeros_like(raw_logits)], axis=-1)
    cal = TemperatureScaler().fit(z2, p2, soft_targets=True, sample_weights=w)
    return float(cal.temperature), 0.0


def build_stage2_race_dataset(bundle: DatasetBundle, cache: Stage1Cache, *, kappa_rf: float, kappa_rl: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    xs, bs, ys, ws = [], [], [], []

    def _add(f: str, l: str, y: np.ndarray, w: float, drop_f: bool, drop_l: bool) -> None:
        if f:
            pmf, _, hrf, _ = cache.get_first(f, use_oof=True)
            pf, lhf, lcf = _blend_race(pmf, hrf, kappa_rf, drop_f)
        else:
            pf, pmf, lhf, lcf = list(PI_MODEL_DEFAULT), list(PI_MODEL_DEFAULT), 0.0, 0.0
        if l:
            pml, hrl = cache.get_last(l, use_oof=True)
            pl, lhl, lcl = _blend_race(pml, hrl, kappa_rl, drop_l)
        else:
            pl, pml, lhl, lcl = list(PI_MODEL_DEFAULT), list(PI_MODEL_DEFAULT), 0.0, 0.0
        x, base = build_meta_race_features(f, l, pf, pl, pmf, pml, lhf, lcf, lhl, lcl, PI_MODEL_DEFAULT)
        xs.append(x)
        bs.append(base)
        ys.append(y)
        ws.append(w)

    jt = bundle.ncsbe_train
    hr = np.flatnonzero(jt.has_race)
    jw = np.maximum(jt.weights[hr].astype(np.float64), 1e-6)
    for idx in rng.choice(hr, size=min(140_000, len(hr)), replace=False, p=jw / jw.sum()):
        ii = int(idx)
        u = float(rng.random())
        _add(jt.firsts[ii], jt.lasts[ii], jt.race_probs[ii].astype(np.float64), 0.9, u < 0.45, (u < 0.30) or (0.45 <= u < 0.60))

    bayes = CensusBayesJointSampler(bundle.c20_first_train, bundle.c20_last_train, bundle.c20_sex_train, seed=seed + 10)
    bf, bl, br_p, _, _, _ = bayes.sample_batch(140_000)
    for i in range(140_000):
        u = float(rng.random())
        _add(bf[i], bl[i], br_p[i].astype(np.float64), 1.0, u < 0.45, (u < 0.30) or (0.45 <= u < 0.60))

    c20l = bundle.c20_last_train
    lw = np.power(np.maximum(c20l.counts.astype(np.float64), 1.0), 0.65)
    for idx in rng.choice(len(c20l), size=min(50_000, len(c20l)), replace=False, p=lw / lw.sum()):
        ii = int(idx)
        _add("", c20l.names[ii], c20l.probs[ii].astype(np.float64), 0.85, True, float(rng.random()) < 0.55)

    c20f = bundle.c20_first_train
    fw = np.power(np.maximum(c20f.counts.astype(np.float64), 1.0), 0.65)
    for idx in rng.choice(len(c20f), size=min(40_000, len(c20f)), replace=False, p=fw / fw.sum()):
        ii = int(idx)
        _add(c20f.names[ii], "", c20f.probs[ii].astype(np.float64), 0.75, float(rng.random()) < 0.55, True)

    y_arr = np.asarray(ys, dtype=np.float64)
    w_arr = _align_weights_to_prior(y_arr, np.asarray(ws, dtype=np.float64), US_PI)
    return np.asarray(xs, dtype=np.float32), np.asarray(bs, dtype=np.float64), y_arr, w_arr


def build_stage2_race_val(bundle: DatasetBundle, cache: Stage1Cache, *, kappa_rf: float, kappa_rl: float):
    def _asm(pairs, targets, weights):
        xs, bs = [], []
        for f, l in pairs:
            if f:
                pmf, _, hrf, _ = cache.get_first(f, use_oof=False)
                pf, lhf, lcf = _blend_race(pmf, hrf, kappa_rf, False)
            else:
                pf, pmf, lhf, lcf = list(PI_MODEL_DEFAULT), list(PI_MODEL_DEFAULT), 0.0, 0.0
            if l:
                pml, hrl = cache.get_last(l, use_oof=False)
                pl, lhl, lcl = _blend_race(pml, hrl, kappa_rl, False)
            else:
                pl, pml, lhl, lcl = list(PI_MODEL_DEFAULT), list(PI_MODEL_DEFAULT), 0.0, 0.0
            x, base = build_meta_race_features(f, l, pf, pl, pmf, pml, lhf, lcf, lhl, lcl, PI_MODEL_DEFAULT)
            xs.append(x)
            bs.append(base)
        return np.asarray(xs, dtype=np.float32), np.asarray(bs, dtype=np.float64), np.asarray(targets, dtype=np.float64), np.asarray(weights, dtype=np.float64)

    jv = bundle.ncsbe_val
    hr = np.flatnonzero(jv.has_race)
    jrw = bundle.ncsbe_val_realworld
    hr_rw = np.flatnonzero(jrw.has_race)
    return {
        "fl_oov": _asm([(jv.firsts[int(i)], jv.lasts[int(i)]) for i in hr], jv.race_probs[hr], jv.weights[hr]),
        "fl_rw": _asm([(jrw.firsts[int(i)], jrw.lasts[int(i)]) for i in hr_rw], jrw.race_probs[hr_rw], jrw.weights[hr_rw]),
        "last_oov": _asm([("", n) for n in bundle.c20_last_val.names], bundle.c20_last_val.probs, bundle.c20_last_val.counts),
        "last_rw": _asm([("", jrw.lasts[int(i)]) for i in hr_rw], jrw.race_probs[hr_rw], jrw.weights[hr_rw]),
        "first_oov": _asm([(n, "") for n in bundle.c20_first_val.names], bundle.c20_first_val.probs, bundle.c20_first_val.counts),
        "first_rw": _asm([(jrw.firsts[int(i)], "") for i in hr_rw], jrw.race_probs[hr_rw], jrw.weights[hr_rw]),
    }


def build_stage2_gender_dataset(bundle: DatasetBundle, cache: Stage1Cache, *, kappa_rf: float, kappa_rl: float, kappa_gf: float, seed: int = 43):
    rng = np.random.default_rng(seed)
    xs, bs, ys, ws = [], [], [], []

    def _add(f: str, l: str, pf_t: float, w: float, drop_g: bool, drop_l: bool) -> None:
        pmf, lmg, hrf, hgf = cache.get_first(f, use_oof=True)
        lg_base, lhg, lcg = _blend_gender(lmg, hgf, kappa_gf, drop_g)
        pf, _, _ = _blend_race(pmf, hrf, kappa_rf, drop_g)
        if l:
            pml, hrl = cache.get_last(l, use_oof=True)
            pl, _, _ = _blend_race(pml, hrl, kappa_rl, drop_l)
        else:
            pl = list(PI_MODEL_DEFAULT)
        xs.append(build_meta_gender_features(f, l, lg_base, lmg, lhg, lcg, pl, pf))
        bs.append(lg_base)
        ys.append(pf_t)
        ws.append(w)

    jt = bundle.ncsbe_train
    hg = np.flatnonzero(jt.has_gender)
    for idx in rng.choice(hg, size=min(150_000, len(hg)), replace=False):
        ii = int(idx)
        _add(jt.firsts[ii], jt.lasts[ii], float(jt.gender_probs[ii, 0]), 1.0, float(rng.random()) < 0.50, float(rng.random()) < 0.35)

    c20s = bundle.c20_sex_train
    sw = np.power(np.maximum(c20s.counts.astype(np.float64), 1.0), 0.50)
    for idx in rng.choice(len(c20s), size=min(50_000, len(c20s)), replace=False, p=sw / sw.sum()):
        ii = int(idx)
        _add(c20s.names[ii], "", float(c20s.probs[ii, 0]), 0.90, float(rng.random()) < 0.55, True)

    y_arr = np.asarray(ys, dtype=np.float64)
    w_arr = _align_weights_to_prior(np.stack([y_arr, 1.0 - y_arr], axis=-1), np.asarray(ws, dtype=np.float64), np.array([0.5, 0.5]))
    return np.asarray(xs, dtype=np.float32), np.asarray(bs, dtype=np.float64), y_arr, w_arr


def build_stage2_gender_val(bundle: DatasetBundle, cache: Stage1Cache, *, kappa_rf: float, kappa_rl: float, kappa_gf: float):
    def _asm(pairs, targets, weights):
        xs, bs = [], []
        for f, l in pairs:
            pmf, lmg, hrf, hgf = cache.get_first(f, use_oof=False)
            lg_base, lhg, lcg = _blend_gender(lmg, hgf, kappa_gf, False)
            pf, _, _ = _blend_race(pmf, hrf, kappa_rf, False)
            if l:
                pml, hrl = cache.get_last(l, use_oof=False)
                pl, _, _ = _blend_race(pml, hrl, kappa_rl, False)
            else:
                pl = list(PI_MODEL_DEFAULT)
            xs.append(build_meta_gender_features(f, l, lg_base, lmg, lhg, lcg, pl, pf))
            bs.append(lg_base)
        return np.asarray(xs, dtype=np.float32), np.asarray(bs, dtype=np.float64), np.asarray(targets, dtype=np.float64), np.asarray(weights, dtype=np.float64)

    jv = bundle.ncsbe_val
    hg = np.flatnonzero(jv.has_gender)
    jrw = bundle.ncsbe_val_realworld
    hg_rw = np.flatnonzero(jrw.has_gender)
    return {
        "fl_oov": _asm([(jv.firsts[int(i)], jv.lasts[int(i)]) for i in hg], jv.gender_probs[hg, 0], np.ones(len(hg), dtype=np.float64)),
        "fl_rw": _asm([(jrw.firsts[int(i)], jrw.lasts[int(i)]) for i in hg_rw], jrw.gender_probs[hg_rw, 0], np.ones(len(hg_rw), dtype=np.float64)),
        "first_oov": _asm([(n, "") for n in bundle.c20_sex_val.names], bundle.c20_sex_val.probs[:, 0], bundle.c20_sex_val.counts),
        "first_rw": _asm([(jrw.firsts[int(i)], "") for i in hg_rw], jrw.gender_probs[hg_rw, 0], np.ones(len(hg_rw), dtype=np.float64)),
    }


def generate_golden_io(model: NameModel, model_path: Path, golden_path: Path) -> dict[str, Any]:
    raw_cases: list[tuple[str | None, str | None, str]] = [
        ("John", "Smith", "joint_white_m"),
        ("María", "García", "joint_hispanic_f"),
        ("José", "Nuñez", "joint_hispanic_m"),
        ("Wei", "Chen", "joint_api_cn"),
        ("DeAndre", "Washington", "joint_black_m"),
        ("Aaliyah", "Brooks", "joint_black_f"),
        ("Priya", "Subramanian", "joint_api_in_oov"),
        ("Andrea", "Rossi", "joint_it_andrea"),
        ("Andrea", "Smith", "joint_us_andrea"),
        ("Nikita", "Petrov", "joint_ru_nikita"),
        ("Nikita", "Patel", "joint_in_nikita"),
        ("Jean", "Moreau", "joint_fr_jean"),
        ("Jean", "Smith", "joint_us_jean"),
        ("Kim", "Park", "joint_kr_kim"),
        ("Kim", "Smith", "joint_us_kim"),
        ("Dr. María Elena", "De La Cruz Jr.", "compound_honorific_suffix"),
        ("Jean-Luc", "O'Connor", "hyphen_apostrophe"),
        ("Łukasz", "Kowalski", "unicode_special_latin"),
        ("Ada", None, "first_only_f"),
        ("Satoshi", None, "first_only_api_m"),
        (None, "Nguyen", "last_only_api"),
        (None, "García-López", "last_only_hyphen_hispanic"),
        ("Zorblax", "Qwertopoulos", "oov_synthetic"),
        ("Bartholomew-Alexander", "Montgomery-Fitzwilliam", "long_compound"),
    ]
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    cases_out = []
    for raw_f, raw_l, tag in raw_cases:
        nf = normalize_name(raw_f) if raw_f else ""
        nl = normalize_name(raw_l) if raw_l else ""
        gp, rp = model.predict_one(nf, nl)
        cases_out.append({
            "tag": tag,
            "raw_first": raw_f,
            "raw_last": raw_l,
            "first_norm": nf,
            "last_norm": nl,
            "gender_probs": [round(float(x), 7) for x in gp],
            "race_probs": [round(float(x), 7) for x in rp],
        })
    payload = {
        "model_name": MODEL_NAME,
        "architecture": ARCHITECTURE,
        "model_version": MODEL_VERSION,
        "format_magic": MAGIC.decode("ascii"),
        "format_version": FORMAT_VERSION,
        "model_file": model_path.name,
        "model_sha256": sha256,
        "gender_labels": list(GENDER_LABELS),
        "race_labels": list(RACE_LABELS),
        "pi_model": list(PI_MODEL_DEFAULT),
        "cases": cases_out,
    }
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[golden] Wrote {len(cases_out)} parity cases to {golden_path}", flush=True)
    return payload


def write_model_metadata(model: NameModel, model_path: Path, meta_path: Path, report: dict[str, Any]) -> None:
    raw_bytes = model_path.read_bytes()
    meta = {
        "model_name": MODEL_NAME,
        "architecture": ARCHITECTURE,
        "model_version": MODEL_VERSION,
        "format_magic": MAGIC.decode("ascii"),
        "format_version": FORMAT_VERSION,
        "shipped_model_file": model_path.name,
        "shipped_model_bytes": len(raw_bytes),
        "shipped_model_mb": round(len(raw_bytes) / (1024 * 1024), 4),
        "shipped_model_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "pi_model": list(model.pi_model),
        "kappas": {"race_first": model.kappa_rf, "race_last": model.kappa_rl, "gender_first": model.kappa_gf},
        "dimensions": {
            "dense_name_dim": DENSE_NAME_DIM,
            "meta_race_dim": META_RACE_DIM,
            "meta_gender_dim": META_GENDER_DIM,
            "morph_race_first_buckets": model.morph_rf.num_buckets,
            "morph_race_last_buckets": model.morph_rl.num_buckets,
            "morph_gender_first_buckets": model.morph_gf.num_buckets,
        },
        "lexicon_sizes": {
            "race_first": int(len(model.lex_rf.keys)),
            "race_last": int(len(model.lex_rl.keys)),
            "gender_first": int(len(model.lex_gf.keys)),
        },
        "gbdt": {
            "race_rounds": len(model.gbdt_race.trees),
            "race_trees": len(model.gbdt_race.trees) * model.gbdt_race.num_classes,
            "gender_rounds": len(model.gbdt_gender.trees),
            "gender_trees": len(model.gbdt_gender.trees) * model.gbdt_gender.num_classes,
        },
        "calibration": {
            "race_temps": {"first_last": model.race_temps[0], "last_only": model.race_temps[1], "first_only": model.race_temps[2]},
            "race_biases": {"first_last": model.race_biases[0], "last_only": model.race_biases[1], "first_only": model.race_biases[2]},
            "gender_temps": {"first_last": model.gender_temps[0], "first_only": model.gender_temps[1]},
            "gender_biases": {"first_last": model.gender_biases[0], "first_only": model.gender_biases[1]},
        },
        "output_contract": {
            "gender_probs": {"dtype": "float32", "shape": ["batch", 2], "labels": list(GENDER_LABELS)},
            "race_probs": {"dtype": "float32", "shape": ["batch", 5], "labels": list(RACE_LABELS)},
        },
        "validation_summary": report,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[metadata] Wrote {meta_path}", flush=True)


def evaluate_on_validation(model: NameModel, r_vals, g_vals) -> dict[str, Any]:
    print("\n=== Held-Out Validation Report (85 <= h < 92, Non-Durham/Alamance) ===", flush=True)
    report: dict[str, Any] = {}

    for k, m_idx in {"fl_oov": 0, "fl_rw": 0, "last_oov": 1, "last_rw": 1, "first_oov": 2, "first_rw": 2}.items():
        xm, bm, ym, wm = r_vals[k]
        z = (bm + model.gbdt_race.predict_delta(xm)) / model.race_temps[m_idx] + np.asarray(model.race_biases[m_idx])[None, :]
        probs = softmax_f64(z)
        if k.endswith("_rw"):
            y_hard = np.argmax(ym, axis=-1)
            rep = evaluate_hard_labels(probs, y_hard, RACE_LABELS, sample_weights=wm)
            report[f"race_{k}_us_weighted"] = {
                "acc": round(rep["accuracy"], 4), "macro_f1": round(rep["macro_f1"], 4),
                "auroc": round(rep["auroc_macro"] or 0.0, 4), "nll": round(rep["nll"], 4),
                "brier": round(rep["brier_score"], 4), "ece": round(rep["ece"], 4),
            }
            print(f"  Race {k:9s} (US-w) | Acc={rep['accuracy']:.4f} MacroF1={rep['macro_f1']:.4f} AUROC={rep['auroc_macro']:.4f} NLL={rep['nll']:.4f} Brier={rep['brier_score']:.4f} ECE={rep['ece']:.4f}", flush=True)
        else:
            rep_s = evaluate_soft_labels(probs, ym, RACE_LABELS, sample_weights=wm)
            pure = np.max(ym, axis=-1) >= 0.999
            extra = {}
            if int(np.sum(pure)) >= 100:
                rh = evaluate_hard_labels(probs[pure], np.argmax(ym[pure], axis=-1), RACE_LABELS, sample_weights=wm[pure])
                extra = {
                    "hard_acc": round(rh["accuracy"], 4), "hard_macro_f1": round(rh["macro_f1"], 4),
                    "hard_auroc": round(rh["auroc_macro"] or 0.0, 4), "hard_nll": round(rh["nll"], 4),
                    "hard_brier": round(rh["brier_score"], 4), "hard_ece": round(rh["ece"], 4),
                }
            report[f"race_{k}"] = {
                "kl": round(rep_s["kl_divergence"], 4), "ce": round(rep_s["cross_entropy"], 4),
                "brier_soft": round(rep_s["brier_soft"], 4), "top1": round(rep_s["top1_agreement"], 4), **extra,
            }
            print(f"  Race {k:9s} (OOV)  | KL={rep_s['kl_divergence']:.4f} Brier={rep_s['brier_soft']:.4f} Top1={rep_s['top1_agreement']:.4f}" + (f" | Hard(Acc={extra['hard_acc']:.4f} MF1={extra['hard_macro_f1']:.4f} AUC={extra['hard_auroc']:.4f} NLL={extra['hard_nll']:.4f})" if extra else ""), flush=True)

    for k, m_idx in {"fl_oov": 0, "fl_rw": 0, "first_oov": 1, "first_rw": 1}.items():
        xm, bm, ym, wm = g_vals[k]
        z = (bm + model.gbdt_gender.predict_delta(xm)) / model.gender_temps[m_idx] + model.gender_biases[m_idx]
        pf = sigmoid_f64(z)
        probs = np.stack([pf, 1.0 - pf], axis=-1)
        if k.endswith("_rw") or k == "fl_oov":
            pure = (ym >= 0.999) | (ym <= 0.001)
            rh = evaluate_hard_labels(probs[pure], (ym[pure] < 0.5).astype(np.int64), GENDER_LABELS)
            report[f"gender_{k}"] = {
                "acc": round(rh["accuracy"], 4), "macro_f1": round(rh["macro_f1"], 4),
                "auroc": round(rh["auroc_macro"] or 0.0, 4), "nll": round(rh["nll"], 4),
                "brier": round(rh["brier_score"], 4), "ece": round(rh["ece"], 4),
            }
            print(f"  Gender {k:7s}       | Acc={rh['accuracy']:.4f} MacroF1={rh['macro_f1']:.4f} AUROC={rh['auroc_macro']:.4f} NLL={rh['nll']:.4f} Brier={rh['brier_score']:.4f} ECE={rh['ece']:.4f}", flush=True)
        else:
            rs = evaluate_soft_labels(probs, np.stack([ym, 1.0 - ym], axis=-1), GENDER_LABELS, sample_weights=wm)
            report[f"gender_{k}"] = {"kl": round(rs["kl_divergence"], 4), "ce": round(rs["cross_entropy"], 4), "brier_soft": round(rs["brier_soft"], 4), "top1": round(rs["top1_agreement"], 4)}
            print(f"  Gender {k:7s} (OOV) | KL={rs['kl_divergence']:.4f} Brier={rs['brier_soft']:.4f} Top1={rs['top1_agreement']:.4f}", flush=True)

    return report


def train_and_export(
    *,
    out_model_path: Path,
    b_rf: int = 131_072,
    b_rl: int = 262_144,
    b_gf: int = 131_072,
    l2_rf: float = 1.2e-5,
    l2_rl: float = 5.0e-6,
    l2_gf: float = 4.0e-6,
    kappa_rf: float = 8.0,
    kappa_rl: float = 8.0,
    kappa_gf: float = 6.0,
    race_rounds: int = 110,
    gender_rounds: int = 75,
    max_depth: int = 5,
    num_leaves: int = 24,
    seed: int = 42,
):
    t_all = time.perf_counter()
    bundle = load_datasets(seed=seed)
    lex_rf, lex_rl, lex_gf = build_train_lexicons(bundle)
    morph_rf, morph_rl, morph_gf, oof_rf, oof_rl, oof_gf, s1_diag = train_stage1_morphological(
        bundle, b_rf=b_rf, b_rl=b_rl, b_gf=b_gf, l2_rf=l2_rf, l2_rl=l2_rl, l2_gf=l2_gf
    )
    cache = Stage1Cache(morph_rf, morph_rl, morph_gf, lex_rf, lex_rl, lex_gf, oof_rf, oof_rl, oof_gf)

    def _concat_w(dmap, spec):
        xs, bs, ys, ws = [], [], [], []
        for k, sc in spec:
            xk, bk, yk, wk = dmap[k]
            xs.append(xk)
            bs.append(bk)
            ys.append(yk)
            ws.append(wk / max(float(wk.sum()), 1e-12) * sc)
        return np.concatenate(xs), np.concatenate(bs), np.concatenate(ys), np.concatenate(ws)

    print("\n=== Stage-2a: Race Residual GBDT (3-Fold OOF -> LightGBM -> FlatTree) ===", flush=True)
    x_r_tr, b_r_tr, y_r_tr, w_r_tr = build_stage2_race_dataset(bundle, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, seed=seed)
    r_vals = build_stage2_race_val(bundle, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl)
    x_r_va, b_r_va, y_r_va, w_r_va = _concat_w(r_vals, [("fl_oov", 0.35), ("fl_rw", 0.35), ("last_oov", 0.12), ("last_rw", 0.08), ("first_oov", 0.06), ("first_rw", 0.04)])
    w_r_va = _align_weights_to_prior(y_r_va, w_r_va, US_PI)
    gbdt_race = fit_residual_gbdt(
        x_r_tr, b_r_tr, y_r_tr, w_r_tr,
        x_val=x_r_va, base_margin_val=b_r_va, targets_val=y_r_va, weights_val=w_r_va,
        n_rounds=race_rounds, learning_rate=0.06, max_depth=max_depth, num_leaves=num_leaves,
        l2_reg=20.0, min_child_hess=80.0, subsample=0.8, colsample=0.8, early_stopping_rounds=15,
        seed=seed, name="Stage2RaceGBDT",
    )

    race_temps, race_biases = [], []
    for m_name, parts in [("first_last", [("fl_oov", 0.45), ("fl_rw", 0.55)]), ("last_only", [("last_oov", 0.50), ("last_rw", 0.50)]), ("first_only", [("first_oov", 0.50), ("first_rw", 0.50)])]:
        xm, bm, ym, wm = _concat_w(r_vals, parts)
        t_m, b_m = fit_scalar_temp_race(bm + gbdt_race.predict_delta(xm), ym, wm)
        race_temps.append(t_m)
        race_biases.append(b_m)
        print(f"[Cal Race {m_name:10s}] T={t_m:.4f}", flush=True)

    print("\n=== Stage-2b: Gender Residual GBDT (3-Fold OOF -> LightGBM -> FlatTree) ===", flush=True)
    x_g_tr, b_g_tr, y_g_tr, w_g_tr = build_stage2_gender_dataset(bundle, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf, seed=seed + 1)
    g_vals = build_stage2_gender_val(bundle, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf)
    x_g_va, b_g_va, y_g_va, w_g_va = _concat_w(g_vals, [("fl_oov", 0.35), ("fl_rw", 0.35), ("first_oov", 0.15), ("first_rw", 0.15)])
    w_g_va = _align_weights_to_prior(np.stack([y_g_va, 1.0 - y_g_va], axis=-1), w_g_va, np.array([0.5, 0.5]))
    gbdt_gender = fit_residual_gbdt(
        x_g_tr, b_g_tr, y_g_tr, w_g_tr,
        x_val=x_g_va, base_margin_val=b_g_va, targets_val=y_g_va, weights_val=w_g_va,
        n_rounds=gender_rounds, learning_rate=0.06, max_depth=max_depth, num_leaves=num_leaves,
        l2_reg=20.0, min_child_hess=60.0, subsample=0.8, colsample=0.8, early_stopping_rounds=15,
        seed=seed + 1, name="Stage2GenderGBDT",
    )

    gender_temps, gender_biases = [], []
    for m_name, parts in [("first_last", [("fl_oov", 0.45), ("fl_rw", 0.55)]), ("first_only", [("first_oov", 0.50), ("first_rw", 0.50)])]:
        xm, bm, ym, wm = _concat_w(g_vals, parts)
        t_m, b_m = fit_scalar_temp_gender(bm + gbdt_gender.predict_delta(xm), ym, wm)
        gender_temps.append(t_m)
        gender_biases.append(b_m)
        print(f"[Cal Gender {m_name:10s}] T={t_m:.4f}", flush=True)

    model = NameModel(
        pi_model=PI_MODEL_DEFAULT,
        kappa_rf=kappa_rf,
        kappa_rl=kappa_rl,
        kappa_gf=kappa_gf,
        lex_rf=lex_rf,
        lex_rl=lex_rl,
        lex_gf=lex_gf,
        morph_rf=morph_rf,
        morph_rl=morph_rl,
        morph_gf=morph_gf,
        gbdt_race=gbdt_race,
        gbdt_gender=gbdt_gender,
        race_temps=race_temps,
        race_biases=race_biases,
        gender_temps=gender_temps,
        gender_biases=gender_biases,
    )
    n_bytes = model.save(out_model_path)
    print(f"\n[export] Saved {out_model_path} ({n_bytes:,} B = {n_bytes / (1024 * 1024):.2f} MB) in {time.perf_counter() - t_all:.1f}s", flush=True)

    reloaded = NameModel.load(out_model_path)
    report = evaluate_on_validation(reloaded, r_vals, g_vals)
    report["stage1"] = s1_diag
    report["model_bytes"] = n_bytes
    report["model_mb"] = round(n_bytes / (1024 * 1024), 4)
    return reloaded, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train name2demo Empirical Bayes + morphological linear + GBDT model.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "assets" / "name2demo.bin.zlib")
    parser.add_argument("--report-out", type=Path, default=ARTIFACT_DIR / "train_report.json")
    parser.add_argument("--export-production", action="store_true")
    args = parser.parse_args()

    model, report = train_and_export(out_model_path=args.out)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.export_production:
        write_model_metadata(model, args.out, REPO_ROOT / "assets" / "model_metadata.json", report)
        generate_golden_io(model, args.out, REPO_ROOT / "training" / "golden_io.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
