"""End-to-end training, 5-fold OOF Stage-2 GBDTs, regime calibration, and binary export.

Supports two execution modes:
- Held-out evaluation mode (default, `--full-data` off):
  All lexicons, Stage-1 discriminative & generative models, 5-fold OOF predictions,
  and Stage-2 residual GBDTs train strictly on `train` (`h < 85`, excluding NCSBE
  Durham=32 and Alamance=1). Calibration fits strictly on `val` (`85 <= h < 92`).
- Full-data production mode (`--full-data`):
  Final Stage-1 lexicons, discriminative morph models, and generative char-LMs train
  on 100% of all available data. Stage-2 GBDTs and regime calibration use 5-fold
  name-disjoint OOF Stage-1 features and an OOF early-stopping/calibration split
  before refitting Stage-2 ensembles on 100% of rows for the validated round counts.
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
    fit_temp_and_bias_multiclass,
)
from training.model_io import (
    FORMAT_VERSION,
    GENDER_REGIMES,
    MAGIC,
    META_GENDER_DIM,
    META_RACE_DIM,
    PI_MODEL_DEFAULT,
    RACE_REGIMES,
    NameModel,
    blend_oov_gender,
    blend_oov_race,
    build_gender_lexicon,
    build_meta_gender_features,
    build_meta_race_features,
    build_race_lexicon,
    gender_regime_index,
    quantize_morph_gender,
    quantize_morph_race,
    race_regime_index,
)
from training.normalize import GENDER_LABELS, RACE_LABELS, normalize_name
from training.solvers import (
    CompactGBDT,
    fit_char_ngram_lm,
    fit_lm_temperature,
    fit_residual_gbdt,
    fit_sparse_dense_logreg,
    sigmoid_f64,
    softmax_f64,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = REPO_ROOT / "training" / "artifacts"

MODEL_NAME = "name2demo-eb-gbdt"
ARCHITECTURE = "EmpiricalBayesDualViewGBDT"
MODEL_VERSION = "1.1.0"
LOG_PI_DEFAULT = [math.log(v) for v in PI_MODEL_DEFAULT]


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


def _merge_race_tables_for_stage1(
    primary: MarginalTable,
    aux_schedule: Sequence[tuple[MarginalTable, float, float]],
    *,
    count_power: float = 0.38,
    min_aux_cnt: float = 1.5,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    names: list[str] = list(primary.names)
    probs_list: list[np.ndarray] = [primary.probs.astype(np.float64)]
    weights_list: list[np.ndarray] = [
        np.power(np.maximum(primary.counts.astype(np.float64), 1.0), count_power)
    ]
    seen: set[str] = set(primary.names)

    for tbl, scale, cap in aux_schedule:
        if len(tbl) == 0:
            continue
        keep = [i for i, (n, c) in enumerate(zip(tbl.names, tbl.counts)) if c >= min_aux_cnt and n not in seen]
        if not keep:
            continue
        for i in keep:
            seen.add(tbl.names[i])
            names.append(tbl.names[i])
        sub_p = tbl.probs[keep].astype(np.float64)
        sub_c = np.minimum(tbl.counts[keep].astype(np.float64) * scale, cap)
        alpha = sub_c / (sub_c + 4.0)
        probs_list.append(alpha[:, None] * sub_p + (1.0 - alpha[:, None]) * US_PI[None, :])
        weights_list.append(np.power(np.maximum(sub_c, 1.0), count_power) * min(scale, 1.0))

    all_probs = np.concatenate(probs_list, axis=0)
    all_w = _align_weights_to_prior(all_probs, np.concatenate(weights_list, axis=0), US_PI)
    return names, all_probs, all_w


def _merge_gender_tables_for_stage1(
    c20_sex: MarginalTable,
    ssa_sex: MarginalTable,
    aux_schedule: Sequence[tuple[MarginalTable, float, float]],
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

    # Auxiliary registries fill OOV names without overriding US Census/SSA gender norms.
    # Foreign registries carry a lower morphological weight multiplier so US OOV phonotactics remain sharp.
    us_sources = frozenset({"ncsbe", "nyc_baby", "uci_gender"})
    foreign_names: set[str] = set()
    for tbl, scale, cap in aux_schedule:
        if len(tbl) == 0:
            continue
        is_us = any(tok in tbl.source for tok in us_sources)
        for name, pr, cnt in zip(tbl.names, tbl.probs, tbl.counts):
            if cnt < 1.5 or name in agg:
                continue
            eff = min(float(cnt) * scale, cap)
            if eff < 1.0:
                continue
            agg[name] = [float(pr[0]) * eff + 0.5, float(pr[1]) * eff + 0.5, eff]
            if not is_us:
                foreign_names.add(name)

    names = sorted(agg.keys())
    pf = np.array([agg[n][0] / max(agg[n][0] + agg[n][1], 1e-12) for n in names], dtype=np.float64)
    w = np.array(
        [(max(agg[n][2], 1.0) ** count_power) * (0.15 if n in foreign_names else 1.0) for n in names],
        dtype=np.float64,
    )
    w = _align_weights_to_prior(np.stack([pf, 1.0 - pf], axis=-1), w, np.array([0.5, 0.5]))
    return names, pf, w


def build_lexicons(
    bundle: DatasetBundle,
    *,
    max_rf: int = 120_000,
    max_rl: int = 240_000,
    max_gf: int = 160_000,
):
    rf_map: dict[str, tuple[np.ndarray, float]] = {}
    for n, p, c in zip(bundle.c20_first_train.names, bundle.c20_first_train.probs, bundle.c20_first_train.counts):
        rf_map[n] = (p.astype(np.float64), float(c))
    for tbl, scale, cap in bundle.extra_race_first_train:
        if len(tbl) == 0:
            continue
        for n, p, c in zip(tbl.names, tbl.probs, tbl.counts):
            if c < 1.5:
                continue
            eff = min(float(c) * scale, cap)
            if n not in rf_map:
                rf_map[n] = (p.astype(np.float64), eff)
            else:
                p0, c0 = rf_map[n]
                w_add = min(eff * 0.35, 0.20 * c0, cap)
                rf_map[n] = ((p0 * c0 + p.astype(np.float64) * w_add) / (c0 + w_add), c0 + w_add)
    rf_items = sorted(rf_map.items(), key=lambda kv: -kv[1][1])[:max_rf]
    lex_rf = build_race_lexicon(
        [k for k, _ in rf_items],
        np.stack([v[0] for _, v in rf_items], axis=0),
        np.array([v[1] for _, v in rf_items], dtype=np.float64),
    )

    rl_map: dict[str, tuple[np.ndarray, float]] = {}
    for n, p, c in zip(bundle.c20_last_train.names, bundle.c20_last_train.probs, bundle.c20_last_train.counts):
        rl_map[n] = (p.astype(np.float64), float(c))
    for tbl, scale, cap in bundle.extra_race_last_train:
        if len(tbl) == 0:
            continue
        for n, p, c in zip(tbl.names, tbl.probs, tbl.counts):
            if c < 1.5:
                continue
            eff = min(float(c) * scale, cap)
            if n not in rl_map:
                rl_map[n] = (p.astype(np.float64), eff)
            else:
                p0, c0 = rl_map[n]
                w_add = min(eff * 0.35, 0.20 * c0, cap)
                rl_map[n] = ((p0 * c0 + p.astype(np.float64) * w_add) / (c0 + w_add), c0 + w_add)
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
    for tbl, scale, cap in bundle.extra_gender_train:
        if len(tbl) == 0:
            continue
        for n, p, c in zip(tbl.names, tbl.probs, tbl.counts):
            if c < 1.5 or n in gf_map:
                continue
            eff = min(float(c) * scale, cap)
            if eff >= 1.0:
                gf_map[n] = [float(p[0]) * eff, eff]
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


def _tune_lm_mix_race(p_morph: np.ndarray, p_lm: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    best_w, best_kl = 0.0, 1e9
    lm_log = np.log(np.clip(p_lm, 1e-7, 1.0))
    mo_log = np.log(np.clip(p_morph, 1e-7, 1.0))
    for w_lm in np.linspace(0.0, 0.65, 27):
        z = (1.0 - w_lm) * mo_log + w_lm * lm_log
        r = evaluate_soft_labels(z, y, RACE_LABELS, from_logits=True, sample_weights=w)
        if r["kl_divergence"] < best_kl:
            best_kl, best_w = r["kl_divergence"], float(w_lm)
    return best_w


def _tune_lm_mix_gender(z_morph: np.ndarray, z_lm: np.ndarray, y_probs: np.ndarray, w: np.ndarray) -> float:
    best_w, best_kl = 0.0, 1e9
    for w_lm in np.linspace(0.0, 0.65, 27):
        z = (1.0 - w_lm) * z_morph + w_lm * z_lm
        z2 = np.stack([z, np.zeros_like(z)], axis=-1)
        r = evaluate_soft_labels(z2, y_probs, GENDER_LABELS, from_logits=True, sample_weights=w)
        if r["kl_divergence"] < best_kl:
            best_kl, best_w = r["kl_divergence"], float(w_lm)
    return best_w


def _compute_oof_dual_stage1(
    names: Sequence[str],
    off: np.ndarray,
    idx: np.ndarray,
    val: np.ndarray,
    den: np.ndarray,
    targets: np.ndarray,
    weights_lr: np.ndarray,
    weights_lm: np.ndarray,
    *,
    num_buckets: int,
    l2_sparse: float,
    max_ngrams: int,
    wb_discount: float,
    is_gender: bool,
    label: str,
    n_folds: int = 5,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Compute K-fold name-disjoint OOF logits/probs for BOTH discriminative LogReg & generative LM.

    Returns `(oof_morph_dict, oof_lm_dict, raw_morph_oof_logits, raw_lm_oof_ll)`.
    """
    folds = np.array([hash64(n.encode("ascii")) % n_folds for n in names], dtype=np.int32)
    n = len(names)
    c_lr = 1 if is_gender else targets.shape[1]
    c_lm = 2 if is_gender else targets.shape[1]
    raw_morph_z = np.zeros((n, c_lr), dtype=np.float64) if not is_gender else np.zeros(n, dtype=np.float64)
    raw_lm_ll = np.zeros((n, c_lm), dtype=np.float64)
    raw_lm_bn = np.zeros(n, dtype=np.float64)

    for k in range(n_folds):
        tr_rows = np.flatnonzero(folds != k)
        va_rows = np.flatnonzero(folds == k)
        off_tr, idx_tr, val_tr, den_tr = _subset_csr(off, idx, val, den, tr_rows)
        off_va, idx_va, val_va, den_va = _subset_csr(off, idx, val, den, va_rows)
        mk = fit_sparse_dense_logreg(
            off_tr, idx_tr, val_tr, den_tr, targets[tr_rows], weights_lr[tr_rows],
            num_buckets=num_buckets, l2_sparse=l2_sparse, l2_dense=2e-4, max_iter=90, verbose=False,
        )
        zk = mk.predict_logits(off_va, idx_va, val_va, den_va)
        raw_morph_z[va_rows] = zk

        tr_names = [names[int(r)] for r in tr_rows]
        va_names = [names[int(r)] for r in va_rows]
        lmk = fit_char_ngram_lm(
            tr_names, targets[tr_rows], weights_lm[tr_rows],
            max_ngrams=max_ngrams, min_total_count=2.0, wb_discount=wb_discount, verbose=False,
        )
        llk, bnk = lmk.score_batch(va_names)
        raw_lm_ll[va_rows] = llk
        raw_lm_bn[va_rows] = bnk

    print(f"[{label}] Computed {n_folds}-fold dual-view OOF for {n:,} names", flush=True)
    return raw_morph_z, raw_lm_ll, raw_lm_bn


def train_stage1_dual_view(
    bundle: DatasetBundle,
    *,
    b_rf: int = 131_072,
    b_rl: int = 262_144,
    b_gf: int = 131_072,
    l2_rf: float = 1.2e-5,
    l2_rl: float = 5.0e-6,
    l2_gf: float = 4.0e-6,
    n_folds: int = 5,
):
    t0 = time.perf_counter()
    diag: dict[str, Any] = {}
    log_pi_np = np.asarray(LOG_PI_DEFAULT, dtype=np.float64)
    has_val_splits = not bundle.full_data and len(bundle.c20_first_val) > 0

    # --- Stage 1a: RaceFirst (Discriminative LogReg + Generative Witten-Bell Char-LM) ---
    print("\n=== Stage-1a: RaceFirst (Discriminative LogReg + Generative Char-LM) ===", flush=True)
    rf_names, rf_probs, rf_w = _merge_race_tables_for_stage1(
        bundle.c20_first_train, bundle.extra_race_first_train, count_power=0.38
    )
    rf_w_lm = np.power(np.maximum(rf_w, 1e-6), 0.22 / 0.38)
    print(f"[RaceFirst] Extracting features for {len(rf_names):,} names (B={b_rf:,})...", flush=True)
    off, idx, val, den = batch_extract_name_features(rf_names, b_rf)
    m_rf = fit_sparse_dense_logreg(off, idx, val, den, rf_probs, rf_w, num_buckets=b_rf, l2_sparse=l2_rf, l2_dense=2e-4, max_iter=200, name="MorphRaceFirst")
    lm_rf = fit_char_ngram_lm(rf_names, rf_probs, rf_w_lm, max_ngrams=50_000, min_total_count=2.0, wb_discount=4.5, name="LmRaceFirst")

    oof_z_rf, oof_ll_rf, oof_bn_rf = _compute_oof_dual_stage1(
        rf_names, off, idx, val, den, rf_probs, rf_w, rf_w_lm,
        num_buckets=b_rf, l2_sparse=l2_rf, max_ngrams=50_000, wb_discount=4.5,
        is_gender=False, label="OOF_RF", n_folds=n_folds,
    )
    if has_val_splits:
        off_v, idx_v, val_v, den_v = batch_extract_name_features(bundle.c20_first_val.names, b_rf)
        z_v = m_rf.predict_logits(off_v, idx_v, val_v, den_v)
        ll_v, _ = lm_rf.score_batch(bundle.c20_first_val.names)
        cal_rf = TemperatureScaler().fit(z_v, bundle.c20_first_val.probs, soft_targets=True, sample_weights=bundle.c20_first_val.counts)
        t_lm_rf = fit_lm_temperature(ll_v, bundle.c20_first_val.probs, bundle.c20_first_val.counts, log_prior=log_pi_np)
        p_mo_v = softmax_f64(z_v / cal_rf.temperature)
        p_lm_v = softmax_f64(ll_v / t_lm_rf + log_pi_np[None, :])
        w_lm_rf = _tune_lm_mix_race(p_mo_v, p_lm_v, bundle.c20_first_val.probs, bundle.c20_first_val.counts)
        rep_mo = evaluate_soft_labels(p_mo_v, bundle.c20_first_val.probs, RACE_LABELS, sample_weights=bundle.c20_first_val.counts)
        rep_lm = evaluate_soft_labels(p_lm_v, bundle.c20_first_val.probs, RACE_LABELS, sample_weights=bundle.c20_first_val.counts)
        p_oov_v = np.array([blend_oov_race(p_mo_v[i], p_lm_v[i], w_lm_rf) for i in range(len(p_mo_v))])
        rep_oov = evaluate_soft_labels(p_oov_v, bundle.c20_first_val.probs, RACE_LABELS, sample_weights=bundle.c20_first_val.counts)
        diag["stage1_race_first_val"] = {
            "T_morph": cal_rf.temperature, "T_lm": t_lm_rf, "w_lm": w_lm_rf,
            "morph_kl": rep_mo["kl_divergence"], "lm_kl": rep_lm["kl_divergence"],
            "oov_kl": rep_oov["kl_divergence"], "oov_brier": rep_oov["brier_soft"], "oov_top1": rep_oov["top1_agreement"],
        }
        print(
            f"[RaceFirst VAL OOV] morph_KL={rep_mo['kl_divergence']:.4f} lm_KL={rep_lm['kl_divergence']:.4f} "
            f"-> blend(w={w_lm_rf:.2f}) KL={rep_oov['kl_divergence']:.4f} Brier={rep_oov['brier_soft']:.4f} Top1={rep_oov['top1_agreement']:.4f}",
            flush=True,
        )
    else:
        n_c20 = len(bundle.c20_first_train)
        c20_w = bundle.c20_first_train.counts.astype(np.float64)
        cal_rf = TemperatureScaler().fit(oof_z_rf[:n_c20], rf_probs[:n_c20], soft_targets=True, sample_weights=c20_w)
        t_lm_rf = fit_lm_temperature(oof_ll_rf[:n_c20], rf_probs[:n_c20], c20_w, log_prior=log_pi_np)
        p_mo_v = softmax_f64(oof_z_rf[:n_c20] / cal_rf.temperature)
        p_lm_v = softmax_f64(oof_ll_rf[:n_c20] / t_lm_rf + log_pi_np[None, :])
        w_lm_rf = _tune_lm_mix_race(p_mo_v, p_lm_v, rf_probs[:n_c20], c20_w)
        diag["stage1_race_first_oof"] = {"T_morph": cal_rf.temperature, "T_lm": t_lm_rf, "w_lm": w_lm_rf}
        print(f"[RaceFirst FULL OOF] T_morph={cal_rf.temperature:.4f} T_lm={t_lm_rf:.4f} w_lm={w_lm_rf:.2f}", flush=True)

    q_rf = quantize_morph_race(m_rf, temp=cal_rf.temperature)
    lm_rf.temp = float(np.float32(t_lm_rf))
    p_oof_mo_rf = softmax_f64(oof_z_rf / cal_rf.temperature)
    p_oof_lm_rf = softmax_f64(oof_ll_rf / t_lm_rf + log_pi_np[None, :])
    oof_rf = {
        rf_names[i]: (
            [float(p_oof_mo_rf[i, c]) for c in range(5)],
            [float(p_oof_lm_rf[i, c]) for c in range(5)],
            float(oof_bn_rf[i]),
        )
        for i in range(len(rf_names))
    }

    # --- Stage 1b: RaceLast (Discriminative LogReg + Generative Witten-Bell Char-LM) ---
    print("\n=== Stage-1b: RaceLast (Discriminative LogReg + Generative Char-LM) ===", flush=True)
    rl_names, rl_probs, rl_w = _merge_race_tables_for_stage1(
        bundle.c20_last_train, bundle.extra_race_last_train, count_power=0.38
    )
    rl_w_lm = np.power(np.maximum(rl_w, 1e-6), 0.22 / 0.38)
    print(f"[RaceLast] Extracting features for {len(rl_names):,} names (B={b_rl:,})...", flush=True)
    off, idx, val, den = batch_extract_name_features(rl_names, b_rl)
    m_rl = fit_sparse_dense_logreg(off, idx, val, den, rl_probs, rl_w, num_buckets=b_rl, l2_sparse=l2_rl, l2_dense=2e-4, max_iter=200, name="MorphRaceLast")
    lm_rl = fit_char_ngram_lm(rl_names, rl_probs, rl_w_lm, max_ngrams=75_000, min_total_count=2.0, wb_discount=4.5, name="LmRaceLast")

    oof_z_rl, oof_ll_rl, oof_bn_rl = _compute_oof_dual_stage1(
        rl_names, off, idx, val, den, rl_probs, rl_w, rl_w_lm,
        num_buckets=b_rl, l2_sparse=l2_rl, max_ngrams=75_000, wb_discount=4.5,
        is_gender=False, label="OOF_RL", n_folds=n_folds,
    )
    if has_val_splits:
        off_v, idx_v, val_v, den_v = batch_extract_name_features(bundle.c20_last_val.names, b_rl)
        z_v = m_rl.predict_logits(off_v, idx_v, val_v, den_v)
        ll_v, _ = lm_rl.score_batch(bundle.c20_last_val.names)
        cal_rl = TemperatureScaler().fit(z_v, bundle.c20_last_val.probs, soft_targets=True, sample_weights=bundle.c20_last_val.counts)
        t_lm_rl = fit_lm_temperature(ll_v, bundle.c20_last_val.probs, bundle.c20_last_val.counts, log_prior=log_pi_np)
        p_mo_v = softmax_f64(z_v / cal_rl.temperature)
        p_lm_v = softmax_f64(ll_v / t_lm_rl + log_pi_np[None, :])
        w_lm_rl = _tune_lm_mix_race(p_mo_v, p_lm_v, bundle.c20_last_val.probs, bundle.c20_last_val.counts)
        rep_mo = evaluate_soft_labels(p_mo_v, bundle.c20_last_val.probs, RACE_LABELS, sample_weights=bundle.c20_last_val.counts)
        rep_lm = evaluate_soft_labels(p_lm_v, bundle.c20_last_val.probs, RACE_LABELS, sample_weights=bundle.c20_last_val.counts)
        p_oov_v = np.array([blend_oov_race(p_mo_v[i], p_lm_v[i], w_lm_rl) for i in range(len(p_mo_v))])
        rep_oov = evaluate_soft_labels(p_oov_v, bundle.c20_last_val.probs, RACE_LABELS, sample_weights=bundle.c20_last_val.counts)
        diag["stage1_race_last_val"] = {
            "T_morph": cal_rl.temperature, "T_lm": t_lm_rl, "w_lm": w_lm_rl,
            "morph_kl": rep_mo["kl_divergence"], "lm_kl": rep_lm["kl_divergence"],
            "oov_kl": rep_oov["kl_divergence"], "oov_brier": rep_oov["brier_soft"], "oov_top1": rep_oov["top1_agreement"],
        }
        print(
            f"[RaceLast VAL OOV] morph_KL={rep_mo['kl_divergence']:.4f} lm_KL={rep_lm['kl_divergence']:.4f} "
            f"-> blend(w={w_lm_rl:.2f}) KL={rep_oov['kl_divergence']:.4f} Brier={rep_oov['brier_soft']:.4f} Top1={rep_oov['top1_agreement']:.4f}",
            flush=True,
        )
    else:
        n_c20 = len(bundle.c20_last_train)
        c20_w = bundle.c20_last_train.counts.astype(np.float64)
        cal_rl = TemperatureScaler().fit(oof_z_rl[:n_c20], rl_probs[:n_c20], soft_targets=True, sample_weights=c20_w)
        t_lm_rl = fit_lm_temperature(oof_ll_rl[:n_c20], rl_probs[:n_c20], c20_w, log_prior=log_pi_np)
        p_mo_v = softmax_f64(oof_z_rl[:n_c20] / cal_rl.temperature)
        p_lm_v = softmax_f64(oof_ll_rl[:n_c20] / t_lm_rl + log_pi_np[None, :])
        w_lm_rl = _tune_lm_mix_race(p_mo_v, p_lm_v, rl_probs[:n_c20], c20_w)
        diag["stage1_race_last_oof"] = {"T_morph": cal_rl.temperature, "T_lm": t_lm_rl, "w_lm": w_lm_rl}
        print(f"[RaceLast FULL OOF] T_morph={cal_rl.temperature:.4f} T_lm={t_lm_rl:.4f} w_lm={w_lm_rl:.2f}", flush=True)

    q_rl = quantize_morph_race(m_rl, temp=cal_rl.temperature)
    lm_rl.temp = float(np.float32(t_lm_rl))
    p_oof_mo_rl = softmax_f64(oof_z_rl / cal_rl.temperature)
    p_oof_lm_rl = softmax_f64(oof_ll_rl / t_lm_rl + log_pi_np[None, :])
    oof_rl = {
        rl_names[i]: (
            [float(p_oof_mo_rl[i, c]) for c in range(5)],
            [float(p_oof_lm_rl[i, c]) for c in range(5)],
            float(oof_bn_rl[i]),
        )
        for i in range(len(rl_names))
    }

    # --- Stage 1c: GenderFirst (Discriminative LogReg + Generative Witten-Bell Char-LM) ---
    print("\n=== Stage-1c: GenderFirst (Discriminative LogReg + Generative Char-LM) ===", flush=True)
    gf_names, gf_pf, gf_w = _merge_gender_tables_for_stage1(
        bundle.c20_sex_train, bundle.ssa_sex_train, bundle.extra_gender_train, count_power=0.38
    )
    gf_w_lm = np.power(np.maximum(gf_w, 1e-6), 0.22 / 0.38)
    print(f"[GenderFirst] Extracting features for {len(gf_names):,} names (B={b_gf:,})...", flush=True)
    off, idx, val, den = batch_extract_name_features(gf_names, b_gf)
    m_gf = fit_sparse_dense_logreg(off, idx, val, den, gf_pf, gf_w, num_buckets=b_gf, l2_sparse=l2_gf, l2_dense=2e-4, max_iter=200, name="MorphGenderFirst")
    lm_gf = fit_char_ngram_lm(gf_names, gf_pf, gf_w_lm, max_ngrams=50_000, min_total_count=2.0, wb_discount=4.5, name="LmGenderFirst")

    oof_z_gf, oof_ll_gf, oof_bn_gf = _compute_oof_dual_stage1(
        gf_names, off, idx, val, den, gf_pf, gf_w, gf_w_lm,
        num_buckets=b_gf, l2_sparse=l2_gf, max_ngrams=50_000, wb_discount=4.5,
        is_gender=True, label="OOF_GF", n_folds=n_folds,
    )
    if has_val_splits:
        val_g_names = list(bundle.c20_sex_val.names) + list(bundle.ncsbe_first_sex_val.names)
        val_g_probs = np.concatenate([bundle.c20_sex_val.probs, bundle.ncsbe_first_sex_val.probs], axis=0)
        w_c20 = bundle.c20_sex_val.counts.astype(np.float64)
        w_c20 /= max(float(w_c20.sum()), 1e-12)
        w_nc = np.power(np.maximum(bundle.ncsbe_first_sex_val.counts.astype(np.float64), 1.0), 0.7)
        w_nc = 0.5 * (w_nc / max(float(w_nc.sum()), 1e-12))
        val_g_w = _align_weights_to_prior(val_g_probs, np.concatenate([w_c20, w_nc], axis=0), np.array([0.5, 0.5]))

        off_v, idx_v, val_v, den_v = batch_extract_name_features(val_g_names, b_gf)
        z_v = m_gf.predict_logits(off_v, idx_v, val_v, den_v)
        ll_v, _ = lm_gf.score_batch(val_g_names)
        z2_v = np.stack([z_v, np.zeros_like(z_v)], axis=-1)
        cal_gf = TemperatureScaler().fit(z2_v, val_g_probs, soft_targets=True, sample_weights=val_g_w)
        t_lm_gf = fit_lm_temperature(ll_v, val_g_probs[:, 0], val_g_w)
        z_mo_cal = z_v / cal_gf.temperature
        z_lm_cal = (ll_v[:, 0] - ll_v[:, 1]) / t_lm_gf
        w_lm_gf = _tune_lm_mix_gender(z_mo_cal, z_lm_cal, val_g_probs, val_g_w)

        n_c20 = len(bundle.c20_sex_val)
        rep_mo = evaluate_soft_labels(np.stack([z_mo_cal[:n_c20], np.zeros(n_c20)], axis=-1), bundle.c20_sex_val.probs, GENDER_LABELS, from_logits=True, sample_weights=bundle.c20_sex_val.counts)
        z_blend = (1.0 - w_lm_gf) * z_mo_cal[:n_c20] + w_lm_gf * z_lm_cal[:n_c20]
        rep_oov = evaluate_soft_labels(np.stack([z_blend, np.zeros(n_c20)], axis=-1), bundle.c20_sex_val.probs, GENDER_LABELS, from_logits=True, sample_weights=bundle.c20_sex_val.counts)
        diag["stage1_gender_first_val"] = {
            "T_morph": cal_gf.temperature, "T_lm": t_lm_gf, "w_lm": w_lm_gf,
            "morph_kl": rep_mo["kl_divergence"], "oov_kl": rep_oov["kl_divergence"],
            "oov_brier": rep_oov["brier_soft"], "oov_top1": rep_oov["top1_agreement"],
        }
        print(
            f"[GenderFirst VAL OOV] morph_KL={rep_mo['kl_divergence']:.4f} "
            f"-> blend(w={w_lm_gf:.2f}) KL={rep_oov['kl_divergence']:.4f} Brier={rep_oov['brier_soft']:.4f} Top1={rep_oov['top1_agreement']:.4f}",
            flush=True,
        )
    else:
        c20_set = {nm: float(c) for nm, c in zip(bundle.c20_sex_train.names, bundle.c20_sex_train.counts)}
        idx_c20 = np.array([i for i, nm in enumerate(gf_names) if nm in c20_set], dtype=np.int64)
        w_c20 = np.array([c20_set[gf_names[int(i)]] for i in idx_c20], dtype=np.float64)
        p2 = np.stack([gf_pf[idx_c20], 1.0 - gf_pf[idx_c20]], axis=-1)
        z2_oof = np.stack([oof_z_gf[idx_c20], np.zeros(len(idx_c20))], axis=-1)
        cal_gf = TemperatureScaler().fit(z2_oof, p2, soft_targets=True, sample_weights=w_c20)
        t_lm_gf = fit_lm_temperature(oof_ll_gf[idx_c20], gf_pf[idx_c20], w_c20)
        z_mo_cal = oof_z_gf[idx_c20] / cal_gf.temperature
        z_lm_cal = (oof_ll_gf[idx_c20, 0] - oof_ll_gf[idx_c20, 1]) / t_lm_gf
        w_lm_gf = _tune_lm_mix_gender(z_mo_cal, z_lm_cal, p2, w_c20)
        diag["stage1_gender_first_oof"] = {"T_morph": cal_gf.temperature, "T_lm": t_lm_gf, "w_lm": w_lm_gf}
        print(f"[GenderFirst FULL OOF] T_morph={cal_gf.temperature:.4f} T_lm={t_lm_gf:.4f} w_lm={w_lm_gf:.2f}", flush=True)

    q_gf = quantize_morph_gender(m_gf, temp=cal_gf.temperature)
    lm_gf.temp = float(np.float32(t_lm_gf))
    z_oof_mo_gf = oof_z_gf / cal_gf.temperature
    z_oof_lm_gf = (oof_ll_gf[:, 0] - oof_ll_gf[:, 1]) / t_lm_gf
    oof_gf = {
        gf_names[i]: (float(z_oof_mo_gf[i]), float(z_oof_lm_gf[i]), float(oof_bn_gf[i]))
        for i in range(len(gf_names))
    }

    lm_mix = (float(np.float32(w_lm_rf)), float(np.float32(w_lm_rl)), float(np.float32(w_lm_gf)))
    print(f"[Stage-1 Dual-View + {n_folds}-Fold OOF] Finished in {time.perf_counter() - t0:.1f}s | lm_mix={lm_mix}", flush=True)
    return q_rf, q_rl, q_gf, lm_rf, lm_rl, lm_gf, lm_mix, oof_rf, oof_rl, oof_gf, diag


class Stage1Cache:
    def __init__(self, morph_rf, morph_rl, morph_gf, lm_rf, lm_rl, lm_gf, lm_mix, lex_rf, lex_rl, lex_gf, oof_rf, oof_rl, oof_gf) -> None:
        self.morph_rf, self.morph_rl, self.morph_gf = morph_rf, morph_rl, morph_gf
        self.lm_rf, self.lm_rl, self.lm_gf = lm_rf, lm_rl, lm_gf
        self.lm_mix = lm_mix
        self.lex_rf, self.lex_rl, self.lex_gf = lex_rf, lex_rl, lex_gf
        self.oof_rf, self.oof_rl, self.oof_gf = oof_rf, oof_rl, oof_gf
        self._fc: dict[tuple[str, bool, float, float], Any] = {}
        self._lc: dict[tuple[str, bool, float], Any] = {}
        self._dense_c: dict[str, list[float]] = {}

    def _dense(self, name: str) -> list[float]:
        d = self._dense_c.get(name)
        if d is None:
            d = extract_dense_name_features(name)
            self._dense_c[name] = d
        return d

    def get_first(self, name: str, *, use_oof: bool, kappa_rf: float, kappa_gf: float):
        key = (name, use_oof, kappa_rf, kappa_gf)
        res = self._fc.get(key)
        if res is not None:
            return res
        dense_f = self._dense(name)
        hit_rf = self.lex_rf.lookup_compositional(name, kappa_rf, PI_MODEL_DEFAULT)
        hit_gf = self.lex_gf.lookup_compositional(name, kappa_gf)

        oof_r = self.oof_rf.get(name) if use_oof else None
        oof_g = self.oof_gf.get(name) if use_oof else None
        if oof_r is not None:
            pmf, plmf, ll_nf = oof_r
        else:
            sp_rf = extract_sparse_name_features(name, self.morph_rf.num_buckets)
            pmf = self.morph_rf.predict_probs_from_feats(sp_rf, dense_f)
            plmf, ll_nf = self.lm_rf.predict_race_probs_one(name, LOG_PI_DEFAULT)

        if oof_g is not None:
            lmg, llmg, ll_ng = oof_g
        else:
            sp_gf = extract_sparse_name_features(name, self.morph_gf.num_buckets)
            lmg = self.morph_gf.predict_logit_from_feats(sp_gf, dense_f)
            llmg, ll_ng = self.lm_gf.predict_gender_logit_one(name)

        poov_f = blend_oov_race(pmf, plmf, self.lm_mix[0])
        loov_g = blend_oov_gender(lmg, llmg, self.lm_mix[2])
        res = (pmf, plmf, poov_f, ll_nf, hit_rf, lmg, llmg, loov_g, ll_ng, hit_gf, dense_f)
        self._fc[key] = res
        return res

    def get_last(self, name: str, *, use_oof: bool, kappa_rl: float):
        key = (name, use_oof, kappa_rl)
        res = self._lc.get(key)
        if res is not None:
            return res
        dense_l = self._dense(name)
        hit_rl = self.lex_rl.lookup_compositional(name, kappa_rl, PI_MODEL_DEFAULT)
        oof_l = self.oof_rl.get(name) if use_oof else None
        if oof_l is not None:
            pml, plml, ll_nl = oof_l
        else:
            sp_rl = extract_sparse_name_features(name, self.morph_rl.num_buckets)
            pml = self.morph_rl.predict_probs_from_feats(sp_rl, dense_l)
            plml, ll_nl = self.lm_rl.predict_race_probs_one(name, LOG_PI_DEFAULT)
        poov_l = blend_oov_race(pml, plml, self.lm_mix[1])
        res = (pml, plml, poov_l, ll_nl, hit_rl, float(dense_l[65]), float(dense_l[66]))
        self._lc[key] = res
        return res


def _blend_race(poov: list[float], hit, kappa: float, drop_lex: bool):
    if hit is None or drop_lex:
        return poov, 0.0, 0.0, 0.0
    p_lex, cnt, mt = hit
    a = cnt / (cnt + kappa)
    return [a * p_lex[r] + (1.0 - a) * poov[r] for r in range(5)], 1.0, math.log1p(cnt), mt


def _blend_gender(loov: float, hit, kappa: float, drop_lex: bool):
    poov = float(sigmoid_f64(np.array(loov)))
    if hit is None or drop_lex:
        pc = min(max(poov, 1e-6), 1.0 - 1e-6)
        return math.log(pc / (1.0 - pc)), 0.0, 0.0, 0.0
    pf_lex, cnt, mt = hit
    a = cnt / (cnt + kappa)
    p = min(max(a * pf_lex + (1.0 - a) * poov, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p)), 1.0, math.log1p(cnt), mt


def tune_kappas(bundle: DatasetBundle, cache: Stage1Cache) -> tuple[float, float, float]:
    """Tune Empirical Bayes shrinkage `(kappa_rf, kappa_rl, kappa_gf)` via held-out NLL."""
    if bundle.full_data or len(bundle.ncsbe_val_realworld) < 500:
        return 2.0, 2.0, 18.0

    jrw = bundle.ncsbe_val_realworld
    hr = np.flatnonzero(jrw.has_race)[:15_000]
    hg = np.flatnonzero(jrw.has_gender)[:15_000]

    def _eval_k_race(field: str, k_val: float) -> float:
        y = np.argmax(jrw.race_probs[hr], axis=1)
        w = jrw.weights[hr].astype(np.float64)
        wn = w / max(float(w.sum()), 1e-12)
        nll = 0.0
        for j, ii in enumerate(hr):
            if field == "first":
                _, _, poov, _, hit, *_ = cache.get_first(jrw.firsts[int(ii)], use_oof=False, kappa_rf=k_val, kappa_gf=5.0)
            else:
                _, _, poov, _, hit, *_ = cache.get_last(jrw.lasts[int(ii)], use_oof=False, kappa_rl=k_val)
            p, _, _, _ = _blend_race(poov, hit, k_val, False)
            nll -= wn[j] * math.log(max(p[int(y[j])], 1e-7))
        return nll

    def _eval_k_gender(k_val: float) -> float:
        y = jrw.gender_probs[hg, 0].astype(np.float64)
        nll = 0.0
        inv = 1.0 / max(len(hg), 1)
        for j, ii in enumerate(hg):
            _, _, _, _, _, _, _, loov, _, hit_g, _ = cache.get_first(jrw.firsts[int(ii)], use_oof=False, kappa_rf=6.0, kappa_gf=k_val)
            lg, _, _, _ = _blend_gender(loov, hit_g, k_val, False)
            pf = float(sigmoid_f64(np.array(lg)))
            nll -= inv * (y[j] * math.log(max(pf, 1e-7)) + (1.0 - y[j]) * math.log(max(1.0 - pf, 1e-7)))
        return nll

    grid = [2.0, 4.0, 6.0, 8.0, 12.0, 18.0]
    k_rf = min(grid, key=lambda k: _eval_k_race("first", k))
    k_rl = min(grid, key=lambda k: _eval_k_race("last", k))
    k_gf = min(grid, key=lambda k: _eval_k_gender(k))
    print(f"[kappa] CV-tuned Empirical Bayes kappas: race_first={k_rf}, race_last={k_rl}, gender_first={k_gf}", flush=True)
    return float(k_rf), float(k_rl), float(k_gf)


def _assemble_race_rows(
    pairs: Sequence[tuple[str, str]],
    targets: np.ndarray,
    weights: np.ndarray,
    cache: Stage1Cache,
    *,
    kappa_rf: float,
    kappa_rl: float,
    use_oof: bool,
    drop_flags: Sequence[tuple[bool, bool]] | None = None,
):
    xs, bs, regs = [], [], []
    for i, (f, l) in enumerate(pairs):
        df = drop_flags[i][0] if drop_flags is not None else False
        dl = drop_flags[i][1] if drop_flags is not None else False
        if f:
            pmf, plmf, poov_f, ll_nf, hrf, _, _, _, _, _, dense_f = cache.get_first(f, use_oof=use_oof, kappa_rf=kappa_rf, kappa_gf=5.0)
            pf, lhf, lcf, mtf = _blend_race(poov_f, hrf, kappa_rf, df)
            py_f, mo_f = float(dense_f[65]), float(dense_f[66])
        else:
            pf = pmf = plmf = poov_f = list(PI_MODEL_DEFAULT)
            ll_nf = lhf = lcf = mtf = py_f = mo_f = 0.0
        if l:
            pml, plml, poov_l, ll_nl, hrl, py_l, mo_l = cache.get_last(l, use_oof=use_oof, kappa_rl=kappa_rl)
            pl, lhl, lcl, mtl = _blend_race(poov_l, hrl, kappa_rl, dl)
        else:
            pl = pml = plml = poov_l = list(PI_MODEL_DEFAULT)
            ll_nl = lhl = lcl = mtl = py_l = mo_l = 0.0
        x, base = build_meta_race_features(
            f, l, pf, pl, pmf, pml, plmf, plml, poov_f, poov_l, ll_nf, ll_nl,
            lhf, lcf, mtf, lhl, lcl, mtl, PI_MODEL_DEFAULT,
            pinyin_f=py_f, pinyin_l=py_l, mora_f=mo_f, mora_l=mo_l,
        )
        xs.append(x)
        bs.append(base)
        regs.append(race_regime_index(bool(f), bool(l), lhf, lhl))
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(bs, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
        np.asarray(weights, dtype=np.float64),
        np.asarray(regs, dtype=np.int32),
    )


def _assemble_gender_rows(
    pairs: Sequence[tuple[str, str]],
    targets_pf: np.ndarray,
    weights: np.ndarray,
    cache: Stage1Cache,
    *,
    kappa_rf: float,
    kappa_rl: float,
    kappa_gf: float,
    use_oof: bool,
    drop_flags: Sequence[tuple[bool, bool]] | None = None,
    ambiguity_boost: float = 0.0,
):
    xs, bs, regs, ws = [], [], [], []
    for i, (f, l) in enumerate(pairs):
        dg = drop_flags[i][0] if drop_flags is not None else False
        dl = drop_flags[i][1] if drop_flags is not None else False
        pmf, _, poov_f, _, hrf, lmg, llmg, loov_g, ll_ng, hgf, dense_f = cache.get_first(f, use_oof=use_oof, kappa_rf=kappa_rf, kappa_gf=kappa_gf)
        lg_base, lhg, lcg, mtg = _blend_gender(loov_g, hgf, kappa_gf, dg)
        pf, _, _, _ = _blend_race(poov_f, hrf, kappa_rf, dg)
        if l:
            pml, _, poov_l, _, hrl, py_l, _ = cache.get_last(l, use_oof=use_oof, kappa_rl=kappa_rl)
            pl, lhl, lcl, _ = _blend_race(poov_l, hrl, kappa_rl, dl)
        else:
            pl = pml = list(PI_MODEL_DEFAULT)
            lhl = lcl = py_l = 0.0
        xs.append(
            build_meta_gender_features(
                f, l, lg_base, lmg, llmg, ll_ng, lhg, lcg, mtg,
                pl, pf, pml, lhl, lcl, PI_MODEL_DEFAULT,
                dense_f=dense_f, pinyin_l=py_l,
            )
        )
        bs.append(lg_base)
        regs.append(gender_regime_index(bool(l), lhg))
        wi = float(weights[i])
        if ambiguity_boost > 0.0:
            pg = float(sigmoid_f64(np.array(lg_base)))
            wi *= 1.0 + ambiguity_boost * (4.0 * pg * (1.0 - pg))
        ws.append(wi)
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(bs, dtype=np.float64),
        np.asarray(targets_pf, dtype=np.float64),
        np.asarray(ws, dtype=np.float64),
        np.asarray(regs, dtype=np.int32),
    )


def build_stage2_race_datasets(bundle: DatasetBundle, cache: Stage1Cache, *, kappa_rf: float, kappa_rl: float, seed: int = 42):
    rng = np.random.default_rng(seed)

    # 1. first_last mode
    fl_pairs: list[tuple[str, str]] = []
    fl_y: list[np.ndarray] = []
    fl_w: list[float] = []
    fl_drops: list[tuple[bool, bool]] = []

    jt = bundle.ncsbe_train
    hr = np.flatnonzero(jt.has_race)
    jw = np.maximum(jt.weights[hr].astype(np.float64), 1e-6)
    n_nc = min(320_000, len(hr))
    for idx in rng.choice(hr, size=n_nc, replace=False, p=jw / jw.sum()):
        ii = int(idx)
        u = float(rng.random())
        fl_pairs.append((jt.firsts[ii], jt.lasts[ii]))
        fl_y.append(jt.race_probs[ii].astype(np.float64))
        fl_w.append(0.95)
        fl_drops.append((u < 0.38, (u < 0.22) or (0.38 <= u < 0.54)))

    bayes = CensusBayesJointSampler(bundle.c20_first_train, bundle.c20_last_train, bundle.c20_sex_train, seed=seed + 10)
    n_bayes = 160_000
    bf, bl, br_p, _, _, _ = bayes.sample_batch(n_bayes)
    for i in range(n_bayes):
        u = float(rng.random())
        fl_pairs.append((bf[i], bl[i]))
        fl_y.append(br_p[i].astype(np.float64))
        fl_w.append(1.0)
        fl_drops.append((u < 0.38, (u < 0.22) or (0.38 <= u < 0.54)))

    x_fl, b_fl, y_fl, w_fl, r_fl = _assemble_race_rows(
        fl_pairs, np.asarray(fl_y), np.asarray(fl_w), cache,
        kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=True, drop_flags=fl_drops,
    )

    # 2. last_only mode: train on exact US Census 2020 + prior-shifted NCSBE marginals
    # (no label-dependent reweighting, preserving exact conditional P(race | last))
    l_pairs: list[tuple[str, str]] = []
    l_y: list[np.ndarray] = []
    l_w: list[float] = []
    l_drops: list[tuple[bool, bool]] = []
    c20l = bundle.c20_last_train
    lw = np.power(np.maximum(c20l.counts.astype(np.float64), 1.0), 0.65)
    n_c20l = min(110_000, len(c20l))
    for idx in rng.choice(len(c20l), size=n_c20l, replace=False, p=lw / lw.sum()):
        ii = int(idx)
        l_pairs.append(("", c20l.names[ii]))
        l_y.append(c20l.probs[ii].astype(np.float64))
        l_w.append(float(c20l.counts[ii]) ** 0.35)
        l_drops.append((True, float(rng.random()) < 0.55))
    ncl = bundle.ncsbe_last_race_train
    keep_ncl = np.flatnonzero(ncl.counts >= 3.0)
    if len(keep_ncl) > 0:
        ncl_w = np.power(ncl.counts[keep_ncl].astype(np.float64), 0.50)
        for idx in rng.choice(keep_ncl, size=min(25_000, len(keep_ncl)), replace=False, p=ncl_w / ncl_w.sum()):
            ii = int(idx)
            l_pairs.append(("", ncl.names[ii]))
            l_y.append(ncl.probs[ii].astype(np.float64))
            l_w.append(0.45 * (float(ncl.counts[ii]) ** 0.35))
            l_drops.append((True, float(rng.random()) < 0.45))

    x_l, b_l, y_l, w_l, r_l = _assemble_race_rows(
        l_pairs, np.asarray(l_y), np.asarray(l_w), cache,
        kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=True, drop_flags=l_drops,
    )

    # 3. first_only mode: train on exact US Census 2020 + prior-shifted NCSBE marginals
    f_pairs: list[tuple[str, str]] = []
    f_y: list[np.ndarray] = []
    f_w: list[float] = []
    f_drops: list[tuple[bool, bool]] = []
    c20f = bundle.c20_first_train
    fw = np.power(np.maximum(c20f.counts.astype(np.float64), 1.0), 0.65)
    n_c20f = min(55_000, len(c20f))
    for idx in rng.choice(len(c20f), size=n_c20f, replace=False, p=fw / fw.sum()):
        ii = int(idx)
        f_pairs.append((c20f.names[ii], ""))
        f_y.append(c20f.probs[ii].astype(np.float64))
        f_w.append(float(c20f.counts[ii]) ** 0.35)
        f_drops.append((float(rng.random()) < 0.55, True))
    ncf = bundle.ncsbe_first_race_train
    keep_ncf = np.flatnonzero(ncf.counts >= 3.0)
    if len(keep_ncf) > 0:
        ncf_w = np.power(ncf.counts[keep_ncf].astype(np.float64), 0.50)
        for idx in rng.choice(keep_ncf, size=min(20_000, len(keep_ncf)), replace=False, p=ncf_w / ncf_w.sum()):
            ii = int(idx)
            f_pairs.append((ncf.names[ii], ""))
            f_y.append(ncf.probs[ii].astype(np.float64))
            f_w.append(0.45 * (float(ncf.counts[ii]) ** 0.35))
            f_drops.append((float(rng.random()) < 0.45, True))

    x_f, b_f, y_f, w_f, r_f = _assemble_race_rows(
        f_pairs, np.asarray(f_y), np.asarray(f_w), cache,
        kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=True, drop_flags=f_drops,
    )

    return {
        "fl": (x_fl, b_fl, y_fl, w_fl, r_fl),
        "last": (x_l, b_l, y_l, w_l, r_l),
        "first": (x_f, b_f, y_f, w_f, r_f),
    }


def build_stage2_race_val(bundle: DatasetBundle, cache: Stage1Cache, *, kappa_rf: float, kappa_rl: float):
    jv = bundle.ncsbe_val
    hr = np.flatnonzero(jv.has_race)
    jrw = bundle.ncsbe_val_realworld
    hr_rw = np.flatnonzero(jrw.has_race)
    return {
        "fl_oov": _assemble_race_rows([(jv.firsts[int(i)], jv.lasts[int(i)]) for i in hr], jv.race_probs[hr], jv.weights[hr], cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=False),
        "fl_rw": _assemble_race_rows([(jrw.firsts[int(i)], jrw.lasts[int(i)]) for i in hr_rw], jrw.race_probs[hr_rw], jrw.weights[hr_rw], cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=False),
        "last_oov": _assemble_race_rows([("", n) for n in bundle.c20_last_val.names], bundle.c20_last_val.probs, bundle.c20_last_val.counts, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=False),
        "last_rw": _assemble_race_rows([("", jrw.lasts[int(i)]) for i in hr_rw], jrw.race_probs[hr_rw], jrw.weights[hr_rw], cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=False),
        "first_oov": _assemble_race_rows([(n, "") for n in bundle.c20_first_val.names], bundle.c20_first_val.probs, bundle.c20_first_val.counts, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=False),
        "first_rw": _assemble_race_rows([(jrw.firsts[int(i)], "") for i in hr_rw], jrw.race_probs[hr_rw], jrw.weights[hr_rw], cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, use_oof=False),
    }


def build_stage2_gender_datasets(bundle: DatasetBundle, cache: Stage1Cache, *, kappa_rf: float, kappa_rl: float, kappa_gf: float, seed: int = 43):
    rng = np.random.default_rng(seed)

    # 1. first_last gender mode (ambiguity-enriched over large NCSBE pair sample)
    jt = bundle.ncsbe_train
    hg = np.flatnonzero(jt.has_gender)
    n_fl = min(400_000, len(hg))
    sel = rng.choice(hg, size=n_fl, replace=False)
    fl_pairs = [(jt.firsts[int(i)], jt.lasts[int(i)]) for i in sel]
    fl_y = jt.gender_probs[sel, 0].astype(np.float64)
    fl_w = np.ones(n_fl, dtype=np.float64)
    fl_drops = [(float(rng.random()) < 0.45, float(rng.random()) < 0.30) for _ in range(n_fl)]

    x_fl, b_fl, y_fl, w_fl, r_fl = _assemble_gender_rows(
        fl_pairs, fl_y, fl_w, cache,
        kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf,
        use_oof=True, drop_flags=fl_drops, ambiguity_boost=2.5,
    )

    # 2. first_only gender mode
    f_pairs: list[tuple[str, str]] = []
    f_y: list[float] = []
    f_w: list[float] = []
    f_drops: list[tuple[bool, bool]] = []

    c20s = bundle.c20_sex_train
    sw = np.power(np.maximum(c20s.counts.astype(np.float64), 1.0), 0.50)
    n_c20s = min(45_000, len(c20s))
    for idx in rng.choice(len(c20s), size=n_c20s, replace=False, p=sw / sw.sum()):
        ii = int(idx)
        f_pairs.append((c20s.names[ii], ""))
        f_y.append(float(c20s.probs[ii, 0]))
        f_w.append(1.0)
        f_drops.append((float(rng.random()) < 0.55, True))

    ssa = bundle.ssa_sex_train
    ssw = np.power(np.maximum(ssa.counts.astype(np.float64), 1.0), 0.45)
    n_ssa = min(35_000, len(ssa))
    for idx in rng.choice(len(ssa), size=n_ssa, replace=False, p=ssw / ssw.sum()):
        ii = int(idx)
        f_pairs.append((ssa.names[ii], ""))
        f_y.append(float(ssa.probs[ii, 0]))
        f_w.append(0.65)
        f_drops.append((float(rng.random()) < 0.65, True))

    n_ncg = min(40_000, len(hg))
    for idx in rng.choice(hg, size=n_ncg, replace=False):
        ii = int(idx)
        f_pairs.append((jt.firsts[ii], ""))
        f_y.append(float(jt.gender_probs[ii, 0]))
        f_w.append(0.80)
        f_drops.append((float(rng.random()) < 0.45, True))

    x_f, b_f, y_f, w_f, r_f = _assemble_gender_rows(
        f_pairs, np.asarray(f_y), np.asarray(f_w), cache,
        kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf,
        use_oof=True, drop_flags=f_drops, ambiguity_boost=1.5,
    )

    return {
        "fl": (x_fl, b_fl, y_fl, w_fl, r_fl),
        "first": (x_f, b_f, y_f, w_f, r_f),
    }


def build_stage2_gender_val(bundle: DatasetBundle, cache: Stage1Cache, *, kappa_rf: float, kappa_rl: float, kappa_gf: float):
    jv = bundle.ncsbe_val
    hg = np.flatnonzero(jv.has_gender)
    jrw = bundle.ncsbe_val_realworld
    hg_rw = np.flatnonzero(jrw.has_gender)
    return {
        "fl_oov": _assemble_gender_rows([(jv.firsts[int(i)], jv.lasts[int(i)]) for i in hg], jv.gender_probs[hg, 0], np.ones(len(hg)), cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf, use_oof=False),
        "fl_rw": _assemble_gender_rows([(jrw.firsts[int(i)], jrw.lasts[int(i)]) for i in hg_rw], jrw.gender_probs[hg_rw, 0], np.ones(len(hg_rw)), cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf, use_oof=False),
        "first_oov": _assemble_gender_rows([(n, "") for n in bundle.c20_sex_val.names], bundle.c20_sex_val.probs[:, 0], bundle.c20_sex_val.counts, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf, use_oof=False),
        "first_rw": _assemble_gender_rows([(jrw.firsts[int(i)], "") for i in hg_rw], jrw.gender_probs[hg_rw, 0], np.ones(len(hg_rw)), cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf, use_oof=False),
    }


def _fit_gbdt_oof_then_refit(
    x: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    n_rounds: int,
    learning_rate: float,
    max_depth: int,
    num_leaves: int,
    l2_reg: float,
    min_child_hess: float,
    seed: int,
    name: str,
) -> tuple[CompactGBDT, np.ndarray, np.ndarray]:
    """Full-data Stage-2 trainer: hold out 15% rows for early-stopping & OOF calibration logits, then refit on 100%."""
    rng = np.random.default_rng(seed + 100)
    n = len(x)
    perm = rng.permutation(n)
    n_val = max(int(0.15 * n), 2000)
    va_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    m_es = fit_residual_gbdt(
        x[tr_idx], b[tr_idx], y[tr_idx], w[tr_idx],
        x_val=x[va_idx], base_margin_val=b[va_idx], targets_val=y[va_idx], weights_val=w[va_idx],
        n_rounds=n_rounds, learning_rate=learning_rate, max_depth=max_depth, num_leaves=num_leaves,
        l2_reg=l2_reg, min_child_hess=min_child_hess, subsample=0.8, colsample=0.8,
        early_stopping_rounds=15, seed=seed, name=f"{name}_es",
    )
    oof_logits = b[va_idx] + m_es.predict_delta(x[va_idx])
    best_rounds = len(m_es.trees)
    if best_rounds == 0:
        return m_es, va_idx, oof_logits

    m_full = fit_residual_gbdt(
        x, b, y, w,
        n_rounds=best_rounds, learning_rate=learning_rate, max_depth=max_depth, num_leaves=num_leaves,
        l2_reg=l2_reg, min_child_hess=min_child_hess, subsample=0.8, colsample=0.8,
        early_stopping_rounds=0, seed=seed, name=f"{name}_full",
    )
    return m_full, va_idx, oof_logits


def _fit_race_regime_calibration(
    logits: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    regimes: np.ndarray,
) -> tuple[list[float], list[list[float]]]:
    temps = [1.0] * RACE_REGIMES
    biases = [[0.0] * 5 for _ in range(RACE_REGIMES)]
    for reg in range(RACE_REGIMES):
        mask = regimes == reg
        if int(np.sum(mask)) < 40:
            continue
        t_r, b_r = fit_temp_and_bias_multiclass(logits[mask], targets[mask], sample_weights=weights[mask], l2_bias=0.05)
        temps[reg] = t_r
        biases[reg] = b_r
        print(f"[Cal Race reg={reg}] n={int(np.sum(mask)):6d} T={t_r:.4f} b={[round(v, 3) for v in b_r]}", flush=True)
    return temps, biases


def _fit_gender_regime_calibration(
    logits: np.ndarray,
    targets_pf: np.ndarray,
    weights: np.ndarray,
    regimes: np.ndarray,
) -> tuple[list[float], list[float]]:
    temps = [1.0] * GENDER_REGIMES
    biases = [0.0] * GENDER_REGIMES
    for reg in range(GENDER_REGIMES):
        mask = regimes == reg
        if int(np.sum(mask)) < 40:
            continue
        p2 = np.stack([targets_pf[mask], 1.0 - targets_pf[mask]], axis=-1)
        z2 = np.stack([logits[mask], np.zeros_like(logits[mask])], axis=-1)
        t_g = float(TemperatureScaler().fit(z2, p2, soft_targets=True, sample_weights=weights[mask]).temperature)
        temps[reg] = t_g
        biases[reg] = 0.0
        print(f"[Cal Gender reg={reg}] n={int(np.sum(mask)):6d} T={t_g:.4f} b=+0.0000", flush=True)
    return temps, biases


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
    race_reg_names = ["fl_both_iv", "fl_one_oov", "fl_both_oov", "last_iv", "last_oov", "first_iv", "first_oov"]
    gen_reg_names = ["fl_iv", "fl_oov", "first_iv", "first_oov"]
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
        "lm_mix": {"race_first": model.lm_mix[0], "race_last": model.lm_mix[1], "gender_first": model.lm_mix[2]},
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
        "char_lm_sizes": {
            "race_first_ngrams": int(len(model.lm_rf.ngram_keys)),
            "race_last_ngrams": int(len(model.lm_rl.ngram_keys)),
            "gender_first_ngrams": int(len(model.lm_gf.ngram_keys)),
        },
        "gbdt": {
            "race_fl_rounds": len(model.gbdt_race_fl.trees),
            "race_last_rounds": len(model.gbdt_race_last.trees),
            "race_first_rounds": len(model.gbdt_race_first.trees),
            "gender_fl_rounds": len(model.gbdt_gender_fl.trees),
            "gender_first_rounds": len(model.gbdt_gender_first.trees),
        },
        "calibration": {
            "race_temps": dict(zip(race_reg_names, model.race_temps)),
            "race_biases": dict(zip(race_reg_names, model.race_biases)),
            "gender_temps": dict(zip(gen_reg_names, model.gender_temps)),
            "gender_biases": dict(zip(gen_reg_names, model.gender_biases)),
        },
        "output_contract": {
            "gender_probs": {"dtype": "float32", "shape": ["batch", 2], "labels": list(GENDER_LABELS)},
            "race_probs": {"dtype": "float32", "shape": ["batch", 5], "labels": list(RACE_LABELS)},
        },
        "validation_summary": report,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[metadata] Wrote {meta_path}", flush=True)


def evaluate_on_validation(model: NameModel, bundle: DatasetBundle, r_vals, g_vals) -> dict[str, Any]:
    print("\n=== Held-Out Validation Report (85 <= h < 92, Non-Durham/Alamance) ===", flush=True)
    report: dict[str, Any] = {}

    gbdt_r_map = {"fl": model.gbdt_race_fl, "last": model.gbdt_race_last, "first": model.gbdt_race_first}
    for k, mode in [("fl_oov", "fl"), ("fl_rw", "fl"), ("last_oov", "last"), ("last_rw", "last"), ("first_oov", "first"), ("first_rw", "first")]:
        xm, bm, ym, wm, regs = r_vals[k]
        raw_z = bm + gbdt_r_map[mode].predict_delta(xm)
        z = np.empty_like(raw_z)
        for reg in range(RACE_REGIMES):
            m = regs == reg
            if np.any(m):
                z[m] = raw_z[m] / model.race_temps[reg] + np.asarray(model.race_biases[reg])[None, :]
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
            print(f"  Race {k:9s} (OOV)  | KL={rep_s['kl_divergence']:.4f} Brier={rep_s['brier_soft']:.4f} Top1={rep_s['top1_agreement']:.4f}" + (f" | Hard(Acc={extra['hard_acc']:.4f} MF1={extra['hard_macro_f1']:.4f} AUC={extra['hard_auroc']:.4f} NLL={extra['hard_nll']:.4f} ECE={extra['hard_ece']:.4f})" if extra else ""), flush=True)

    gbdt_g_map = {"fl": model.gbdt_gender_fl, "first": model.gbdt_gender_first}
    for k, mode in [("fl_oov", "fl"), ("fl_rw", "fl"), ("first_oov", "first"), ("first_rw", "first")]:
        xm, bm, ym, wm, regs = g_vals[k]
        raw_z = bm + gbdt_g_map[mode].predict_delta(xm)
        z = np.empty_like(raw_z)
        for reg in range(GENDER_REGIMES):
            m = regs == reg
            if np.any(m):
                z[m] = raw_z[m] / model.gender_temps[reg] + model.gender_biases[reg]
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

    # Zero-shot external OOD checks (Tzioumis 2018 & nomquamgender unseen h>=92)
    if len(bundle.ood_tzioumis_race) > 0:
        for tag, tbl in [("tzioumis_full", bundle.ood_tzioumis_race), ("tzioumis_unseen", bundle.ood_tzioumis_race_unseen)]:
            if len(tbl) == 0:
                continue
            pr = np.array([model.predict_one(nm, "")[1] for nm in tbl.names], dtype=np.float64)
            rs = evaluate_soft_labels(pr, tbl.probs, RACE_LABELS, sample_weights=tbl.counts)
            report[f"ood_{tag}"] = {
                "n": len(tbl), "kl": round(rs["kl_divergence"], 4),
                "brier_soft": round(rs["brier_soft"], 4), "top1": round(rs["top1_agreement"], 4),
            }
            print(f"  OOD {tag:16s} | n={len(tbl):5d} KL={rs['kl_divergence']:.4f} Brier={rs['brier_soft']:.4f} Top1={rs['top1_agreement']:.4f}", flush=True)

    if len(bundle.ood_nomquamgender_unseen) > 0:
        tbl = bundle.ood_nomquamgender_unseen
        pure = (tbl.probs[:, 0] >= 0.999) | (tbl.probs[:, 0] <= 0.001)
        idx_p = np.flatnonzero(pure)
        # Deterministic subsample up to 25k for fast Python eval (Rust full eval runs separately)
        if len(idx_p) > 25_000:
            idx_p = idx_p[:: max(len(idx_p) // 25_000, 1)][:25_000]
        pr = np.array([model.predict_one(tbl.names[int(i)], "")[0] for i in idx_p], dtype=np.float64)
        y_h = (tbl.probs[idx_p, 0] < 0.5).astype(np.int64)
        rh = evaluate_hard_labels(pr, y_h, GENDER_LABELS)
        report["ood_nomquamgender_unseen"] = {
            "n": int(len(idx_p)), "acc": round(rh["accuracy"], 4),
            "macro_f1": round(rh["macro_f1"], 4), "auroc": round(rh["auroc_macro"] or 0.0, 4),
            "nll": round(rh["nll"], 4), "ece": round(rh["ece"], 4),
        }
        print(f"  OOD nqg_unseen(h>=92)| n={len(idx_p):5d} Acc={rh['accuracy']:.4f} MF1={rh['macro_f1']:.4f} AUC={rh['auroc_macro']:.4f} NLL={rh['nll']:.4f} ECE={rh['ece']:.4f}", flush=True)

    return report


def train_and_export(
    *,
    out_model_path: Path,
    full_data: bool = False,
    b_rf: int = 131_072,
    b_rl: int = 262_144,
    b_gf: int = 131_072,
    l2_rf: float = 1.2e-5,
    l2_rl: float = 5.0e-6,
    l2_gf: float = 4.0e-6,
    n_folds: int = 4,
    seed: int = 42,
):
    t_all = time.perf_counter()
    bundle = load_datasets(full_data=full_data, seed=seed)
    max_rf = 175_000 if full_data else 110_000
    max_rl = 340_000 if full_data else 230_000
    max_gf = 220_000 if full_data else 160_000
    lex_rf, lex_rl, lex_gf = build_lexicons(bundle, max_rf=max_rf, max_rl=max_rl, max_gf=max_gf)

    morph_rf, morph_rl, morph_gf, lm_rf, lm_rl, lm_gf, lm_mix, oof_rf, oof_rl, oof_gf, s1_diag = train_stage1_dual_view(
        bundle, b_rf=b_rf, b_rl=b_rl, b_gf=b_gf, l2_rf=l2_rf, l2_rl=l2_rl, l2_gf=l2_gf, n_folds=n_folds,
    )
    cache = Stage1Cache(morph_rf, morph_rl, morph_gf, lm_rf, lm_rl, lm_gf, lm_mix, lex_rf, lex_rl, lex_gf, oof_rf, oof_rl, oof_gf)
    kappa_rf, kappa_rl, kappa_gf = tune_kappas(bundle, cache)

    def _concat_w(dmap, spec):
        xs, bs, ys, ws, rs = [], [], [], [], []
        for k, sc in spec:
            xk, bk, yk, wk, rk = dmap[k]
            xs.append(xk)
            bs.append(bk)
            ys.append(yk)
            ws.append(wk / max(float(wk.sum()), 1e-12) * sc)
            rs.append(rk)
        return np.concatenate(xs), np.concatenate(bs), np.concatenate(ys), np.concatenate(ws), np.concatenate(rs)

    print(f"\n=== Stage-2a: Mode-Decoupled Race Residual GBDTs ({n_folds}-Fold OOF) ===", flush=True)
    r_tr = build_stage2_race_datasets(bundle, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, seed=seed)

    if not full_data:
        r_vals = build_stage2_race_val(bundle, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl)
        x_fl_va, b_fl_va, y_fl_va, w_fl_va, _ = _concat_w(r_vals, [("fl_oov", 0.45), ("fl_rw", 0.55)])
        w_fl_va = _align_weights_to_prior(y_fl_va, w_fl_va, US_PI)
        gbdt_race_fl = fit_residual_gbdt(
            r_tr["fl"][0], r_tr["fl"][1], r_tr["fl"][2], r_tr["fl"][3],
            x_val=x_fl_va, base_margin_val=b_fl_va, targets_val=y_fl_va, weights_val=w_fl_va,
            n_rounds=160, learning_rate=0.055, max_depth=5, num_leaves=24,
            l2_reg=18.0, min_child_hess=60.0, subsample=0.8, colsample=0.8, early_stopping_rounds=18,
            seed=seed, name="Stage2RaceFL",
        )

        x_l_va, b_l_va, y_l_va, w_l_va, _ = _concat_w(r_vals, [("last_oov", 0.55), ("last_rw", 0.45)])
        w_l_va = _align_weights_to_prior(y_l_va, w_l_va, US_PI)
        gbdt_race_last = fit_residual_gbdt(
            r_tr["last"][0], r_tr["last"][1], r_tr["last"][2], r_tr["last"][3],
            x_val=x_l_va, base_margin_val=b_l_va, targets_val=y_l_va, weights_val=w_l_va,
            n_rounds=80, learning_rate=0.05, max_depth=4, num_leaves=16,
            l2_reg=20.0, min_child_hess=60.0, subsample=0.8, colsample=0.8, early_stopping_rounds=15,
            seed=seed + 1, name="Stage2RaceLast",
        )

        x_f_va, b_f_va, y_f_va, w_f_va, _ = _concat_w(r_vals, [("first_oov", 0.55), ("first_rw", 0.45)])
        w_f_va = _align_weights_to_prior(y_f_va, w_f_va, US_PI)
        gbdt_race_first = fit_residual_gbdt(
            r_tr["first"][0], r_tr["first"][1], r_tr["first"][2], r_tr["first"][3],
            x_val=x_f_va, base_margin_val=b_f_va, targets_val=y_f_va, weights_val=w_f_va,
            n_rounds=80, learning_rate=0.05, max_depth=4, num_leaves=16,
            l2_reg=20.0, min_child_hess=60.0, subsample=0.8, colsample=0.8, early_stopping_rounds=15,
            seed=seed + 2, name="Stage2RaceFirst",
        )

        # Regime-aware calibration on held-out val
        cal_z_list, cal_y_list, cal_w_list, cal_r_list = [], [], [], []
        for k, gbdt_m in [
            ("fl_oov", gbdt_race_fl), ("fl_rw", gbdt_race_fl),
            ("last_oov", gbdt_race_last), ("last_rw", gbdt_race_last),
            ("first_oov", gbdt_race_first), ("first_rw", gbdt_race_first),
        ]:
            xk, bk, yk, wk, rk = r_vals[k]
            cal_z_list.append(bk + gbdt_m.predict_delta(xk))
            cal_y_list.append(yk)
            cal_w_list.append(wk / max(float(wk.sum()), 1e-12))
            cal_r_list.append(rk)
        race_temps, race_biases = _fit_race_regime_calibration(
            np.concatenate(cal_z_list), np.concatenate(cal_y_list), np.concatenate(cal_w_list), np.concatenate(cal_r_list),
        )
    else:
        r_vals = None
        gbdt_race_fl, va_fl, z_fl_oof = _fit_gbdt_oof_then_refit(
            r_tr["fl"][0], r_tr["fl"][1], r_tr["fl"][2], r_tr["fl"][3],
            n_rounds=160, learning_rate=0.055, max_depth=5, num_leaves=24, l2_reg=18.0, min_child_hess=60.0, seed=seed, name="Stage2RaceFL",
        )
        gbdt_race_last, va_l, z_l_oof = _fit_gbdt_oof_then_refit(
            r_tr["last"][0], r_tr["last"][1], r_tr["last"][2], r_tr["last"][3],
            n_rounds=80, learning_rate=0.05, max_depth=4, num_leaves=16, l2_reg=20.0, min_child_hess=60.0, seed=seed + 1, name="Stage2RaceLast",
        )
        gbdt_race_first, va_f, z_f_oof = _fit_gbdt_oof_then_refit(
            r_tr["first"][0], r_tr["first"][1], r_tr["first"][2], r_tr["first"][3],
            n_rounds=80, learning_rate=0.05, max_depth=4, num_leaves=16, l2_reg=20.0, min_child_hess=60.0, seed=seed + 2, name="Stage2RaceFirst",
        )
        race_temps, race_biases = _fit_race_regime_calibration(
            np.concatenate([z_fl_oof, z_l_oof, z_f_oof]),
            np.concatenate([r_tr["fl"][2][va_fl], r_tr["last"][2][va_l], r_tr["first"][2][va_f]]),
            np.concatenate([r_tr["fl"][3][va_fl], r_tr["last"][3][va_l], r_tr["first"][3][va_f]]),
            np.concatenate([r_tr["fl"][4][va_fl], r_tr["last"][4][va_l], r_tr["first"][4][va_f]]),
        )

    print(f"\n=== Stage-2b: Mode-Decoupled Gender Residual GBDTs ({n_folds}-Fold OOF) ===", flush=True)
    g_tr = build_stage2_gender_datasets(bundle, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf, seed=seed + 10)

    if not full_data:
        g_vals = build_stage2_gender_val(bundle, cache, kappa_rf=kappa_rf, kappa_rl=kappa_rl, kappa_gf=kappa_gf)
        x_gfl_va, b_gfl_va, y_gfl_va, w_gfl_va, _ = _concat_w(g_vals, [("fl_oov", 0.45), ("fl_rw", 0.55)])
        w_gfl_va = _align_weights_to_prior(np.stack([y_gfl_va, 1.0 - y_gfl_va], axis=-1), w_gfl_va, np.array([0.5, 0.5]))
        gbdt_gender_fl = fit_residual_gbdt(
            g_tr["fl"][0], g_tr["fl"][1], g_tr["fl"][2], g_tr["fl"][3],
            x_val=x_gfl_va, base_margin_val=b_gfl_va, targets_val=y_gfl_va, weights_val=w_gfl_va,
            n_rounds=100, learning_rate=0.05, max_depth=5, num_leaves=24,
            l2_reg=8.0, min_child_hess=10.0, subsample=0.8, colsample=0.8, early_stopping_rounds=18,
            seed=seed + 3, name="Stage2GenderFL",
        )

        x_gf_va, b_gf_va, y_gf_va, w_gf_va, _ = _concat_w(g_vals, [("first_oov", 0.55), ("first_rw", 0.45)])
        w_gf_va = _align_weights_to_prior(np.stack([y_gf_va, 1.0 - y_gf_va], axis=-1), w_gf_va, np.array([0.5, 0.5]))
        gbdt_gender_first = fit_residual_gbdt(
            g_tr["first"][0], g_tr["first"][1], g_tr["first"][2], g_tr["first"][3],
            x_val=x_gf_va, base_margin_val=b_gf_va, targets_val=y_gf_va, weights_val=w_gf_va,
            n_rounds=80, learning_rate=0.05, max_depth=4, num_leaves=16,
            l2_reg=8.0, min_child_hess=10.0, subsample=0.8, colsample=0.8, early_stopping_rounds=15,
            seed=seed + 4, name="Stage2GenderFirst",
        )

        cal_z_list, cal_y_list, cal_w_list, cal_r_list = [], [], [], []
        for k, gbdt_m in [("fl_oov", gbdt_gender_fl), ("fl_rw", gbdt_gender_fl), ("first_oov", gbdt_gender_first), ("first_rw", gbdt_gender_first)]:
            xk, bk, yk, wk, rk = g_vals[k]
            cal_z_list.append(bk + gbdt_m.predict_delta(xk))
            cal_y_list.append(yk)
            cal_w_list.append(wk / max(float(wk.sum()), 1e-12))
            cal_r_list.append(rk)
        gender_temps, gender_biases = _fit_gender_regime_calibration(
            np.concatenate(cal_z_list), np.concatenate(cal_y_list), np.concatenate(cal_w_list), np.concatenate(cal_r_list),
        )
    else:
        g_vals = None
        gbdt_gender_fl, va_gfl, z_gfl_oof = _fit_gbdt_oof_then_refit(
            g_tr["fl"][0], g_tr["fl"][1], g_tr["fl"][2], g_tr["fl"][3],
            n_rounds=100, learning_rate=0.05, max_depth=5, num_leaves=24, l2_reg=8.0, min_child_hess=10.0, seed=seed + 3, name="Stage2GenderFL",
        )
        gbdt_gender_first, va_gf, z_gf_oof = _fit_gbdt_oof_then_refit(
            g_tr["first"][0], g_tr["first"][1], g_tr["first"][2], g_tr["first"][3],
            n_rounds=80, learning_rate=0.05, max_depth=4, num_leaves=16, l2_reg=8.0, min_child_hess=10.0, seed=seed + 4, name="Stage2GenderFirst",
        )
        gender_temps, gender_biases = _fit_gender_regime_calibration(
            np.concatenate([z_gfl_oof, z_gf_oof]),
            np.concatenate([g_tr["fl"][2][va_gfl], g_tr["first"][2][va_gf]]),
            np.concatenate([g_tr["fl"][3][va_gfl], g_tr["first"][3][va_gf]]),
            np.concatenate([g_tr["fl"][4][va_gfl], g_tr["first"][4][va_gf]]),
        )

    model = NameModel(
        pi_model=PI_MODEL_DEFAULT,
        kappa_rf=kappa_rf,
        kappa_rl=kappa_rl,
        kappa_gf=kappa_gf,
        lm_mix=lm_mix,
        lex_rf=lex_rf,
        lex_rl=lex_rl,
        lex_gf=lex_gf,
        morph_rf=morph_rf,
        morph_rl=morph_rl,
        morph_gf=morph_gf,
        lm_rf=lm_rf,
        lm_rl=lm_rl,
        lm_gf=lm_gf,
        gbdt_race_fl=gbdt_race_fl,
        gbdt_race_last=gbdt_race_last,
        gbdt_race_first=gbdt_race_first,
        gbdt_gender_fl=gbdt_gender_fl,
        gbdt_gender_first=gbdt_gender_first,
        race_temps=race_temps,
        race_biases=race_biases,
        gender_temps=gender_temps,
        gender_biases=gender_biases,
    )
    n_bytes = model.save(out_model_path)
    print(f"\n[export] Saved {out_model_path} ({n_bytes:,} B = {n_bytes / (1024 * 1024):.2f} MB) in {time.perf_counter() - t_all:.1f}s", flush=True)

    reloaded = NameModel.load(out_model_path)
    if not full_data and r_vals is not None and g_vals is not None:
        report = evaluate_on_validation(reloaded, bundle, r_vals, g_vals)
    else:
        report = {"training_mode": "full_data"}
    report["stage1"] = s1_diag
    report["model_bytes"] = n_bytes
    report["model_mb"] = round(n_bytes / (1024 * 1024), 4)
    return reloaded, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train name2demo Empirical Bayes + dual-view Stage-1 + mode-decoupled GBDT model.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "assets" / "name2demo.bin.zlib")
    parser.add_argument("--report-out", type=Path, default=ARTIFACT_DIR / "train_report.json")
    parser.add_argument("--full-data", action="store_true", help="Train final shipped model on all available names and counties.")
    parser.add_argument("--export-production", action="store_true", help="Write assets/model_metadata.json and training/golden_io.json.")
    parser.add_argument("--validation-summary-json", type=Path, default=None, help="Optional held-out validation report JSON to attach when training on full data.")
    args = parser.parse_args()

    model, report = train_and_export(out_model_path=args.out, full_data=args.full_data)
    if args.full_data and args.validation_summary_json and args.validation_summary_json.is_file():
        heldout = json.loads(args.validation_summary_json.read_text(encoding="utf-8"))
        for k, v in heldout.items():
            if k not in ("stage1", "model_bytes", "model_mb"):
                report[k] = v
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.export_production:
        write_model_metadata(model, args.out, REPO_ROOT / "assets" / "model_metadata.json", report)
        generate_golden_io(model, args.out, REPO_ROOT / "training" / "golden_io.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
