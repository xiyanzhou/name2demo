"""End-to-end training, calibration, evaluation, and ONNX export for `NameTransformer` (`name2demo-v1`).

Supports both:
  1. Fast local CPU Pre-Colab smoke test (`--smoke-test`): runs full `NameTransformer`
     (`v1`, 6 layers, d=192, ~3.63M params -> ~7.05 MB `fp16_weights` ONNX) on synthetic data,
     verifying training, calibration, evaluation, ONNX opset-17 export, and `L=10/16/24` parity.
  2. Full Google Colab A100 GPU production training (`--work-dir /content/name2demo`):
     trains domain 4096-vocab Unigram tokenizer (strictly on train-split names, zero leakage),
     trains 6-layer `NameTransformer` with BF16 AMP + MuonAdamW + Cosine LR + EMA + field dropout
     + realistic noise across all 5 harmonized US data streams, calibrates with damped-Newton
     temperature scaling, evaluates on all unseen & OOD benchmarks (Tzioumis 2018 & nomquamgender),
     and exports verified ~7.05 MB `name2demo.onnx` + `tokenizer.json` + `eval_report.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import data as data_mod
from . import export_onnx, metrics
from .model import (
    ModelEMA,
    MuonAdamW,
    NameTransformer,
    NameTransformerConfig,
    build_optimizer_param_groups,
)
from .tokenizer import (
    DEFAULT_VOCAB_SIZE,
    GENDER_LABELS,
    LENGTH_BUCKETS,
    MAX_SEQ_LEN,
    RACE_LABELS,
    US_2020_RACE_PRIORS,
    UnigramTokenizer,
    augment_name_string,
    normalize_name,
    split_name_single,
    write_tokenizer_golden,
)


# =============================================================================
# Reproducibility & Tokenizer Training (Strictly Train-Split Only!)
# =============================================================================


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_domain_tokenizer(
    bundle: data_mod.DataBundle,
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> UnigramTokenizer:
    """Train Morphological Unigram LM strictly on TRAIN-split normalized names (zero leakage)."""
    weighted: list[tuple[str, float]] = []

    for tbl in bundle.race_marginals_first_train:
        for name, cnt in zip(tbl.names, tbl.counts):
            weighted.append((name, float(cnt)))
    for tbl in bundle.race_marginals_last_train:
        for name, cnt in zip(tbl.names, tbl.counts):
            weighted.append((name, float(cnt)))
    for tbl in bundle.gender_marginals_train:
        for name, cnt in zip(tbl.names, tbl.counts):
            weighted.append((name, float(cnt)))

    return UnigramTokenizer.train(weighted, vocab_size=vocab_size)


# =============================================================================
# Multi-Stream Balanced Training Batch Generator
# =============================================================================


class _WeightedMarginalSampler:
    """Sub-linear frequency sampler over one or more `MarginalTable`s with explicit source weights."""

    def __init__(
        self,
        tables: Sequence[data_mod.MarginalTable],
        *,
        count_power: float = 0.65,
        source_weights: Mapping[str, float] | None = None,
        target_prior: Sequence[float] | None = None,
        seed: int = 42,
    ) -> None:
        self.names: list[str] = []
        self.field_kinds: list[str] = []
        probs_list: list[np.ndarray] = []
        weights_list: list[np.ndarray] = []
        sw_map = dict(source_weights or {})
        tp = np.asarray(target_prior, dtype=np.float64) if target_prior is not None else None

        for tbl in tables:
            if len(tbl) == 0:
                continue
            self.names.extend(tbl.names)
            self.field_kinds.extend([tbl.field_kind] * len(tbl))
            p_arr = tbl.probs.astype(np.float32)
            probs_list.append(p_arr)
            w = np.power(np.maximum(tbl.counts.astype(np.float64), 1.0), count_power)
            if tp is not None and p_arr.shape[1] == tp.shape[0]:
                # Align marginal sampling prior to exact target_prior without altering targets q(x)
                p64 = p_arr.astype(np.float64)
                for _ in range(4):
                    emp = (p64 * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-12)
                    ratio = np.clip(tp / np.maximum(emp, 1e-6), 0.35, 2.8)
                    row_scale = np.clip(p64 @ ratio, 0.35, 2.8)
                    w = w * row_scale
            # Normalize per source table, then scale by explicit source priority weight
            base_source = tbl.source.split(":")[0]
            tbl_scale = float(sw_map.get(base_source, 1.0))
            w = (w / max(float(w.sum()), 1e-12)) * tbl_scale
            weights_list.append(w)

        if not self.names:
            self.probs = np.zeros((0, 1), dtype=np.float32)
            self.cdf = np.zeros((0,), dtype=np.float64)
        else:
            self.probs = np.concatenate(probs_list, axis=0)
            all_w = np.concatenate(weights_list, axis=0)
            all_w = all_w / max(float(all_w.sum()), 1e-12)
            self.cdf = np.cumsum(all_w)
            self.cdf[-1] = 1.0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.names)

    def sample(self, n: int) -> tuple[list[str], list[str], np.ndarray]:
        u = self.rng.random(n)
        idx = np.clip(np.searchsorted(self.cdf, u), 0, len(self.names) - 1)
        names = [self.names[int(i)] for i in idx]
        kinds = [self.field_kinds[int(i)] for i in idx]
        return names, kinds, self.probs[idx]


class MultiTaskBatchSampler:
    """Produces balanced multi-task batches across all 5 harmonized US data streams.

    Stream mix per batch (automatically adapts if a stream is absent):
      - Stream A (35%): Real joint records (NCSBE 2026, NC->US prior weighted) + field dropout
      - Stream B (20%): Online Census 2020 Bayes-composed joint pairs + field dropout
      - Stream C (25%): US Race marginals (Census 2020/2010 + Rosenman prior-shifted)
      - Stream D (15%): US Living-Population Gender marginals (Census 2020 Sex + SSA 1880-2024)
      - Stream E ( 5%): International Gender marginals (WIPO WGND 2.0)
    """

    def __init__(
        self,
        bundle: data_mod.DataBundle,
        tokenizer: UnigramTokenizer,
        *,
        batch_size: int = 2048,
        field_drop_first: float = 0.20,
        field_drop_last: float = 0.20,
        noise_prob: float = 0.08,
        label_smoothing: float = 0.0,
        race_count_power: float = 0.65,
        gender_count_power: float = 0.55,
        intl_gender_count_power: float = 0.40,
        seed: int = 42,
    ) -> None:
        self.bundle = bundle
        self.tokenizer = tokenizer
        self.batch_size = int(batch_size)
        self.field_drop_first = float(field_drop_first)
        self.field_drop_last = float(field_drop_last)
        self.noise_prob = float(noise_prob)
        self.label_smoothing = float(label_smoothing)
        self.py_rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        # Joint NCSBE weighted CDF
        self.joint = bundle.joint_train
        if self.joint is not None and len(self.joint) > 0:
            jw = np.maximum(self.joint.weights.astype(np.float64), 1e-6)
            self.joint_cdf = np.cumsum(jw / jw.sum())
            self.joint_cdf[-1] = 1.0
        else:
            self.joint_cdf = None

        self.race_last_sampler = _WeightedMarginalSampler(
            bundle.race_marginals_last_train,
            count_power=float(race_count_power),
            source_weights={
                "census2020_last_race": 0.65,
                "rosenman_last_us": 0.22,
                "census2010_last_race": 0.13,
            },
            target_prior=US_2020_RACE_PRIORS,
            seed=seed + 1,
        )
        self.race_first_sampler = _WeightedMarginalSampler(
            bundle.race_marginals_first_train,
            count_power=float(race_count_power),
            source_weights={
                "census2020_first_race": 0.72,
                "rosenman_first_us": 0.28,
            },
            target_prior=US_2020_RACE_PRIORS,
            seed=seed + 2,
        )

        # Split gender marginals into US living vs international WGND
        us_g = [t for t in bundle.gender_marginals_train if "wgnd" not in t.source.lower()]
        intl_g = [t for t in bundle.gender_marginals_train if "wgnd" in t.source.lower()]
        self.us_gender_sampler = _WeightedMarginalSampler(
            us_g,
            count_power=float(gender_count_power),
            source_weights={
                "census2020_first_sex": 0.60,
                "ssa_1880_2024_living": 0.40,
            },
            target_prior=(0.50, 0.50),
            seed=seed + 3,
        )
        self.intl_gender_sampler = _WeightedMarginalSampler(
            intl_g,
            count_power=float(intl_gender_count_power),
            target_prior=(0.50, 0.50),
            seed=seed + 4,
        )

        # Compute effective per-stream batch quotas
        raw_shares = {
            "joint": 0.30 if (self.joint is not None and len(self.joint) > 0) else 0.0,
            "bayes": 0.25 if bundle.bayes_joint_sampler is not None else 0.0,
            "race_last": 0.16 if len(self.race_last_sampler) > 0 else 0.0,
            "race_first": 0.09 if len(self.race_first_sampler) > 0 else 0.0,
            "gender_us": 0.15 if len(self.us_gender_sampler) > 0 else 0.0,
            "gender_intl": 0.05 if len(self.intl_gender_sampler) > 0 else 0.0,
        }
        tot = sum(raw_shares.values())
        if tot <= 0.0:
            raise ValueError("DataBundle has no training streams")
        self.quotas: dict[str, int] = {
            k: int(round(self.batch_size * (v / tot))) for k, v in raw_shares.items()
        }
        # Adjust largest active stream so total equals exact batch_size
        diff = self.batch_size - sum(self.quotas.values())
        largest_k = max(self.quotas, key=lambda k: self.quotas[k])
        self.quotas[largest_k] = max(0, self.quotas[largest_k] + diff)

    def _smooth(self, probs: np.ndarray, eps: float) -> np.ndarray:
        if eps <= 0.0:
            return probs
        k = probs.shape[-1]
        return (1.0 - eps) * probs + (eps / float(k))

    def _maybe_noise(self, name: str | None, *, is_first: bool) -> str | None:
        if not name or self.noise_prob <= 0.0:
            return name
        if self.py_rng.random() < self.noise_prob:
            return augment_name_string(name, self.py_rng, is_first=is_first)
        return name

    def next_batch(self) -> dict[str, torch.Tensor]:
        pairs: list[tuple[str | None, str | None]] = []
        race_targets: list[np.ndarray] = []
        has_race: list[bool] = []
        gender_targets: list[np.ndarray] = []
        has_gender: list[bool] = []
        sample_weights: list[float] = []

        zero_r = np.full(5, 0.2, dtype=np.float32)
        zero_g = np.full(2, 0.5, dtype=np.float32)

        # --- Stream A: Joint NCSBE ---
        n_j = self.quotas["joint"]
        if n_j > 0 and self.joint is not None and self.joint_cdf is not None:
            u = self.np_rng.random(n_j)
            idx = np.clip(np.searchsorted(self.joint_cdf, u), 0, len(self.joint) - 1)
            r_sm = self._smooth(self.joint.race_probs[idx], self.label_smoothing)
            g_sm = self._smooth(self.joint.gender_probs[idx], self.label_smoothing * 0.5)
            for k_i, j_i in enumerate(idx):
                f_str: str | None = self.joint.firsts[int(j_i)]
                l_str: str | None = self.joint.lasts[int(j_i)]
                hr = bool(self.joint.has_race[int(j_i)])
                hg = bool(self.joint.has_gender[int(j_i)])

                # Structured field dropout
                r_drop = self.py_rng.random()
                if r_drop < self.field_drop_first:
                    f_str = None
                    hg = False  # Never supervise gender when first name is dropped!
                elif r_drop < self.field_drop_first + self.field_drop_last:
                    l_str = None

                f_str = self._maybe_noise(f_str, is_first=True)
                l_str = self._maybe_noise(l_str, is_first=False)
                pairs.append((f_str, l_str))
                race_targets.append(r_sm[k_i])
                has_race.append(hr)
                gender_targets.append(g_sm[k_i])
                has_gender.append(hg)
                sample_weights.append(1.0)

        # --- Stream B: Online Census 2020 Bayes-Composed Joint Pairs (NO field drop, Race-only!) ---
        # Keeping both fields intact guarantees exact unbiased Bayes posterior P_US(r|f,l)
        # (Streams C1/C2 cover exact marginals), and leaving gender masked preserves NCSBE's
        # genuine surname-conditioned gender disambiguation signal (e.g., Andrea Rossi vs Smith).
        n_b = self.quotas["bayes"]
        if n_b > 0 and self.bundle.bayes_joint_sampler is not None:
            fs, ls, rp, hr_arr, _, _ = self.bundle.bayes_joint_sampler.sample_batch(n_b)
            for i in range(n_b):
                f_str = self._maybe_noise(fs[i], is_first=True)
                l_str = self._maybe_noise(ls[i], is_first=False)
                pairs.append((f_str, l_str))
                race_targets.append(rp[i])
                has_race.append(bool(hr_arr[i]))
                gender_targets.append(zero_g)
                has_gender.append(False)
                sample_weights.append(1.0)

        # --- Stream C1: Last-Only Race Marginals ---
        n_rl = self.quotas["race_last"]
        if n_rl > 0 and len(self.race_last_sampler) > 0:
            names, _, probs = self.race_last_sampler.sample(n_rl)
            for i in range(n_rl):
                pairs.append((None, self._maybe_noise(names[i], is_first=False)))
                race_targets.append(probs[i])
                has_race.append(True)
                gender_targets.append(zero_g)
                # Mild maximum-entropy [0.5, 0.5] gender supervision on 15% of last-only rows
                # so gender_probs stays calibrated at ~0.50/0.50 when first_name is absent!
                has_gender.append(self.py_rng.random() < 0.15)
                sample_weights.append(1.0)

        # --- Stream C2: First-Only Race Marginals ---
        n_rf = self.quotas["race_first"]
        if n_rf > 0 and len(self.race_first_sampler) > 0:
            names, _, probs = self.race_first_sampler.sample(n_rf)
            for i in range(n_rf):
                pairs.append((self._maybe_noise(names[i], is_first=True), None))
                race_targets.append(probs[i])
                has_race.append(True)
                gender_targets.append(zero_g)
                has_gender.append(False)
                sample_weights.append(1.0)

        # --- Stream D: US Living Gender Marginals ---
        n_gu = self.quotas["gender_us"]
        if n_gu > 0 and len(self.us_gender_sampler) > 0:
            names, _, probs = self.us_gender_sampler.sample(n_gu)
            for i in range(n_gu):
                pairs.append((self._maybe_noise(names[i], is_first=True), None))
                race_targets.append(zero_r)
                has_race.append(False)
                gender_targets.append(probs[i])
                has_gender.append(True)
                sample_weights.append(1.0)

        # --- Stream E: International WGND 2.0 Gender Marginals ---
        n_gi = self.quotas["gender_intl"]
        if n_gi > 0 and len(self.intl_gender_sampler) > 0:
            names, _, probs = self.intl_gender_sampler.sample(n_gi)
            for i in range(n_gi):
                pairs.append((self._maybe_noise(names[i], is_first=True), None))
                race_targets.append(zero_r)
                has_race.append(False)
                gender_targets.append(probs[i])
                has_gender.append(True)
                sample_weights.append(0.8)

        enc = self.tokenizer.encode_batch(pairs, already_normalized=True, bucket_pad=True)
        return {
            "input_ids": torch.from_numpy(enc["input_ids"]),
            "segment_ids": torch.from_numpy(enc["segment_ids"]),
            "attention_mask": torch.from_numpy(enc["attention_mask"]),
            "race_target": torch.from_numpy(np.stack(race_targets).astype(np.float32)),
            "has_race": torch.from_numpy(np.asarray(has_race, dtype=np.float32)),
            "gender_target": torch.from_numpy(np.stack(gender_targets).astype(np.float32)),
            "has_gender": torch.from_numpy(np.asarray(has_gender, dtype=np.float32)),
            "sample_weight": torch.from_numpy(np.asarray(sample_weights, dtype=np.float32)),
        }


# =============================================================================
# Loss, Inference & Evaluation Helpers
# =============================================================================


def masked_kl_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Numerically exact weighted masked KL divergence `KL(target || softmax(logits))`."""
    eff_w = mask * weights
    denom = eff_w.sum()
    if float(denom.detach()) <= 0.0:
        return logits.sum() * 0.0
    log_p = F.log_softmax(logits.float(), dim=-1)
    q = target_probs.float().clamp(min=0.0)
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_q = torch.where(q > 1e-8, torch.log(q.clamp(min=1e-8)), torch.zeros_like(q))
    kl_per_sample = (q * (log_q - log_p)).sum(dim=-1).clamp(min=0.0)
    return (kl_per_sample * eff_w).sum() / denom.clamp(min=1e-8)


@torch.no_grad()
def predict_logits_batched(
    model: NameTransformer,
    tokenizer: UnigramTokenizer,
    pairs: Sequence[tuple[str | None, str | None]],
    *,
    device: torch.device,
    batch_size: int = 2048,
    already_normalized: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference returning raw `(gender_logits, race_logits)` float64 arrays."""
    model.eval()
    n = len(pairs)
    g_out = np.zeros((n, 2), dtype=np.float64)
    r_out = np.zeros((n, 5), dtype=np.float64)

    for start in range(0, n, batch_size):
        chunk = pairs[start : start + batch_size]
        enc = tokenizer.encode_batch(
            chunk, already_normalized=already_normalized, bucket_pad=True
        )
        ids = torch.from_numpy(enc["input_ids"]).to(device, non_blocking=True)
        segs = torch.from_numpy(enc["segment_ids"]).to(device, non_blocking=True)
        mask = torch.from_numpy(enc["attention_mask"]).to(device, non_blocking=True)
        g_log, r_log = model.forward_logits(ids, segs, mask)
        g_out[start : start + len(chunk)] = g_log.float().cpu().numpy()
        r_out[start : start + len(chunk)] = r_log.float().cpu().numpy()
    return g_out, r_out


def _deterministic_indices(n: int, max_eval: int | None, seed: int = 12345) -> np.ndarray:
    """Return full indices or a deterministic shuffled subset (never an alphabetical/county prefix!)."""
    if max_eval is None or n <= max_eval:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=max_eval, replace=False)


def _quick_val_loss(
    model: NameTransformer,
    tokenizer: UnigramTokenizer,
    bundle: data_mod.DataBundle,
    *,
    device: torch.device,
    max_eval: int = 12_000,
) -> dict[str, float]:
    """Fast periodic validation loss across full/shuffled Census 2020 + strictly unseen Joint val splits."""
    res: dict[str, float] = {}

    # 1. Census 2020 Last-Only Val (full or shuffled across entire a-z alphabet)
    c_last = bundle.census2020_last_val
    if len(c_last) > 0:
        idx = _deterministic_indices(len(c_last), max_eval, seed=101)
        pairs = [(None, c_last.names[int(i)]) for i in idx]
        _, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)
        rep = metrics.evaluate_soft_labels(
            r_log, c_last.probs[idx], RACE_LABELS, from_logits=True, sample_weights=c_last.counts[idx]
        )
        res["val_c20_last_kl"] = rep["kl_divergence"]

    # 2. Census 2020 Sex Val (full or shuffled across entire a-z alphabet)
    c_sex = bundle.census2020_sex_val
    if c_sex is not None and len(c_sex) > 0:
        idx = _deterministic_indices(len(c_sex), max_eval, seed=102)
        pairs = [(c_sex.names[int(i)], None) for i in idx]
        g_log, _ = predict_logits_batched(model, tokenizer, pairs, device=device)
        rep = metrics.evaluate_soft_labels(
            g_log, c_sex.probs[idx], GENDER_LABELS, from_logits=True, sample_weights=c_sex.counts[idx]
        )
        res["val_c20_sex_kl"] = rep["kl_divergence"]

    # 3. Joint Val (NCSBE — strictly both-unseen & already county-shuffled)
    jv = bundle.joint_val
    if jv is not None and len(jv) > 0:
        idx = _deterministic_indices(len(jv), max_eval, seed=103)
        pairs = [(jv.firsts[int(i)], jv.lasts[int(i)]) for i in idx]
        g_log, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)
        hr = jv.has_race[idx]
        hg = jv.has_gender[idx]
        if np.any(hr):
            r_probs_sub = jv.race_probs[idx][hr]
            r_w_sub = jv.weights[idx][hr]
            rep_r_soft = metrics.evaluate_soft_labels(
                r_log[hr], r_probs_sub, RACE_LABELS, from_logits=True, sample_weights=r_w_sub
            )
            res["val_joint_race_kl"] = rep_r_soft["kl_divergence"]
            # Hard-label Macro-F1 on unambiguous single-class pairs (or all if synthetic soft)
            pure_r = np.max(r_probs_sub, axis=-1) >= 0.999
            if int(np.sum(pure_r)) >= 20:
                y_r = np.argmax(r_probs_sub[pure_r], axis=-1)
                rep_r = metrics.evaluate_hard_labels(
                    r_log[hr][pure_r], y_r, RACE_LABELS, from_logits=True, sample_weights=r_w_sub[pure_r]
                )
            else:
                y_r = np.argmax(r_probs_sub, axis=-1)
                rep_r = metrics.evaluate_hard_labels(
                    r_log[hr], y_r, RACE_LABELS, from_logits=True, sample_weights=r_w_sub
                )
            res["val_joint_race_macro_f1"] = rep_r["macro_f1"]
            res["val_joint_race_f1_4class"] = float(
                np.mean([rep_r["per_class"][c]["f1"] for c in RACE_LABELS[:4]])
            )
            res["val_joint_race_auroc"] = float(rep_r.get("auroc_macro") or 0.0)
        if np.any(hg):
            g_probs_sub = jv.gender_probs[idx][hg]
            rep_g_soft = metrics.evaluate_soft_labels(
                g_log[hg], g_probs_sub, GENDER_LABELS, from_logits=True
            )
            res["val_joint_gender_kl"] = rep_g_soft["kl_divergence"]
            pure_g = np.max(g_probs_sub, axis=-1) >= 0.999
            if int(np.sum(pure_g)) >= 20:
                y_g = np.argmax(g_probs_sub[pure_g], axis=-1)
                rep_g = metrics.evaluate_hard_labels(g_log[hg][pure_g], y_g, GENDER_LABELS, from_logits=True)
            else:
                y_g = np.argmax(g_probs_sub, axis=-1)
                rep_g = metrics.evaluate_hard_labels(g_log[hg], y_g, GENDER_LABELS, from_logits=True)
            res["val_joint_gender_f1"] = rep_g["macro_f1"]

    composite = (
        res.get("val_c20_last_kl", 0.0)
        + 0.8 * res.get("val_c20_sex_kl", 0.0)
        + 0.5 * res.get("val_joint_race_kl", 0.0)
        + 0.4 * res.get("val_joint_gender_kl", 0.0)
    )
    res["val_composite"] = float(composite)
    return res


# =============================================================================
# Training Loop, Calibration, Evaluation & ONNX Export Orchestration
# =============================================================================


def run_training(
    *,
    data_bundle: data_mod.DataBundle,
    ckpt_dir: Path,
    artifact_dir: Path,
    config: Mapping[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    drive_backup_dir: Path | None = None,
    tokenizer: UnigramTokenizer | None = None,
) -> dict[str, Any]:
    """Train `NameTransformer` with AMP, AdamW, Cosine LR, EMA, and resumable checkpoints."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 42))
    seed_everything(seed)

    preset = str(config.get("preset", "v1"))
    vocab_size = int(config.get("vocab_size", DEFAULT_VOCAB_SIZE))
    tok_path = artifact_dir / "tokenizer.json"

    if tokenizer is None:
        if bool(config.get("resume", True)) and tok_path.is_file():
            print(f"[train] Loaded existing tokenizer from {tok_path}", flush=True)
            tokenizer = UnigramTokenizer.load(tok_path)
        else:
            t0 = time.perf_counter()
            print(f"[train] Training Morphological Unigram tokenizer (vocab={vocab_size}) on train split...", flush=True)
            tokenizer = train_domain_tokenizer(data_bundle, vocab_size=vocab_size)
            tokenizer.save(tok_path)
            print(
                f"[train] Trained & saved {tok_path} (actual vocab={tokenizer.vocab_size}, "
                f"{tok_path.stat().st_size / 1024:.1f} KB, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    else:
        tokenizer.save(tok_path)

    cfg_overrides: dict[str, Any] = {"vocab_size": tokenizer.vocab_size}
    if config.get("dropout") is not None:
        cfg_overrides["dropout"] = float(config["dropout"])
    model_cfg = NameTransformerConfig.from_preset(preset, **cfg_overrides)
    model = NameTransformer(model_cfg).to(device)
    ema = ModelEMA(model, decay=float(config.get("ema_decay", 0.999)))
    param_info = model.count_parameters()
    print(f"[train] NameTransformer ({preset}): {param_info}", flush=True)

    total_steps = int(config.get("total_steps", 24_000))
    batch_size = int(config.get("batch_size", 2048))
    lr = float(config.get("learning_rate", 1.2e-3))
    min_lr = float(config.get("min_lr", 1e-5))
    weight_decay = float(config.get("weight_decay", 0.04))
    warmup_steps = int(config.get("warmup_steps", max(10, int(0.05 * total_steps))))
    eval_every = int(config.get("eval_every", max(20, total_steps // 12)))
    log_every = int(config.get("log_every", max(10, eval_every // 4)))
    lambda_race = float(config.get("lambda_race", 1.0))
    lambda_gender = float(config.get("lambda_gender", 0.8))
    use_amp = bool(config.get("use_amp", True)) and device.type == "cuda"

    opt_name = str(config.get("optimizer", "muon")).lower()
    muon_lr_cfg = config.get("muon_lr", None)
    if opt_name == "muon":
        optimizer: torch.optim.Optimizer = MuonAdamW(
            model,
            adamw_lr=lr,
            muon_lr=float(muon_lr_cfg) if muon_lr_cfg is not None else lr * 4.0,
            weight_decay=weight_decay,
            muon_momentum=float(config.get("muon_momentum", 0.95)),
            adamw_betas=(0.9, 0.95),
            adamw_eps=1e-8,
        )
        n_muon_tensors = sum(len(pg["params"]) for pg in optimizer.param_groups if pg.get("use_muon"))
        n_muon_params = sum(p.numel() for pg in optimizer.param_groups if pg.get("use_muon") for p in pg["params"])
        print(
            f"[train] Optimizer: MuonAdamW (Muon: {n_muon_tensors} tensors / {n_muon_params:,} params "
            f"@ lr={optimizer.param_groups[0]['base_lr']:.2e} | AdamW @ lr={lr:.2e}, wd={weight_decay})",
            flush=True,
        )
    else:
        groups = build_optimizer_param_groups(model, weight_decay=weight_decay)
        for pg in groups:
            pg["base_lr"] = lr
        optimizer = torch.optim.AdamW(
            groups,
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        print(f"[train] Optimizer: AdamW (lr={lr:.2e}, wd={weight_decay})", flush=True)

    def _lr_mult_for_step(step: int) -> float:
        min_ratio = min_lr / max(lr, 1e-12)
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    last_ckpt_path = ckpt_dir / "last_ckpt.pt"
    best_ckpt_path = ckpt_dir / "best_ckpt.pt"
    start_step = 0
    best_val_score = float("inf")
    history: list[dict[str, Any]] = []

    if bool(config.get("resume", True)) and last_ckpt_path.is_file():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        best_val_score = float(ckpt.get("best_val_score", float("inf")))
        history = list(ckpt.get("history", []))
        print(f"[train] Resumed from {last_ckpt_path} at step {start_step}/{total_steps}", flush=True)

    sampler = MultiTaskBatchSampler(
        data_bundle,
        tokenizer,
        batch_size=batch_size,
        field_drop_first=float(config.get("field_drop_first", 0.20)),
        field_drop_last=float(config.get("field_drop_last", 0.20)),
        noise_prob=float(config.get("noise_prob", 0.08)),
        label_smoothing=float(config.get("label_smoothing", 0.0)),
        race_count_power=float(config.get("race_count_power", 0.65)),
        gender_count_power=float(config.get("gender_count_power", 0.55)),
        intl_gender_count_power=float(config.get("intl_gender_count_power", 0.40)),
        seed=seed + start_step,
    )
    print(f"[train] Stream batch quotas (B={batch_size}): {sampler.quotas}", flush=True)

    fwd_logits_fn: Any = model.forward_logits
    if device.type == "cuda" and bool(config.get("use_compile", True)) and hasattr(torch, "compile"):
        try:
            fwd_logits_fn = torch.compile(model.forward_logits)
            print("[train] Enabled torch.compile(model.forward_logits) for fused GPU kernels", flush=True)
        except Exception as exc:
            print(f"[train] torch.compile unavailable ({exc}); using eager mode", flush=True)

    t_start = time.perf_counter()
    running_loss = 0.0
    running_r = 0.0
    running_g = 0.0
    running_cnt = 0

    for step in range(start_step + 1, total_steps + 1):
        model.train()
        lr_mult = _lr_mult_for_step(step - 1)
        cur_lr = lr * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg.get("base_lr", lr)) * lr_mult

        batch = sampler.next_batch()
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        segment_ids = batch["segment_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        race_target = batch["race_target"].to(device, non_blocking=True)
        has_race = batch["has_race"].to(device, non_blocking=True)
        gender_target = batch["gender_target"].to(device, non_blocking=True)
        has_gender = batch["has_gender"].to(device, non_blocking=True)
        sample_weight = batch["sample_weight"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            try:
                g_logits, r_logits = fwd_logits_fn(input_ids, segment_ids, attention_mask)
            except Exception as compile_exc:
                if fwd_logits_fn is not model.forward_logits:
                    print(f"[train] torch.compile execution fallback to eager ({compile_exc})", flush=True)
                    fwd_logits_fn = model.forward_logits
                    g_logits, r_logits = fwd_logits_fn(input_ids, segment_ids, attention_mask)
                else:
                    raise
            loss_r = masked_kl_loss(r_logits, race_target, has_race, sample_weight)
            loss_g = masked_kl_loss(g_logits, gender_target, has_gender, sample_weight)
            loss = lambda_race * loss_r + lambda_gender * loss_g

        if scaler is not None and use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        ema.update(model)

        running_loss += float(loss.detach())
        running_r += float(loss_r.detach())
        running_g += float(loss_g.detach())
        running_cnt += 1

        if step % log_every == 0 or step == 1 or step == total_steps:
            elapsed = time.perf_counter() - t_start
            steps_done = step - start_step
            sps = steps_done / max(elapsed, 1e-6)
            eta_s = (total_steps - step) / max(sps, 1e-6)
            print(
                f"[step {step:6d}/{total_steps}] loss={running_loss/running_cnt:.4f} "
                f"(race_kl={running_r/running_cnt:.4f}, gender_kl={running_g/running_cnt:.4f}) "
                f"lr={cur_lr:.2e} | {sps:.1f} step/s | ETA {eta_s/60:.1f}m",
                flush=True,
            )
            running_loss = running_r = running_g = 0.0
            running_cnt = 0

        if step % eval_every == 0 or step == total_steps:
            val_metrics = _quick_val_loss(
                ema.ema, tokenizer, data_bundle, device=device, max_eval=int(config.get("val_max_eval", 8000))
            )
            val_score = val_metrics["val_composite"]
            row = {"step": step, "lr": cur_lr, **val_metrics}
            history.append(row)
            print(f"  [val @ {step}] {json.dumps({k: round(v, 4) for k, v in val_metrics.items()})}", flush=True)

            ckpt_payload = {
                "step": step,
                "config": model_cfg.to_dict(),
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val_score": min(best_val_score, val_score),
                "history": history,
            }
            torch.save(ckpt_payload, last_ckpt_path)

            if val_score < best_val_score:
                best_val_score = val_score
                torch.save(ckpt_payload, best_ckpt_path)
                print(f"  [ckpt] New best EMA checkpoint saved (composite={best_val_score:.4f})", flush=True)
                if drive_backup_dir is not None:
                    shutil.copy2(best_ckpt_path, drive_backup_dir / "best_ckpt.pt")

    # Reload best EMA weights for downstream calibration & export
    if best_ckpt_path.is_file():
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        ema.load_state_dict(best_ckpt["ema"])

    return {
        "model_cfg": model_cfg,
        "ema_model": ema.ema.to(device).eval(),
        "tokenizer": tokenizer,
        "tokenizer_path": str(tok_path),
        "best_ckpt_path": str(best_ckpt_path),
        "best_val_score": best_val_score,
        "history": history,
        "param_info": param_info,
    }


def run_calibration_and_eval(
    *,
    train_state: Mapping[str, Any],
    data_bundle: data_mod.DataBundle,
    artifact_dir: Path,
    device: torch.device,
    max_eval_per_split: int = 50_000,
) -> dict[str, Any]:
    """Fit post-hoc damped-Newton temperature scaling and run comprehensive multi-mode + OOD eval."""
    model: NameTransformer = train_state["ema_model"]
    tokenizer: UnigramTokenizer = train_state["tokenizer"]
    model.to(device).eval()

    calibrator = metrics.MultiHeadCalibrator()
    md_sections: list[str] = [
        "# `name2demo-v1` (`NameTransformer`) Evaluation & Calibration Report\n",
        f"- **Architecture:** `{train_state['model_cfg'].to_dict()}`",
        f"- **Parameters:** `{train_state['param_info']}`",
        f"- **Tokenizer Vocab:** `{tokenizer.vocab_size}` (Morphological Unigram Viterbi DP)\n",
    ]

    # -------------------------------------------------------------------------
    # 1. Fit Post-Hoc Temperature Scaling on Validation Splits
    # -------------------------------------------------------------------------
    race_val_logits_list: list[np.ndarray] = []
    race_val_targets_list: list[np.ndarray] = []
    race_val_weights_list: list[np.ndarray] = []

    gender_val_logits_list: list[np.ndarray] = []
    gender_val_targets_list: list[np.ndarray] = []
    gender_val_weights_list: list[np.ndarray] = []

    # Joint validation (first, last — strictly both-unseen & shuffled)
    jv = data_bundle.joint_val
    if jv is not None and len(jv) > 0:
        idx_v = _deterministic_indices(len(jv), max_eval_per_split, seed=201)
        pairs = [(jv.firsts[int(i)], jv.lasts[int(i)]) for i in idx_v]
        g_log, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)

        hr = jv.has_race[idx_v]
        if np.any(hr):
            r_probs_v = jv.race_probs[idx_v][hr]
            w_r_v = jv.weights[idx_v][hr]
            calibrator.fit_head(
                "race:first_last",
                r_log[hr],
                r_probs_v,
                soft_targets=True,
                sample_weights=w_r_v,
            )
            w_r = w_r_v.astype(np.float64)
            race_val_logits_list.append(r_log[hr])
            race_val_targets_list.append(r_probs_v)
            race_val_weights_list.append(w_r / max(w_r.sum(), 1e-12))

        hg = jv.has_gender[idx_v]
        if np.any(hg):
            g_probs_v = jv.gender_probs[idx_v][hg]
            calibrator.fit_head(
                "gender:first_last",
                g_log[hg],
                g_probs_v,
                soft_targets=True,
            )
            w_g = np.ones(int(hg.sum()), dtype=np.float64)
            gender_val_logits_list.append(g_log[hg])
            gender_val_targets_list.append(g_probs_v)
            gender_val_weights_list.append(w_g / max(w_g.sum(), 1e-12))

    # Census 2020 Last-Only Val
    c20_lv = data_bundle.census2020_last_val
    if len(c20_lv) > 0:
        pairs = [(None, n) for n in c20_lv.names]
        _, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)
        calibrator.fit_head(
            "race:last_only",
            r_log,
            c20_lv.probs,
            soft_targets=True,
            sample_weights=c20_lv.counts,
        )
        w = c20_lv.counts.astype(np.float64)
        race_val_logits_list.append(r_log)
        race_val_targets_list.append(c20_lv.probs)
        race_val_weights_list.append(0.8 * (w / max(w.sum(), 1e-12)))

    # Census 2020 First-Only Race Val
    c20_fv = data_bundle.census2020_first_val
    if len(c20_fv) > 0:
        pairs = [(n, None) for n in c20_fv.names]
        _, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)
        calibrator.fit_head(
            "race:first_only",
            r_log,
            c20_fv.probs,
            soft_targets=True,
            sample_weights=c20_fv.counts,
        )
        w = c20_fv.counts.astype(np.float64)
        race_val_logits_list.append(r_log)
        race_val_targets_list.append(c20_fv.probs)
        race_val_weights_list.append(0.5 * (w / max(w.sum(), 1e-12)))

    # Census 2020 First-Only Sex Val
    c20_sv = data_bundle.census2020_sex_val
    if c20_sv is not None and len(c20_sv) > 0:
        pairs = [(n, None) for n in c20_sv.names]
        g_log, _ = predict_logits_batched(model, tokenizer, pairs, device=device)
        calibrator.fit_head(
            "gender:first_only",
            g_log,
            c20_sv.probs,
            soft_targets=True,
            sample_weights=c20_sv.counts,
        )
        w = c20_sv.counts.astype(np.float64)
        gender_val_logits_list.append(g_log)
        gender_val_targets_list.append(c20_sv.probs)
        gender_val_weights_list.append(w / max(w.sum(), 1e-12))

    # Global unified temperatures baked into ONNX
    if race_val_logits_list:
        calibrator.fit_head(
            "race:global",
            np.concatenate(race_val_logits_list, axis=0),
            np.concatenate(race_val_targets_list, axis=0),
            soft_targets=True,
            sample_weights=np.concatenate(race_val_weights_list, axis=0),
        )
    if gender_val_logits_list:
        calibrator.fit_head(
            "gender:global",
            np.concatenate(gender_val_logits_list, axis=0),
            np.concatenate(gender_val_targets_list, axis=0),
            soft_targets=True,
            sample_weights=np.concatenate(gender_val_weights_list, axis=0),
        )

    t_gender = calibrator.get_temperature("gender:global", default=1.0)
    t_race = calibrator.get_temperature("race:global", default=1.0)
    model.set_temperatures(gender_temp=t_gender, race_temp=t_race)
    md_sections.append(metrics.format_calibration_summary(calibrator.results) + "\n")

    # -------------------------------------------------------------------------
    # 2. Comprehensive Multi-Mode & Zero-Shot OOD Evaluation
    # -------------------------------------------------------------------------
    eval_reports: dict[str, Any] = {}

    def _eval_joint_split(
        tbl: data_mod.JointTable | None,
        key_prefix: str,
        label: str,
        *,
        is_aggregated: bool,
    ) -> None:
        if tbl is None or len(tbl) == 0:
            return
        idx = _deterministic_indices(len(tbl), max_eval_per_split, seed=202)
        modes = [
            ("first_last", [(tbl.firsts[int(i)], tbl.lasts[int(i)]) for i in idx]),
            ("last_only", [(None, tbl.lasts[int(i)]) for i in idx]),
            ("first_only", [(tbl.firsts[int(i)], None) for i in idx]),
        ]
        hr = tbl.has_race[idx]
        hg = tbl.has_gender[idx]
        r_probs_all = tbl.race_probs[idx]
        g_probs_all = tbl.gender_probs[idx]
        w_all = tbl.weights[idx]

        for mode_name, pairs in modes:
            g_log, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)
            if np.any(hr):
                if is_aggregated:
                    # Exact soft-label distribution evaluation across 100% of aggregated pairs
                    rep_soft = metrics.evaluate_soft_labels(
                        r_log[hr] / t_race,
                        r_probs_all[hr],
                        RACE_LABELS,
                        from_logits=True,
                        sample_weights=w_all[hr],
                    )
                    eval_reports[f"{key_prefix}_race_{mode_name}_soft"] = rep_soft
                    md_sections.append(
                        metrics.format_soft_report_markdown(
                            rep_soft, title=f"{label} — US Race Soft ({mode_name})"
                        )
                        + "\n"
                    )
                    # Hard-label metrics strictly on unambiguous single-race pairs (fallback to all on synthetic)
                    pure_r = np.max(r_probs_all[hr], axis=-1) >= 0.999
                    use_r = pure_r if int(np.sum(pure_r)) >= 20 else np.ones(int(np.sum(hr)), dtype=bool)
                    y_r = np.argmax(r_probs_all[hr][use_r], axis=-1)
                    rep_r = metrics.evaluate_hard_labels(
                        r_log[hr][use_r] / t_race,
                        y_r,
                        RACE_LABELS,
                        from_logits=True,
                        sample_weights=w_all[hr][use_r],
                        confidence_thresholds=[0.5, 0.7, 0.85],
                    )
                else:
                    y_r = np.argmax(r_probs_all[hr], axis=-1)
                    rep_r = metrics.evaluate_hard_labels(
                        r_log[hr] / t_race,
                        y_r,
                        RACE_LABELS,
                        from_logits=True,
                        sample_weights=w_all[hr],
                        confidence_thresholds=[0.5, 0.7, 0.85],
                    )
                eval_reports[f"{key_prefix}_race_{mode_name}"] = rep_r
                md_sections.append(
                    metrics.format_hard_report_markdown(
                        rep_r, title=f"{label} — US Race ({mode_name})"
                    )
                    + "\n"
                )
            if mode_name != "last_only" and np.any(hg):
                if is_aggregated:
                    pure_g = np.max(g_probs_all[hg], axis=-1) >= 0.999
                    use_g = pure_g if int(np.sum(pure_g)) >= 20 else np.ones(int(np.sum(hg)), dtype=bool)
                    y_g = np.argmax(g_probs_all[hg][use_g], axis=-1)
                    rep_g = metrics.evaluate_hard_labels(
                        g_log[hg][use_g] / t_gender,
                        y_g,
                        GENDER_LABELS,
                        from_logits=True,
                        confidence_thresholds=[0.5, 0.7, 0.85],
                    )
                else:
                    y_g = np.argmax(g_probs_all[hg], axis=-1)
                    rep_g = metrics.evaluate_hard_labels(
                        g_log[hg] / t_gender,
                        y_g,
                        GENDER_LABELS,
                        from_logits=True,
                        confidence_thresholds=[0.5, 0.7, 0.85],
                    )
                eval_reports[f"{key_prefix}_gender_{mode_name}"] = rep_g
                md_sections.append(
                    metrics.format_hard_report_markdown(
                        rep_g, title=f"{label} — Gender ({mode_name})"
                    )
                    + "\n"
                )

    _eval_joint_split(
        data_bundle.joint_test_unseen,
        "test_unseen",
        "NCSBE Strictly Both-Unseen Holdout",
        is_aggregated=True,
    )
    _eval_joint_split(
        data_bundle.joint_test_realworld,
        "test_realworld",
        "NCSBE Real-World Stratified Individual Voters",
        is_aggregated=False,
    )

    # Census 2020 Held-Out Unseen Surnames (`last_only`, soft KL/TV/R^2)
    c20_lt = data_bundle.census2020_last_test
    if len(c20_lt) > 0:
        pairs = [(None, n) for n in c20_lt.names]
        _, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)
        rep = metrics.evaluate_soft_labels(
            r_log / t_race, c20_lt.probs, RACE_LABELS, from_logits=True, sample_weights=c20_lt.counts
        )
        eval_reports["census2020_last_test_weighted"] = rep
        md_sections.append(
            metrics.format_soft_report_markdown(rep, title="Census 2020 Unseen Surnames (Population-Weighted)") + "\n"
        )

    # Census 2020 Held-Out Unseen First Names (Race + Sex)
    c20_ft = data_bundle.census2020_first_test
    if len(c20_ft) > 0:
        pairs = [(n, None) for n in c20_ft.names]
        _, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)
        rep = metrics.evaluate_soft_labels(
            r_log / t_race, c20_ft.probs, RACE_LABELS, from_logits=True, sample_weights=c20_ft.counts
        )
        eval_reports["census2020_first_race_test_weighted"] = rep
        md_sections.append(
            metrics.format_soft_report_markdown(rep, title="Census 2020 Unseen First Names Race (Weighted)") + "\n"
        )

    c20_st = data_bundle.census2020_sex_test
    if c20_st is not None and len(c20_st) > 0:
        pairs = [(n, None) for n in c20_st.names]
        g_log, _ = predict_logits_batched(model, tokenizer, pairs, device=device)
        rep_soft = metrics.evaluate_soft_labels(
            g_log / t_gender, c20_st.probs, GENDER_LABELS, from_logits=True, sample_weights=c20_st.counts
        )
        eval_reports["census2020_first_sex_test_weighted"] = rep_soft
        md_sections.append(
            metrics.format_soft_report_markdown(rep_soft, title="Census 2020 Unseen First Names Sex (Weighted)") + "\n"
        )

    # External OOD Benchmark 1: Tzioumis (2018) HMDA First Names (Race) — full + strictly unseen (h >= 92)
    tz = data_bundle.ood_tzioumis_race
    if tz is not None and len(tz) > 0:
        pairs = [(n, None) for n in tz.names]
        _, r_log = predict_logits_batched(model, tokenizer, pairs, device=device)
        rep_tz = metrics.evaluate_soft_labels(
            r_log / t_race, tz.probs, RACE_LABELS, from_logits=True, sample_weights=tz.counts
        )
        eval_reports["ood_tzioumis_2018_weighted"] = rep_tz
        md_sections.append(
            metrics.format_soft_report_markdown(rep_tz, title="External OOD Benchmark: Tzioumis (2018) HMDA First Names (All)") + "\n"
        )
        unseen_tz = np.asarray([split_name_single(n) == "test" for n in tz.names], dtype=bool)
        if int(np.sum(unseen_tz)) >= 10:
            rep_tz_u = metrics.evaluate_soft_labels(
                r_log[unseen_tz] / t_race,
                tz.probs[unseen_tz],
                RACE_LABELS,
                from_logits=True,
                sample_weights=tz.counts[unseen_tz],
            )
            eval_reports["ood_tzioumis_2018_unseen_weighted"] = rep_tz_u
            md_sections.append(
                metrics.format_soft_report_markdown(rep_tz_u, title="External OOD Benchmark: Tzioumis (2018) Strictly Unseen Names (h>=92)") + "\n"
            )

    # External OOD Benchmark 2: nomquamgender (Gender) — full top-50k + strictly unseen (h >= 92)
    nqg = data_bundle.ood_nomquamgender_gender
    if nqg is not None and len(nqg) > 0:
        n_q = min(len(nqg), max_eval_per_split)
        order = np.argsort(-nqg.counts)[:n_q]
        pairs = [(nqg.names[int(i)], None) for i in order]
        g_log, _ = predict_logits_batched(model, tokenizer, pairs, device=device)
        rep_nqg = metrics.evaluate_soft_labels(
            g_log / t_gender, nqg.probs[order], GENDER_LABELS, from_logits=True, sample_weights=nqg.counts[order]
        )
        eval_reports["ood_nomquamgender_weighted"] = rep_nqg
        md_sections.append(
            metrics.format_soft_report_markdown(rep_nqg, title="External OOD Benchmark: nomquamgender (Count-Weighted, Top-50k)") + "\n"
        )
        unseen_nqg = np.asarray([split_name_single(nqg.names[int(i)]) == "test" for i in order], dtype=bool)
        if int(np.sum(unseen_nqg)) >= 10:
            rep_nqg_u = metrics.evaluate_soft_labels(
                g_log[unseen_nqg] / t_gender,
                nqg.probs[order][unseen_nqg],
                GENDER_LABELS,
                from_logits=True,
                sample_weights=nqg.counts[order][unseen_nqg],
            )
            eval_reports["ood_nomquamgender_unseen_weighted"] = rep_nqg_u
            md_sections.append(
                metrics.format_soft_report_markdown(rep_nqg_u, title="External OOD Benchmark: nomquamgender Strictly Unseen Names (h>=92)") + "\n"
            )

    md_report = "\n".join(md_sections)
    (artifact_dir / "eval_report.md").write_text(md_report, encoding="utf-8")

    summary = {
        "temperatures": {"gender": t_gender, "race": t_race},
        "calibration": calibrator.to_dict(),
        "eval_reports": eval_reports,
        "markdown_report": md_report,
    }
    metrics_payload = {k: v for k, v in summary.items() if k != "markdown_report"}
    metrics.save_json_report(metrics_payload, str(artifact_dir / "metrics_report.json"))
    metrics.save_json_report(metrics_payload, str(artifact_dir / "eval_metrics.json"))
    return summary


def run_onnx_export_and_verify(
    *,
    train_state: Mapping[str, Any],
    eval_summary: Mapping[str, Any],
    artifact_dir: Path,
    base_name: str = "name2demo",
    ship_variant: str = "fp16_weights",
) -> dict[str, Any]:
    """Export calibrated `NameTransformer` to ONNX opset 17, audit ops, verify L=10/16/24 parity,
    and write `name2demo.onnx`, `model_metadata.json`, and `golden_io.json`."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model: NameTransformer = train_state["ema_model"].to("cpu").eval()
    tokenizer: UnigramTokenizer = train_state["tokenizer"]
    cfg: NameTransformerConfig = train_state["model_cfg"]

    temps = eval_summary.get("temperatures", {"gender": 1.0, "race": 1.0})
    model.set_temperatures(
        gender_temp=float(temps["gender"]),
        race_temp=float(temps["race"]),
    )

    spec = export_onnx.ExportSpec(
        input_names=["input_ids", "segment_ids", "attention_mask"],
        output_names=["gender_probs", "race_probs"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "segment_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "gender_probs": {0: "batch"},
            "race_probs": {0: "batch"},
        },
        opset_version=17,
        simplify=False,
        metadata={
            "name2demo.version": cfg.model_version,
            "name2demo.architecture": "NameTransformer",
            "name2demo.config": cfg.to_dict(),
            "name2demo.gender_labels": list(GENDER_LABELS),
            "name2demo.race_labels": list(RACE_LABELS),
            "name2demo.us_2020_race_priors": list(US_2020_RACE_PRIORS),
            "name2demo.length_buckets": list(LENGTH_BUCKETS),
            "name2demo.temperatures": temps,
        },
    )

    # Sample input for ONNX trace at middle bucket L=16
    sample_b = tokenizer.encode_batch(
        [("john", "smith"), ("maria", "de la cruz"), ("ada", None), (None, "nguyen")],
        seq_len=16,
    )
    sample_inputs = (
        torch.from_numpy(sample_b["input_ids"]),
        torch.from_numpy(sample_b["segment_ids"]),
        torch.from_numpy(sample_b["attention_mask"]),
    )

    # Multi-bucket parity batches covering L=10, L=16, L=24, batch=1, and all 3 input modes!
    test_batches = [
        tokenizer.encode_batch([("john", "smith")], seq_len=10),
        tokenizer.encode_batch(
            [("wei", "li"), ("ada", None), (None, "garcia"), ("andrea", "rossi")],
            seq_len=10,
        ),
        tokenizer.encode_batch(
            [
                ("maria", "de la cruz"),
                ("jean-luc", "o'connor"),
                ("priya", "subramanian"),
                ("deandre", "washington"),
                ("aaliyah", None),
                (None, "takahashi"),
                ("nikita", "petrov"),
            ],
            seq_len=16,
        ),
        tokenizer.encode_batch(
            [
                ("bartholomew-alexander", "montgomery-fitzwilliam"),
                ("guadalupe", "hernandez-ramirez"),
                ("christopher-jonathan", "van der waerden-houghton"),
            ],
            seq_len=24,
        ),
    ]

    variants_res = export_onnx.export_and_verify_variants(
        model,
        sample_inputs,
        test_batches,
        artifact_dir,
        base_name,
        spec,
        variants=("fp32", "fp16_weights"),
        atol_map={"fp32": 1e-5, "fp16_weights": 5e-4},
        outputs_are_probs=True,
    )

    # Verify strict zero-conv pure opset-17 contract AND numerical parity gate on ALL variants!
    for v_name in ("fp32", "fp16_weights"):
        assert "error" not in variants_res[v_name], f"{v_name} export failed: {variants_res[v_name]}"
        audit = variants_res[v_name]["audit"]
        parity = variants_res[v_name]["parity"]
        assert audit["ort_compatible"] is True, f"{v_name} failed ORT audit: {audit}"
        assert audit["tract_friendly"] is True, f"{v_name} failed tract audit: {audit}"
        assert "Conv" not in audit["op_counts"], f"Unexpected Conv op in NameTransformer: {audit}"
        assert parity["all_passed"] is True, f"{v_name} failed ONNX parity gate: {parity}"

    # Promote chosen shipped variant to canonical `name2demo.onnx`
    chosen_src = Path(variants_res[ship_variant]["path"])
    canonical_onnx = artifact_dir / f"{base_name}.onnx"
    shutil.copy2(chosen_src, canonical_onnx)

    # Generate golden_io.json (16 diverse inputs across all 3 modes & all 3 buckets L=10, 16, 24)
    golden_raw: list[tuple[str | None, str | None, str]] = [
        ("John", "Smith", "joint_b10_white_m"),
        ("María", "García", "joint_b10_hispanic_f"),
        ("José", "Nuñez", "joint_b10_hispanic_m"),
        ("Wei", "Chen", "joint_b10_api"),
        ("DeAndre", "Washington", "joint_b16_black_m"),
        ("Aaliyah", "Brooks", "joint_b16_black_f"),
        ("Priya", "Subramanian", "joint_b16_api_f"),
        ("Andrea", "Rossi", "joint_b10_cross_cultural_it"),
        ("Andrea", "Smith", "joint_b10_cross_cultural_us"),
        ("Nikita", "Patel", "joint_b10_cross_cultural_in"),
        ("Nikita", "Petrov", "joint_b10_cross_cultural_ru"),
        ("Dr. María Elena", "De La Cruz Jr.", "joint_b16_compound"),
        ("Jean-Luc", "O'Connor", "joint_b16_punct"),
        ("Ada", None, "first_only_b10"),
        ("Taylor", None, "first_only_unisex_b10"),
        (None, "Nguyen", "last_only_b10"),
        ("Bartholomew-Alexander", "Montgomery-Fitzwilliam", "joint_b24_long"),
    ]

    import onnxruntime as ort  # type: ignore

    ort_sess = ort.InferenceSession(str(canonical_onnx), providers=["CPUExecutionProvider"])
    golden_cases: list[dict[str, Any]] = []

    with torch.no_grad():
        for raw_f, raw_l, tag in golden_raw:
            fn = normalize_name(raw_f)
            ln = normalize_name(raw_l)
            f_ids = tokenizer.encode_field(fn) if fn else [4]
            l_ids = tokenizer.encode_field(ln) if ln else [4]
            bucket = tokenizer.select_length_bucket(len(f_ids), len(l_ids))
            enc = tokenizer.encode_batch([(fn, ln)], seq_len=bucket, already_normalized=True)

            pt_g, pt_r = model(
                torch.from_numpy(enc["input_ids"]),
                torch.from_numpy(enc["segment_ids"]),
                torch.from_numpy(enc["attention_mask"]),
            )
            ort_g, ort_r = ort_sess.run(
                ["gender_probs", "race_probs"],
                {
                    "input_ids": enc["input_ids"],
                    "segment_ids": enc["segment_ids"],
                    "attention_mask": enc["attention_mask"],
                },
            )
            golden_cases.append(
                {
                    "tag": tag,
                    "raw_first": raw_f,
                    "raw_last": raw_l,
                    "first_norm": fn,
                    "last_norm": ln,
                    "bucket_len": bucket,
                    "input_ids": enc["input_ids"][0].tolist(),
                    "segment_ids": enc["segment_ids"][0].tolist(),
                    "attention_mask": enc["attention_mask"][0].tolist(),
                    "pytorch_fp32": {
                        "gender_probs": [round(float(x), 7) for x in pt_g[0].tolist()],
                        "race_probs": [round(float(x), 7) for x in pt_r[0].tolist()],
                    },
                    "onnx_shipped": {
                        "gender_probs": [round(float(x), 7) for x in ort_g[0].tolist()],
                        "race_probs": [round(float(x), 7) for x in ort_r[0].tolist()],
                    },
                }
            )

    golden_io_path = artifact_dir / "golden_io.json"
    golden_io_path.write_text(
        json.dumps(
            {
                "model_version": cfg.model_version,
                "shipped_variant": ship_variant,
                "onnx_file": canonical_onnx.name,
                "onnx_sha256": hashlib.sha256(canonical_onnx.read_bytes()).hexdigest(),
                "input_names": spec.input_names,
                "output_names": spec.output_names,
                "gender_labels": list(GENDER_LABELS),
                "race_labels": list(RACE_LABELS),
                "cases": golden_cases,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    model_meta = {
        "model_version": cfg.model_version,
        "architecture": "NameTransformer",
        "config": cfg.to_dict(),
        "param_info": train_state["param_info"],
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "shipped_variant": ship_variant,
        "shipped_onnx_bytes": canonical_onnx.stat().st_size,
        "shipped_onnx_mb": round(canonical_onnx.stat().st_size / (1024 * 1024), 4),
        "shipped_onnx_sha256": hashlib.sha256(canonical_onnx.read_bytes()).hexdigest(),
        "temperatures": temps,
        "input_contract": {
            "input_ids": {"dtype": "int64", "shape": ["batch", "seq_len"]},
            "segment_ids": {"dtype": "int64", "shape": ["batch", "seq_len"]},
            "attention_mask": {"dtype": "float32", "shape": ["batch", "seq_len"]},
            "length_buckets": list(LENGTH_BUCKETS),
            "max_seq_len": MAX_SEQ_LEN,
        },
        "output_contract": {
            "gender_probs": {"dtype": "float32", "shape": ["batch", 2], "labels": list(GENDER_LABELS)},
            "race_probs": {"dtype": "float32", "shape": ["batch", 5], "labels": list(RACE_LABELS)},
        },
        "variants": variants_res,
    }
    meta_path = artifact_dir / "model_metadata.json"
    meta_path.write_text(
        json.dumps(metrics.to_json_serializable(model_meta), indent=2) + "\n",
        encoding="utf-8",
    )
    return model_meta


def pack_artifact_bundle(artifact_dir: Path, zip_name: str = "name2demo_artifacts.zip") -> Path:
    bundle_path = artifact_dir / zip_name
    files = sorted(
        p for p in artifact_dir.rglob("*")
        if p.is_file() and p.name != zip_name and not p.name.endswith("_fp32.onnx")
    )
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files:
            zf.write(fp, arcname=str(fp.relative_to(artifact_dir)))
    return bundle_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train, calibrate, evaluate, and export NameTransformer (name2demo-v1)."
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/content/name2demo"))
    parser.add_argument("--run-name", default="", help="Optional subdir for checkpoints & artifacts (reuses shared data/)")
    parser.add_argument("--preset", default="v1", choices=["v1", "small"])
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--total-steps", type=int, default=24_000)
    parser.add_argument("--epochs", type=int, default=None, help="Alias scaling total_steps (~2000 steps/epoch)")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.04)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--race-count-power", type=float, default=0.65)
    parser.add_argument("--gender-count-power", type=float, default=0.55)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-ncsbe", action="store_true")
    parser.add_argument("--ncsbe-max-rows", type=int, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast local CPU smoke test verifying training, calibration, and ONNX export.",
    )
    parser.add_argument(
        "--smoke-output-dir",
        type=Path,
        default=Path("/tmp/name2demo_smoke"),
        help="Where to write smoke-test ONNX, tokenizer, and golden JSON outputs.",
    )
    args = parser.parse_args(argv)

    if args.smoke_test:
        device = torch.device("cpu")
        amp_dtype = torch.float32
        smoke_work = args.smoke_output_dir / ".smoke_work"
        if smoke_work.exists():
            shutil.rmtree(smoke_work)
        ckpt_dir = smoke_work / "checkpoints"
        art_dir = smoke_work / "artifacts"

        print("[smoke] Building synthetic smoke DataBundle...", flush=True)
        bundle = data_mod.build_synthetic_smoke_bundle(seed=args.seed)

        # If real Census 2020 xlsx files are cached in /tmp/name2demo_parser_check, train
        # the smoke tokenizer on real US names with the requested vocab size.
        c20_tmp = Path("/tmp/name2demo_parser_check")
        if (c20_tmp / "c20_first_race.xlsx").is_file() and (c20_tmp / "c20_last_race.xlsx").is_file():
            print(f"[smoke] Training {args.vocab_size}-vocab Unigram tokenizer on cached real Census 2020 names...", flush=True)
            t_fr = data_mod.parse_census_2020_race_xlsx(c20_tmp / "c20_first_race.xlsx", field_kind="first", source_name="c20_fr")
            t_lr = data_mod.parse_census_2020_race_xlsx(c20_tmp / "c20_last_race.xlsx", field_kind="last", source_name="c20_lr")
            weighted = [(n, float(c)) for n, c in zip(t_fr.names, t_fr.counts)] + [
                (n, float(c)) for n, c in zip(t_lr.names, t_lr.counts)
            ]
            tok = UnigramTokenizer.train(weighted, vocab_size=args.vocab_size)
        else:
            tok = train_domain_tokenizer(bundle, vocab_size=min(args.vocab_size, 512))

        smoke_cfg = {
            "preset": args.preset,
            "vocab_size": tok.vocab_size,
            "total_steps": 30,
            "batch_size": 64,
            "learning_rate": 3e-3,
            "warmup_steps": 5,
            "eval_every": 15,
            "log_every": 10,
            "val_max_eval": 300,
            "use_amp": False,
            "resume": False,
            "seed": args.seed,
        }
        train_state = run_training(
            data_bundle=bundle,
            ckpt_dir=ckpt_dir,
            artifact_dir=art_dir,
            config=smoke_cfg,
            device=device,
            amp_dtype=amp_dtype,
            tokenizer=tok,
        )
        eval_summary = run_calibration_and_eval(
            train_state=train_state,
            data_bundle=bundle,
            artifact_dir=art_dir,
            device=device,
            max_eval_per_split=300,
        )
        export_meta = run_onnx_export_and_verify(
            train_state=train_state,
            eval_summary=eval_summary,
            artifact_dir=art_dir,
            base_name="name2demo",
            ship_variant="fp16_weights",
        )

        out_dir = args.smoke_output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(art_dir / "name2demo.onnx", out_dir / "name2demo.onnx")
        shutil.copy2(art_dir / "tokenizer.json", out_dir / "tokenizer.json")
        shutil.copy2(art_dir / "golden_io.json", out_dir / "golden_io.json")
        write_tokenizer_golden(tok, out_dir / "tokenizer_golden.json")
        shutil.rmtree(smoke_work, ignore_errors=True)

        print(
            json.dumps(
                {
                    "smoke_status": "PASS",
                    "preset": args.preset,
                    "params": export_meta["param_info"],
                    "vocab_size": tok.vocab_size,
                    "fp32_mb": export_meta["variants"]["fp32"]["parity"]["file_size_mb"],
                    "fp16_mb": export_meta["variants"]["fp16_weights"]["parity"]["file_size_mb"],
                    "fp32_max_diff": {
                        k: v["max_abs_diff"]
                        for k, v in export_meta["variants"]["fp32"]["parity"]["outputs"].items()
                    },
                    "fp16_max_diff": {
                        k: v["max_abs_diff"]
                        for k, v in export_meta["variants"]["fp16_weights"]["parity"]["outputs"].items()
                    },
                    "ops_fp16": sorted(export_meta["variants"]["fp16_weights"]["audit"]["op_counts"].keys()),
                    "artifacts": [
                        str(out_dir / "name2demo.onnx"),
                        str(out_dir / "tokenizer.json"),
                        str(out_dir / "tokenizer_golden.json"),
                        str(out_dir / "golden_io.json"),
                    ],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    # --- Full Production Training Run (Colab GPU / Local GPU) ---
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    if has_cuda:
        cap_major, _ = torch.cuda.get_device_capability(0)
        amp_dtype = torch.bfloat16 if (cap_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(
            f"[train] CUDA GPU: {torch.cuda.get_device_name(0)} | AMP dtype: {amp_dtype}",
            flush=True,
        )
    else:
        amp_dtype = torch.float32
        print("[train] WARNING: Running on CPU!", flush=True)

    total_steps = args.total_steps
    if args.epochs is not None:
        total_steps = max(1000, int(args.epochs) * 2000)

    work_dir = args.work_dir
    data_dir = work_dir / "data"
    run_root = (work_dir / args.run_name) if args.run_name else work_dir
    ckpt_dir = run_root / "checkpoints"
    art_dir = run_root / "artifacts"

    cfg: dict[str, Any] = {
        "preset": args.preset,
        "vocab_size": args.vocab_size,
        "total_steps": total_steps,
        "batch_size": args.batch_size,
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "muon_lr": args.muon_lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "race_count_power": args.race_count_power,
        "gender_count_power": args.gender_count_power,
        "ema_decay": args.ema_decay,
        "use_amp": has_cuda,
        "resume": not args.no_resume,
        "seed": args.seed,
    }
    if args.dropout is not None:
        cfg["dropout"] = args.dropout

    bundle = data_mod.prepare_datasets(
        data_dir,
        config=cfg,
        include_ncsbe=not args.no_ncsbe,
        ncsbe_max_rows=args.ncsbe_max_rows,
    )
    print("[train] Dataset summary:", json.dumps(bundle.summary(), indent=2), flush=True)

    train_state = run_training(
        data_bundle=bundle,
        ckpt_dir=ckpt_dir,
        artifact_dir=art_dir,
        config=cfg,
        device=device,
        amp_dtype=amp_dtype,
    )
    eval_summary = run_calibration_and_eval(
        train_state=train_state,
        data_bundle=bundle,
        artifact_dir=art_dir,
        device=device,
    )
    export_meta = run_onnx_export_and_verify(
        train_state=train_state,
        eval_summary=eval_summary,
        artifact_dir=art_dir,
        base_name="name2demo",
        ship_variant="fp16_weights",
    )
    write_tokenizer_golden(train_state["tokenizer"], art_dir / "tokenizer_golden.json")
    bundle_zip = pack_artifact_bundle(art_dir)
    print(f"[train] DONE! Artifact bundle ready: {bundle_zip} ({bundle_zip.stat().st_size/(1024*1024):.3f} MB)", flush=True)
    print(eval_summary["markdown_report"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
