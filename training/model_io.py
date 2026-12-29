"""Compact binary model format (`N2DCML01`, zlib-compressed) and quantized inference engine.

Single source of truth for the Rust <-> Python inference contract.
Little-endian serialization with float64 score accumulation.

Binary layout (uncompressed payload inside `.bin.zlib`):
================================================================================
Header (64 bytes):
  [0..8]   magic: b"N2DCML01"
  [8..12]  version: u32 = 1
  [12..16] dense_name_dim: u32 = 80
  [16..20] meta_race_dim: u32 = 112
  [20..24] meta_gender_dim: u32 = 56
  [24..28] flags: u32 = 0
  [28..48] pi_model: [f32; 5] = [0.5784, 0.1205, 0.1873, 0.0613, 0.0525]
  [48..60] kappas: [f32; 3] = [kappa_race_first, kappa_race_last, kappa_gender_first]
  [60..64] reserved: u32 = 0

Section 1: Quantized Empirical Bayes Lexicons (3 sorted Struct-of-Arrays tables):
  Keys are lossless sorted-delta + byte-transposed (`[u8; n*8]`).
  Race probs use `sqrt(p)` u8 quantization to preserve tail likelihood-ratio precision.
  1a. RaceFirstLexicon:   n: u32, keys_dt: [u8; n*8], probs_sqrt_q: [u8; n*5], log_cnt_q: [u8; n]
  1b. RaceLastLexicon:    n: u32, keys_dt: [u8; n*8], probs_sqrt_q: [u8; n*5], log_cnt_q: [u8; n]
  1c. GenderFirstLexicon: n: u32, keys_dt: [u8; n*8], p_female_q: [u16; n], log_cnt_q: [u8; n]

Section 2a: Stage-1 Discriminative Sparse+Dense Linear Models (3 models):
  2a-1. MorphRaceFirst (C=5):   num_buckets: u32, temp: f32, scale: [f32; 5], bias: [f32; 5],
                                w_dense: [f32; 80*5], w_sparse_q: [i8; num_buckets*5]
  2a-2. MorphRaceLast (C=5):    same layout
  2a-3. MorphGenderFirst (C=1): num_buckets: u32, temp: f32, scale: f32, bias: f32,
                                w_dense: [f32; 80], w_sparse_q: [i16; num_buckets]

Section 2b: Stage-1 Generative Witten-Bell Character N-gram LMs (3 models):
  lm_mix: [f32; 3]  # log-linear mix weight of generative LM into Stage-1 OOV prior [rf, rl, gf]
  For each of LmRaceFirst (C=5), LmRaceLast (C=5), LmGenderFirst (C=2):
    num_classes: u32, temp: f32, max_neg_logp: f32,
    unigram_logp: [f32; 29*C],
    n_ngrams: u32, ng_keys_dt: [u8; n_ngrams*4], ng_nlogp_q: [u8; n_ngrams*C],
    n_ctx: u32, ctx_keys_dt: [u8; n_ctx*4], ctx_bo_q: [u8; n_ctx*C]

Section 3: Stage-2 Mode-Decoupled Residual GBDT Meta-Models (5 ensembles):
  3a. gbdt_race_fl (C=5)
  3b. gbdt_race_last (C=5)
  3c. gbdt_race_first (C=5)
  3d. gbdt_gender_fl (C=1)
  3e. gbdt_gender_first (C=1)
  Each ensemble:
    num_classes: u32, num_rounds: u32
    For each tree (outer=round, inner=class):
      num_nodes: u16, feature: [i16; m], threshold: [f32; m],
      left: [u16; m], right: [u16; m], value: [f32; m]

Section 4: Regime-Aware Post-Hoc Calibration Parameters:
  race_temps: [f32; 7]        # [fl_both_iv, fl_one_oov, fl_both_oov, last_iv, last_oov, first_iv, first_oov]
  race_biases: [f32; 7 * 5]   # row-major [regime][class]
  gender_temps: [f32; 4]      # [fl_iv, fl_oov, first_iv, first_oov]
  gender_biases: [f32; 4]     # [fl_iv, fl_oov, first_iv, first_oov]
================================================================================
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from training.features import (
    DENSE_NAME_DIM,
    LM_ALPHABET_SIZE,
    extract_dense_name_features,
    extract_sparse_name_features,
    hash64,
    japanese_mora_score,
    pinyin_grammar_score,
)
from training.solvers import (
    CompactGBDT,
    FlatTree,
    QuantizedCharNgramLM,
    SparseDenseLinearModel,
)

MAGIC = b"N2DCML01"
FORMAT_VERSION = 1
META_RACE_DIM = 112
META_GENDER_DIM = 56
RACE_REGIMES = 7
GENDER_REGIMES = 4
PI_MODEL_DEFAULT: tuple[float, ...] = (0.5784, 0.1205, 0.1873, 0.0613, 0.0525)
_LN5 = math.log(5.0)
_LN2 = math.log(2.0)


def _encode_sorted_u64_dt(keys: np.ndarray) -> bytes:
    n = len(keys)
    if n == 0:
        return b""
    k = np.ascontiguousarray(keys, dtype="<u8")
    diffs = np.empty_like(k)
    diffs[0] = k[0]
    if n > 1:
        diffs[1:] = k[1:] - k[:-1]
    return np.ascontiguousarray(diffs.view(np.uint8).reshape(n, 8).T).tobytes()


def _decode_sorted_u64_dt(buf: memoryview, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(8, n)
    diffs = np.ascontiguousarray(arr.T).view("<u8").reshape(n)
    return np.cumsum(diffs, dtype=np.uint64)


def _encode_sorted_u32_dt(keys: np.ndarray) -> bytes:
    n = len(keys)
    if n == 0:
        return b""
    k = np.ascontiguousarray(keys, dtype="<u4")
    diffs = np.empty_like(k)
    diffs[0] = k[0]
    if n > 1:
        diffs[1:] = k[1:] - k[:-1]
    return np.ascontiguousarray(diffs.view(np.uint8).reshape(n, 4).T).tobytes()


def _decode_sorted_u32_dt(buf: memoryview, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.uint32)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(4, n)
    diffs = np.ascontiguousarray(arr.T).view("<u4").reshape(n)
    return np.cumsum(diffs, dtype=np.uint32)


def _softmax5(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))


def _logit(p: float) -> float:
    pc = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _entropy(probs: Sequence[float]) -> float:
    return -sum(p * math.log(p) for p in probs if p > 1e-12)


def _bin_entropy(p: float) -> float:
    pc = min(max(p, 1e-9), 1.0 - 1e-9)
    return -(pc * math.log(pc) + (1.0 - pc) * math.log(1.0 - pc))


def _top1_margin(probs: Sequence[float]) -> tuple[float, float]:
    m1 = -1.0
    m2 = -1.0
    for p in probs:
        if p >= m1:
            m2 = m1
            m1 = p
        elif p > m2:
            m2 = p
    return m1, max(m1 - m2, 0.0)


def _js_div(p: Sequence[float], q: Sequence[float]) -> float:
    js = 0.0
    for pi, qi in zip(p, q):
        mi = 0.5 * (pi + qi)
        if mi > 1e-12:
            if pi > 1e-12:
                js += 0.5 * pi * math.log(pi / mi)
            if qi > 1e-12:
                js += 0.5 * qi * math.log(qi / mi)
    return js


def blend_oov_race(p_morph: Sequence[float], p_lm: Sequence[float], w_lm: float) -> list[float]:
    if w_lm <= 0.0:
        return list(p_morph)
    if w_lm >= 1.0:
        return list(p_lm)
    w_m = 1.0 - w_lm
    logits = [
        w_m * math.log(max(float(p_morph[r]), 1e-7)) + w_lm * math.log(max(float(p_lm[r]), 1e-7))
        for r in range(5)
    ]
    return _softmax5(logits)


def blend_oov_gender(logit_morph: float, logit_lm: float, w_lm: float) -> float:
    return (1.0 - w_lm) * float(logit_morph) + w_lm * float(logit_lm)


def _strip_seps(s: str) -> str:
    return s.replace(" ", "").replace("-", "").replace("'", "")


def _split_subtokens(s: str) -> list[str]:
    return [p for p in s.replace("-", " ").replace("'", " ").split() if len(p) >= 2]


@dataclass
class RaceLexicon:
    keys: np.ndarray  # uint64 (N,)
    probs_q: np.ndarray  # uint8 (N, 5) — sqrt(p) * 255
    log_cnt_q: np.ndarray  # uint8 (N,)

    def lookup(self, key: int) -> tuple[list[float], float] | None:
        n = len(self.keys)
        if n == 0:
            return None
        idx = int(np.searchsorted(self.keys, key))
        if idx < n and int(self.keys[idx]) == key:
            q = self.probs_q[idx]
            p = [max((float(q[r]) / 255.0) ** 2, 1e-5) for r in range(5)]
            s = sum(p)
            return [v / s for v in p], math.expm1(float(self.log_cnt_q[idx]) / 16.0)
        return None

    def lookup_compositional(
        self,
        name: str,
        kappa: float,
        pi_model: Sequence[float],
    ) -> tuple[list[float], float, float] | None:
        """3-tier general structural lookup: exact (3) -> concat (2) -> sub-token Bayes (1)."""
        if not name:
            return None
        hit = self.lookup(hash64(name.encode("ascii")))
        if hit is not None:
            return hit[0], hit[1], 3.0

        if " " in name or "-" in name or "'" in name:
            cat = _strip_seps(name)
            if cat and cat != name:
                hit_cat = self.lookup(hash64(cat.encode("ascii")))
                if hit_cat is not None:
                    return hit_cat[0], hit_cat[1] * 0.85, 2.0

            parts = _split_subtokens(name)
            if len(parts) >= 2:
                p_comb = [0.0] * 5
                w_sum = 0.0
                cnt_sum = 0.0
                n_hits = 0
                for tok in parts:
                    thit = self.lookup(hash64(tok.encode("ascii")))
                    if thit is None:
                        continue
                    tp, tc = thit
                    a = tc / (tc + kappa)
                    q = [a * tp[r] + (1.0 - a) * float(pi_model[r]) for r in range(5)]
                    info = max(0.15, 1.0 - _entropy(q) / _LN5) * math.log1p(tc)
                    for r in range(5):
                        p_comb[r] += info * q[r]
                    w_sum += info
                    cnt_sum += tc
                    n_hits += 1
                if n_hits > 0 and w_sum > 0.0:
                    inv = 1.0 / w_sum
                    p_norm = [v * inv for v in p_comb]
                    s = sum(p_norm)
                    return [v / s for v in p_norm], (cnt_sum / n_hits) * 0.50, 1.0
        return None


@dataclass
class GenderLexicon:
    keys: np.ndarray  # uint64 (N,)
    p_female_q: np.ndarray  # uint16 (N,)
    log_cnt_q: np.ndarray  # uint8 (N,)

    def lookup(self, key: int) -> tuple[float, float] | None:
        n = len(self.keys)
        if n == 0:
            return None
        idx = int(np.searchsorted(self.keys, key))
        if idx < n and int(self.keys[idx]) == key:
            return float(self.p_female_q[idx]) / 65535.0, math.expm1(float(self.log_cnt_q[idx]) / 16.0)
        return None

    def lookup_compositional(
        self,
        name: str,
        kappa: float,
    ) -> tuple[float, float, float] | None:
        """3-tier general structural lookup: exact (3) -> concat (2) -> sub-token info-logit (1)."""
        if not name:
            return None
        hit = self.lookup(hash64(name.encode("ascii")))
        if hit is not None:
            return hit[0], hit[1], 3.0

        if " " in name or "-" in name or "'" in name:
            cat = _strip_seps(name)
            if cat and cat != name:
                hit_cat = self.lookup(hash64(cat.encode("ascii")))
                if hit_cat is not None:
                    return hit_cat[0], hit_cat[1] * 0.85, 2.0

            parts = _split_subtokens(name)
            if len(parts) >= 2:
                z_sum = 0.0
                w_sum = 0.0
                cnt_sum = 0.0
                n_hits = 0
                for idx_p, tok in enumerate(parts):
                    thit = self.lookup(hash64(tok.encode("ascii")))
                    if thit is None:
                        continue
                    tpf, tc = thit
                    a = tc / (tc + kappa)
                    q = a * tpf + (1.0 - a) * 0.5
                    pos_w = 1.0 if idx_p == 0 else 0.55
                    info = pos_w * max(0.10, 1.0 - _bin_entropy(q) / _LN2) * math.log1p(tc)
                    z_sum += info * _logit(q)
                    w_sum += info
                    cnt_sum += tc
                    n_hits += 1
                if n_hits > 0 and w_sum > 0.0:
                    return _sigmoid(z_sum / w_sum), (cnt_sum / n_hits) * 0.50, 1.0
        return None


@dataclass
class QuantizedMorphRace:
    num_buckets: int
    temp: float
    w_sparse_scale: np.ndarray  # float32 (5,)
    bias: np.ndarray  # float32 (5,)
    w_dense: np.ndarray  # float32 (80, 5)
    w_sparse_q: np.ndarray  # int8 (num_buckets, 5)

    def predict_probs_from_feats(self, sparse: dict[int, float], dense: Sequence[float]) -> list[float]:
        logits = [float(self.bias[c]) for c in range(5)]
        wd = self.w_dense
        for d_i, dv in enumerate(dense):
            if dv != 0.0:
                row = wd[d_i]
                for c in range(5):
                    logits[c] += dv * float(row[c])
        wsq = self.w_sparse_q
        scales = [float(self.w_sparse_scale[c]) for c in range(5)]
        for b, sv in sparse.items():
            row_q = wsq[b]
            for c in range(5):
                logits[c] += sv * (float(row_q[c]) * scales[c])
        inv_t = 1.0 / float(self.temp)
        return _softmax5([z * inv_t for z in logits])


@dataclass
class QuantizedMorphGender:
    num_buckets: int
    temp: float
    w_sparse_scale: float
    bias: float
    w_dense: np.ndarray  # float32 (80,)
    w_sparse_q: np.ndarray  # int16 (num_buckets,)

    def predict_logit_from_feats(self, sparse: dict[int, float], dense: Sequence[float]) -> float:
        z = float(self.bias)
        wd = self.w_dense
        for d_i, dv in enumerate(dense):
            if dv != 0.0:
                z += dv * float(wd[d_i])
        wsq = self.w_sparse_q
        sc = float(self.w_sparse_scale)
        for b, sv in sparse.items():
            z += sv * (float(wsq[b]) * sc)
        return z / float(self.temp)


def build_race_lexicon(names: Sequence[str], probs: np.ndarray, counts: np.ndarray) -> RaceLexicon:
    entries: list[tuple[int, np.ndarray, int]] = []
    seen: set[int] = set()
    for name, p_row, cnt in zip(names, probs, counts):
        if not name or cnt <= 0.0:
            continue
        h = hash64(name.encode("ascii"))
        if h in seen:
            raise ValueError(f"64-bit hash collision for {name!r}")
        seen.add(h)
        p_cl = np.clip(np.asarray(p_row, dtype=np.float64), 0.0, 1.0)
        q_p = np.clip(np.rint(np.sqrt(p_cl) * 255.0), 0, 255).astype(np.uint8)
        q_c = int(np.clip(round(math.log1p(float(cnt)) * 16.0), 0, 255))
        entries.append((h, q_p, q_c))
    entries.sort(key=lambda x: x[0])
    n = len(entries)
    return RaceLexicon(
        keys=np.array([e[0] for e in entries], dtype=np.uint64),
        probs_q=np.stack([e[1] for e in entries], axis=0) if n > 0 else np.zeros((0, 5), dtype=np.uint8),
        log_cnt_q=np.array([e[2] for e in entries], dtype=np.uint8),
    )


def build_gender_lexicon(names: Sequence[str], p_female: np.ndarray, counts: np.ndarray) -> GenderLexicon:
    entries: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    for name, pf, cnt in zip(names, p_female, counts):
        if not name or cnt <= 0.0:
            continue
        h = hash64(name.encode("ascii"))
        if h in seen:
            raise ValueError(f"64-bit hash collision for {name!r}")
        seen.add(h)
        q_pf = int(np.clip(round(float(pf) * 65535.0), 0, 65535))
        q_c = int(np.clip(round(math.log1p(float(cnt)) * 16.0), 0, 255))
        entries.append((h, q_pf, q_c))
    entries.sort(key=lambda x: x[0])
    return GenderLexicon(
        keys=np.array([e[0] for e in entries], dtype=np.uint64),
        p_female_q=np.array([e[1] for e in entries], dtype=np.uint16),
        log_cnt_q=np.array([e[2] for e in entries], dtype=np.uint8),
    )


def quantize_morph_race(model: SparseDenseLinearModel, temp: float = 1.0) -> QuantizedMorphRace:
    ws = model.w_sparse.astype(np.float64)
    scales = np.zeros(5, dtype=np.float32)
    w_q = np.zeros_like(model.w_sparse, dtype=np.int8)
    for c in range(5):
        mx = max(float(np.percentile(np.abs(ws[:, c]), 99.95)), 1e-4)
        scales[c] = np.float32(mx / 127.0)
        w_q[:, c] = np.clip(np.rint(ws[:, c] / float(scales[c])), -127, 127).astype(np.int8)
    return QuantizedMorphRace(
        num_buckets=model.num_buckets,
        temp=float(np.float32(temp)),
        w_sparse_scale=scales,
        bias=model.bias.astype(np.float32),
        w_dense=model.w_dense.astype(np.float32),
        w_sparse_q=w_q,
    )


def quantize_morph_gender(model: SparseDenseLinearModel, temp: float = 1.0) -> QuantizedMorphGender:
    ws = model.w_sparse[:, 0].astype(np.float64)
    mx = float(np.max(np.abs(ws)))
    sc = float(np.float32(mx / 32767.0 if mx > 0.0 else 1.0))
    w_q = np.clip(np.rint(ws / sc), -32767, 32767).astype(np.int16)
    return QuantizedMorphGender(
        num_buckets=model.num_buckets,
        temp=float(np.float32(temp)),
        w_sparse_scale=sc,
        bias=float(np.float32(model.bias[0])),
        w_dense=model.w_dense[:, 0].astype(np.float32),
        w_sparse_q=w_q,
    )


def race_regime_index(has_f: bool, has_l: bool, lex_hit_f: float, lex_hit_l: float) -> int:
    if has_f and has_l:
        hf = lex_hit_f > 0.5
        hl = lex_hit_l > 0.5
        if hf and hl:
            return 0
        if hf or hl:
            return 1
        return 2
    if has_l:
        return 3 if lex_hit_l > 0.5 else 4
    return 5 if lex_hit_f > 0.5 else 6


def gender_regime_index(has_l: bool, lex_hit_g: float) -> int:
    hg = lex_hit_g > 0.5
    if has_l:
        return 0 if hg else 1
    return 2 if hg else 3


def build_meta_race_features(
    first_norm: str,
    last_norm: str,
    p_f: Sequence[float],
    p_l: Sequence[float],
    p_morph_f: Sequence[float],
    p_morph_l: Sequence[float],
    p_lm_f: Sequence[float],
    p_lm_l: Sequence[float],
    p_oov_f: Sequence[float],
    p_oov_l: Sequence[float],
    ll_norm_f: float,
    ll_norm_l: float,
    lex_hit_f: float,
    log_cnt_f: float,
    match_type_f: float,
    lex_hit_l: float,
    log_cnt_l: float,
    match_type_l: float,
    pi_model: Sequence[float],
    *,
    pinyin_f: float | None = None,
    pinyin_l: float | None = None,
    mora_f: float | None = None,
    mora_l: float | None = None,
) -> tuple[list[float], list[float]]:
    """Construct 112-dim general race meta-features and 5-dim Bayes base margin."""
    has_f = 1.0 if first_norm else 0.0
    has_l = 1.0 if last_norm else 0.0
    lp_f = [math.log(max(float(p_f[r]), 1e-6)) for r in range(5)]
    lp_l = [math.log(max(float(p_l[r]), 1e-6)) for r in range(5)]
    log_pi = [math.log(float(pi_model[r])) for r in range(5)]
    llr_f = [lp_f[r] - log_pi[r] for r in range(5)]
    llr_l = [lp_l[r] - log_pi[r] for r in range(5)]

    if has_f > 0.5 and has_l > 0.5:
        base = [lp_f[r] + lp_l[r] - log_pi[r] for r in range(5)]
    elif has_l > 0.5:
        base = lp_l
    elif has_f > 0.5:
        base = lp_f
    else:
        base = log_pi

    nb_prob = _softmax5(base)
    max_pf, marg_pf = _top1_margin(p_f)
    max_pl, marg_pl = _top1_margin(p_l)
    max_nb, marg_nb = _top1_margin(nb_prob)

    nt_f = len([t for t in first_norm.replace("-", " ").split() if t]) if first_norm else 0
    nt_l = len([t for t in last_norm.replace("-", " ").split() if t]) if last_norm else 0

    pf_py = pinyin_grammar_score(first_norm) if (pinyin_f is None and first_norm) else float(pinyin_f or 0.0)
    pl_py = pinyin_grammar_score(last_norm) if (pinyin_l is None and last_norm) else float(pinyin_l or 0.0)
    pf_mo = japanese_mora_score(first_norm) if (mora_f is None and first_norm) else float(mora_f or 0.0)
    pl_mo = japanese_mora_score(last_norm) if (mora_l is None and last_norm) else float(mora_l or 0.0)

    x: list[float] = [has_f, has_l]
    x.extend(p_f)
    x.extend(p_l)
    x.extend(nb_prob)
    x.extend(p_morph_f)
    x.extend(p_morph_l)
    x.extend(p_lm_f)
    x.extend(p_lm_l)
    x.extend(llr_f)
    x.extend(llr_l)
    x.extend([
        lex_hit_f,
        log_cnt_f / 12.0,
        match_type_f / 3.0,
        lex_hit_l,
        log_cnt_l / 12.0,
        match_type_l / 3.0,
        ll_norm_f,
        ll_norm_l,
        _entropy(p_f),
        _entropy(p_l),
        _entropy(nb_prob),
        _entropy(p_morph_f),
        _entropy(p_morph_l),
        _entropy(p_lm_f),
        _entropy(p_lm_l),
        max_pf,
        marg_pf,
        max_pl,
        marg_pl,
        max_nb,
        marg_nb,
        _js_div(p_f, p_l),
        sum(abs(p_f[r] - p_l[r]) for r in range(5)),
        sum(p_f[r] * p_l[r] for r in range(5)),
        _js_div(p_morph_f, p_lm_f),
        _js_div(p_morph_l, p_lm_l),
        _js_div(p_f, p_oov_f),
        _js_div(p_l, p_oov_l),
    ])
    for i in range(5):
        pfi = float(p_f[i])
        for j in range(5):
            x.append(pfi * float(p_l[j]))
    x.extend([
        min(len(first_norm) / 12.0, 2.0),
        min(len(last_norm) / 12.0, 2.0),
        min(nt_f / 3.0, 2.0),
        min(nt_l / 3.0, 2.0),
        1.0 if (" " in last_norm) else 0.0,
        1.0 if ("-" in last_norm) else 0.0,
        1.0 if ("'" in first_norm) else 0.0,
        1.0 if ("'" in last_norm) else 0.0,
        pf_py,
        pl_py,
        pf_mo,
        pl_mo,
    ])
    assert len(x) == META_RACE_DIM, f"META_RACE_DIM mismatch: {len(x)} != {META_RACE_DIM}"
    return x, base


def build_meta_gender_features(
    first_norm: str,
    last_norm: str,
    logit_g_base: float,
    logit_morph_g: float,
    logit_lm_g: float,
    ll_norm_g: float,
    lex_hit_g: float,
    log_cnt_g: float,
    match_type_g: float,
    p_l: Sequence[float],
    p_f: Sequence[float],
    p_morph_l: Sequence[float],
    lex_hit_l: float,
    log_cnt_l: float,
    pi_model: Sequence[float],
    *,
    dense_f: Sequence[float] | None = None,
    pinyin_l: float | None = None,
) -> list[float]:
    """Construct 56-dim general gender meta-features."""
    has_l = 1.0 if last_norm else 0.0
    last_ch = first_norm[-1] if first_norm else ""
    log_pi = [math.log(float(pi_model[r])) for r in range(5)]
    llr_l = [math.log(max(float(p_l[r]), 1e-6)) - log_pi[r] for r in range(5)]

    df = extract_dense_name_features(first_norm) if dense_f is None else dense_f
    vowel_ratio_f = float(df[5])
    syllables_f = float(df[11])
    pinyin_f = float(df[65])
    mora_f = float(df[66])
    cv_alt_f = float(df[67])
    pl_py = pinyin_grammar_score(last_norm) if (pinyin_l is None and last_norm) else float(pinyin_l or 0.0)

    x: list[float] = [
        logit_g_base,
        abs(logit_g_base),
        logit_morph_g,
        logit_lm_g,
        logit_g_base - logit_morph_g,
        logit_morph_g - logit_lm_g,
        lex_hit_g,
        log_cnt_g / 12.0,
        match_type_g / 3.0,
        ll_norm_g,
        has_l,
    ]
    x.extend(p_l)
    x.extend(p_f)
    x.extend(llr_l)
    x.extend(p_morph_l)
    x.extend([
        _entropy(p_f),
        _entropy(p_l),
        _js_div(p_f, p_l),
        log_cnt_l / 12.0,
        lex_hit_l,
        min(len(first_norm) / 12.0, 2.0),
        min(len(last_norm) / 12.0, 2.0),
        vowel_ratio_f,
        cv_alt_f,
        syllables_f,
        pinyin_f,
        mora_f,
        pl_py,
    ])
    for ec in "aeiuyonlrs":
        x.append(1.0 if last_ch == ec else 0.0)
    x.extend([
        1.0 if ("-" in first_norm) else 0.0,
        1.0 if (" " in first_norm or "'" in first_norm) else 0.0,
    ])
    assert len(x) == META_GENDER_DIM, f"META_GENDER_DIM mismatch: {len(x)} != {META_GENDER_DIM}"
    return x


@dataclass
class NameModel:
    pi_model: tuple[float, ...]
    kappa_rf: float
    kappa_rl: float
    kappa_gf: float
    lm_mix: tuple[float, float, float]  # (w_lm_rf, w_lm_rl, w_lm_gf)
    lex_rf: RaceLexicon
    lex_rl: RaceLexicon
    lex_gf: GenderLexicon
    morph_rf: QuantizedMorphRace
    morph_rl: QuantizedMorphRace
    morph_gf: QuantizedMorphGender
    lm_rf: QuantizedCharNgramLM
    lm_rl: QuantizedCharNgramLM
    lm_gf: QuantizedCharNgramLM
    gbdt_race_fl: CompactGBDT
    gbdt_race_last: CompactGBDT
    gbdt_race_first: CompactGBDT
    gbdt_gender_fl: CompactGBDT
    gbdt_gender_first: CompactGBDT
    race_temps: list[float]  # [7]
    race_biases: list[list[float]]  # [7][5]
    gender_temps: list[float]  # [4]
    gender_biases: list[float]  # [4]

    def predict_one(self, first_norm: str, last_norm: str) -> tuple[list[float], list[float]]:
        """Scalar forward pass matching the Rust runtime bit-for-bit."""
        has_f = bool(first_norm)
        has_l = bool(last_norm)
        if not has_f and not has_l:
            return [0.5, 0.5], list(self.pi_model)

        log_pi = [math.log(v) for v in self.pi_model]
        w_lm_rf, w_lm_rl, w_lm_gf = self.lm_mix

        if has_f:
            dense_f = extract_dense_name_features(first_norm)
            sp_rf = extract_sparse_name_features(first_norm, self.morph_rf.num_buckets)
            p_morph_f = self.morph_rf.predict_probs_from_feats(sp_rf, dense_f)
            p_lm_f, ll_norm_f = self.lm_rf.predict_race_probs_one(first_norm, log_pi)
            p_oov_f = blend_oov_race(p_morph_f, p_lm_f, w_lm_rf)

            hit_rf = self.lex_rf.lookup_compositional(first_norm, self.kappa_rf, self.pi_model)
            if hit_rf is not None:
                p_lex, cnt, mt_f = hit_rf
                alpha = cnt / (cnt + self.kappa_rf)
                p_f = [alpha * p_lex[r] + (1.0 - alpha) * p_oov_f[r] for r in range(5)]
                lex_hit_f, log_cnt_f = 1.0, math.log1p(cnt)
            else:
                p_f, lex_hit_f, log_cnt_f, mt_f = p_oov_f, 0.0, 0.0, 0.0

            sp_gf = (
                sp_rf
                if self.morph_gf.num_buckets == self.morph_rf.num_buckets
                else extract_sparse_name_features(first_norm, self.morph_gf.num_buckets)
            )
            logit_morph_g = self.morph_gf.predict_logit_from_feats(sp_gf, dense_f)
            logit_lm_g, ll_norm_g = self.lm_gf.predict_gender_logit_one(first_norm)
            logit_oov_g = blend_oov_gender(logit_morph_g, logit_lm_g, w_lm_gf)
            p_oov_g = _sigmoid(logit_oov_g)

            hit_gf = self.lex_gf.lookup_compositional(first_norm, self.kappa_gf)
            if hit_gf is not None:
                pf_lex, cnt_g, mt_g = hit_gf
                alpha_g = cnt_g / (cnt_g + self.kappa_gf)
                p_g = alpha_g * pf_lex + (1.0 - alpha_g) * p_oov_g
                lex_hit_g, log_cnt_g = 1.0, math.log1p(cnt_g)
            else:
                p_g, lex_hit_g, log_cnt_g, mt_g = p_oov_g, 0.0, 0.0, 0.0
            logit_g_base = _logit(p_g)
            pinyin_f, mora_f = float(dense_f[65]), float(dense_f[66])
        else:
            dense_f = None
            p_f = list(self.pi_model)
            p_morph_f = list(self.pi_model)
            p_lm_f = list(self.pi_model)
            p_oov_f = list(self.pi_model)
            ll_norm_f = lex_hit_f = log_cnt_f = mt_f = 0.0
            logit_morph_g = logit_lm_g = ll_norm_g = logit_g_base = lex_hit_g = log_cnt_g = mt_g = 0.0
            pinyin_f = mora_f = 0.0

        if has_l:
            dense_l = extract_dense_name_features(last_norm)
            sp_rl = extract_sparse_name_features(last_norm, self.morph_rl.num_buckets)
            p_morph_l = self.morph_rl.predict_probs_from_feats(sp_rl, dense_l)
            p_lm_l, ll_norm_l = self.lm_rl.predict_race_probs_one(last_norm, log_pi)
            p_oov_l = blend_oov_race(p_morph_l, p_lm_l, w_lm_rl)

            hit_rl = self.lex_rl.lookup_compositional(last_norm, self.kappa_rl, self.pi_model)
            if hit_rl is not None:
                p_lex, cnt, mt_l = hit_rl
                alpha = cnt / (cnt + self.kappa_rl)
                p_l = [alpha * p_lex[r] + (1.0 - alpha) * p_oov_l[r] for r in range(5)]
                lex_hit_l, log_cnt_l = 1.0, math.log1p(cnt)
            else:
                p_l, lex_hit_l, log_cnt_l, mt_l = p_oov_l, 0.0, 0.0, 0.0
            pinyin_l, mora_l = float(dense_l[65]), float(dense_l[66])
        else:
            p_l = list(self.pi_model)
            p_morph_l = list(self.pi_model)
            p_lm_l = list(self.pi_model)
            p_oov_l = list(self.pi_model)
            ll_norm_l = lex_hit_l = log_cnt_l = mt_l = 0.0
            pinyin_l = mora_l = 0.0

        x_race, base_race = build_meta_race_features(
            first_norm, last_norm, p_f, p_l, p_morph_f, p_morph_l,
            p_lm_f, p_lm_l, p_oov_f, p_oov_l, ll_norm_f, ll_norm_l,
            lex_hit_f, log_cnt_f, mt_f, lex_hit_l, log_cnt_l, mt_l, self.pi_model,
            pinyin_f=pinyin_f, pinyin_l=pinyin_l, mora_f=mora_f, mora_l=mora_l,
        )
        gbdt_r = self.gbdt_race_fl if (has_f and has_l) else (self.gbdt_race_last if has_l else self.gbdt_race_first)
        delta_race = gbdt_r.predict_delta_one(np.asarray(x_race, dtype=np.float32))
        reg_r = race_regime_index(has_f, has_l, lex_hit_f, lex_hit_l)
        t_r = float(self.race_temps[reg_r])
        b_r = self.race_biases[reg_r]
        race_probs = _softmax5([(base_race[c] + float(delta_race[c])) / t_r + float(b_r[c]) for c in range(5)])

        if not has_f:
            gender_probs = [0.5, 0.5]
        else:
            x_gen = build_meta_gender_features(
                first_norm, last_norm, logit_g_base, logit_morph_g, logit_lm_g, ll_norm_g,
                lex_hit_g, log_cnt_g, mt_g, p_l, p_f, p_morph_l, lex_hit_l, log_cnt_l, self.pi_model,
                dense_f=dense_f, pinyin_l=pinyin_l,
            )
            gbdt_g = self.gbdt_gender_fl if has_l else self.gbdt_gender_first
            delta_g = float(gbdt_g.predict_delta_one(np.asarray(x_gen, dtype=np.float32)))
            reg_g = gender_regime_index(has_l, lex_hit_g)
            pf = _sigmoid((logit_g_base + delta_g) / float(self.gender_temps[reg_g]) + float(self.gender_biases[reg_g]))
            gender_probs = [pf, 1.0 - pf]

        return gender_probs, race_probs

    def to_bytes(self, *, compress_level: int = 9) -> bytes:
        buf = bytearray()
        buf.extend(MAGIC)
        buf.extend(struct.pack("<IIIII", FORMAT_VERSION, DENSE_NAME_DIM, META_RACE_DIM, META_GENDER_DIM, 0))
        buf.extend(struct.pack("<5f", *[float(v) for v in self.pi_model]))
        buf.extend(struct.pack("<3f", float(self.kappa_rf), float(self.kappa_rl), float(self.kappa_gf)))
        buf.extend(struct.pack("<I", 0))
        assert len(buf) == 64

        for lex in (self.lex_rf, self.lex_rl):
            buf.extend(struct.pack("<I", len(lex.keys)))
            buf.extend(_encode_sorted_u64_dt(lex.keys))
            buf.extend(np.ascontiguousarray(lex.probs_q, dtype="u1").tobytes())
            buf.extend(np.ascontiguousarray(lex.log_cnt_q, dtype="u1").tobytes())

        buf.extend(struct.pack("<I", len(self.lex_gf.keys)))
        buf.extend(_encode_sorted_u64_dt(self.lex_gf.keys))
        buf.extend(np.ascontiguousarray(self.lex_gf.p_female_q, dtype="<u2").tobytes())
        buf.extend(np.ascontiguousarray(self.lex_gf.log_cnt_q, dtype="u1").tobytes())

        for mr in (self.morph_rf, self.morph_rl):
            buf.extend(struct.pack("<If", mr.num_buckets, float(mr.temp)))
            buf.extend(np.ascontiguousarray(mr.w_sparse_scale, dtype="<f4").tobytes())
            buf.extend(np.ascontiguousarray(mr.bias, dtype="<f4").tobytes())
            buf.extend(np.ascontiguousarray(mr.w_dense, dtype="<f4").tobytes())
            buf.extend(np.ascontiguousarray(mr.w_sparse_q, dtype="i1").tobytes())

        mg = self.morph_gf
        buf.extend(struct.pack("<Ifff", mg.num_buckets, float(mg.temp), float(mg.w_sparse_scale), float(mg.bias)))
        buf.extend(np.ascontiguousarray(mg.w_dense, dtype="<f4").tobytes())
        buf.extend(np.ascontiguousarray(mg.w_sparse_q, dtype="<i2").tobytes())

        # Section 2b: Generative Witten-Bell Character N-gram LMs
        buf.extend(struct.pack("<3f", *[float(v) for v in self.lm_mix]))
        for lm in (self.lm_rf, self.lm_rl, self.lm_gf):
            buf.extend(struct.pack("<Iff", lm.num_classes, float(lm.temp), float(lm.max_neg_logp)))
            buf.extend(np.ascontiguousarray(lm.unigram_logp, dtype="<f4").tobytes())
            buf.extend(struct.pack("<I", len(lm.ngram_keys)))
            buf.extend(_encode_sorted_u32_dt(lm.ngram_keys))
            buf.extend(np.ascontiguousarray(lm.ngram_nlogp_q, dtype="u1").tobytes())
            buf.extend(struct.pack("<I", len(lm.ctx_keys)))
            buf.extend(_encode_sorted_u32_dt(lm.ctx_keys))
            buf.extend(np.ascontiguousarray(lm.ctx_bo_q, dtype="u1").tobytes())

        # Section 3: 5 Mode-Decoupled GBDT Ensembles
        for gbdt in (
            self.gbdt_race_fl,
            self.gbdt_race_last,
            self.gbdt_race_first,
            self.gbdt_gender_fl,
            self.gbdt_gender_first,
        ):
            buf.extend(struct.pack("<II", gbdt.num_classes, len(gbdt.trees)))
            for rnd in gbdt.trees:
                for tree in rnd:
                    buf.extend(struct.pack("<H", len(tree.feature)))
                    buf.extend(np.ascontiguousarray(tree.feature, dtype="<i2").tobytes())
                    buf.extend(np.ascontiguousarray(tree.threshold, dtype="<f4").tobytes())
                    buf.extend(np.ascontiguousarray(tree.left, dtype="<u2").tobytes())
                    buf.extend(np.ascontiguousarray(tree.right, dtype="<u2").tobytes())
                    buf.extend(np.ascontiguousarray(tree.value, dtype="<f4").tobytes())

        # Section 4: Regime-Aware Calibration
        buf.extend(struct.pack(f"<{RACE_REGIMES}f", *[float(v) for v in self.race_temps]))
        for m in range(RACE_REGIMES):
            buf.extend(struct.pack("<5f", *[float(v) for v in self.race_biases[m]]))
        buf.extend(struct.pack(f"<{GENDER_REGIMES}f", *[float(v) for v in self.gender_temps]))
        buf.extend(struct.pack(f"<{GENDER_REGIMES}f", *[float(v) for v in self.gender_biases]))

        return zlib.compress(bytes(buf), level=compress_level)

    @classmethod
    def from_bytes(cls, compressed: bytes) -> "NameModel":
        raw = zlib.decompress(compressed)
        mv = memoryview(raw)
        pos = 0

        def read_bytes(n: int) -> memoryview:
            nonlocal pos
            out = mv[pos : pos + n]
            pos += n
            return out

        def read_fmt(fmt: str) -> tuple:
            return struct.unpack(fmt, read_bytes(struct.calcsize(fmt)))

        magic = bytes(read_bytes(8))
        if magic != MAGIC:
            raise ValueError(f"Invalid magic {magic!r}")
        ver, d_dim, mr_dim, mg_dim, _flags = read_fmt("<IIIII")
        if ver != FORMAT_VERSION or d_dim != DENSE_NAME_DIM or mr_dim != META_RACE_DIM or mg_dim != META_GENDER_DIM:
            raise ValueError(f"Incompatible header: ver={ver}, dims={(d_dim, mr_dim, mg_dim)}")
        pi_model = tuple(float(v) for v in read_fmt("<5f"))
        kappa_rf, kappa_rl, kappa_gf = read_fmt("<3f")
        read_fmt("<I")
        assert pos == 64

        def read_race_lex() -> RaceLexicon:
            (n,) = read_fmt("<I")
            return RaceLexicon(
                keys=_decode_sorted_u64_dt(read_bytes(n * 8), n),
                probs_q=np.frombuffer(read_bytes(n * 5), dtype="u1").reshape(n, 5).copy(),
                log_cnt_q=np.frombuffer(read_bytes(n), dtype="u1").copy(),
            )

        lex_rf = read_race_lex()
        lex_rl = read_race_lex()
        (n_g,) = read_fmt("<I")
        lex_gf = GenderLexicon(
            keys=_decode_sorted_u64_dt(read_bytes(n_g * 8), n_g),
            p_female_q=np.frombuffer(read_bytes(n_g * 2), dtype="<u2").copy(),
            log_cnt_q=np.frombuffer(read_bytes(n_g), dtype="u1").copy(),
        )

        def read_morph_race() -> QuantizedMorphRace:
            nb, temp = read_fmt("<If")
            return QuantizedMorphRace(
                nb,
                float(temp),
                np.frombuffer(read_bytes(20), dtype="<f4").copy(),
                np.frombuffer(read_bytes(20), dtype="<f4").copy(),
                np.frombuffer(read_bytes(d_dim * 20), dtype="<f4").reshape(d_dim, 5).copy(),
                np.frombuffer(read_bytes(nb * 5), dtype="i1").reshape(nb, 5).copy(),
            )

        morph_rf = read_morph_race()
        morph_rl = read_morph_race()
        nb_g, t_g, sc_g, b_g = read_fmt("<Ifff")
        morph_gf = QuantizedMorphGender(
            nb_g,
            float(t_g),
            float(sc_g),
            float(b_g),
            np.frombuffer(read_bytes(d_dim * 4), dtype="<f4").copy(),
            np.frombuffer(read_bytes(nb_g * 2), dtype="<i2").copy(),
        )

        lm_mix = tuple(float(v) for v in read_fmt("<3f"))

        def read_lm() -> QuantizedCharNgramLM:
            nc, temp, max_nlp = read_fmt("<Iff")
            uni = np.frombuffer(read_bytes(LM_ALPHABET_SIZE * nc * 4), dtype="<f4").reshape(LM_ALPHABET_SIZE, nc).copy()
            (n_ng,) = read_fmt("<I")
            ng_keys = _decode_sorted_u32_dt(read_bytes(n_ng * 4), n_ng)
            ng_q = np.frombuffer(read_bytes(n_ng * nc), dtype="u1").reshape(n_ng, nc).copy()
            (n_cx,) = read_fmt("<I")
            cx_keys = _decode_sorted_u32_dt(read_bytes(n_cx * 4), n_cx)
            cx_q = np.frombuffer(read_bytes(n_cx * nc), dtype="u1").reshape(n_cx, nc).copy()
            return QuantizedCharNgramLM(
                num_classes=nc,
                temp=float(temp),
                max_neg_logp=float(max_nlp),
                unigram_logp=uni,
                ngram_keys=ng_keys,
                ngram_nlogp_q=ng_q,
                ctx_keys=cx_keys,
                ctx_bo_q=cx_q,
            )

        lm_rf = read_lm()
        lm_rl = read_lm()
        lm_gf = read_lm()

        def read_gbdt() -> CompactGBDT:
            nc, nr = read_fmt("<II")
            trees: list[list[FlatTree]] = []
            for _ in range(nr):
                rnd: list[FlatTree] = []
                for _ in range(nc):
                    (m,) = read_fmt("<H")
                    rnd.append(
                        FlatTree(
                            np.frombuffer(read_bytes(m * 2), dtype="<i2").copy(),
                            np.frombuffer(read_bytes(m * 4), dtype="<f4").copy(),
                            np.frombuffer(read_bytes(m * 2), dtype="<u2").copy(),
                            np.frombuffer(read_bytes(m * 2), dtype="<u2").copy(),
                            np.frombuffer(read_bytes(m * 4), dtype="<f4").copy(),
                        )
                    )
                trees.append(rnd)
            return CompactGBDT(num_classes=nc, learning_rate=1.0, trees=trees)

        gbdt_race_fl = read_gbdt()
        gbdt_race_last = read_gbdt()
        gbdt_race_first = read_gbdt()
        gbdt_gender_fl = read_gbdt()
        gbdt_gender_first = read_gbdt()

        race_temps = list(read_fmt(f"<{RACE_REGIMES}f"))
        race_biases = [list(read_fmt("<5f")) for _ in range(RACE_REGIMES)]
        gender_temps = list(read_fmt(f"<{GENDER_REGIMES}f"))
        gender_biases = list(read_fmt(f"<{GENDER_REGIMES}f"))
        assert pos == len(raw), f"Trailing bytes: {len(raw) - pos}"

        return cls(
            pi_model=pi_model,
            kappa_rf=float(kappa_rf),
            kappa_rl=float(kappa_rl),
            kappa_gf=float(kappa_gf),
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

    def save(self, path: Path | str) -> int:
        p = Path(path)
        data = self.to_bytes()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return len(data)

    @classmethod
    def load(cls, path: Path | str) -> "NameModel":
        return cls.from_bytes(Path(path).read_bytes())
