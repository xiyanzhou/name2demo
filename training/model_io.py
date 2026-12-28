"""Compact binary model format (`N2DCML01`, zlib-compressed) and quantized inference engine.

Single source of truth for the Rust <-> Python inference contract.
Little-endian serialization with float64 score accumulation.

Binary layout (uncompressed payload inside `.bin.zlib`):
================================================================================
Header (64 bytes):
  [0..8]   magic: b"N2DCML01"
  [8..12]  version: u32 = 3
  [12..16] dense_name_dim: u32 = 80
  [16..20] meta_race_dim: u32 = 72
  [20..24] meta_gender_dim: u32 = 32
  [24..28] flags: u32 = 0
  [28..48] pi_model: [f32; 5] = [0.5784, 0.1205, 0.1873, 0.0613, 0.0525]
  [48..60] kappas: [f32; 3] = [kappa_race_first, kappa_race_last, kappa_gender_first]
  [60..64] reserved: u32 = 0

Section 1: Quantized Empirical Bayes Lexicons (3 sorted Struct-of-Arrays tables):
  1a. RaceFirstLexicon:   n: u32, keys: [u64; n], probs_q: [u8; n*5], log_cnt_q: [u8; n]
  1b. RaceLastLexicon:    n: u32, keys: [u64; n], probs_q: [u8; n*5], log_cnt_q: [u8; n]
  1c. GenderFirstLexicon: n: u32, keys: [u64; n], p_female_q: [u16; n], log_cnt_q: [u8; n]

Section 2: Stage-1 Morphological Sparse+Dense Linear Models (3 models):
  2a. MorphRaceFirst (C=5):   num_buckets: u32, temp: f32, scale: [f32; 5], bias: [f32; 5],
                              w_dense: [f32; 80*5], w_sparse_q: [i8; num_buckets*5]
  2b. MorphRaceLast (C=5):    same layout
  2c. MorphGenderFirst (C=1): num_buckets: u32, temp: f32, scale: f32, bias: f32,
                              w_dense: [f32; 80], w_sparse_q: [i16; num_buckets]

Section 3: Stage-2 Residual GBDT Meta-Models (2 ensembles: race C=5, gender C=1):
  Each ensemble:
    num_classes: u32, num_rounds: u32
    For each tree (outer=round, inner=class):
      num_nodes: u16, feature: [i16; m], threshold: [f32; m],
      left: [u16; m], right: [u16; m], value: [f32; m]

Section 4: Mode-Specific Post-Hoc Calibration Parameters:
  race_temps: [f32; 3]        # [first_last, last_only, first_only]
  race_biases: [f32; 3 * 5]   # row-major [mode][class]
  gender_temps: [f32; 2]      # [first_last, first_only]
  gender_biases: [f32; 2]     # [first_last, first_only]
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
    extract_dense_name_features,
    extract_sparse_name_features,
    hash64,
    pinyin_grammar_score,
)
from training.solvers import CompactGBDT, FlatTree, SparseDenseLinearModel

MAGIC = b"N2DCML01"
FORMAT_VERSION = 3
META_RACE_DIM = 72
META_GENDER_DIM = 32
PI_MODEL_DEFAULT: tuple[float, ...] = (0.5784, 0.1205, 0.1873, 0.0613, 0.0525)


@dataclass
class RaceLexicon:
    keys: np.ndarray  # uint64 (N,)
    probs_q: np.ndarray  # uint8 (N, 5)
    log_cnt_q: np.ndarray  # uint8 (N,)

    def lookup(self, key: int) -> tuple[list[float], float] | None:
        n = len(self.keys)
        if n == 0:
            return None
        idx = int(np.searchsorted(self.keys, key))
        if idx < n and int(self.keys[idx]) == key:
            q = self.probs_q[idx]
            p = [max(float(q[r]) / 255.0, 1e-4) for r in range(5)]
            s = sum(p)
            return [v / s for v in p], math.expm1(float(self.log_cnt_q[idx]) / 16.0)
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
        q_p = np.clip(np.rint(np.asarray(p_row, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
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


def build_meta_race_features(
    first_norm: str,
    last_norm: str,
    p_f: Sequence[float],
    p_l: Sequence[float],
    p_morph_f: Sequence[float],
    p_morph_l: Sequence[float],
    lex_hit_f: float,
    log_cnt_f: float,
    lex_hit_l: float,
    log_cnt_l: float,
    pi_model: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Construct 72-dim race meta-features and 5-dim Bayes base margin."""
    has_f = 1.0 if first_norm else 0.0
    has_l = 1.0 if last_norm else 0.0
    lp_f = [math.log(max(p_f[r], 1e-6)) for r in range(5)]
    lp_l = [math.log(max(p_l[r], 1e-6)) for r in range(5)]
    log_pi = [math.log(pi_model[r]) for r in range(5)]

    if has_f > 0.5 and has_l > 0.5:
        base = [lp_f[r] + lp_l[r] - log_pi[r] for r in range(5)]
    elif has_l > 0.5:
        base = lp_l
    elif has_f > 0.5:
        base = lp_f
    else:
        base = log_pi

    nb_prob = _softmax5(base)
    x: list[float] = [has_f, has_l]
    x.extend(p_f)
    x.extend(p_l)
    x.extend(nb_prob)
    x.extend(p_morph_f)
    x.extend(p_morph_l)
    x.extend([
        lex_hit_f,
        log_cnt_f / 12.0,
        lex_hit_l,
        log_cnt_l / 12.0,
        _entropy(p_f),
        _entropy(p_l),
        max(p_f),
        max(p_l),
        _js_div(p_f, p_l),
        sum(abs(p_f[r] - p_l[r]) for r in range(5)),
        sum(p_f[r] * p_l[r] for r in range(5)),
    ])
    for i in range(5):
        pfi = p_f[i]
        for j in range(5):
            x.append(pfi * p_l[j])
    x.extend([
        min(len(first_norm) / 12.0, 2.0),
        min(len(last_norm) / 12.0, 2.0),
        1.0 if (" " in last_norm) else 0.0,
        1.0 if ("-" in last_norm) else 0.0,
        1.0 if ("'" in first_norm) else 0.0,
        1.0 if ("'" in last_norm) else 0.0,
        max(nb_prob),
        pinyin_grammar_score(first_norm) if first_norm else 0.0,
        pinyin_grammar_score(last_norm) if last_norm else 0.0,
    ])
    assert len(x) == META_RACE_DIM
    return x, base


def build_meta_gender_features(
    first_norm: str,
    last_norm: str,
    logit_g_base: float,
    logit_morph_g: float,
    lex_hit_g: float,
    log_cnt_g: float,
    p_l: Sequence[float],
    p_f: Sequence[float],
) -> list[float]:
    """Construct 32-dim gender meta-features."""
    has_l = 1.0 if last_norm else 0.0
    last_ch = first_norm[-1] if first_norm else ""
    x: list[float] = [
        logit_g_base,
        abs(logit_g_base),
        logit_morph_g,
        lex_hit_g,
        log_cnt_g / 12.0,
        has_l,
    ]
    x.extend(p_l)
    x.extend(p_f)
    x.extend([
        min(len(first_norm) / 12.0, 2.0),
        min(len(last_norm) / 12.0, 2.0),
        1.0 if last_ch == "a" else 0.0,
        1.0 if last_ch == "e" else 0.0,
        1.0 if last_ch == "i" else 0.0,
        1.0 if last_ch == "o" else 0.0,
        1.0 if last_ch == "u" else 0.0,
        1.0 if last_ch == "y" else 0.0,
        1.0 if last_ch == "n" else 0.0,
        1.0 if last_ch == "l" else 0.0,
        1.0 if last_ch == "r" else 0.0,
        1.0 if last_ch == "t" else 0.0,
        1.0 if last_ch == "h" else 0.0,
        1.0 if last_ch == "s" else 0.0,
        1.0 if ("-" in first_norm) else 0.0,
        1.0 if ("'" in first_norm) else 0.0,
    ])
    assert len(x) == META_GENDER_DIM
    return x


@dataclass
class NameModel:
    pi_model: tuple[float, ...]
    kappa_rf: float
    kappa_rl: float
    kappa_gf: float
    lex_rf: RaceLexicon
    lex_rl: RaceLexicon
    lex_gf: GenderLexicon
    morph_rf: QuantizedMorphRace
    morph_rl: QuantizedMorphRace
    morph_gf: QuantizedMorphGender
    gbdt_race: CompactGBDT
    gbdt_gender: CompactGBDT
    race_temps: list[float]  # [first_last, last_only, first_only]
    race_biases: list[list[float]]  # [3][5]
    gender_temps: list[float]  # [first_last, first_only]
    gender_biases: list[float]  # [first_last, first_only]

    def predict_one(self, first_norm: str, last_norm: str) -> tuple[list[float], list[float]]:
        """Scalar forward pass matching the Rust runtime."""
        has_f = bool(first_norm)
        has_l = bool(last_norm)
        if not has_f and not has_l:
            return [0.5, 0.5], list(self.pi_model)

        if has_f:
            fh = hash64(first_norm.encode("ascii"))
            dense_f = extract_dense_name_features(first_norm)
            sp_rf = extract_sparse_name_features(first_norm, self.morph_rf.num_buckets)
            p_morph_f = self.morph_rf.predict_probs_from_feats(sp_rf, dense_f)
            hit_rf = self.lex_rf.lookup(fh)
            if hit_rf is not None:
                p_lex, cnt = hit_rf
                alpha = cnt / (cnt + self.kappa_rf)
                p_f = [alpha * p_lex[r] + (1.0 - alpha) * p_morph_f[r] for r in range(5)]
                lex_hit_f, log_cnt_f = 1.0, math.log1p(cnt)
            else:
                p_f, lex_hit_f, log_cnt_f = p_morph_f, 0.0, 0.0

            sp_gf = (
                sp_rf
                if self.morph_gf.num_buckets == self.morph_rf.num_buckets
                else extract_sparse_name_features(first_norm, self.morph_gf.num_buckets)
            )
            logit_morph_g = self.morph_gf.predict_logit_from_feats(sp_gf, dense_f)
            p_morph_g = _sigmoid(logit_morph_g)
            hit_gf = self.lex_gf.lookup(fh)
            if hit_gf is not None:
                pf_lex, cnt_g = hit_gf
                alpha_g = cnt_g / (cnt_g + self.kappa_gf)
                p_g = alpha_g * pf_lex + (1.0 - alpha_g) * p_morph_g
                lex_hit_g, log_cnt_g = 1.0, math.log1p(cnt_g)
            else:
                p_g, lex_hit_g, log_cnt_g = p_morph_g, 0.0, 0.0
            logit_g_base = _logit(p_g)
        else:
            p_f = list(self.pi_model)
            p_morph_f = list(self.pi_model)
            lex_hit_f = log_cnt_f = logit_morph_g = logit_g_base = lex_hit_g = log_cnt_g = 0.0

        if has_l:
            lh = hash64(last_norm.encode("ascii"))
            dense_l = extract_dense_name_features(last_norm)
            sp_rl = extract_sparse_name_features(last_norm, self.morph_rl.num_buckets)
            p_morph_l = self.morph_rl.predict_probs_from_feats(sp_rl, dense_l)
            hit_rl = self.lex_rl.lookup(lh)
            if hit_rl is not None:
                p_lex, cnt = hit_rl
                alpha = cnt / (cnt + self.kappa_rl)
                p_l = [alpha * p_lex[r] + (1.0 - alpha) * p_morph_l[r] for r in range(5)]
                lex_hit_l, log_cnt_l = 1.0, math.log1p(cnt)
            else:
                p_l, lex_hit_l, log_cnt_l = p_morph_l, 0.0, 0.0
        else:
            p_l = list(self.pi_model)
            p_morph_l = list(self.pi_model)
            lex_hit_l = log_cnt_l = 0.0

        x_race, base_race = build_meta_race_features(
            first_norm, last_norm, p_f, p_l, p_morph_f, p_morph_l,
            lex_hit_f, log_cnt_f, lex_hit_l, log_cnt_l, self.pi_model,
        )
        delta_race = self.gbdt_race.predict_delta_one(np.asarray(x_race, dtype=np.float32))
        mode_r = 0 if (has_f and has_l) else (1 if has_l else 2)
        t_r = float(self.race_temps[mode_r])
        b_r = self.race_biases[mode_r]
        race_probs = _softmax5([(base_race[c] + float(delta_race[c])) / t_r + float(b_r[c]) for c in range(5)])

        if not has_f:
            gender_probs = [0.5, 0.5]
        else:
            x_gen = build_meta_gender_features(
                first_norm, last_norm, logit_g_base, logit_morph_g, lex_hit_g, log_cnt_g, p_l, p_f,
            )
            delta_g = float(self.gbdt_gender.predict_delta_one(np.asarray(x_gen, dtype=np.float32)))
            mode_g = 0 if has_l else 1
            pf = _sigmoid((logit_g_base + delta_g) / float(self.gender_temps[mode_g]) + float(self.gender_biases[mode_g]))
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
            buf.extend(np.ascontiguousarray(lex.keys, dtype="<u8").tobytes())
            buf.extend(np.ascontiguousarray(lex.probs_q, dtype="u1").tobytes())
            buf.extend(np.ascontiguousarray(lex.log_cnt_q, dtype="u1").tobytes())

        buf.extend(struct.pack("<I", len(self.lex_gf.keys)))
        buf.extend(np.ascontiguousarray(self.lex_gf.keys, dtype="<u8").tobytes())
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

        for gbdt in (self.gbdt_race, self.gbdt_gender):
            buf.extend(struct.pack("<II", gbdt.num_classes, len(gbdt.trees)))
            for rnd in gbdt.trees:
                for tree in rnd:
                    buf.extend(struct.pack("<H", len(tree.feature)))
                    buf.extend(np.ascontiguousarray(tree.feature, dtype="<i2").tobytes())
                    buf.extend(np.ascontiguousarray(tree.threshold, dtype="<f4").tobytes())
                    buf.extend(np.ascontiguousarray(tree.left, dtype="<u2").tobytes())
                    buf.extend(np.ascontiguousarray(tree.right, dtype="<u2").tobytes())
                    buf.extend(np.ascontiguousarray(tree.value, dtype="<f4").tobytes())

        buf.extend(struct.pack("<3f", *[float(v) for v in self.race_temps]))
        for m in range(3):
            buf.extend(struct.pack("<5f", *[float(v) for v in self.race_biases[m]]))
        buf.extend(struct.pack("<2f", *[float(v) for v in self.gender_temps]))
        buf.extend(struct.pack("<2f", *[float(v) for v in self.gender_biases]))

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
                keys=np.frombuffer(read_bytes(n * 8), dtype="<u8").copy(),
                probs_q=np.frombuffer(read_bytes(n * 5), dtype="u1").reshape(n, 5).copy(),
                log_cnt_q=np.frombuffer(read_bytes(n), dtype="u1").copy(),
            )

        lex_rf = read_race_lex()
        lex_rl = read_race_lex()
        (n_g,) = read_fmt("<I")
        lex_gf = GenderLexicon(
            keys=np.frombuffer(read_bytes(n_g * 8), dtype="<u8").copy(),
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

        gbdt_race = read_gbdt()
        gbdt_gender = read_gbdt()
        race_temps = list(read_fmt("<3f"))
        race_biases = [list(read_fmt("<5f")) for _ in range(3)]
        gender_temps = list(read_fmt("<2f"))
        gender_biases = list(read_fmt("<2f"))
        assert pos == len(raw), f"Trailing bytes: {len(raw) - pos}"

        return cls(
            pi_model=pi_model,
            kappa_rf=float(kappa_rf),
            kappa_rl=float(kappa_rl),
            kappa_gf=float(kappa_gf),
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

    def save(self, path: Path | str) -> int:
        p = Path(path)
        data = self.to_bytes()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return len(data)

    @classmethod
    def load(cls, path: Path | str) -> "NameModel":
        return cls.from_bytes(Path(path).read_bytes())
