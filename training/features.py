"""Deterministic phonological, structural, and character n-gram feature extractor.

Mirrors `src/features.rs` bit-for-bit:
- 64-bit FNV-1a + SplitMix64 hashing (`hash64`, `hash_bucket_sign`).
- 80 dense general structural, orthographic, and phonological features.
- Multi-scale L2-normalized (`norm = 2.5`) sparse signed-hashed features including
  character n-grams, anchored positional n-grams, phonetic forms, CV skeletons,
  and consonant-frame skeletons.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

_U64_MASK = 0xFFFFFFFFFFFFFFFF
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3

_VOWELS = frozenset("aeiou")
_SONORANTS = frozenset("lrmnyw")
_FRICATIVES = frozenset("szfvhx")
_END_CHARS = "aeiuynszrlhdtkmgvwxo"

_PINYIN_ONSETS = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "r", "z", "c", "s", "y", "w", "",
)
_PINYIN_RIMES = frozenset({
    "a", "o", "e", "i", "u", "v", "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "ong",
    "ia", "ie", "iao", "iu", "ian", "in", "iang", "ing", "iong",
    "ua", "uo", "uai", "ui", "uan", "un", "uang", "ue", "er",
})

_ASPIRATES = ("bh", "dh", "gh", "jh", "kh", "chh", "ph", "th")
_SIBILANTS = ("cz", "sz", "rz", "dz", "szcz", "sh", "zh", "ch")
_OBSTRUENT_CLUSTERS = ("sch", "tz", "ck", "pf", "ff")
_LIQUID_GEM_CLUSTERS = ("ll", "rr", "qu", "gu", "gn", "gl", "cc", "tt", "zz")
_PRENASAL_CLUSTERS = ("gb", "kp", "nw", "nk", "mb", "nd", "ng", "kw", "gw")

_JAP_FORBIDDEN = ("je", "ti", "tu", "si", "hu", "wu", "yi", "ye", "ng", "th", "ph", "wh", "qu")

DENSE_NAME_DIM = 80
LM_ALPHABET_SIZE = 29  # 0=BOS('^'), 1..26='a'..'z', 27=sep, 28=EOS('$')


def fnv1a_64(data: bytes) -> int:
    h = _FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * _FNV_PRIME) & _U64_MASK
    return h


def splitmix64(x: int) -> int:
    x &= _U64_MASK
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & _U64_MASK
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & _U64_MASK
    x ^= x >> 31
    return x & _U64_MASK


def hash64(data: bytes) -> int:
    return splitmix64(fnv1a_64(data))


def hash_bucket_sign(data: bytes, mask: int) -> tuple[int, float]:
    h = hash64(data)
    return h & mask, (1.0 if ((h >> 63) == 0) else -1.0)


def encode_lm_symbols(s: str) -> list[int]:
    """Encode normalized ASCII name into LM symbol IDs `[0 (BOS), ..., 28 (EOS)]`."""
    out = [0]
    for ch in s:
        o = ord(ch)
        if 97 <= o <= 122:
            out.append(o - 96)
        elif ch in (" ", "-", "'"):
            out.append(27)
    out.append(28)
    return out


def pack_lm_ngram_key(syms: Sequence[int]) -> int:
    """Lossless collision-free u32 packing for symbol sequences of length 1..5."""
    m = len(syms)
    acc = 0
    for s in syms:
        acc = acc * LM_ALPHABET_SIZE + s
    return (m << 25) | acc


def pack_lm_ctx_key(syms: Sequence[int]) -> int:
    """Lossless collision-free u32 packing for context sequences of length 1..4."""
    k = len(syms)
    acc = 0
    for s in syms:
        acc = acc * LM_ALPHABET_SIZE + s
    return (k << 20) | acc


def phonetic_form(s: str) -> str:
    raw = "".join(c for c in s if "a" <= c <= "z")
    n = len(raw)
    if n == 0:
        return ""
    out: list[str] = []
    i = 0
    while i < n:
        c = raw[i]
        nxt = raw[i + 1] if i + 1 < n else ""
        nxt2 = raw[i + 2] if i + 2 < n else ""

        if i == 0 and ((c == "k" and nxt == "n") or (c == "w" and nxt == "r") or (c == "p" and nxt == "s")):
            i += 1
            continue
        if c == "t" and nxt == "c" and nxt2 == "h":
            out.append("C"); i += 3; continue
        if c == "s" and nxt == "c" and nxt2 == "h":
            out.append("S"); i += 3; continue
        if c == "g" and nxt == "h" and nxt2 == "t":
            out.append("t"); i += 3; continue
        if c == "p" and nxt == "h":
            out.append("f"); i += 2; continue
        if c == "c" and nxt == "k":
            out.append("k"); i += 2; continue
        if c == "q" and nxt == "u":
            out.append("k"); out.append("w"); i += 2; continue
        if c == "c" and nxt == "h":
            out.append("C"); i += 2; continue
        if c == "s" and nxt == "h":
            out.append("S"); i += 2; continue
        if c == "z" and nxt == "h":
            out.append("Z"); i += 2; continue
        if c == "t" and nxt == "h":
            out.append("T"); i += 2; continue
        if c == "n" and nxt == "g":
            out.append("N"); i += 2; continue
        if c == "d" and nxt == "g":
            out.append("j"); i += 2; continue
        if c == "g" and nxt == "h" and i > 0:
            out.append("H"); i += 2; continue

        if c == "c":
            out.append("s" if nxt in ("e", "i", "y") else "k")
        elif c == "q":
            out.append("k")
        elif c == "x":
            out.append("k"); out.append("s")
        elif c == "y" and i > 0:
            out.append("i")
        elif c == "z":
            out.append("s")
        else:
            out.append(c)
        i += 1

    collapsed: list[str] = []
    for ch in out:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    return "".join(collapsed)


def cv_skeleton(s: str) -> str:
    out: list[str] = []
    for ch in s:
        if ch in _VOWELS:
            out.append("V")
        elif ch == "y":
            out.append("Y")
        elif ch in ("l", "r"):
            out.append("L")
        elif ch in ("m", "n"):
            out.append("N")
        elif ch in ("s", "z", "x"):
            out.append("S")
        elif ch == "h":
            out.append("H")
        elif "a" <= ch <= "z":
            out.append("C")
        else:
            out.append("_")
    return "".join(out)


def consonant_skeleton(s: str) -> str:
    """General consonant-root skeleton (strip vowels, collapse adjacent repeats)."""
    out: list[str] = []
    for ch in s:
        if "a" <= ch <= "z" and ch not in _VOWELS:
            if not out or out[-1] != ch:
                out.append(ch)
    return "".join(out)


def _is_pinyin_syllable(tok: str) -> bool:
    for ons in _PINYIN_ONSETS:
        if tok.startswith(ons) and tok[len(ons) :] in _PINYIN_RIMES:
            return True
    return False


def pinyin_grammar_score(s: str) -> float:
    toks = [t for t in s.replace("-", " ").replace("'", " ").split() if t]
    if not toks:
        return 0.0
    covered = 0
    total = 0
    for tok in toks:
        n = len(tok)
        total += n
        if n > 8:
            continue
        if _is_pinyin_syllable(tok):
            covered += n
            continue
        i = syls = tok_cov = 0
        while i < n:
            matched = 0
            for L in range(min(6, n - i), 0, -1):
                if _is_pinyin_syllable(tok[i : i + L]):
                    matched = L
                    break
            if matched > 0:
                tok_cov += matched
                syls += 1
                i += matched
            else:
                i += 1
        if syls <= 2 or (syls == 3 and n <= 7):
            covered += tok_cov
    return covered / max(total, 1)


def japanese_mora_score(s: str) -> float:
    raw = "".join(c for c in s if "a" <= c <= "z")
    n = len(raw)
    if n < 4 or any(c in ("l", "v", "q", "x") for c in raw) or any(b in raw for b in _JAP_FORBIDDEN):
        return 0.0
    for idx, ch in enumerate(raw):
        if ch == "c" and (idx + 1 >= n or raw[idx + 1] != "h"):
            return 0.0
        if ch == "f" and (idx + 1 >= n or raw[idx + 1] != "u"):
            return 0.0
    i = good = 0
    while i < n:
        c = raw[i]
        if c in _VOWELS:
            good += 1; i += 1
        elif c == "n" and (i + 1 == n or raw[i + 1] not in _VOWELS):
            good += 1; i += 1
        elif i + 2 < n and raw[i : i + 2] in ("sh", "ch", "ts", "ky", "gy", "sy", "zy", "ty", "ny", "hy", "by", "py", "my", "ry") and raw[i + 2] in _VOWELS:
            good += 3; i += 3
        elif i + 1 < n and raw[i + 1] in _VOWELS:
            good += 2; i += 2
        elif i + 1 < n and raw[i] == raw[i + 1] and c in ("k", "s", "t", "p"):
            good += 1; i += 1
        else:
            i += 1
    return good / n


def extract_dense_name_features(s: str) -> list[float]:
    if not s:
        return [0.0] * DENSE_NAME_DIM

    n = len(s)
    letters = [c for c in s if "a" <= c <= "z"]
    n_let = max(len(letters), 1)
    inv_let = 1.0 / n_let

    n_vowels = n_y = n_rare = n_sonorants = n_fricatives = 0
    max_cons = cur_cons = max_vow = cur_vow = doubles = syllables = vv_pairs = cv_trans = 0
    has_double_cons = 0.0
    prev_vow = False
    prev_ch = ""
    letter_counts = [0.0] * 26

    for idx_l, ch in enumerate(letters):
        letter_counts[ord(ch) - 97] += 1.0
        is_v = ch in _VOWELS
        if idx_l > 0 and is_v != prev_vow:
            cv_trans += 1
        if ch in _SONORANTS:
            n_sonorants += 1
        if ch in _FRICATIVES:
            n_fricatives += 1
        if is_v:
            n_vowels += 1
            cur_vow += 1
            if cur_vow > max_vow:
                max_vow = cur_vow
            cur_cons = 0
            if prev_vow:
                vv_pairs += 1
            else:
                syllables += 1
            prev_vow = True
        else:
            if ch == "y":
                n_y += 1
            if ch in ("q", "x", "z", "j", "k", "w", "v"):
                n_rare += 1
            cur_cons += 1
            if cur_cons > max_cons:
                max_cons = cur_cons
            cur_vow = 0
            prev_vow = False
        if ch == prev_ch:
            doubles += 1
            if not is_v:
                has_double_cons = 1.0
        prev_ch = ch

    toks = [t for t in s.replace("-", " ").split() if t]
    last_ch = letters[-1] if letters else ""
    penult_vow = 1.0 if (len(letters) >= 2 and letters[-2] in _VOWELS) else 0.0
    init_cc = 1.0 if (len(letters) >= 2 and letters[0] not in _VOWELS and letters[1] not in _VOWELS) else 0.0
    cv_alt_rate = cv_trans / max(len(letters) - 1, 1) if len(letters) >= 2 else 0.0

    feats: list[float] = [
        min(n / 12.0, 2.0),
        math.log1p(n) / 3.0,
        1.0 if n <= 2 else 0.0,
        1.0 if n <= 3 else 0.0,
        1.0 if n >= 9 else 0.0,
        n_vowels * inv_let,
        n_y * inv_let,
        n_rare * inv_let,
        min(max_cons / 4.0, 2.0),
        min(max_vow / 3.0, 2.0),
        min(doubles / 3.0, 2.0),
        min(syllables / 5.0, 2.0),
        1.0 if (letters and letters[0] in _VOWELS) else 0.0,
        1.0 if (letters and letters[-1] in _VOWELS) else 0.0,
    ]
    for ec in _END_CHARS:
        feats.append(1.0 if last_ch == ec else 0.0)
    feats.extend(c * inv_let for c in letter_counts)
    feats.extend([
        1.0 if " " in s else 0.0,
        1.0 if "-" in s else 0.0,
        1.0 if "'" in s else 0.0,
        min(len(toks) / 3.0, 2.0),
        1.0 if (n >= 2 and s[1] == "'") else 0.0,
        pinyin_grammar_score(s),
        japanese_mora_score(s),
    ])
    init_prenasal = 1.0 if (n >= 4 and s[0] in ("n", "m") and s[1] not in _VOWELS and s[1] != "y" and "a" <= s[1] <= "z") else 0.0
    feats.extend([
        cv_alt_rate,
        n_sonorants * inv_let,
        n_fricatives * inv_let,
        init_cc,
        min(sum(1 for cl in _ASPIRATES if cl in s) / 2.0, 1.5),
        min(sum(1 for cl in _SIBILANTS if cl in s) / 2.0, 1.5),
        min(sum(1 for cl in _OBSTRUENT_CLUSTERS if cl in s) / 2.0, 1.5),
        min(sum(1 for cl in _LIQUID_GEM_CLUSTERS if cl in s) / 2.0, 1.5),
        min((sum(1 for cl in _PRENASAL_CLUSTERS if cl in s) + init_prenasal) / 2.0, 1.5),
        1.0 if (("q" in s and "qu" not in s) or ("qu" in s and not s.startswith("qu"))) else 0.0,
        has_double_cons,
        min(vv_pairs * inv_let * 3.0, 1.5),
        penult_vow,
    ])
    return feats


def _len_bucket_byte(n: int) -> bytes:
    if n <= 3:
        return b"0"
    if n <= 5:
        return b"1"
    if n <= 7:
        return b"2"
    if n <= 10:
        return b"3"
    return b"4"


def extract_sparse_name_features(s: str, num_buckets: int) -> dict[int, float]:
    if not s:
        return {}
    mask = num_buckets - 1
    acc: dict[int, float] = {}

    def _add(key: bytes, weight: float = 1.0) -> None:
        b, sign = hash_bucket_sign(key, mask)
        acc[b] = acc.get(b, 0.0) + sign * weight

    def _emit_token_grams(tok: str, ns: bytes, scale: float) -> None:
        tb = tok.encode("ascii")
        tn = len(tb)
        if tn == 0:
            return
        max_pre = min(5, tn - 1) if tn >= 5 else min(5, tn)
        for k in range(1, max_pre + 1):
            _add(ns + b"P:" + tb[:k], scale * (1.2 if k >= 2 else 0.7))

        max_suf = min(6, tn - 1) if tn >= 5 else min(6, tn)
        for k in range(1, max_suf + 1):
            _add(ns + b"S:" + tb[tn - k :], scale * (1.4 if k >= 2 else 0.9))

        lb = _len_bucket_byte(tn)
        if tn >= 2:
            _add(ns + b"SL1:" + tb[tn - 1 :] + b"_" + lb, scale * 0.9)
            _add(ns + b"SL2:" + tb[tn - 2 :] + b"_" + lb, scale * 1.1)
        if tn >= 3:
            _add(ns + b"SL3:" + tb[tn - 3 :] + b"_" + lb, scale * 1.1)

        if tn >= 4:
            _add(ns + b"PS22:" + tb[:2] + b"_" + tb[tn - 2 :], scale * 0.9)
            _add(ns + b"PS13:" + tb[:1] + b"_" + tb[tn - 3 :], scale * 0.8)
            # General anchored internal positional n-grams
            _add(ns + b"I1:" + tb[1:3], scale * 0.65)
            _add(ns + b"E1:" + tb[tn - 4 : tn - 1], scale * 0.75)
        if tn >= 5:
            _add(ns + b"PS23:" + tb[:2] + b"_" + tb[tn - 3 :], scale * 0.9)

        padded = b"^" + tb + b"$"
        pn = len(padded)
        for ng in (2, 3, 4, 5, 6):
            if pn < ng:
                continue
            w_ng = 0.8 if ng == 2 else (1.0 if ng <= 4 else (0.95 if ng == 5 else 0.85))
            for i in range(pn - ng + 1):
                if tn >= 4 and i == 0 and ng == pn:
                    continue
                _add(ns + b"N:" + padded[i : i + ng], scale * w_ng)

        if tn >= 4:
            _add(ns + b"SK:" + tb[tn - 3 : tn - 2] + b"_" + tb[tn - 1 :], scale * 0.7)
            _add(ns + b"SK4:" + tb[tn - 4 : tn - 3] + b"_" + tb[tn - 1 :], scale * 0.6)

    _emit_token_grams(s, b"", 1.0)

    if " " in s or "-" in s or "'" in s:
        raw_parts = s.replace("-", " ").replace("'", " ").split()
        if len(raw_parts) >= 2:
            p0 = raw_parts[0].encode("ascii")
            pl = raw_parts[-1].encode("ascii")
            _add(b"T0:" + p0, 1.2)
            _add(b"TL:" + pl, 1.0)
            _add(b"T0L:" + p0[:3] + b"_" + pl[:3], 0.75)
            _emit_token_grams(raw_parts[0], b"A", 0.65)
            _emit_token_grams(raw_parts[-1], b"Z", 0.85)

    ph = phonetic_form(s)
    if len(ph) >= 2:
        phb = ph.encode("ascii")
        pn = len(phb)
        for k in range(2, min(5, pn) + 1):
            if pn >= 5 and k == pn:
                continue
            _add(b"PP:" + phb[:k], 0.75)
            _add(b"PS:" + phb[pn - k :], 0.85)
        for ng in (3, 4):
            if pn >= ng:
                for i in range(pn - ng + 1):
                    if pn >= 5 and i == 0 and ng == pn:
                        continue
                    _add(b"PN:" + phb[i : i + ng], 0.65)

    cs = consonant_skeleton(s)
    if len(cs) >= 2:
        csb = cs.encode("ascii")
        csn = len(csb)
        if csn <= 7:
            _add(b"CSF:" + csb, 0.7)
        for k in range(2, min(4, csn) + 1):
            if csn >= 4 and k == csn:
                continue
            _add(b"CSP:" + csb[:k], 0.65)
            _add(b"CSS:" + csb[csn - k :], 0.7)
        if csn >= 3:
            for i in range(csn - 2):
                _add(b"CSN:" + csb[i : i + 3], 0.6)

    cv = cv_skeleton(s)
    if len(cv) >= 2:
        cvb = cv.encode("ascii")
        cn = len(cvb)
        if cn <= 9:
            _add(b"CVF:" + cvb, 0.5)
        for k in (3, 4, 5):
            if cn >= k:
                _add(b"CVP:" + cvb[:k], 0.45)
                _add(b"CVS:" + cvb[cn - k :], 0.55)
        vowels = "".join(c for c in s if c in _VOWELS)
        if 1 <= len(vowels) <= 6:
            _add(b"VS:" + vowels.encode("ascii"), 0.45)

    sq = sum(v * v for v in acc.values())
    if sq > 0.0:
        scale_norm = 2.5 / math.sqrt(sq)
        for k in acc:
            acc[k] *= scale_norm
    return acc


def batch_extract_name_features(
    names: Sequence[str],
    num_buckets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(names)
    offsets = np.zeros(n + 1, dtype=np.int64)
    dense = np.zeros((n, DENSE_NAME_DIM), dtype=np.float32)
    idx_list: list[int] = []
    val_list: list[float] = []

    for i, name in enumerate(names):
        dense[i] = extract_dense_name_features(name)
        sp = extract_sparse_name_features(name, num_buckets)
        for b, v in sp.items():
            idx_list.append(b)
            val_list.append(v)
        offsets[i + 1] = len(idx_list)

    return offsets, np.asarray(idx_list, dtype=np.int32), np.asarray(val_list, dtype=np.float32), dense
