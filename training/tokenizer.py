"""Morphological Unigram Subword Tokenizer + bit-for-bit `src/normalize.rs` mirror.

Shared immutable contract with Rust (`name2demo-v1` / `NameTransformer`):
- Normalization & full-name splitting: bit-for-bit Python mirror of `src/normalize.rs`.
- Tokenizer: Standard SentencePiece-family Unigram Subword LM (`VOCAB_SIZE = 4096`):
  * Special tokens (0..5): [PAD]=0, [CLS]=1, [SEP]=2, [EOS]=3, [MASK]=4, [UNK]=5
  * Base ASCII single chars (6..35): ' ', '-', "'", 'a'..'z', '.' (ALWAYS protected -> 0% OOV!)
  * Learned morphological subwords (36..4095): length 2..8 over [a-z'-]
  * Exported cleanly as `tokenizer.json` (~89 KB) and decoded via exact deterministic
    float64 Viterbi DP with epsilon tie-breaking (`tie_break_eps = 1e-12`, smaller token_id wins).
- Sequence layout (`MAX_SEQ_LEN = 24`, `NUM_SEGMENTS = 4`, Rust buckets `L = 10, 16, 24`):
  * `[CLS] <first_subwords[:10]> [SEP] <last_subwords[:11]> [EOS] [PAD]*`
  * Segment IDs: `0 = special ([CLS]/[SEP]/[EOS])`, `1 = first`, `2 = last`, `3 = pad`
- Deterministic anti-leakage name-disjoint split via blake2b % 100:
  * train: [0, 85), val/cal: [85, 92), test: [92, 100)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# =============================================================================
# Immutable Contract Constants (`name2demo-v1`)
# =============================================================================

PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
EOS_ID = 3
MASK_ID = 4
UNK_ID = 5

SPECIAL_TOKENS: tuple[str, ...] = ("[PAD]", "[CLS]", "[SEP]", "[EOS]", "[MASK]", "[UNK]")
BASE_ASCII_CHARS: tuple[str, ...] = (
    " ",
    "-",
    "'",
    *(chr(ord("a") + i) for i in range(26)),
    ".",
)

DEFAULT_VOCAB_SIZE = 4096
MAX_PIECE_LEN = 8
TIE_BREAK_EPS = 1e-12
UNK_SCORE = -20.0

# Segment IDs (`NUM_SEGMENTS = 4`)
SEG_SPECIAL = 0
SEG_FIRST = 1
SEG_LAST = 2
SEG_PAD = 3
NUM_SEGMENTS = 4

# Subword sequence limits (`1 + 10 + 1 + 11 + 1 = 24`)
MAX_FIRST_TOKENS = 10
MAX_LAST_TOKENS = 11
MAX_SEQ_LEN = 24
LENGTH_BUCKETS: tuple[int, ...] = (10, 16, 24)

# Canonical class contracts (immutable)
GENDER_LABELS: tuple[str, ...] = ("female", "male")
RACE_LABELS: tuple[str, ...] = ("white", "black", "hispanic", "api", "other")
US_2020_RACE_PRIORS: tuple[float, ...] = (0.5784, 0.1205, 0.1873, 0.0613, 0.0525)


# =============================================================================
# Bit-for-Bit Python Mirror of `src/normalize.rs`
# =============================================================================

_PREFIXES: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "miss",
        "mx",
        "dr",
        "prof",
        "professor",
        "rev",
        "reverend",
        "sir",
        "hon",
        "honorable",
        "capt",
        "captain",
        "col",
        "colonel",
        "sgt",
        "sergeant",
        "lt",
        "lieutenant",
    }
)

_SUFFIXES: frozenset[str] = frozenset(
    {
        "jr",
        "sr",
        "ii",
        "iii",
        "iv",
        "phd",
        "md",
        "esq",
        "esquire",
        "dds",
        "dvm",
        "mba",
        "cpa",
    }
)

_SURNAME_PARTICLES: frozenset[str] = frozenset(
    {
        "de",
        "del",
        "della",
        "di",
        "da",
        "das",
        "do",
        "dos",
        "du",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "van",
        "von",
        "der",
        "den",
        "ter",
        "ten",
        "st",
        "saint",
        "san",
        "santa",
        "al",
        "el",
        "ben",
        "ibn",
        "abu",
        "bin",
        "mac",
        "mc",
    }
)

_SPECIAL_LATIN: dict[str, str] = {
    "ß": "ss",
    "ẞ": "ss",
    "æ": "ae",
    "Æ": "ae",
    "œ": "oe",
    "Œ": "oe",
    "ø": "o",
    "Ø": "o",
    "ł": "l",
    "Ł": "l",
    "đ": "d",
    "Đ": "d",
    "ð": "d",
    "Ð": "d",
    "þ": "th",
    "Þ": "th",
    "ı": "i",
    "İ": "i",
    "\u2018": "'",
    "\u2019": "'",
    "\u201B": "'",
    "\u02BC": "'",
    "\u00B4": "'",
    "\uFF07": "'",
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\uFF0D": "-",
}


def _is_combining_mark(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x0300 <= cp <= 0x036F
        or 0x1AB0 <= cp <= 0x1AFF
        or 0x1DC0 <= cp <= 0x1DFF
        or 0x20D0 <= cp <= 0x20FF
        or 0xFE20 <= cp <= 0xFE2F
    )


def _fold_to_ascii(text: str) -> str:
    """Exact mirror of `fold_ascii` / `fold_unicode` in `src/normalize.rs`."""
    out: list[str] = []
    prev_space = True

    if text.isascii():
        for ch in text:
            o = ord(ch)
            if 97 <= o <= 122:
                out.append(ch)
                prev_space = False
            elif 65 <= o <= 90:
                out.append(chr(o + 32))
                prev_space = False
            elif ch in ("'", "-", "."):
                out.append(ch)
                prev_space = False
            elif ch == "`":
                out.append("'")
                prev_space = False
            else:
                if not prev_space:
                    out.append(" ")
                    prev_space = True
        return "".join(out)

    for ch in text:
        o = ord(ch)
        if o < 128:
            if 97 <= o <= 122:
                out.append(ch)
                prev_space = False
            elif 65 <= o <= 90:
                out.append(chr(o + 32))
                prev_space = False
            elif ch in ("'", "-", "."):
                out.append(ch)
                prev_space = False
            elif ch == "`":
                out.append("'")
                prev_space = False
            else:
                if not prev_space:
                    out.append(" ")
                    prev_space = True
            continue

        mapped = _SPECIAL_LATIN.get(ch)
        if mapped is not None:
            out.append(mapped)
            prev_space = False
            continue

        if ch.isspace():
            if not prev_space:
                out.append(" ")
                prev_space = True
            continue

        emitted = False
        for d in unicodedata.normalize("NFKD", ch):
            do = ord(d)
            if 65 <= do <= 90:
                out.append(chr(do + 32))
                emitted = True
                prev_space = False
            elif 97 <= do <= 122:
                out.append(d)
                emitted = True
                prev_space = False

        if not emitted and not _is_combining_mark(ch) and not prev_space:
            out.append(" ")
            prev_space = True

    return "".join(out)


def _clean_token(raw: str) -> str:
    """Exact mirror of `push_cleaned_token` in `src/normalize.rs`."""
    buf: list[str] = []
    prev_punct: str | None = None
    has_alpha = False

    for ch in raw:
        if "a" <= ch <= "z":
            buf.append(ch)
            prev_punct = None
            has_alpha = True
        elif ch in ("'", "-"):
            if has_alpha and prev_punct != ch:
                buf.append(ch)
                prev_punct = ch
        elif ch == ".":
            continue

    while buf and buf[-1] in ("-", "'"):
        buf.pop()

    return "".join(buf) if (has_alpha and buf) else ""


def normalize_name(text: str | None) -> str:
    """Bit-for-bit Python mirror of `src/normalize.rs::normalize_name`."""
    if not text:
        return ""
    folded = _fold_to_ascii(text)
    if not folded:
        return ""

    tokens: list[str] = []
    for raw_tok in folded.split():
        dot_pos = raw_tok.find(".")
        if dot_pos > 0:
            left = raw_tok[:dot_pos]
            right = raw_tok[dot_pos + 1 :]
            if len(right) >= 2 and "." not in right and left in _PREFIXES:
                c_left = _clean_token(left)
                c_right = _clean_token(right)
                if c_left:
                    tokens.append(c_left)
                if c_right:
                    tokens.append(c_right)
                continue
        cleaned = _clean_token(raw_tok)
        if cleaned:
            tokens.append(cleaned)

    if not tokens:
        return ""

    start = 0
    end = len(tokens)
    while start < end and tokens[start] in _PREFIXES:
        start += 1
    while end > start and tokens[end - 1] in _SUFFIXES:
        end -= 1

    return " ".join(tokens[start:end])


def _extract_first_given(given_norm: str) -> str:
    toks = given_norm.split()
    if not toks:
        return ""
    if len(toks[0]) == 1 and len(toks) >= 2 and len(toks[1]) > 1:
        return toks[1]
    return toks[0]


def _split_normalized_tokens(full_norm: str) -> tuple[str, str]:
    if not full_norm:
        return "", ""
    raw_toks = full_norm.split()
    toks = (raw_toks[:15] + [raw_toks[-1]]) if len(raw_toks) > 16 else raw_toks
    n = len(toks)
    if n == 0:
        return "", ""
    if n == 1:
        return toks[0], ""
    if n == 2:
        return toks[0], toks[1]

    last_start = n - 1
    while last_start > 1 and toks[last_start - 1] in _SURNAME_PARTICLES:
        last_start -= 1

    first = toks[1] if (len(toks[0]) == 1 and last_start >= 2 and len(toks[1]) > 1) else toks[0]
    last = " ".join(toks[last_start:])
    return first, last


def split_full_name(text: str | None) -> tuple[str, str]:
    """Bit-for-bit Python mirror of `src/normalize.rs::split_full_name`."""
    if not text or not text.strip():
        return "", ""

    comma_idx = text.find(",")
    if comma_idx != -1:
        left_raw = text[:comma_idx]
        right_raw = text[comma_idx + 1 :]
        aux = normalize_name(right_raw)
        if aux:
            last_out = normalize_name(left_raw)
            first_out = _extract_first_given(aux)
            return first_out, last_out
        aux = normalize_name(left_raw)
        return _split_normalized_tokens(aux)

    aux = normalize_name(text)
    return _split_normalized_tokens(aux)


# =============================================================================
# Deterministic Anti-Leakage Splits & Training Noise
# =============================================================================


def name_split_bucket(norm_name: str) -> int:
    digest = hashlib.blake2b(norm_name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 100


def split_name_single(norm_name: str) -> str:
    b = name_split_bucket(norm_name)
    if b < 85:
        return "train"
    if b < 92:
        return "val"
    return "test"


def split_name_pair(norm_first: str, norm_last: str) -> str:
    """Strict zero-partial-leakage name-disjoint pair split:
    - 'train': hf < 85 AND hl < 85 (strictly train names only)
    - 'val':   85 <= hf < 92 AND 85 <= hl < 92 (strictly val names only)
    - 'test':  hf >= 92 AND hl >= 92 (strictly unseen test names only)
    - 'mixed': one field in train and another in val/test (excluded to prevent partial leakage)
    """
    hf = name_split_bucket(norm_first) if norm_first else 0
    hl = name_split_bucket(norm_last) if norm_last else 0
    if hf < 85 and hl < 85:
        return "train"
    if 85 <= hf < 92 and 85 <= hl < 92:
        return "val"
    if hf >= 92 and hl >= 92:
        return "test"
    return "mixed"


def augment_name_string(name: str, rng: random.Random, *, is_first: bool = False) -> str:
    """Apply realistic administrative/OCR noise during training only."""
    n = len(name)
    if n <= 2:
        return name
    r = rng.random()
    if r < 0.35 and n >= 4:
        idx = rng.randrange(1, n - 1)
        return name[:idx] + name[idx + 1] + name[idx] + name[idx + 2 :]
    if r < 0.65 and n >= 4:
        idx = rng.randrange(1, n)
        return name[:idx] + name[idx + 1 :]
    if r < 0.85:
        idx = rng.randrange(1, n)
        return name[:idx] + name[idx] + name[idx:]
    if is_first and n >= 4:
        return name[0]
    if " " in name:
        return name.replace(" ", "-", 1)
    if "-" in name:
        return name.replace("-", " ", 1)
    return name


# =============================================================================
# Morphological Unigram Subword Tokenizer (Exact Viterbi DP + EM Trainer)
# =============================================================================


class UnigramTokenizer:
    """Standard Unigram Subword LM (SentencePiece family) with exact deterministic Viterbi DP.

    Invariants guaranteed for 100% Python <-> Rust bit-for-bit parity:
    1. Token IDs `0..5` are special tokens `[PAD], [CLS], [SEP], [EOS], [MASK], [UNK]`.
    2. Token IDs `6..35` are ALL 30 base ASCII single characters (`' ', '-', "'", 'a'..'z', '.'`),
       ALWAYS present with finite log-probabilities -> 0% OOV on normalized names.
    3. Viterbi DP runs in float64 over ASCII bytes with exact tie-breaking:
       update if `cand > dp[j] + TIE_BREAK_EPS` OR (`abs(cand - dp[j]) <= TIE_BREAK_EPS`
       and `token_id < back_id[j]`).
    """

    def __init__(
        self,
        pieces: Sequence[tuple[str, float]],
        *,
        max_piece_len: int = MAX_PIECE_LEN,
        unk_score: float = UNK_SCORE,
    ) -> None:
        if len(pieces) < len(SPECIAL_TOKENS) + len(BASE_ASCII_CHARS):
            raise ValueError("Vocabulary too small to contain special + base ASCII tokens")
        for i, tok in enumerate(SPECIAL_TOKENS):
            if pieces[i][0] != tok:
                raise ValueError(f"Expected special token {tok!r} at id {i}, got {pieces[i][0]!r}")

        self.pieces: list[tuple[str, float]] = [(str(p), float(s)) for p, s in pieces]
        self.vocab_size = len(self.pieces)
        self.max_piece_len = int(max_piece_len)
        self.unk_score = float(unk_score)

        # Lookup table excluding special tokens 0..5 (never matched as literal text)
        self._lookup: dict[str, tuple[int, float]] = {}
        for tid in range(len(SPECIAL_TOKENS), self.vocab_size):
            piece, score = self.pieces[tid]
            self._lookup[piece] = (tid, score)

        # Verify all 30 base ASCII single chars exist
        for ch in BASE_ASCII_CHARS:
            if ch not in self._lookup:
                raise ValueError(f"Base ASCII character {ch!r} missing from Unigram vocab")

        # Small cache for ultra-fast repeated name encoding during training/eval
        self._encode_cache: dict[str, tuple[int, ...]] = {}

    def encode_field(self, norm_field: str) -> list[int]:
        """Exact deterministic float64 Viterbi DP tokenization of one normalized field."""
        if not norm_field:
            return []
        cached = self._encode_cache.get(norm_field)
        if cached is not None:
            return list(cached)

        n = len(norm_field)
        neg_inf = float("-inf")
        dp = [neg_inf] * (n + 1)
        back_prev = [0] * (n + 1)
        back_id = [self.vocab_size] * (n + 1)
        dp[0] = 0.0

        lookup = self._lookup
        max_len = self.max_piece_len
        eps = TIE_BREAK_EPS
        unk_s = self.unk_score

        for i in range(n):
            base = dp[i]
            if base == neg_inf:
                continue
            lim = min(max_len, n - i)
            for plen in range(1, lim + 1):
                entry = lookup.get(norm_field[i : i + plen])
                if entry is None:
                    if plen == 1:
                        tid, score = UNK_ID, unk_s
                    else:
                        continue
                else:
                    tid, score = entry
                j = i + plen
                cand = base + score
                cur = dp[j]
                if cand > cur + eps or (abs(cand - cur) <= eps and tid < back_id[j]):
                    dp[j] = cand
                    back_prev[j] = i
                    back_id[j] = tid

        ids: list[int] = []
        pos = n
        while pos > 0:
            ids.append(back_id[pos])
            pos = back_prev[pos]
        ids.reverse()

        if len(self._encode_cache) < 500_000:
            self._encode_cache[norm_field] = tuple(ids)
        return ids

    def decode_ids(self, ids: Sequence[int], *, skip_special: bool = True) -> str:
        out: list[str] = []
        for tid in ids:
            if skip_special and tid < len(SPECIAL_TOKENS):
                continue
            if 0 <= tid < self.vocab_size:
                out.append(self.pieces[tid][0])
        return "".join(out)

    def select_length_bucket(self, first_ids_len: int, last_ids_len: int) -> int:
        f_n = min(max(first_ids_len, 1), MAX_FIRST_TOKENS)
        l_n = min(max(last_ids_len, 1), MAX_LAST_TOKENS)
        needed = 3 + f_n + l_n
        for b in LENGTH_BUCKETS:
            if needed <= b:
                return b
        return MAX_SEQ_LEN

    def encode_pair(
        self,
        first: str | None,
        last: str | None,
        *,
        seq_len: int = MAX_SEQ_LEN,
        already_normalized: bool = True,
    ) -> tuple[list[int], list[int], list[float]]:
        """Encode `(first, last)` into `(input_ids, segment_ids, attention_mask)`.

        Layout: `[CLS] first_subwords[:10] (or [MASK]) [SEP] last_subwords[:11] (or [MASK]) [EOS] [PAD]*`
        Segment IDs: `0=special, 1=first, 2=last, 3=pad`.
        """
        f_norm = (first or "") if already_normalized else normalize_name(first)
        l_norm = (last or "") if already_normalized else normalize_name(last)

        f_ids = self.encode_field(f_norm)[:MAX_FIRST_TOKENS] if f_norm else [MASK_ID]
        l_ids = self.encode_field(l_norm)[:MAX_LAST_TOKENS] if l_norm else [MASK_ID]

        ids: list[int] = [CLS_ID] + f_ids + [SEP_ID] + l_ids + [EOS_ID]
        segs: list[int] = (
            [SEG_SPECIAL]
            + [SEG_FIRST] * len(f_ids)
            + [SEG_SPECIAL]
            + [SEG_LAST] * len(l_ids)
            + [SEG_SPECIAL]
        )

        if len(ids) > seq_len:
            ids = ids[: seq_len - 1] + [EOS_ID]
            segs = segs[: seq_len - 1] + [SEG_SPECIAL]

        active = len(ids)
        pad_n = seq_len - active
        mask = [1.0] * active + [0.0] * pad_n
        if pad_n > 0:
            ids.extend([PAD_ID] * pad_n)
            segs.extend([SEG_PAD] * pad_n)
        return ids, segs, mask

    def encode_batch(
        self,
        pairs: Sequence[tuple[str | None, str | None]],
        *,
        seq_len: int | None = None,
        already_normalized: bool = True,
        bucket_pad: bool = False,
    ) -> dict[str, np.ndarray]:
        """Encode a batch of `(first, last)` pairs into ONNX-ready NumPy arrays."""
        b = len(pairs)
        if b == 0:
            L = seq_len or LENGTH_BUCKETS[0]
            return {
                "input_ids": np.zeros((0, L), dtype=np.int64),
                "segment_ids": np.zeros((0, L), dtype=np.int64),
                "attention_mask": np.zeros((0, L), dtype=np.float32),
            }

        encoded_fl: list[tuple[list[int], list[int]]] = []
        max_needed = 5
        for raw_f, raw_l in pairs:
            fn = (raw_f or "") if already_normalized else normalize_name(raw_f)
            ln = (raw_l or "") if already_normalized else normalize_name(raw_l)
            f_ids = self.encode_field(fn)[:MAX_FIRST_TOKENS] if fn else [MASK_ID]
            l_ids = self.encode_field(ln)[:MAX_LAST_TOKENS] if ln else [MASK_ID]
            encoded_fl.append((f_ids, l_ids))
            need = 3 + len(f_ids) + len(l_ids)
            if need > max_needed:
                max_needed = need

        if seq_len is not None:
            L = int(seq_len)
        elif bucket_pad:
            L = MAX_SEQ_LEN
            for cand in LENGTH_BUCKETS:
                if max_needed <= cand:
                    L = cand
                    break
        else:
            L = min(max_needed, MAX_SEQ_LEN)

        ids_arr = np.full((b, L), PAD_ID, dtype=np.int64)
        segs_arr = np.full((b, L), SEG_PAD, dtype=np.int64)
        mask_arr = np.zeros((b, L), dtype=np.float32)

        for i, (f_ids, l_ids) in enumerate(encoded_fl):
            row_ids = [CLS_ID] + f_ids + [SEP_ID] + l_ids + [EOS_ID]
            row_segs = (
                [SEG_SPECIAL]
                + [SEG_FIRST] * len(f_ids)
                + [SEG_SPECIAL]
                + [SEG_LAST] * len(l_ids)
                + [SEG_SPECIAL]
            )
            if len(row_ids) > L:
                row_ids = row_ids[: L - 1] + [EOS_ID]
                row_segs = row_segs[: L - 1] + [SEG_SPECIAL]
            act = len(row_ids)
            ids_arr[i, :act] = row_ids
            segs_arr[i, :act] = row_segs
            mask_arr[i, :act] = 1.0

        return {
            "input_ids": ids_arr,
            "segment_ids": segs_arr,
            "attention_mask": mask_arr,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "name2demo-v1",
            "type": "unigram_viterbi",
            "vocab_size": self.vocab_size,
            "num_segments": NUM_SEGMENTS,
            "max_seq_len": MAX_SEQ_LEN,
            "max_first_tokens": MAX_FIRST_TOKENS,
            "max_last_tokens": MAX_LAST_TOKENS,
            "max_piece_len": self.max_piece_len,
            "length_buckets": list(LENGTH_BUCKETS),
            "tie_break_eps": TIE_BREAK_EPS,
            "unk_score": self.unk_score,
            "special_ids": {
                "pad": PAD_ID,
                "cls": CLS_ID,
                "sep": SEP_ID,
                "eos": EOS_ID,
                "mask": MASK_ID,
                "unk": UNK_ID,
            },
            "segment_ids": {
                "special": SEG_SPECIAL,
                "first": SEG_FIRST,
                "last": SEG_LAST,
                "pad": SEG_PAD,
            },
            "gender_labels": list(GENDER_LABELS),
            "race_labels": list(RACE_LABELS),
            "us_2020_race_priors": list(US_2020_RACE_PRIORS),
            "pieces": [[p, round(s, 8)] for p, s in self.pieces],
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UnigramTokenizer":
        pieces = [(str(p), float(s)) for p, s in data["pieces"]]
        return cls(
            pieces=pieces,
            max_piece_len=int(data.get("max_piece_len", MAX_PIECE_LEN)),
            unk_score=float(data.get("unk_score", UNK_SCORE)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "UnigramTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def train(
        cls,
        weighted_names: Iterable[tuple[str, float]],
        *,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        max_piece_len: int = MAX_PIECE_LEN,
        seed_multiplier: int = 8,
        em_sub_iters: int = 2,
        shrink_factor: float = 0.78,
        max_corpus_words: int = 120_000,
    ) -> "UnigramTokenizer":
        """Train a SentencePiece-style Morphological Unigram LM on weighted normalized names.

        Algorithm (Kudo 2018 Unigram LM):
        1. Extract word tokens (split on space so multi-char subwords stay pure `[a-z'-]`,
           while space `' '` remains a protected single-char base token).
        2. Seed vocabulary with ALL 30 protected single-char base tokens + top candidate
           substrings (len 2..max_piece_len) scored by weighted frequency.
        3. Iteratively run EM (Viterbi expected counts + smoothed log-probs) and prune
           the lowest-impact non-mandatory pieces until reaching exact `vocab_size`.
        4. Run final EM stabilization and return exact `UnigramTokenizer`.
        """
        n_fixed = len(SPECIAL_TOKENS) + len(BASE_ASCII_CHARS)
        if vocab_size < n_fixed:
            raise ValueError(f"vocab_size={vocab_size} must be >= {n_fixed}")

        # Aggregate unique word tokens with sub-linear log weights
        word_weights: dict[str, float] = {}
        for raw_name, weight in weighted_names:
            norm = raw_name if raw_name.isascii() and raw_name == raw_name.lower() else normalize_name(raw_name)
            if not norm:
                continue
            w = math.log1p(max(float(weight), 1.0))
            for tok in norm.split():
                if tok:
                    word_weights[tok] = word_weights.get(tok, 0.0) + w

        if not word_weights:
            raise ValueError("Cannot train UnigramTokenizer on empty name corpus")

        # Cap unique words for fast EM if corpus is huge (retaining top weighted words)
        if len(word_weights) > max_corpus_words:
            top_items = sorted(word_weights.items(), key=lambda kv: (-kv[1], kv[0]))[:max_corpus_words]
            corpus = top_items
        else:
            corpus = sorted(word_weights.items(), key=lambda kv: (-kv[1], kv[0]))

        # Step 1: Collect candidate multi-char substrings (len 2..max_piece_len)
        substr_scores: dict[str, float] = {}
        char_counts: dict[str, float] = {ch: 1.0 for ch in BASE_ASCII_CHARS}
        for word, w in corpus:
            lw = len(word)
            for ch in word:
                if ch in char_counts:
                    char_counts[ch] += w
            for i in range(lw):
                lim = min(max_piece_len, lw - i)
                for plen in range(2, lim + 1):
                    sub = word[i : i + plen]
                    substr_scores[sub] = substr_scores.get(sub, 0.0) + w

        target_multi = vocab_size - n_fixed
        seed_multi = max(target_multi, min(len(substr_scores), target_multi * seed_multiplier))

        # Rank seed substrings by `weighted_freq * (len ** 0.25)` to preserve strong morphemes
        ranked_subs = sorted(
            substr_scores.items(),
            key=lambda kv: (-(kv[1] * (len(kv[0]) ** 0.25)), kv[0]),
        )[:seed_multi]

        # Initialize unigram log-probabilities
        piece_scores: dict[str, float] = {}
        total_init = sum(char_counts.values()) + sum(v for _, v in ranked_subs)
        log_total = math.log(max(total_init, 1.0))
        for ch in BASE_ASCII_CHARS:
            piece_scores[ch] = math.log(max(char_counts[ch], 1.0)) - log_total
        for sub, freq in ranked_subs:
            piece_scores[sub] = math.log(max(freq, 1.0)) - log_total

        mandatory = set(BASE_ASCII_CHARS)

        def _viterbi_segment_word(word: str, scores: Mapping[str, float]) -> tuple[list[str], float]:
            n = len(word)
            neg_inf = float("-inf")
            dp = [neg_inf] * (n + 1)
            prev = [0] * (n + 1)
            dp[0] = 0.0
            for i in range(n):
                base = dp[i]
                if base == neg_inf:
                    continue
                lim = min(max_piece_len, n - i)
                for plen in range(1, lim + 1):
                    sc = scores.get(word[i : i + plen])
                    if sc is None:
                        continue
                    cand = base + sc
                    if cand > dp[i + plen]:
                        dp[i + plen] = cand
                        prev[i + plen] = i
            segs: list[str] = []
            pos = n
            while pos > 0:
                p = prev[pos]
                segs.append(word[p:pos])
                pos = p
            segs.reverse()
            return segs, dp[n]

        def _run_em_step(scores: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
            counts: dict[str, float] = {p: 0.1 for p in mandatory}
            for word, w in corpus:
                segs, _ = _viterbi_segment_word(word, scores)
                for seg in segs:
                    counts[seg] = counts.get(seg, 0.0) + w
            total_c = sum(counts.values())
            log_z = math.log(max(total_c, 1.0))
            new_scores: dict[str, float] = {}
            for p in scores:
                c = counts.get(p, 0.0)
                if p in mandatory:
                    new_scores[p] = math.log(max(c, 0.1)) - log_z
                elif c > 0.0:
                    new_scores[p] = math.log(c) - log_z
                else:
                    new_scores[p] = -30.0
            return new_scores, counts

        # Step 2: Iterative EM + Unigram Loss-Based Pruning
        while True:
            cur_multi = len(piece_scores) - len(mandatory)
            for _ in range(em_sub_iters):
                piece_scores, piece_counts = _run_em_step(piece_scores)
            if cur_multi <= target_multi:
                break

            next_multi = max(target_multi, int(cur_multi * shrink_factor))
            if next_multi == cur_multi:
                next_multi = max(target_multi, cur_multi - 1)

            # Estimate likelihood loss of dropping each multi-char piece `p`:
            # loss(p) = count(p) * (score(p) - alt_best_score(p without p))
            loss_estimates: list[tuple[float, str]] = []
            for p, sc in list(piece_scores.items()):
                if p in mandatory:
                    continue
                cnt = piece_counts.get(p, 0.0)
                if cnt <= 0.0:
                    loss_estimates.append((0.0, p))
                    continue
                # Compute alternative segmentation score of `p` using strictly shorter pieces
                saved_sc = piece_scores.pop(p)
                _, alt_sc = _viterbi_segment_word(p, piece_scores)
                piece_scores[p] = saved_sc
                delta = max(saved_sc - alt_sc, 0.0)
                loss_estimates.append((cnt * delta, p))

            loss_estimates.sort(key=lambda kv: (-kv[0], kv[1]))
            keep_multi = {p for _, p in loss_estimates[:next_multi]}
            piece_scores = {
                p: sc for p, sc in piece_scores.items() if (p in mandatory or p in keep_multi)
            }

        # Step 3: Final EM stabilization on exact target vocabulary
        for _ in range(3):
            piece_scores, _ = _run_em_step(piece_scores)

        # If tiny synthetic corpus had fewer unique substrings than vocab_size, pad deterministically
        # with harmless unused filler tokens only if explicitly desired — actually better: keep
        # exact discovered vocab <= vocab_size (or pad up to exact vocab_size if needed for fixed embedding).
        multi_pieces = sorted(
            ((p, piece_scores[p]) for p in piece_scores if p not in mandatory),
            key=lambda kv: (-kv[1], kv[0]),
        )
        # Ensure base ASCII single chars have deterministic order `6..35`
        final_pieces: list[tuple[str, float]] = [(tok, -100.0) for tok in SPECIAL_TOKENS]
        for ch in BASE_ASCII_CHARS:
            final_pieces.append((ch, round(float(piece_scores[ch]), 8)))
        for p, sc in multi_pieces[:target_multi]:
            final_pieces.append((p, round(float(sc), 8)))

        return cls(final_pieces, max_piece_len=max_piece_len, unk_score=UNK_SCORE)


def build_tokenizer_golden_cases(tokenizer: UnigramTokenizer) -> dict[str, Any]:
    """Build 55+ comprehensive golden cases verifying normalization, splitting, and Viterbi DP."""
    norm_inputs: list[str] = [
        "José",
        "Nuñez",
        "François",
        "Müller",
        "Zoë",
        "Łukasz",
        "Øystein",
        "Weiß",
        "Æthelred",
        "Cœur",
        "Đorđe",
        "İstanbul",
        "O'Connor",
        "O\u2019Connor",
        "D'Angelo",
        "Jean-Luc",
        "García\u2013López",
        "De La Cruz",
        "  van   der   Berg  ",
        "St. Clair",
        "--Smith--",
        "Jean--Luc",
        "Dr. José Nuñez",
        "Dr.John",
        "Mr. Robert Downey Jr.",
        "Mrs. Jane Smith, Ph.D.",
        "Ms. Emily Chen, M.D.",
        "Prof. Dr. María De La Cruz III",
        "John Smith, Jr., M.D.",
        "William Gates IV",
        "Henry Ford II",
        "Martin Luther King Sr.",
        "Do",
        "Ma",
        "Li",
        "Nguyen",
        "JD",
        "J.R. Smith",
        "",
        "   \t\n  ",
        "---",
        "12345",
        "Dr.",
        "Ph.D.",
        "Mr. Jr.",
        "张伟",
        "Þórður",
    ]
    normalization_cases = [
        {"raw": s, "normalized": normalize_name(s)} for s in norm_inputs
    ]

    full_name_inputs: list[str] = [
        "Ada Lovelace",
        "Smith, John A.",
        "Smith, John A., Jr.",
        "John Smith, Jr., Ph.D.",
        "Dr. María Elena De La Cruz Jr.",
        "J. Robert Oppenheimer",
        "Oppenheimer, J. Robert",
        "Ludwig van Beethoven",
        "Madonna",
        "   ",
        "De La Cruz, Dr. María Elena Jr.",
        "Prof. Wei-Ching Chang-Lin, Ph.D.",
        "O'Connor, Seán Patrick",
        "Al-Mansoor, Fatima",
        "Martin Luther King, Jr.",
        "Dr. Jean-Luc Picard",
        "van der Berg, Johannes",
        "St. Clair, Claire",
    ]
    full_name_cases: list[dict[str, Any]] = []
    for raw in full_name_inputs:
        f_n, l_n = split_full_name(raw)
        is_empty = not f_n and not l_n
        entry: dict[str, Any] = {
            "raw_full_name": raw,
            "first_norm": f_n,
            "last_norm": l_n,
            "is_empty": is_empty,
        }
        if not is_empty:
            f_ids = tokenizer.encode_field(f_n)[:MAX_FIRST_TOKENS] if f_n else [MASK_ID]
            l_ids = tokenizer.encode_field(l_n)[:MAX_LAST_TOKENS] if l_n else [MASK_ID]
            bucket = tokenizer.select_length_bucket(len(f_ids), len(l_ids))
            ids_b, segs_b, mask_b = tokenizer.encode_pair(f_n, l_n, seq_len=bucket, already_normalized=True)
            entry["bucket_len"] = bucket
            entry["first_subword_ids"] = f_ids
            entry["last_subword_ids"] = l_ids
            entry["bucket_encoded"] = {
                "input_ids": ids_b,
                "segment_ids": segs_b,
                "attention_mask": mask_b,
            }
        else:
            entry["bucket_len"] = 0
        full_name_cases.append(entry)

    raw_pairs: list[tuple[str | None, str | None, str]] = [
        ("John", "Smith", "joint_short"),
        ("Wei", "Li", "joint_min"),
        ("María", "García", "joint_unicode"),
        ("José", "Nuñez", "joint_diacritic"),
        ("Andrea", "Rossi", "joint_cross_cultural_it"),
        ("Andrea", "Smith", "joint_cross_cultural_us"),
        ("DeAndre", "Washington", "joint_deandre"),
        ("Priya", "Subramanian", "joint_south_asian"),
        ("Jean-Luc", "O'Connor", "joint_punct"),
        ("Dr. María Elena", "De La Cruz Jr.", "joint_compound"),
        ("Bartholomew-Alexander", "Montgomery-Fitzwilliam", "joint_long"),
        ("VeryLongFirstNameExceedingNormalLimits", "VeryLongSurnameExceedingNormalLimits", "joint_trunc"),
        ("Christopher-Jonathan", "Van Der Waerden-Houghton", "joint_long_compound"),
        ("Ada", None, "first_only"),
        ("Aaliyah", "", "first_only_empty_last"),
        ("Taylor", None, "first_only_unisex"),
        ("François-Xavier", None, "first_only_hyphen"),
        ("Dr. Łukasz", None, "first_only_unicode"),
        (None, "Garcia", "last_only"),
        ("", "Nguyen", "last_only_empty_first"),
        (None, "O\u2019Brien", "last_only_curly_apos"),
        (None, "De Los Santos", "last_only_compound"),
        (None, "Schwarzenegger-Kowalski", "last_only_long"),
        (None, None, "both_null"),
        ("", "", "both_empty"),
        ("Dr.", "Ph.D.", "only_titles_empty"),
        ("张伟", "12345", "non_latin_empty"),
        ("  MARY   ANN  ", "  ST.  CLAIR  ", "multi_space"),
        ("d`angelo", "mc'donald", "backtick_apos"),
        ("Weiß", "Øystein", "special_latin_pair"),
        ("Nikita", "Patel", "joint_nikita_patel"),
        ("Nikita", "Petrov", "joint_nikita_petrov"),
        ("Jean", "Moreau", "joint_jean_moreau"),
        ("Jean", "Johnson", "joint_jean_johnson"),
        ("Keiko", "Takahashi", "joint_japanese"),
        ("Min-Jun", "Kim", "joint_korean"),
        ("Chinedu", "Okafor", "joint_nigerian"),
        ("Svetlana", "Kuznetsova", "joint_slavic"),
        ("Mohammed", "Al-Hashimi", "joint_arabic"),
        ("Guadalupe", "Hernández-Ramírez", "joint_hispanic_long"),
    ]

    pair_cases: list[dict[str, Any]] = []
    for raw_f, raw_l, tag in raw_pairs:
        fn = normalize_name(raw_f)
        ln = normalize_name(raw_l)
        is_empty = not fn and not ln
        item: dict[str, Any] = {
            "tag": tag,
            "raw_first": raw_f,
            "raw_last": raw_l,
            "first_norm": fn,
            "last_norm": ln,
            "is_empty": is_empty,
        }
        if not is_empty:
            f_ids = tokenizer.encode_field(fn)[:MAX_FIRST_TOKENS] if fn else [MASK_ID]
            l_ids = tokenizer.encode_field(ln)[:MAX_LAST_TOKENS] if ln else [MASK_ID]
            bucket = tokenizer.select_length_bucket(len(f_ids), len(l_ids))
            ids_b, segs_b, mask_b = tokenizer.encode_pair(fn, ln, seq_len=bucket, already_normalized=True)
            ids_24, segs_24, mask_24 = tokenizer.encode_pair(fn, ln, seq_len=MAX_SEQ_LEN, already_normalized=True)
            item["bucket_len"] = bucket
            item["first_subword_ids"] = f_ids
            item["last_subword_ids"] = l_ids
            item["bucket_encoded"] = {
                "input_ids": ids_b,
                "segment_ids": segs_b,
                "attention_mask": mask_b,
            }
            item["seq24_encoded"] = {
                "input_ids": ids_24,
                "segment_ids": segs_24,
                "attention_mask": mask_24,
            }
        else:
            item["bucket_len"] = 0
        pair_cases.append(item)

    return {
        "schema_version": "1.0",
        "model_version": "name2demo-v1",
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "normalization_cases": normalization_cases,
        "full_name_cases": full_name_cases,
        "pair_cases": pair_cases,
    }


def write_tokenizer_golden(tokenizer: UnigramTokenizer, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = build_tokenizer_golden_cases(tokenizer)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
