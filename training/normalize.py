"""Python mirror of `src/normalize.rs` and deterministic hash-based split helpers."""

from __future__ import annotations

import hashlib
import unicodedata

GENDER_LABELS: tuple[str, ...] = ("female", "male")
RACE_LABELS: tuple[str, ...] = ("white", "black", "hispanic", "api", "other")
US_2020_RACE_PRIORS: tuple[float, ...] = (0.5784, 0.1205, 0.1873, 0.0613, 0.0525)

_PREFIXES: frozenset[str] = frozenset({
    "mr", "mrs", "ms", "miss", "mx", "dr", "prof", "professor", "rev", "reverend",
    "sir", "hon", "honorable", "capt", "captain", "col", "colonel", "sgt", "sergeant",
    "lt", "lieutenant",
})

_SUFFIXES: frozenset[str] = frozenset({
    "jr", "sr", "ii", "iii", "iv", "phd", "md", "esq", "esquire", "dds", "dvm", "mba", "cpa",
})

_SURNAME_PARTICLES: frozenset[str] = frozenset({
    "de", "del", "della", "di", "da", "das", "do", "dos", "du",
    "la", "las", "le", "les", "lo", "los",
    "van", "von", "der", "den", "ter", "ten",
    "st", "saint", "san", "santa",
    "al", "el", "ben", "ibn", "abu", "bin", "mac", "mc",
})

_SPECIAL_LATIN: dict[str, str] = {
    "ß": "ss", "ẞ": "ss", "æ": "ae", "Æ": "ae", "œ": "oe", "Œ": "oe",
    "ø": "o", "Ø": "o", "ł": "l", "Ł": "l", "đ": "d", "Đ": "d", "ð": "d", "Ð": "d",
    "þ": "th", "Þ": "th", "ı": "i", "İ": "i",
    "\u2018": "'", "\u2019": "'", "\u201B": "'", "\u02BC": "'", "\u00B4": "'", "\uFF07": "'",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2015": "-", "\u2212": "-", "\uFF0D": "-",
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
            elif not prev_space:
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
            elif not prev_space:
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
    if not text or not text.strip():
        return "", ""

    comma_idx = text.find(",")
    if comma_idx != -1:
        left_raw = text[:comma_idx]
        right_raw = text[comma_idx + 1 :]
        aux = normalize_name(right_raw)
        if aux:
            return _extract_first_given(aux), normalize_name(left_raw)
        return _split_normalized_tokens(normalize_name(left_raw))

    return _split_normalized_tokens(normalize_name(text))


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
    hf = name_split_bucket(norm_first) if norm_first else 0
    hl = name_split_bucket(norm_last) if norm_last else 0
    if hf < 85 and hl < 85:
        return "train"
    if 85 <= hf < 92 and 85 <= hl < 92:
        return "val"
    if hf >= 92 and hl >= 92:
        return "test"
    return "mixed"
