"""On-demand US Census 2020 Block Group / Block (PL 94-171) fetcher and N2DBLK01 cache."""

from __future__ import annotations

import math
import os
import struct
import tempfile
import time
import urllib.request
import zlib
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from name2demo import _name2demo as _rust

_USER_AGENT = "name2demo-geo-fetch/0.1 (+https://github.com/xiyanzhou/name2demo)"
_PL94_BASE_URL = (
    "https://www2.census.gov/programs-surveys/decennial/2020/data/"
    "01-Redistricting_File--PL_94-171"
)

_N2DBLK_MAGIC = b"N2DBLK01"
_N2DBLK_VERSION = 1
_N2DBLK_HEADER_FMT = "<8sIIII"
_N2DBLK_HEADER_BYTES = struct.calcsize(_N2DBLK_HEADER_FMT)  # 24 bytes
_N2DBLK_RECORD_FMT = "<QI4H"
_N2DBLK_RECORD_BYTES = struct.calcsize(_N2DBLK_RECORD_FMT)  # 20 bytes
_SCALE_U16 = 65_535

_RACE_COUNT_COLS = ("white", "black", "hispanic", "api", "other")
_RACE_PROB_COLS = (
    "prob_white",
    "prob_black",
    "prob_hispanic",
    "prob_api",
    "prob_other",
)

# (fips_int, 2-letter abbr, display name, Census PL 94-171 directory)
_STATES: tuple[tuple[int, str, str, str], ...] = (
    (1, "AL", "Alabama", "Alabama"),
    (2, "AK", "Alaska", "Alaska"),
    (4, "AZ", "Arizona", "Arizona"),
    (5, "AR", "Arkansas", "Arkansas"),
    (6, "CA", "California", "California"),
    (8, "CO", "Colorado", "Colorado"),
    (9, "CT", "Connecticut", "Connecticut"),
    (10, "DE", "Delaware", "Delaware"),
    (11, "DC", "District of Columbia", "District_of_Columbia"),
    (12, "FL", "Florida", "Florida"),
    (13, "GA", "Georgia", "Georgia"),
    (15, "HI", "Hawaii", "Hawaii"),
    (16, "ID", "Idaho", "Idaho"),
    (17, "IL", "Illinois", "Illinois"),
    (18, "IN", "Indiana", "Indiana"),
    (19, "IA", "Iowa", "Iowa"),
    (20, "KS", "Kansas", "Kansas"),
    (21, "KY", "Kentucky", "Kentucky"),
    (22, "LA", "Louisiana", "Louisiana"),
    (23, "ME", "Maine", "Maine"),
    (24, "MD", "Maryland", "Maryland"),
    (25, "MA", "Massachusetts", "Massachusetts"),
    (26, "MI", "Michigan", "Michigan"),
    (27, "MN", "Minnesota", "Minnesota"),
    (28, "MS", "Mississippi", "Mississippi"),
    (29, "MO", "Missouri", "Missouri"),
    (30, "MT", "Montana", "Montana"),
    (31, "NE", "Nebraska", "Nebraska"),
    (32, "NV", "Nevada", "Nevada"),
    (33, "NH", "New Hampshire", "New_Hampshire"),
    (34, "NJ", "New Jersey", "New_Jersey"),
    (35, "NM", "New Mexico", "New_Mexico"),
    (36, "NY", "New York", "New_York"),
    (37, "NC", "North Carolina", "North_Carolina"),
    (38, "ND", "North Dakota", "North_Dakota"),
    (39, "OH", "Ohio", "Ohio"),
    (40, "OK", "Oklahoma", "Oklahoma"),
    (41, "OR", "Oregon", "Oregon"),
    (42, "PA", "Pennsylvania", "Pennsylvania"),
    (44, "RI", "Rhode Island", "Rhode_Island"),
    (45, "SC", "South Carolina", "South_Carolina"),
    (46, "SD", "South Dakota", "South_Dakota"),
    (47, "TN", "Tennessee", "Tennessee"),
    (48, "TX", "Texas", "Texas"),
    (49, "UT", "Utah", "Utah"),
    (50, "VT", "Vermont", "Vermont"),
    (51, "VA", "Virginia", "Virginia"),
    (53, "WA", "Washington", "Washington"),
    (54, "WV", "West Virginia", "West_Virginia"),
    (55, "WI", "Wisconsin", "Wisconsin"),
    (56, "WY", "Wyoming", "Wyoming"),
    (72, "PR", "Puerto Rico", "Puerto_Rico"),
)

_STATE_BY_FIPS: dict[int, tuple[int, str, str, str]] = {row[0]: row for row in _STATES}
_STATE_BY_TOKEN: dict[str, tuple[int, str, str, str]] = {}


def _norm_alpha_token(raw: str) -> str:
    return "".join(ch for ch in raw.lower() if ch.isalpha())


for _row in _STATES:
    _fips, _abbr, _name, _dir = _row
    _STATE_BY_TOKEN[_abbr.lower()] = _row
    _STATE_BY_TOKEN[_norm_alpha_token(_name)] = _row
_STATE_BY_TOKEN["washingtondc"] = _STATE_BY_FIPS[11]

_ACTIVE_CACHE_DIR: Path | None = None


def get_geo_cache_dir() -> Path:
    """Return the block-level cache directory (`NAME2DEMO_GEO_CACHE` or `~/.cache/name2demo/geo`)."""
    env_val = os.environ.get("NAME2DEMO_GEO_CACHE", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return Path.home() / ".cache" / "name2demo" / "geo"


def _effective_cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    if _ACTIVE_CACHE_DIR is not None:
        return _ACTIVE_CACHE_DIR
    return get_geo_cache_dir()


def _sync_rust_cache_dir(cache_dir: str | Path | None) -> Path:
    global _ACTIVE_CACHE_DIR
    if cache_dir is None:
        _ACTIVE_CACHE_DIR = None
        resolved = get_geo_cache_dir()
        _rust.set_geo_cache_dir_py(None)
    else:
        resolved = Path(cache_dir).expanduser()
        _ACTIVE_CACHE_DIR = resolved
        _rust.set_geo_cache_dir_py(str(resolved))
    _rust.clear_geo_cache_py()
    return resolved


def set_geo_cache_dir(path: str | Path | None = None) -> Path:
    """Set (or reset with `None`) the block-level cache directory used by Rust and Python."""
    return _sync_rust_cache_dir(path)


def clear_geo_cache() -> None:
    """Clear the in-memory Rust per-state block cache."""
    _rust.clear_geo_cache_py()


def _strip_float_zero_suffix(s: str) -> str:
    if "." in s:
        left, right = s.split(".", 1)
        if left and right and all(ch == "0" for ch in right):
            return left
    return s


def _clean_code_str(raw: Any) -> str | None:
    if raw is None:
        return None
    tn = type(raw).__name__
    if tn in ("NAType", "NaTType"):
        return None
    if hasattr(raw, "item") and not isinstance(raw, (bytes, bytearray, str)):
        raw = raw.item()
        if raw is None:
            return None
    if isinstance(raw, bool):
        raise TypeError("State/geographic code cannot be a bool.")
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, float):
        if math.isnan(raw):
            return None
        if not math.isfinite(raw):
            raise ValueError(f"Numeric geographic code must be finite, got {raw!r}.")
        return str(int(raw)) if raw.is_integer() else str(raw)
    if isinstance(raw, str):
        s = raw.strip().strip("\"'").strip()
        return s if s else None
    raise TypeError(f"Unsupported geographic code type: {type(raw).__name__}")


def _resolve_state_entry(state: str | int) -> tuple[int, str, str, str]:
    s = _clean_code_str(state)
    if s is None:
        raise ValueError(f"Invalid state identifier: {state!r}")

    if len(s) >= 4 and s[:3].lower() == "us-":
        s = s[3:]
    else:
        upper = s.upper()
        if "US" in upper:
            idx = upper.rfind("US")
            prefix = s[:idx]
            if prefix and prefix.isdigit():
                s = s[idx + 2 :]

    s = _strip_float_zero_suffix(s)
    if s.isdigit():
        entry = _STATE_BY_FIPS.get(int(s))
        if entry is not None:
            return entry
        raise ValueError(f"Unknown US state/territory FIPS code: {state!r}")

    tok = _norm_alpha_token(s)
    entry = _STATE_BY_TOKEN.get(tok)
    if entry is not None:
        return entry
    raise ValueError(f"Unknown US state/territory identifier: {state!r}")


def _resolve_states(states: str | int | Iterable[str | int]) -> list[tuple[int, str, str, str]]:
    if isinstance(states, (bytes, bytearray)):
        raise TypeError("`states` cannot be bytes.")
    if isinstance(states, (str, int)) or (
        hasattr(states, "item") and getattr(states, "ndim", 0) == 0
    ):
        s = _clean_code_str(states)
        if s is not None and s.lower() == "all":
            return list(_STATES)
        return [_resolve_state_entry(states)]  # type: ignore[arg-type]

    resolved: list[tuple[int, str, str, str]] = []
    seen_fips: set[int] = set()
    for item in states:
        s = _clean_code_str(item)
        if s is not None and s.lower() == "all":
            for entry in _STATES:
                if entry[0] not in seen_fips:
                    seen_fips.add(entry[0])
                    resolved.append(entry)
        else:
            entry = _resolve_state_entry(item)
            if entry[0] not in seen_fips:
                seen_fips.add(entry[0])
                resolved.append(entry)

    if not resolved:
        raise ValueError("`states` must specify at least one US state/territory or 'all'.")
    return resolved


def quantize_probs_largest_remainder(
    counts: Sequence[float], total: float
) -> tuple[int, int, int, int]:
    """Quantize 5 non-negative values into `u16` counts summing to 65535; return first 4."""
    if len(counts) != 5:
        raise ValueError(f"Expected 5 class values, got {len(counts)}.")
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Population/weight total must be finite and > 0, got {total!r}.")
    exact = [float(c) * _SCALE_U16 / total for c in counts]
    floors = [int(math.floor(x)) for x in exact]
    remainder = _SCALE_U16 - sum(floors)
    if remainder > 0:
        order = sorted(range(5), key=lambda i: (-(exact[i] - floors[i]), i))
        for idx in order[:remainder]:
            floors[idx] += 1
    elif remainder < 0:
        order = sorted(range(5), key=lambda i: ((exact[i] - floors[i]), i))
        for idx in order[: -remainder]:
            if floors[idx] > 0:
                floors[idx] -= 1
    return (floors[0], floors[1], floors[2], floors[3])


def _write_n2dblk(
    out_path: Path,
    state_fips: int,
    bgs: list[tuple[int, int, tuple[int, int, int, int]]],
    blocks: list[tuple[int, int, tuple[int, int, int, int]]],
) -> Path:
    bgs_sorted = sorted(bgs, key=lambda r: r[0])
    blocks_sorted = sorted(blocks, key=lambda r: r[0])

    buf = bytearray()
    buf += struct.pack(
        _N2DBLK_HEADER_FMT,
        _N2DBLK_MAGIC,
        _N2DBLK_VERSION,
        state_fips,
        len(bgs_sorted),
        len(blocks_sorted),
    )

    for section_name, rows in (("block_group", bgs_sorted), ("block", blocks_sorted)):
        prev_key = -1
        for key, pop18, q4 in rows:
            if key <= prev_key:
                raise ValueError(f"Duplicate or non-ascending {section_name} key: {key}")
            if pop18 <= 0:
                raise ValueError(f"Non-positive pop18={pop18} for {section_name} key={key}")
            if sum(q4) > _SCALE_U16:
                raise ValueError(f"Quantized probability sum overflow for {section_name} key={key}")
            prev_key = key
            buf += struct.pack(_N2DBLK_RECORD_FMT, key, pop18, *q4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.stem}_", suffix=".tmp", dir=str(out_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(buf)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _read_n2dblk_header(path: Path) -> tuple[int, int, int] | None:
    try:
        with path.open("rb") as fh:
            hdr = fh.read(_N2DBLK_HEADER_BYTES)
        if len(hdr) != _N2DBLK_HEADER_BYTES:
            return None
        magic, version, state_fips, n_bgs, n_blocks = struct.unpack_from(_N2DBLK_HEADER_FMT, hdr, 0)
        if magic != _N2DBLK_MAGIC or version != _N2DBLK_VERSION:
            return None
        expected_size = _N2DBLK_HEADER_BYTES + _N2DBLK_RECORD_BYTES * (n_bgs + n_blocks)
        if path.stat().st_size != expected_size:
            return None
        return state_fips, n_bgs, n_blocks
    except OSError:
        return None


def _http_range_read(url: str, start: int, end: int, *, timeout: int = 60, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": _USER_AGENT, "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"HTTP Range read failed for {url} [{start}-{end}]") from last_err


def _read_remote_zip_directory(url: str) -> dict[str, tuple[int, int, int, int]]:
    """Return `{member_name: (comp_method, local_header_offset, compressed_size, uncompressed_size)}`."""
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(head_req, timeout=30) as resp:
        total_size = int(resp.headers["Content-Length"])
        accept_ranges = resp.headers.get("Accept-Ranges", "")
        if "bytes" not in accept_ranges.lower():
            raise RuntimeError(f"Server does not advertise HTTP Range support: {accept_ranges!r}")

    tail_len = min(65536, total_size)
    tail = _http_range_read(url, total_size - tail_len, total_size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd == -1:
        raise RuntimeError(f"Could not locate ZIP End of Central Directory in {url}")

    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
    cd = _http_range_read(url, cd_offset, cd_offset + cd_size - 1)

    entries: dict[str, tuple[int, int, int, int]] = {}
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        (comp_method,) = struct.unpack_from("<H", cd, pos + 10)
        comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack_from("<IIHHH", cd, pos + 20)
        (lh_off,) = struct.unpack_from("<I", cd, pos + 42)
        fname = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        if comp_method not in (0, 8):
            raise RuntimeError(f"Unsupported ZIP compression method {comp_method} for {fname}")
        entries[fname] = (comp_method, lh_off, comp_sz, uncomp_sz)
        pos += 46 + fn_len + ex_len + cm_len
    return entries


def _stream_remote_zip_lines(
    url: str,
    entries: dict[str, tuple[int, int, int, int]],
    member: str,
    *,
    retries: int = 3,
) -> Iterable[str]:
    comp_method, lh_off, comp_sz, _ = entries[member]
    lh = _http_range_read(url, lh_off, lh_off + 255)
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid ZIP local file header for {member}")
    l_fn, l_ex = struct.unpack_from("<HH", lh, 26)
    data_off = lh_off + 30 + l_fn + l_ex

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": _USER_AGENT,
                    "Range": f"bytes={data_off}-{data_off + comp_sz - 1}",
                },
            )
            decomp = zlib.decompressobj(-zlib.MAX_WBITS) if comp_method == 8 else None
            rem = b""
            with urllib.request.urlopen(req, timeout=240) as resp:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    data = decomp.decompress(chunk) if decomp is not None else chunk
                    if not data:
                        continue
                    parts = (rem + data).split(b"\n")
                    rem = parts.pop()
                    for raw_line in parts:
                        yield raw_line.decode("latin1").rstrip("\r")
            tail_data = decomp.flush() if decomp is not None else b""
            if rem or tail_data:
                for raw_line in (rem + tail_data).split(b"\n"):
                    if raw_line:
                        yield raw_line.decode("latin1").rstrip("\r")
            return
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed streaming {member} after {retries} attempts") from last_err


def _fetch_single_state(
    entry: tuple[int, str, str, str],
    *,
    target_dir: Path,
    include_blocks: bool,
    overwrite: bool,
) -> Path:
    state_fips, abbr, _, census_dir = entry
    out_path = target_dir / f"{state_fips:02d}.n2dblk"
    if out_path.exists() and not overwrite:
        hdr = _read_n2dblk_header(out_path)
        if hdr is not None and hdr[0] == state_fips and (not include_blocks or hdr[2] > 0):
            return out_path

    st = abbr.lower()
    url = f"{_PL94_BASE_URL}/{census_dir}/{st}2020.pl.zip"
    entries = _read_remote_zip_directory(url)
    geo_member = f"{st}geo2020.pl"
    seg2_member = f"{st}000022020.pl"
    for member in (geo_member, seg2_member):
        if member not in entries:
            raise RuntimeError(f"Expected member {member!r} not found in {url}")

    target_sumlevs = ("150", "750") if include_blocks else ("150",)
    wanted: dict[str, tuple[str, int]] = {}
    for line in _stream_remote_zip_lines(url, entries, geo_member):
        p = line.split("|", 11)
        if len(p) < 10:
            continue
        sl, geocomp, lrn, geocode = p[2], p[4], p[7], p[9]
        if sl in target_sumlevs and geocomp == "00":
            wanted[lrn] = (sl, int(geocode))

    bgs: list[tuple[int, int, tuple[int, int, int, int]]] = []
    blocks: list[tuple[int, int, tuple[int, int, int, int]]] = []

    for line in _stream_remote_zip_lines(url, entries, seg2_member):
        p = line.split("|", 88)
        if len(p) < 87:
            continue
        meta = wanted.get(p[4])
        if meta is None:
            continue
        sl, key = meta
        tot = int(p[76])
        if tot <= 0:
            continue
        hisp = int(p[77])
        w = int(p[80])
        b = int(p[81])
        aian = int(p[82])
        asian = int(p[83])
        nhpi = int(p[84])
        sor = int(p[85])
        two = int(p[86])
        api = asian + nhpi
        other = aian + sor + two
        if w + b + hisp + api + other != tot:
            raise ValueError(
                f"PL 94-171 P4 partition mismatch for state={abbr} sl={sl} key={key}: "
                f"{tot} != {w + b + hisp + api + other}"
            )
        q4 = quantize_probs_largest_remainder((w, b, hisp, api, other), tot)
        if sl == "150":
            bgs.append((key, tot, q4))
        else:
            blocks.append((key, tot, q4))

    return _write_n2dblk(out_path, state_fips, bgs, blocks)


def fetch_geo(
    states: str | int | Iterable[str | int],
    *,
    level: str = "block",
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Stream Census 2020 PL 94-171 Block Group & Block P4 priors into `<cache_dir>/<fips>.n2dblk`.

    Uses HTTP Range requests to download only `<st>geo2020.pl` and `<st>000022020.pl`
    without a Census API key. `states` accepts 2-letter postal abbreviations (`"NC"`),
    state FIPS (`"37"`, `37`), state names (`"North Carolina"`), sequences of states,
    or `"all"`.
    """
    norm_level = level.strip().lower().replace("-", "_")
    if norm_level == "block":
        include_blocks = True
    elif norm_level in ("block_group", "bg", "blockgroup"):
        include_blocks = False
    else:
        raise ValueError(f"Unsupported level {level!r}; expected 'block' or 'block_group'.")

    resolved_states = _resolve_states(states)
    target_dir = get_geo_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)

    if len(resolved_states) == 1:
        paths = [
            _fetch_single_state(
                resolved_states[0],
                target_dir=target_dir,
                include_blocks=include_blocks,
                overwrite=overwrite,
            )
        ]
    else:
        max_workers = min(4, len(resolved_states))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _fetch_single_state,
                    entry,
                    target_dir=target_dir,
                    include_blocks=include_blocks,
                    overwrite=overwrite,
                )
                for entry in resolved_states
            ]
            paths = [fut.result() for fut in futures]

    _sync_rust_cache_dir(cache_dir)
    return paths


def _parse_custom_geoid(raw: Any, state_fips: int) -> tuple[str, int]:
    s = _clean_code_str(raw)
    if s is None:
        raise ValueError("GEOID column contains null/empty values.")

    explicit_level: str | None = None
    upper = s.upper()
    if "US" in upper:
        idx = upper.rfind("US")
        prefix = s[:idx]
        if prefix.isdigit():
            if prefix.startswith("150"):
                explicit_level = "block_group"
            elif prefix.startswith("750"):
                explicit_level = "block"
            else:
                raise ValueError(f"Unsupported Census GEOID summary prefix in {raw!r}.")
            s = s[idx + 2 :]

    s = _strip_float_zero_suffix(s)
    if not s.isdigit():
        raise ValueError(f"Expected numeric FIPS/GEOID string, got {raw!r}.")

    if state_fips < 10 and len(s) in (11, 14) and s.startswith(str(state_fips)):
        s = f"0{s}"

    if len(s) == 12:
        level = "block_group"
    elif len(s) == 15:
        level = "block"
    else:
        raise ValueError(
            f"GEOID {raw!r} must be 12 digits (block_group) or 15 digits (block), got {len(s)}."
        )

    if explicit_level is not None and explicit_level != level:
        raise ValueError(f"GEOID {raw!r} prefix does not match {len(s)}-digit code.")

    row_state = int(s[:2])
    if row_state != state_fips:
        raise ValueError(
            f"GEOID {raw!r} belongs to state FIPS {row_state:02d}, "
            f"expected {state_fips:02d}."
        )
    return level, int(s)


def _table_to_columns_and_rows(data: Any) -> tuple[list[str], list[dict[str, Any]]]:
    if hasattr(data, "collect") and callable(data.collect):
        data = data.collect()
    if hasattr(data, "to_dicts") and hasattr(data, "columns"):
        return [str(c) for c in data.columns], data.to_dicts()
    if hasattr(data, "to_dict") and hasattr(data, "columns"):
        cols = [str(c) for c in data.columns]
        return cols, data.to_dict(orient="records")
    if isinstance(data, Mapping):
        cols = [str(k) for k in data.keys()]
        if not cols:
            return [], []
        col_lists = {k: list(v) for k, v in data.items()}
        n = len(col_lists[cols[0]])
        if any(len(col_lists[c]) != n for c in cols):
            raise ValueError("All columns in mapping input must have the same length.")
        rows = [{c: col_lists[c][i] for c in cols} for i in range(n)]
        return cols, rows
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        rows = [dict(r) for r in data]
        cols = list(rows[0].keys()) if rows else []
        return cols, rows
    raise TypeError(
        f"Expected Polars DataFrame/LazyFrame, Pandas DataFrame, or dict; got {type(data).__name__}."
    )


def _find_col(columns: Sequence[str], target: str) -> str | None:
    if target in columns:
        return target
    low = {c.strip().lower(): c for c in columns}
    return low.get(target.strip().lower())


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    tn = type(val).__name__
    if tn in ("NAType", "NaTType"):
        return True
    if hasattr(val, "item") and not isinstance(val, (bytes, bytearray, str)):
        val = val.item()
        if val is None:
            return True
    return isinstance(val, float) and math.isnan(val)


def _to_finite_nonneg_float(val: Any, label: str, geoid: Any) -> float:
    if _is_missing(val) or isinstance(val, bool):
        raise ValueError(f"{label} must be finite and >= 0 for GEOID {geoid!r}, got {val!r}.")
    if hasattr(val, "item") and not isinstance(val, (bytes, bytearray, str)):
        val = val.item()
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric for GEOID {geoid!r}, got {val!r}.") from exc
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{label} must be finite and >= 0 for GEOID {geoid!r}, got {val!r}.")
    return fval


def build_block_cache_from_frame(
    state: str | int,
    data: Any,
    *,
    geoid_col: str = "geoid",
    cache_dir: str | Path | None = None,
) -> Path:
    """Build and register a state `N2DBLK01` cache file directly from an in-memory table.

    Accepts a Polars DataFrame/LazyFrame, Pandas DataFrame, or column mapping with:
    - `geoid_col` containing 12-digit block-group and/or 15-digit block FIPS codes
    - either integer/float counts (`white`, `black`, `hispanic`, `api`, `other`)
      or probabilities (`prob_white`, `prob_black`, `prob_hispanic`, `prob_api`, `prob_other`)
      with optional `pop18` (defaults to `1000` when probabilities are supplied without `pop18`).
    """
    entry = _resolve_state_entry(state)
    state_fips = entry[0]
    cols, rows = _table_to_columns_and_rows(data)

    resolved_geoid = _find_col(cols, geoid_col)
    if resolved_geoid is None:
        raise ValueError(
            f"Column {geoid_col!r} not found in data. Available columns: {cols}"
        )

    count_cols = [_find_col(cols, c) for c in _RACE_COUNT_COLS]
    prob_cols = [_find_col(cols, c) for c in _RACE_PROB_COLS]
    pop_col = _find_col(cols, "pop18")

    has_counts = all(c is not None for c in count_cols)
    has_probs = all(c is not None for c in prob_cols)
    if not has_counts and not has_probs:
        raise ValueError(
            "Data must contain either count columns "
            f"{_RACE_COUNT_COLS} or probability columns {_RACE_PROB_COLS}. "
            f"Available columns: {cols}"
        )

    bgs: list[tuple[int, int, tuple[int, int, int, int]]] = []
    blocks: list[tuple[int, int, tuple[int, int, int, int]]] = []

    for row in rows:
        raw_geoid = row[resolved_geoid]
        level, key = _parse_custom_geoid(raw_geoid, state_fips)

        has_pop = pop_col is not None and not _is_missing(row[pop_col])
        pop18_override = (
            int(round(_to_finite_nonneg_float(row[pop_col], "pop18", raw_geoid)))
            if has_pop
            else None
        )

        if has_counts:
            vals = [
                _to_finite_nonneg_float(row[c], "Race counts", raw_geoid)
                for c in count_cols  # type: ignore[index]
            ]
            total = sum(vals)
            pop18 = pop18_override if pop18_override is not None else int(round(total))
            if pop18 <= 0 or total <= 0.0:
                continue
            q4 = quantize_probs_largest_remainder(vals, total)
        else:
            probs = [
                _to_finite_nonneg_float(row[c], "Race probabilities", raw_geoid)
                for c in prob_cols  # type: ignore[index]
            ]
            psum = sum(probs)
            if psum <= 0.0:
                raise ValueError(
                    f"Race probabilities must have positive sum for GEOID {raw_geoid!r}."
                )
            pop18 = pop18_override if pop18_override is not None else 1000
            if pop18 <= 0:
                continue
            q4 = quantize_probs_largest_remainder(probs, psum)

        if level == "block_group":
            bgs.append((key, pop18, q4))
        else:
            blocks.append((key, pop18, q4))

    target_dir = get_geo_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()
    out_path = target_dir / f"{state_fips:02d}.n2dblk"
    _write_n2dblk(out_path, state_fips, bgs, blocks)
    _sync_rust_cache_dir(cache_dir)
    return out_path


register_geo_table = build_block_cache_from_frame


def geo_cache_info(cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Return metadata and file sizes for cached per-state `N2DBLK01` files."""
    resolved = get_geo_cache_dir() if cache_dir is None else Path(cache_dir).expanduser()
    states_info: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    total_bgs = 0
    total_blocks = 0

    if resolved.exists() and resolved.is_dir():
        for path in sorted(resolved.glob("*.n2dblk")):
            hdr = _read_n2dblk_header(path)
            if hdr is None:
                continue
            st_fips, n_bgs, n_blocks = hdr
            entry = _STATE_BY_FIPS.get(st_fips)
            abbr = entry[1] if entry is not None else f"{st_fips:02d}"
            name = entry[2] if entry is not None else f"FIPS {st_fips:02d}"
            size_bytes = path.stat().st_size
            total_bytes += size_bytes
            total_bgs += n_bgs
            total_blocks += n_blocks
            states_info[abbr] = {
                "state_fips": f"{st_fips:02d}",
                "state_abbr": abbr,
                "state_name": name,
                "path": str(path),
                "size_bytes": size_bytes,
                "block_groups": n_bgs,
                "blocks": n_blocks,
            }

    return {
        "cache_dir": str(resolved),
        "exists": resolved.exists(),
        "n_states": len(states_info),
        "total_bytes": total_bytes,
        "total_block_groups": total_bgs,
        "total_blocks": total_blocks,
        "states": states_info,
    }


def _extract_state_fips_from_code(raw: Any, kind: str) -> int | None:
    s = _clean_code_str(raw)
    if s is None:
        return None
    if kind == "state":
        try:
            return _resolve_state_entry(s)[0]
        except ValueError:
            return None

    upper = s.upper()
    if "US" in upper:
        idx = upper.rfind("US")
        prefix = s[:idx]
        if prefix.isdigit():
            if kind == "county" and prefix.startswith("040"):
                return None
            s = s[idx + 2 :]

    s = _strip_float_zero_suffix(s)
    if not s.isdigit():
        return None

    expected_lens = {
        "block": (15, 14),
        "block_group": (12, 11),
        "tract": (11, 10),
        "county": (5, 4),
    }[kind]
    if len(s) == expected_lens[0]:
        fips = int(s[:2])
    elif len(s) == expected_lens[1]:
        fips = int(s[:1])
        if not (1 <= fips <= 9):
            return None
    else:
        return None
    return fips if fips in _STATE_BY_FIPS else None


def _ensure_states_cached(
    state_fips_set: set[int],
    *,
    cache_dir: str | Path | None = None,
) -> None:
    if not state_fips_set:
        return
    resolved = _effective_cache_dir(cache_dir)
    missing: list[str] = []
    for fips in sorted(state_fips_set):
        entry = _STATE_BY_FIPS.get(fips)
        if entry is None:
            continue
        p = resolved / f"{fips:02d}.n2dblk"
        if not p.exists():
            missing.append(entry[1])
    if missing:
        fetch_target = _ACTIVE_CACHE_DIR if cache_dir is None else cache_dir
        fetch_geo(missing, level="block", cache_dir=fetch_target, overwrite=False)


def _iter_scalar_or_seq(val: Any) -> Iterable[Any] | None:
    if val is None:
        return None
    if isinstance(val, (str, bytes, bytearray, int, float)):
        return (val,)
    if hasattr(val, "to_list"):
        return val.to_list()
    if hasattr(val, "tolist"):
        out = val.tolist()
        return out if isinstance(out, list) else (out,)
    if isinstance(val, Iterable):
        return val
    return (val,)


def ensure_geo_cache_for_inputs(
    *,
    state: Any = None,
    county: Any = None,
    tract: Any = None,
    block_group: Any = None,
    block: Any = None,
    cache_dir: str | Path | None = None,
) -> None:
    """When `block` or `block_group` is supplied, ensure needed state `.n2dblk` files exist."""
    if block is None and block_group is None:
        return

    needed: set[int] = set()
    for kind, val in (
        ("block", block),
        ("block_group", block_group),
        ("tract", tract),
        ("county", county),
        ("state", state),
    ):
        items = _iter_scalar_or_seq(val)
        if items is None:
            continue
        for item in items:
            fips = _extract_state_fips_from_code(item, kind)
            if fips is not None:
                needed.add(fips)

    _ensure_states_cached(needed, cache_dir=cache_dir)
