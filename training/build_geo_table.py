"""Build embedded 2020 US Census geographic and demographic prior tables.

Streams ONLY the required members via HTTP Range requests from official US Census
Bureau 2020 archives (DHC National `us2020.dhc.zip` and PL 94-171 52 State/DC/PR
archives), requiring no Census API key and no multi-gigabyte archive downloads.

Tables built:
1. `assets/geo_census2020.bin` (`N2DGEO01`, 16 bytes/record, uncompressed):
   - DHC Table `P11` (Voting-Age 18+ Hispanic/Latino by Race) for 52 States (`040`),
     3,221 Counties (`050`), and 33,615 inhabited 5-digit ZCTAs (`860`).
2. `assets/geo_tracts2020.bin.zlib` (`N2DTRK01`, 20 bytes/record `<QI4H`, zlib level-9):
   - PL 94-171 Table `P4` (Voting-Age 18+, exact parity with DHC `P11`) for all
     inhabited 11-digit Census Tracts (`SUMLEV 140`, `GEOCOMP == "00"`).
3. `assets/geo_p12_2020.bin.zlib` (`N2DP1201`, zlib level-9):
   - DHC Tables `P12H..P12O` (Sex by Age by Race/Ethnicity, all ages):
     * US National (`key=0`, `SUMLEV 010`) + 52 States (`key=1..72`, `SUMLEV 040`):
       468 bytes/record (`<II230H`) storing 5 races x 2 sexes x 23 age bins.
     * 3,221 Counties (`key=1001..72153`, `SUMLEV 050`):
       208 bytes/record (`<II100H`) storing 5 races x 2 sexes x 10 collapsed age bins.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import struct
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Callable, Iterator, Sequence, TypeVar

DHC_NATIONAL_ZIP_URL = (
    "https://www2.census.gov/programs-surveys/decennial/2020/data/"
    "demographic-and-housing-characteristics-file/National/us2020.dhc.zip"
)
PL94_BASE_URL = (
    "https://www2.census.gov/programs-surveys/decennial/2020/data/"
    "01-Redistricting_File--PL_94-171"
)
USER_AGENT = "name2demo-geo-builder/0.1 (+https://github.com/xiyanzhou/name2demo)"

MAGIC = b"N2DGEO01"
TRACTS_MAGIC = b"N2DTRK01"
P12_MAGIC = b"N2DP1201"
FORMAT_VERSION = 1
SCALE_U16 = 65535

# name2demo-v1 training prior (2020 US Census all-ages 5-class OMB taxonomy)
PI_MODEL: tuple[float, ...] = (0.5784, 0.1205, 0.1873, 0.0613, 0.0525)
RACE_LABELS: tuple[str, ...] = ("white", "black", "hispanic", "api", "other")

PL94_STATE_DIRS: dict[str, tuple[str, int]] = {
    "al": ("Alabama", 1),
    "ak": ("Alaska", 2),
    "az": ("Arizona", 4),
    "ar": ("Arkansas", 5),
    "ca": ("California", 6),
    "co": ("Colorado", 8),
    "ct": ("Connecticut", 9),
    "de": ("Delaware", 10),
    "dc": ("District_of_Columbia", 11),
    "fl": ("Florida", 12),
    "ga": ("Georgia", 13),
    "hi": ("Hawaii", 15),
    "id": ("Idaho", 16),
    "il": ("Illinois", 17),
    "in": ("Indiana", 18),
    "ia": ("Iowa", 19),
    "ks": ("Kansas", 20),
    "ky": ("Kentucky", 21),
    "la": ("Louisiana", 22),
    "me": ("Maine", 23),
    "md": ("Maryland", 24),
    "ma": ("Massachusetts", 25),
    "mi": ("Michigan", 26),
    "mn": ("Minnesota", 27),
    "ms": ("Mississippi", 28),
    "mo": ("Missouri", 29),
    "mt": ("Montana", 30),
    "ne": ("Nebraska", 31),
    "nv": ("Nevada", 32),
    "nh": ("New_Hampshire", 33),
    "nj": ("New_Jersey", 34),
    "nm": ("New_Mexico", 35),
    "ny": ("New_York", 36),
    "nc": ("North_Carolina", 37),
    "nd": ("North_Dakota", 38),
    "oh": ("Ohio", 39),
    "ok": ("Oklahoma", 40),
    "or": ("Oregon", 41),
    "pa": ("Pennsylvania", 42),
    "pr": ("Puerto_Rico", 72),
    "ri": ("Rhode_Island", 44),
    "sc": ("South_Carolina", 45),
    "sd": ("South_Dakota", 46),
    "tn": ("Tennessee", 47),
    "tx": ("Texas", 48),
    "ut": ("Utah", 49),
    "vt": ("Vermont", 50),
    "va": ("Virginia", 51),
    "wa": ("Washington", 53),
    "wv": ("West_Virginia", 54),
    "wi": ("Wisconsin", 55),
    "wy": ("Wyoming", 56),
}

P12_AGE_BINS_23: tuple[str, ...] = (
    "0-4",
    "5-9",
    "10-14",
    "15-17",
    "18-19",
    "20",
    "21",
    "22-24",
    "25-29",
    "30-34",
    "35-39",
    "40-44",
    "45-49",
    "50-54",
    "55-59",
    "60-61",
    "62-64",
    "65-66",
    "67-69",
    "70-74",
    "75-79",
    "80-84",
    "85+",
)
P12_COUNTY_BIN_GROUPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (8,),
    (9,),
    (10, 11),
    (12, 13),
    (14, 15, 16),
    (17, 18, 19),
    (20, 21),
    (22,),
)
P12_COUNTY_BINS_10: tuple[str, ...] = (
    "0-17",
    "18-24",
    "25-29",
    "30-34",
    "35-44",
    "45-54",
    "55-64",
    "65-74",
    "75-84",
    "85+",
)

TRACT_SPOT_CHECK_KEYS: list[tuple[tuple[str, ...], str]] = [
    (("37063000101",), "Durham County, NC (Tract 1.01)"),
    (("37063001501", "37063001502", "37063001503", "37063000200"), "Durham County, NC (Duke / Central)"),
    (("06037207301", "06037207303", "06037207304", "06037101110"), "Los Angeles County, CA"),
    (("36061013700", "36061000201"), "New York County, NY (Manhattan)"),
    (("25017353700", "25017353800", "25017300100"), "Middlesex County, MA (Cambridge area)"),
]

P12_SPOT_CHECK_KEYS: list[tuple[str, int, str]] = [
    ("us", 0, "United States (50 States + DC)"),
    ("state", 6, "California"),
    ("state", 37, "North Carolina"),
    ("county", 37063, "Durham County, NC"),
    ("county", 6037, "Los Angeles County, CA"),
]

_T = TypeVar("_T")

SPOT_CHECK_KEYS: list[tuple[str, str, str]] = [
    ("state", "06", "California"),
    ("state", "37", "North Carolina"),
    ("county", "37063", "Durham County, NC"),
    ("county", "06037", "Los Angeles County, CA"),
    ("zip", "02138", "Cambridge, MA (Harvard)"),
    ("zip", "10027", "Harlem / Morningside Heights, NY"),
    ("zip", "27601", "Downtown Raleigh, NC"),
    ("zip", "90210", "Beverly Hills, CA"),
]


def _run_with_retries(fn: Callable[[], _T], *, label: str, retries: int = 4) -> _T:
    """Execute a network streaming task with exponential-backoff retries."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
            else:
                raise RuntimeError(f"Failed {label} after {retries} attempts") from last_err
    raise AssertionError("unreachable")


def _http_range_read(url: str, start: int, end: int, *, timeout: int = 60, retries: int = 4) -> bytes:
    def _once() -> bytes:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    return _run_with_retries(_once, label=f"HTTP Range {start}-{end} on {url}", retries=retries)


def _read_remote_zip_directory(url: str, *, retries: int = 4) -> dict[str, tuple[int, int, int]]:
    """Return `{member_name: (local_header_offset, compressed_size, uncompressed_size)}`."""

    def _head_size() -> int:
        head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(head_req, timeout=30) as resp:
            total_size = int(resp.headers["Content-Length"])
            accept_ranges = resp.headers.get("Accept-Ranges", "")
            if "bytes" not in accept_ranges.lower():
                raise RuntimeError(f"Server does not advertise HTTP Range support: {accept_ranges!r}")
            return total_size

    total_size = _run_with_retries(_head_size, label=f"HEAD {url}", retries=retries)

    tail_len = min(65536, total_size)
    tail = _http_range_read(url, total_size - tail_len, total_size - 1, retries=retries)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd == -1:
        raise RuntimeError("Could not locate ZIP End of Central Directory (EOCD) record.")

    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
    cd = _http_range_read(url, cd_offset, cd_offset + cd_size - 1, retries=retries)

    entries: dict[str, tuple[int, int, int]] = {}
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method, = struct.unpack_from("<H", cd, pos + 10)
        comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack_from("<IIHHH", cd, pos + 20)
        lh_off, = struct.unpack_from("<I", cd, pos + 42)
        fname = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        if comp_method != 8:
            raise RuntimeError(f"Unexpected ZIP compression method {comp_method} for {fname}")
        entries[fname] = (lh_off, comp_sz, uncomp_sz)
        pos += 46 + fn_len + ex_len + cm_len
    return entries


def _stream_remote_zip_lines_once(
    url: str,
    entries: dict[str, tuple[int, int, int]],
    member: str,
) -> Iterator[str]:
    """Stream-decompress a single deflated ZIP member once via HTTP Range."""
    lh_off, comp_sz, _ = entries[member]
    lh = _http_range_read(url, lh_off, lh_off + 127)
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid ZIP local file header for {member}")
    l_fn, l_ex = struct.unpack_from("<HH", lh, 26)
    data_off = lh_off + 30 + l_fn + l_ex

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Range": f"bytes={data_off}-{data_off + comp_sz - 1}",
        },
    )
    decomp = zlib.decompressobj(-zlib.MAX_WBITS)
    rem = b""
    with urllib.request.urlopen(req, timeout=240) as resp:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            data = decomp.decompress(chunk)
            if not data:
                continue
            parts = (rem + data).split(b"\n")
            rem = parts.pop()
            for raw_line in parts:
                yield raw_line.decode("latin1").rstrip("\r")
    tail_data = decomp.flush()
    if rem or tail_data:
        for raw_line in (rem + tail_data).split(b"\n"):
            if raw_line:
                yield raw_line.decode("latin1").rstrip("\r")


def _stream_remote_zip_lines(
    url: str,
    entries: dict[str, tuple[int, int, int]],
    member: str,
    *,
    retries: int = 3,
) -> Iterator[str]:
    """Stream-decompress a single deflated ZIP member via HTTP Range without saving the archive."""
    # Backwards-compatible helper: yields lines in a single pass. Callers wanting
    # whole-member idempotent retries should wrap the consuming function with `_run_with_retries`.
    del retries
    return _stream_remote_zip_lines_once(url, entries, member)


def quantize_probs_largest_remainder(
    counts: Sequence[int],
    total: int | None = None,
    *,
    drop_last: bool = True,
) -> tuple[int, ...]:
    """Quantize `N` non-negative counts into `u16` values summing to exactly 65535.

    When `drop_last=True` (default, for 5-class race vectors), returns the first `N - 1`
    values so the final class is reconstructed as `65535 - sum(result)`. Set
    `drop_last=False` to return all `N` quantized `u16` values (e.g. `P12` cells).
    """
    n = len(counts)
    if n == 0:
        raise ValueError("Cannot quantize an empty sequence of counts")
    tot = sum(counts) if total is None else total
    if tot <= 0:
        raise ValueError(f"Cannot quantize non-positive population total={tot}")
    exact = [c * SCALE_U16 / tot for c in counts]
    floors = [int(math.floor(x)) for x in exact]
    remainder = SCALE_U16 - sum(floors)
    if remainder > 0:
        # Largest-remainder allocation (tie-break deterministically by bin index)
        order = sorted(range(n), key=lambda i: (-(exact[i] - floors[i]), i))
        for idx in order[:remainder]:
            floors[idx] += 1
    assert sum(floors) == SCALE_U16
    assert all(0 <= v <= SCALE_U16 for v in floors)
    return tuple(floors[:-1] if drop_last else floors)


def decode_u16_probs(q4: tuple[int, int, int, int]) -> list[float]:
    q_other = SCALE_U16 - sum(q4)
    return [v / SCALE_U16 for v in (*q4, q_other)]


def _parse_p4_or_p11_row(cols: list[str], label: str) -> tuple[int, tuple[int, int, int, int, int]]:
    """Parse PL 94-171 Table P4 / DHC Table P11 columns 76..86 into `(pop18, (w, b, h, api, other))`."""
    tot = int(cols[76])    # P4_001N / P11_001N: Total 18+
    hisp = int(cols[77])   # P4_002N / P11_002N: Hispanic or Latino
    w = int(cols[80])      # P4_005N / P11_005N: NH White alone
    b = int(cols[81])      # P4_006N / P11_006N: NH Black alone
    aian = int(cols[82])   # P4_007N / P11_007N: NH AIAN alone
    asian = int(cols[83])  # P4_008N / P11_008N: NH Asian alone
    nhpi = int(cols[84])   # P4_009N / P11_009N: NH NHPI alone
    sor = int(cols[85])    # P4_010N / P11_010N: NH Some Other Race alone
    two = int(cols[86])    # P4_011N / P11_011N: NH Two or More Races

    api = asian + nhpi
    other = aian + sor + two
    if tot != w + b + hisp + api + other:
        raise ValueError(
            f"Partition mismatch for {label}: tot={tot} vs sum={w + b + hisp + api + other}"
        )
    return (tot, (w, b, hisp, api, other))


def _load_existing_bin_states(census_bin: Path) -> dict[int, tuple[int, tuple[int, int, int, int]]]:
    """Read `(pop18, q4)` state records from `assets/geo_census2020.bin` (`N2DGEO01`)."""
    raw = census_bin.read_bytes()
    magic, version, n_st, _, _, _ = struct.unpack_from("<8sIIII8s", raw, 0)
    if magic != MAGIC or version != FORMAT_VERSION:
        raise RuntimeError(f"Invalid N2DGEO01 binary at {census_bin}")
    out: dict[int, tuple[int, tuple[int, int, int, int]]] = {}
    offset = 32
    for _ in range(n_st):
        key, pop18, q0, q1, q2, q3 = struct.unpack_from("<II4H", raw, offset)
        offset += 16
        out[key] = (pop18, (q0, q1, q2, q3))
    return out


def _fetch_dhc_p11_state_counts(url: str = DHC_NATIONAL_ZIP_URL) -> dict[int, tuple[int, tuple[int, int, int, int, int]]]:
    """Stream DHC `usgeo2020.dhc` + `us000062020.dhc` for exact `SUMLEV 040` state P11 counts."""
    entries = _read_remote_zip_directory(url)

    def _read_geo() -> dict[str, int]:
        wanted: dict[str, int] = {}
        for line in _stream_remote_zip_lines_once(url, entries, "usgeo2020.dhc"):
            p = line.split("|", 11)
            if p[2] == "040" and p[3] == "00" and p[4] == "00":
                wanted[p[7]] = int(p[9])
        if len(wanted) != 52:
            raise RuntimeError(f"Expected 52 DHC SUMLEV 040 rows, got {len(wanted)}")
        return wanted

    wanted = _run_with_retries(_read_geo, label="DHC usgeo2020.dhc SUMLEV 040")

    def _read_p11() -> dict[int, tuple[int, tuple[int, int, int, int, int]]]:
        states: dict[int, tuple[int, tuple[int, int, int, int, int]]] = {}
        for line in _stream_remote_zip_lines_once(url, entries, "us000062020.dhc"):
            p = line.split("|", 88)
            st_fips = wanted.get(p[4])
            if st_fips is not None:
                states[st_fips] = _parse_p4_or_p11_row(p, f"DHC P11 state={st_fips}")
        if len(states) != 52:
            raise RuntimeError(f"Expected 52 DHC P11 state rows, got {len(states)}")
        return states

    return _run_with_retries(_read_p11, label="DHC us000062020.dhc P11 states")


def _parse_state_pl_tracts(
    st: str,
    state_dir: str,
    expected_fips: int,
) -> tuple[
    int,
    tuple[int, tuple[int, int, int, int, int]],
    dict[int, tuple[int, tuple[int, int, int, int, int]]],
    int,
]:
    """Stream `<st>geo2020.pl` and `<st>000022020.pl` for one state/DC/PR."""
    url = f"{PL94_BASE_URL}/{state_dir}/{st}2020.pl.zip"
    geo_member = f"{st}geo2020.pl"
    seg2_member = f"{st}000022020.pl"

    def _once() -> tuple[
        int,
        tuple[int, tuple[int, int, int, int, int]],
        dict[int, tuple[int, tuple[int, int, int, int, int]]],
        int,
    ]:
        entries = _read_remote_zip_directory(url)
        if geo_member not in entries or seg2_member not in entries:
            raise RuntimeError(f"Missing expected members in {url}: {list(entries)}")

        state_lrn: str | None = None
        tracts_wanted: dict[str, int] = {}
        for line in _stream_remote_zip_lines_once(url, entries, geo_member):
            p = line.split("|", 11)
            sl, geovar, geocomp, lrn, geocode = p[2], p[3], p[4], p[7], p[9]
            if sl == "040" and geovar == "00" and geocomp == "00":
                if state_lrn is not None or int(geocode) != expected_fips:
                    raise RuntimeError(
                        f"Unexpected SUMLEV 040 row in {st}: geocode={geocode!r}, expected={expected_fips}"
                    )
                state_lrn = lrn
            elif sl == "140" and geocomp == "00":
                if geovar != "00":
                    raise RuntimeError(f"Unexpected GEOVAR={geovar!r} on SUMLEV 140 in {st}: {geocode!r}")
                if len(geocode) != 11 or int(geocode[:2]) != expected_fips:
                    raise RuntimeError(f"Malformed 11-digit tract code in {st}: {geocode!r}")
                tracts_wanted[lrn] = int(geocode)

        if state_lrn is None or not tracts_wanted:
            raise RuntimeError(f"Missing state/tract geo rows in {st}")

        state_counts: tuple[int, tuple[int, int, int, int, int]] | None = None
        tracts: dict[int, tuple[int, tuple[int, int, int, int, int]]] = {}
        uninhabited = 0
        for line in _stream_remote_zip_lines_once(url, entries, seg2_member):
            p = line.split("|", 88)
            lrn = p[4]
            if lrn == state_lrn:
                state_counts = _parse_p4_or_p11_row(p, f"PL P4 state={st}")
                continue
            tract_key = tracts_wanted.get(lrn)
            if tract_key is None:
                continue
            tot, counts5 = _parse_p4_or_p11_row(p, f"PL P4 tract={tract_key:011d}")
            if tot == 0:
                uninhabited += 1
                continue
            if tract_key in tracts:
                raise RuntimeError(f"Duplicate tract key {tract_key:011d}")
            tracts[tract_key] = (tot, counts5)

        if state_counts is None:
            raise RuntimeError(f"Missing Table P4 state row for {st}")

        # Verify inhabited tracts sum exactly to the SUMLEV 040 state total on all 5 races.
        tract_tot = sum(v[0] for v in tracts.values())
        tract_c5 = tuple(sum(v[1][i] for v in tracts.values()) for i in range(5))
        if (tract_tot, tract_c5) != state_counts:
            raise RuntimeError(
                f"State {st} tract sum {(tract_tot, tract_c5)} != SUMLEV 040 {state_counts}"
            )
        return expected_fips, state_counts, tracts, uninhabited

    return _run_with_retries(_once, label=f"PL 94-171 state={st}", retries=4)


def build_tracts_table(
    out_zlib: Path,
    *,
    census_bin: Path | None = None,
    p11_state_counts: dict[int, tuple[int, tuple[int, int, int, int, int]]] | None = None,
    verify_p11_network: bool = True,
    max_workers: int = 8,
) -> dict:
    """Build `assets/geo_tracts2020.bin.zlib` (`N2DTRK01`) from 52 PL 94-171 state archives."""
    t0 = time.perf_counter()
    print(f"[build_tracts_table] Streaming PL 94-171 state archives (52 states, workers={max_workers})...")

    all_tracts: dict[int, tuple[int, tuple[int, int, int, int, int]]] = {}
    p4_states: dict[int, tuple[int, tuple[int, int, int, int, int]]] = {}
    uninhabited_total = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_parse_state_pl_tracts, st, state_dir, fips): st
            for st, (state_dir, fips) in sorted(PL94_STATE_DIRS.items())
        }
        for fut in as_completed(futures):
            st = futures[fut]
            st_fips, st_counts, st_tracts, st_uninhabited = fut.result()
            p4_states[st_fips] = st_counts
            all_tracts.update(st_tracts)
            uninhabited_total += st_uninhabited
            print(
                f"  [PL {st.upper()}] fips={st_fips:02d} tracts={len(st_tracts):>5,d} "
                f"(uninhabited={st_uninhabited:>3d}) pop18={st_counts[0]:>10,d}"
            )

    if len(p4_states) != 52:
        raise RuntimeError(f"Expected 52 states, got {len(p4_states)}")

    # Verify exact single-person parity against assets/geo_census2020.bin & DHC Table P11.
    if census_bin is not None and census_bin.exists():
        bin_states = _load_existing_bin_states(census_bin)
        assert set(bin_states) == set(p4_states), "State FIPS mismatch vs geo_census2020.bin"
        for fips, (tot, c5) in p4_states.items():
            bin_pop18, bin_q4 = bin_states[fips]
            if tot != bin_pop18 or quantize_probs_largest_remainder(c5, tot) != bin_q4:
                raise RuntimeError(f"State {fips:02d} PL P4 != geo_census2020.bin")
        print("[build_tracts_table] Verified exact P4 match against geo_census2020.bin on all 52 states.")

    if p11_state_counts is None and verify_p11_network:
        p11_state_counts = _fetch_dhc_p11_state_counts()
    if p11_state_counts is not None:
        assert set(p11_state_counts) == set(p4_states), "State FIPS mismatch vs DHC P11"
        for fips, p4_val in p4_states.items():
            if p4_val != p11_state_counts[fips]:
                raise RuntimeError(
                    f"State {fips:02d} PL P4 {p4_val} != DHC P11 {p11_state_counts[fips]}"
                )
        print("[build_tracts_table] Verified exact single-person integer parity (PL P4 == DHC P11) on all 52 states.")

    tracts_sorted = sorted(all_tracts.items())
    buf = bytearray()
    buf += struct.pack("<8sIII", TRACTS_MAGIC, FORMAT_VERSION, len(tracts_sorted), 0)
    assert len(buf) == 20

    max_quant_err = 0.0
    zero_cell_rows = 0
    quant_lookup: dict[int, tuple[int, tuple[int, int, int, int]]] = {}
    prev_key = -1
    for key, (pop18, counts5) in tracts_sorted:
        assert key > prev_key, f"Non-monotonic tract key {key} <= {prev_key}"
        prev_key = key
        if any(c == 0 for c in counts5):
            zero_cell_rows += 1
        q4 = quantize_probs_largest_remainder(counts5, pop18)
        buf += struct.pack("<QI4H", key, pop18, *q4)
        quant_lookup[key] = (pop18, q4)
        dec = decode_u16_probs(q4)
        for i in range(5):
            err = abs(dec[i] - counts5[i] / pop18)
            if err > max_quant_err:
                max_quant_err = err

    expected_len = 20 + 20 * len(tracts_sorted)
    assert len(buf) == expected_len
    raw_bytes = bytes(buf)
    comp_bytes = zlib.compress(raw_bytes, 9)
    out_zlib.parent.mkdir(parents=True, exist_ok=True)
    out_zlib.write_bytes(comp_bytes)

    verify_tracts_zlib_file(out_zlib)

    spot_checks = []
    for candidates, label in TRACT_SPOT_CHECK_KEYS:
        chosen = next((c for c in candidates if int(c) in all_tracts), None)
        if chosen is None:
            continue
        key = int(chosen)
        pop18, counts5 = all_tracts[key]
        _, q4 = quant_lookup[key]
        spot_checks.append(
            {
                "geo_level": "tract",
                "geo_code": chosen,
                "label": label,
                "pop_18plus": pop18,
                "raw_probs": dict(zip(RACE_LABELS, [round(c / pop18, 6) for c in counts5])),
                "decoded_probs": dict(zip(RACE_LABELS, [round(p, 6) for p in decode_u16_probs(q4)])),
            }
        )

    meta = {
        "format": "N2DTRK01",
        "version": FORMAT_VERSION,
        "header_bytes": 20,
        "record_bytes": 20,
        "uncompressed_bytes": len(raw_bytes),
        "zlib_level9_bytes": len(comp_bytes),
        "uncompressed_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "compressed_sha256": hashlib.sha256(comp_bytes).hexdigest(),
        "source": {
            "agency": "U.S. Census Bureau",
            "release": "2020 Decennial Census Redistricting Data (PL 94-171)",
            "table": "P4 (Voting-Age 18+ Hispanic/Latino by Race)",
            "base_url": PL94_BASE_URL,
            "states_streamed": len(PL94_STATE_DIRS),
            "sumlev_filter": "140",
            "geocomp_filter": "00",
        },
        "counts": {
            "states": len(p4_states),
            "tracts": len(tracts_sorted),
            "tracts_uninhabited_excluded": uninhabited_total,
            "rows_with_zero_class_cell": zero_cell_rows,
        },
        "state_p4_vs_p11_exact_parity": True,
        "max_u16_quantization_abs_error": round(max_quant_err, 9),
        "spot_checks": spot_checks,
    }
    print(
        f"[build_tracts_table] Wrote {out_zlib} ({len(comp_bytes):,} compressed / "
        f"{len(raw_bytes):,} raw bytes, {len(tracts_sorted):,} tracts) in {time.perf_counter() - t0:.1f}s"
    )
    for sc in spot_checks:
        rp = sc["decoded_probs"]
        print(
            f"  tract {sc['geo_code']} ({sc['label']:45s}) pop18={sc['pop_18plus']:>6,d} | "
            f"W={rp['white']:.4f} B={rp['black']:.4f} H={rp['hispanic']:.4f} "
            f"API={rp['api']:.4f} O={rp['other']:.4f}"
        )
    return meta


def _extract_p12_46(cols: list[str], start_col: int, label: str) -> tuple[int, list[int]]:
    """Extract `(race_total, male_23 + female_23)` from one 49-column DHC P12 table."""
    tot = int(cols[start_col])
    male_tot = int(cols[start_col + 1])
    male_bins = [int(cols[start_col + 2 + i]) for i in range(23)]
    female_tot = int(cols[start_col + 25])
    female_bins = [int(cols[start_col + 26 + i]) for i in range(23)]
    if sum(male_bins) != male_tot or sum(female_bins) != female_tot or male_tot + female_tot != tot:
        raise ValueError(f"P12 marginals mismatch for {label} at col {start_col}")
    return tot, male_bins + female_bins


def _collapse_46_to_20(cells_46: Sequence[int]) -> list[int]:
    """Collapse `[male_23, female_23]` into `[male_10, female_10]` for county records."""
    male_10 = [sum(cells_46[i] for i in grp) for grp in P12_COUNTY_BIN_GROUPS]
    female_10 = [sum(cells_46[23 + i] for i in grp) for grp in P12_COUNTY_BIN_GROUPS]
    return male_10 + female_10


def build_p12_table(
    out_zlib: Path,
    *,
    p11_state_counts: dict[int, tuple[int, tuple[int, int, int, int, int]]] | None = None,
    url: str = DHC_NATIONAL_ZIP_URL,
    max_workers: int = 3,
) -> dict:
    """Build `assets/geo_p12_2020.bin.zlib` (`N2DP1201`) from DHC `P12H..P12O`."""
    t0 = time.perf_counter()
    print(f"[build_p12_table] Reading ZIP directory from {url}...")
    entries = _read_remote_zip_directory(url)
    for req_member in ("usgeo2020.dhc", "us000092020.dhc", "us000102020.dhc", "us000112020.dhc"):
        if req_member not in entries:
            raise RuntimeError(f"Expected member {req_member!r} not found in archive.")

    def _read_geo() -> dict[str, tuple[str, int]]:
        wanted: dict[str, tuple[str, int]] = {}
        counts = {"010": 0, "040": 0, "050": 0}
        for line in _stream_remote_zip_lines_once(url, entries, "usgeo2020.dhc"):
            p = line.split("|", 11)
            sl, geovar, geocomp, lrn, geocode = p[2], p[3], p[4], p[7], p[9]
            if sl in ("010", "040", "050") and geovar == "00" and geocomp == "00":
                key = 0 if sl == "010" else int(geocode)
                wanted[lrn] = (sl, key)
                counts[sl] += 1
        if counts != {"010": 1, "040": 52, "050": 3221}:
            raise RuntimeError(f"Unexpected DHC P12 geo counts: {counts}")
        return wanted

    print("[build_p12_table] Streaming usgeo2020.dhc...")
    wanted = _run_with_retries(_read_geo, label="DHC usgeo2020.dhc P12")

    # Stream segments 9, 10, 11 in parallel; each returns {lrn: {table_name: cells_46}}
    def _read_seg(member: str, specs: tuple[tuple[str, int], ...]) -> dict[str, dict[str, list[int]]]:
        def _once() -> dict[str, dict[str, list[int]]]:
            out: dict[str, dict[str, list[int]]] = {}
            for line in _stream_remote_zip_lines_once(url, entries, member):
                p = line.split("|")
                lrn = p[4]
                if lrn not in wanted:
                    continue
                row: dict[str, list[int]] = {}
                for tbl_name, col_start in specs:
                    _, cells_46 = _extract_p12_46(p, col_start, f"{tbl_name} lrn={lrn}")
                    row[tbl_name] = cells_46
                out[lrn] = row
            if len(out) != len(wanted):
                raise RuntimeError(f"{member} matched {len(out)} rows, expected {len(wanted)}")
            return out

        return _run_with_retries(_once, label=f"DHC {member}")

    seg_specs = (
        ("us000092020.dhc", (("P12H", 201),)),
        (
            "us000102020.dhc",
            (("P12I", 5), ("P12J", 54), ("P12K", 103), ("P12L", 152), ("P12M", 201)),
        ),
        ("us000112020.dhc", (("P12N", 5), ("P12O", 54))),
    )
    print(f"[build_p12_table] Streaming segments 09, 10, 11 in parallel (workers={max_workers})...")
    seg_results: list[dict[str, dict[str, list[int]]]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_read_seg, m, specs) for m, specs in seg_specs]
        for fut in futs:
            seg_results.append(fut.result())

    states_raw: dict[int, list[list[int]]] = {}
    counties_raw: dict[int, list[list[int]]] = {}
    for lrn, (sl, key) in wanted.items():
        merged: dict[str, list[int]] = {}
        for seg_map in seg_results:
            merged.update(seg_map[lrn])
        # Canonical race order: [white, black, hispanic, api, other]
        races_5 = [
            merged["P12I"],
            merged["P12J"],
            merged["P12H"],
            [a + b for a, b in zip(merged["P12L"], merged["P12M"])],
            [a + b + c for a, b, c in zip(merged["P12K"], merged["P12N"], merged["P12O"])],
        ]
        if sl in ("010", "040"):
            states_raw[key] = races_5
        else:
            counties_raw[key] = races_5

    # Verify US National total == 331,449,281 and equals sum(50 States + DC) cell-by-cell.
    us_total = sum(sum(r) for r in states_raw[0])
    if us_total != 331_449_281:
        raise RuntimeError(f"Expected US SUMLEV 010 total 331,449,281, got {us_total:,}")
    for r_idx in range(5):
        for c_idx in range(46):
            st50_cell = sum(states_raw[k][r_idx][c_idx] for k in states_raw if k not in (0, 72))
            if st50_cell != states_raw[0][r_idx][c_idx]:
                raise RuntimeError(
                    f"SUMLEV 010 cell mismatch at race={r_idx} cell={c_idx}: "
                    f"{states_raw[0][r_idx][c_idx]} vs sum(50+DC)={st50_cell}"
                )

    # Verify 18+ sum across bins 4..22 matches P11 (258,343,281 for US 50+DC, plus per-state if given).
    us_18plus_from_p12 = sum(
        states_raw[0][r][b] + states_raw[0][r][23 + b]
        for r in range(5)
        for b in range(4, 23)
    )
    if us_18plus_from_p12 != 258_343_281:
        raise RuntimeError(f"P12 18+ US total {us_18plus_from_p12:,} != 258,343,281")
    if p11_state_counts is not None:
        for st_fips, (p11_pop18, p11_c5) in p11_state_counts.items():
            for r in range(5):
                p12_r18 = sum(states_raw[st_fips][r][b] + states_raw[st_fips][r][23 + b] for b in range(4, 23))
                if p12_r18 != p11_c5[r]:
                    raise RuntimeError(
                        f"State {st_fips:02d} race={r} P12 18+ {p12_r18} != P11 {p11_c5[r]}"
                    )
            assert sum(sum(rr) for rr in states_raw[st_fips]) >= p11_pop18

    # Quantize national fallback vectors first (46-bin for states, 20-bin for counties).
    nat_q46 = [
        quantize_probs_largest_remainder(states_raw[0][r], drop_last=False) for r in range(5)
    ]
    nat_20 = [_collapse_46_to_20(states_raw[0][r]) for r in range(5)]
    nat_q20 = [
        quantize_probs_largest_remainder(nat_20[r], drop_last=False) for r in range(5)
    ]

    states_sorted = sorted(states_raw.items())
    counties_sorted = sorted(counties_raw.items())
    assert len(states_sorted) == 53 and len(counties_sorted) == 3221

    buf = bytearray()
    buf += struct.pack("<8sIII", P12_MAGIC, FORMAT_VERSION, len(states_sorted), len(counties_sorted))
    assert len(buf) == 20

    fallback_counts = {"state_race_cells": 0, "county_race_cells": 0}
    quant_states: dict[int, tuple[int, tuple[int, ...]]] = {}
    quant_counties: dict[int, tuple[int, tuple[int, ...]]] = {}

    for key, races_5 in states_sorted:
        pop_total = sum(sum(cells) for cells in races_5)
        cells_230: list[int] = []
        for r in range(5):
            r_tot = sum(races_5[r])
            if r_tot == 0:
                fallback_counts["state_race_cells"] += 1
                cells_230.extend(nat_q46[r])
            else:
                cells_230.extend(quantize_probs_largest_remainder(races_5[r], r_tot, drop_last=False))
        assert len(cells_230) == 230
        buf += struct.pack("<II230H", key, pop_total, *cells_230)
        quant_states[key] = (pop_total, tuple(cells_230))

    for key, races_5 in counties_sorted:
        pop_total = sum(sum(cells) for cells in races_5)
        cells_100: list[int] = []
        for r in range(5):
            collapsed = _collapse_46_to_20(races_5[r])
            r_tot = sum(collapsed)
            if r_tot == 0:
                fallback_counts["county_race_cells"] += 1
                cells_100.extend(nat_q20[r])
            else:
                cells_100.extend(quantize_probs_largest_remainder(collapsed, r_tot, drop_last=False))
        assert len(cells_100) == 100
        buf += struct.pack("<II100H", key, pop_total, *cells_100)
        quant_counties[key] = (pop_total, tuple(cells_100))

    expected_len = 20 + len(states_sorted) * 468 + len(counties_sorted) * 208
    assert len(buf) == expected_len
    raw_bytes = bytes(buf)
    comp_bytes = zlib.compress(raw_bytes, 9)
    out_zlib.parent.mkdir(parents=True, exist_ok=True)
    out_zlib.write_bytes(comp_bytes)

    verify_p12_zlib_file(out_zlib)

    spot_checks = []
    for level, key, label in P12_SPOT_CHECK_KEYS:
        if level in ("us", "state"):
            pop_tot, flat = quant_states[key]
            stride, n_bins = 46, 23
            raw_races = states_raw[key]
        else:
            pop_tot, flat = quant_counties[key]
            stride, n_bins = 20, 10
            raw_races = [_collapse_46_to_20(c) for c in counties_raw[key]]
        race_summary = {}
        for r_idx, r_name in enumerate(RACE_LABELS):
            r_cells = flat[r_idx * stride : (r_idx + 1) * stride]
            male_share = sum(r_cells[:n_bins]) / SCALE_U16
            under18_share = (
                sum(r_cells[:4]) + sum(r_cells[n_bins : n_bins + 4])
                if n_bins == 23
                else (r_cells[0] + r_cells[n_bins])
            ) / SCALE_U16
            race_summary[r_name] = {
                "pop_total": sum(raw_races[r_idx]),
                "male_share": round(male_share, 4),
                "under18_share": round(under18_share, 4),
            }
        spot_checks.append(
            {
                "geo_level": level,
                "geo_code": f"{key:05d}" if level == "county" else f"{key:02d}",
                "label": label,
                "pop_total": pop_tot,
                "by_race": race_summary,
            }
        )

    meta = {
        "format": "N2DP1201",
        "version": FORMAT_VERSION,
        "header_bytes": 20,
        "state_record_bytes": 468,
        "county_record_bytes": 208,
        "uncompressed_bytes": len(raw_bytes),
        "zlib_level9_bytes": len(comp_bytes),
        "uncompressed_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "compressed_sha256": hashlib.sha256(comp_bytes).hexdigest(),
        "source": {
            "agency": "U.S. Census Bureau",
            "release": "2020 Decennial Census Demographic and Housing Characteristics (DHC)",
            "tables": ["P12H", "P12I", "P12J", "P12K", "P12L", "P12M", "P12N", "P12O"],
            "url": url,
            "members_streamed": [
                "usgeo2020.dhc",
                "us000092020.dhc",
                "us000102020.dhc",
                "us000112020.dhc",
            ],
            "geocomp_filter": "00",
        },
        "counts": {
            "states_including_us": len(states_sorted),
            "counties": len(counties_sorted),
            "zero_race_national_fallbacks": fallback_counts,
        },
        "us_total_pop": us_total,
        "us_18plus_50states_dc_check": us_18plus_from_p12,
        "state_age_bins_23": list(P12_AGE_BINS_23),
        "county_age_bins_10": list(P12_COUNTY_BINS_10),
        "spot_checks": spot_checks,
    }
    print(
        f"[build_p12_table] Wrote {out_zlib} ({len(comp_bytes):,} compressed / "
        f"{len(raw_bytes):,} raw bytes, 53 states + 3,221 counties) in {time.perf_counter() - t0:.1f}s"
    )
    for sc in spot_checks:
        w = sc["by_race"]["white"]
        h = sc["by_race"]["hispanic"]
        print(
            f"  {sc['geo_level']:6s} {sc['geo_code']:5s} ({sc['label']:32s}) pop={sc['pop_total']:>11,d} | "
            f"W_u18={w['under18_share']:.3f} H_u18={h['under18_share']:.3f}"
        )
    return meta


def verify_tracts_zlib_file(path: Path) -> None:
    """Decompress and validate every header field and record in `geo_tracts2020.bin.zlib`."""
    raw = zlib.decompress(path.read_bytes())
    if len(raw) < 20:
        raise ValueError(f"Tracts binary too short: {len(raw)} bytes")
    magic, version, n_tracts, reserved = struct.unpack_from("<8sIII", raw, 0)
    assert magic == TRACTS_MAGIC, f"Bad magic: {magic!r}"
    assert version == FORMAT_VERSION, f"Bad version: {version}"
    assert reserved == 0, f"Non-zero reserved: {reserved}"
    assert len(raw) == 20 + 20 * n_tracts, f"Size mismatch: {len(raw)} != {20 + 20 * n_tracts}"

    offset = 20
    prev = 0
    for _ in range(n_tracts):
        key, pop18, pw, pb, ph, pa = struct.unpack_from("<QI4H", raw, offset)
        offset += 20
        assert 1_001_000_000 <= key <= 72_999_999_999, f"Tract key out of range: {key}"
        assert key > prev, f"Tract keys not strictly ascending: {key} <= {prev}"
        assert pop18 > 0, f"Tract key={key} has pop18=0"
        assert pw + pb + ph + pa <= SCALE_U16, f"Tract key={key} prob sum overflow"
        prev = key
    assert offset == len(raw)


def verify_p12_zlib_file(path: Path) -> None:
    """Decompress and validate every header field and record in `geo_p12_2020.bin.zlib`."""
    raw = zlib.decompress(path.read_bytes())
    if len(raw) < 20:
        raise ValueError(f"P12 binary too short: {len(raw)} bytes")
    magic, version, n_states, n_counties = struct.unpack_from("<8sIII", raw, 0)
    assert magic == P12_MAGIC, f"Bad magic: {magic!r}"
    assert version == FORMAT_VERSION, f"Bad version: {version}"
    assert n_states == 53, f"Expected n_states=53, got {n_states}"
    assert n_counties == 3221, f"Expected n_counties=3221, got {n_counties}"
    expected_len = 20 + n_states * 468 + n_counties * 208
    assert len(raw) == expected_len, f"Size mismatch: {len(raw)} != {expected_len}"

    offset = 20
    prev_st = -1
    for i in range(n_states):
        vals = struct.unpack_from("<II230H", raw, offset)
        offset += 468
        key, pop_tot = vals[0], vals[1]
        cells = vals[2:]
        if i == 0:
            assert key == 0 and pop_tot == 331_449_281, f"Bad US root row: key={key} pop={pop_tot}"
        else:
            assert 1 <= key <= 72, f"State key out of range: {key}"
        assert key > prev_st, f"State keys not ascending: {key} <= {prev_st}"
        assert pop_tot > 0
        for r in range(5):
            assert sum(cells[r * 46 : (r + 1) * 46]) == SCALE_U16, (
                f"State key={key} race={r} cells do not sum to {SCALE_U16}"
            )
        prev_st = key

    prev_ct = 0
    for _ in range(n_counties):
        vals = struct.unpack_from("<II100H", raw, offset)
        offset += 208
        key, pop_tot = vals[0], vals[1]
        cells = vals[2:]
        assert 1001 <= key <= 72153, f"County key out of range: {key}"
        assert key > prev_ct, f"County keys not ascending: {key} <= {prev_ct}"
        assert pop_tot > 0
        for r in range(5):
            assert sum(cells[r * 20 : (r + 1) * 20]) == SCALE_U16, (
                f"County key={key} race={r} cells do not sum to {SCALE_U16}"
            )
        prev_ct = key
    assert offset == len(raw)


def build_geo_table(
    out_bin: Path,
    out_meta: Path,
    *,
    url: str = DHC_NATIONAL_ZIP_URL,
) -> dict:
    t0 = time.perf_counter()
    print(f"[build_geo_table] Reading ZIP central directory from {url}...")
    entries = _read_remote_zip_directory(url)
    for req_member in ("usgeo2020.dhc", "us000062020.dhc"):
        if req_member not in entries:
            raise RuntimeError(f"Expected member {req_member!r} not found in archive.")

    # Step 1: Parse usgeo2020.dhc for strict GEOCOMP == "00" geographies.
    # Columns: 0=FILEID, 1=STUSAB, 2=SUMLEV, 3=GEOVAR, 4=GEOCOMP, 5=CHARITER,
    #          6=CIFSN, 7=LOGRECNO, 8=GEOID, 9=GEOCODE
    print("[build_geo_table] Streaming usgeo2020.dhc (31.3 MB compressed)...")
    wanted: dict[str, tuple[str, str]] = {}
    geo_counts = {"010": 0, "040": 0, "050": 0, "860": 0}
    for line in _stream_remote_zip_lines(url, entries, "usgeo2020.dhc"):
        p = line.split("|", 11)
        sl, geovar, geocomp, lrn, geocode = p[2], p[3], p[4], p[7], p[9]
        if sl in ("010", "040", "050") and geovar == "00" and geocomp == "00":
            wanted[lrn] = (sl, geocode)
            geo_counts[sl] += 1
        elif sl == "860" and geocomp == "00":
            wanted[lrn] = (sl, geocode)
            geo_counts[sl] += 1

    if geo_counts["010"] != 1 or geo_counts["040"] != 52 or geo_counts["050"] != 3221:
        raise RuntimeError(f"Unexpected Census 2020 geo counts: {geo_counts}")
    print(f"[build_geo_table] Geography rows matched: {geo_counts} ({time.perf_counter() - t0:.1f}s)")

    # Step 2: Stream us000062020.dhc (Segment 6 -> P10 cols 5..75, P11 cols 76..148).
    print("[build_geo_table] Streaming us000062020.dhc (94.1 MB compressed)...")
    t1 = time.perf_counter()
    # Map level -> {key_int: (pop18, (w, b, h, api, other))}
    tables: dict[str, dict[int, tuple[int, tuple[int, int, int, int, int]]]] = {
        "state": {},
        "county": {},
        "zip": {},
    }
    us_010_counts: tuple[int, tuple[int, int, int, int, int]] | None = None
    uninhabited_zctas = 0
    zero_cell_counts = {"state": 0, "county": 0, "zip": 0}

    for line in _stream_remote_zip_lines(url, entries, "us000062020.dhc"):
        p = line.split("|", 88)
        lrn = p[4]
        meta = wanted.get(lrn)
        if meta is None:
            continue
        sl, geocode = meta

        tot = int(p[76])   # P11_001N: Total 18+
        hisp = int(p[77])  # P11_002N: Hispanic or Latino
        w = int(p[80])     # P11_005N: NH White alone
        b = int(p[81])     # P11_006N: NH Black alone
        aian = int(p[82])  # P11_007N: NH AIAN alone
        asian = int(p[83]) # P11_008N: NH Asian alone
        nhpi = int(p[84])  # P11_009N: NH NHPI alone
        sor = int(p[85])   # P11_010N: NH Some Other Race alone
        two = int(p[86])   # P11_011N: NH Two or More Races

        api = asian + nhpi
        other = aian + sor + two
        if tot != w + b + hisp + api + other:
            raise ValueError(
                f"P11 partition mismatch for SL={sl} code={geocode}: "
                f"tot={tot} vs sum={w + b + hisp + api + other}"
            )

        counts5 = (w, b, hisp, api, other)
        if sl == "010":
            us_010_counts = (tot, counts5)
            continue

        level = {"040": "state", "050": "county", "860": "zip"}[sl]
        if tot == 0:
            if level == "zip":
                uninhabited_zctas += 1
                continue
            raise RuntimeError(f"Unexpected zero-population {level}: {geocode}")

        key = int(geocode)
        if key in tables[level]:
            raise RuntimeError(f"Duplicate {level} key {key} ({geocode})")
        tables[level][key] = (tot, counts5)
        if any(c == 0 for c in counts5):
            zero_cell_counts[level] += 1

    print(f"[build_geo_table] Parsed Table P11 in {time.perf_counter() - t1:.1f}s")
    if us_010_counts is None:
        raise RuntimeError("Missing SUMLEV 010 national row.")

    # Verify 50 States + DC sum matches SUMLEV 010 exactly.
    st50_tot = sum(v[0] for k, v in tables["state"].items() if k != 72)
    st50_c5 = tuple(
        sum(v[1][i] for k, v in tables["state"].items() if k != 72) for i in range(5)
    )
    if (st50_tot, st50_c5) != us_010_counts:
        raise RuntimeError(
            f"SUMLEV 010 {us_010_counts} != sum(50 States + DC) {(st50_tot, st50_c5)}"
        )
    pi_us_18plus = [c / st50_tot for c in st50_c5]

    # Step 3: Sort strictly ascending and serialize 16-byte LE records.
    states_sorted = sorted(tables["state"].items())
    counties_sorted = sorted(tables["county"].items())
    zctas_sorted = sorted(tables["zip"].items())

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += struct.pack(
        "<8sIIII8s",
        MAGIC,
        FORMAT_VERSION,
        len(states_sorted),
        len(counties_sorted),
        len(zctas_sorted),
        b"\x00" * 8,
    )
    assert len(buf) == 32

    max_quant_err = 0.0
    quant_lookup: dict[tuple[str, int], tuple[int, tuple[int, int, int, int]]] = {}
    for level_name, rows in (
        ("state", states_sorted),
        ("county", counties_sorted),
        ("zip", zctas_sorted),
    ):
        prev_key = -1
        for key, (pop18, counts5) in rows:
            assert key > prev_key, f"Non-monotonic key in {level_name}: {key} <= {prev_key}"
            prev_key = key
            q4 = quantize_probs_largest_remainder(counts5, pop18)
            buf += struct.pack("<II4H", key, pop18, *q4)
            quant_lookup[(level_name, key)] = (pop18, q4)
            dec = decode_u16_probs(q4)
            for i in range(5):
                err = abs(dec[i] - counts5[i] / pop18)
                if err > max_quant_err:
                    max_quant_err = err

    expected_bytes = 32 + 16 * (len(states_sorted) + len(counties_sorted) + len(zctas_sorted))
    assert len(buf) == expected_bytes
    out_bin.write_bytes(bytes(buf))
    sha256_hex = hashlib.sha256(buf).hexdigest()

    # Step 4: Verify round-trip read from written binary & assemble spot-checks.
    verify_binary_file(out_bin)

    spot_checks = []
    for level, code_str, label in SPOT_CHECK_KEYS:
        key = int(code_str)
        pop18, counts5 = tables[level][key]
        _, q4 = quant_lookup[(level, key)]
        raw_probs = [round(c / pop18, 6) for c in counts5]
        dec_probs = [round(p, 6) for p in decode_u16_probs(q4)]
        spot_checks.append(
            {
                "geo_level": level,
                "geo_code": code_str,
                "label": label,
                "pop_18plus": pop18,
                "raw_probs": dict(zip(RACE_LABELS, raw_probs)),
                "decoded_probs": dict(zip(RACE_LABELS, dec_probs)),
            }
        )

    metadata = {
        "format": "N2DGEO01",
        "version": FORMAT_VERSION,
        "record_bytes": 16,
        "header_bytes": 32,
        "file_bytes": len(buf),
        "zlib_level9_bytes": len(zlib.compress(bytes(buf), 9)),
        "sha256": sha256_hex,
        "source": {
            "agency": "U.S. Census Bureau",
            "release": "2020 Decennial Census Demographic and Housing Characteristics (DHC)",
            "table": "P11 (Voting-Age 18+ Hispanic/Latino by Race; exact integer parity with PL 94-171 P4)",
            "url": url,
            "members_streamed": ["usgeo2020.dhc", "us000062020.dhc"],
            "geocomp_filter": "00",
        },
        "taxonomy": list(RACE_LABELS),
        "counts": {
            "states": len(states_sorted),
            "counties": len(counties_sorted),
            "zctas": len(zctas_sorted),
            "zctas_uninhabited_excluded": uninhabited_zctas,
            "total_records": len(states_sorted) + len(counties_sorted) + len(zctas_sorted),
            "rows_with_zero_class_cell": zero_cell_counts,
        },
        "us_18plus_50states_dc": {
            "pop_18plus": st50_tot,
            "counts": dict(zip(RACE_LABELS, st50_c5)),
            "pi_us_18plus": [round(p, 8) for p in pi_us_18plus],
        },
        "model_training_prior_all_ages": {
            "pi_model": list(PI_MODEL),
        },
        "max_u16_quantization_abs_error": round(max_quant_err, 9),
        "spot_checks": spot_checks,
    }
    out_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(
        f"[build_geo_table] Wrote {out_bin} ({len(buf):,} bytes, sha256={sha256_hex[:16]}...) "
        f"and {out_meta} in {time.perf_counter() - t0:.1f}s"
    )
    print(
        f"[build_geo_table] PI_US_18PLUS = {[round(p, 6) for p in pi_us_18plus]} "
        f"(max u16 abs err = {max_quant_err:.2e})"
    )
    for sc in spot_checks:
        rp = sc["decoded_probs"]
        print(
            f"  {sc['geo_level']:6s} {sc['geo_code']:5s} ({sc['label']:32s}) "
            f"pop18={sc['pop_18plus']:>10,d} | "
            f"W={rp['white']:.4f} B={rp['black']:.4f} H={rp['hispanic']:.4f} "
            f"API={rp['api']:.4f} O={rp['other']:.4f}"
        )
    return metadata


def verify_binary_file(path: Path) -> None:
    """Independently parse and validate every header field and record in `geo_census2020.bin`."""
    raw = path.read_bytes()
    if len(raw) < 32:
        raise ValueError(f"Binary too short: {len(raw)} bytes")
    magic, version, n_st, n_ct, n_zc, reserved = struct.unpack_from("<8sIIII8s", raw, 0)
    assert magic == MAGIC, f"Bad magic: {magic!r}"
    assert version == FORMAT_VERSION, f"Bad version: {version}"
    assert reserved == b"\x00" * 8, f"Non-zero reserved bytes: {reserved!r}"
    expected_len = 32 + 16 * (n_st + n_ct + n_zc)
    assert len(raw) == expected_len, f"Size mismatch: {len(raw)} != {expected_len}"

    offset = 32
    for name, count, lo, hi in (
        ("states", n_st, 1, 72),
        ("counties", n_ct, 1001, 72153),
        ("zctas", n_zc, 1, 99999),
    ):
        prev = 0
        for _ in range(count):
            key, pop18, pw, pb, ph, pa = struct.unpack_from("<II4H", raw, offset)
            offset += 16
            assert lo <= key <= hi, f"{name} key out of range: {key}"
            assert key > prev, f"{name} keys not strictly ascending: {key} <= {prev}"
            assert pop18 > 0, f"{name} key={key} has pop18=0"
            assert pw + pb + ph + pa <= SCALE_U16, f"{name} key={key} prob sum overflow"
            prev = key
    assert offset == len(raw)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=("all", "p11", "tracts", "p12", "tracts-p12"),
        default="tracts-p12",
        help="Which Census tables to build (default: tracts-p12).",
    )
    parser.add_argument(
        "--out-bin",
        type=Path,
        default=repo_root / "assets" / "geo_census2020.bin",
        help="Output P11 binary path (default: assets/geo_census2020.bin).",
    )
    parser.add_argument(
        "--out-tracts",
        type=Path,
        default=repo_root / "assets" / "geo_tracts2020.bin.zlib",
        help="Output compressed tracts binary path (default: assets/geo_tracts2020.bin.zlib).",
    )
    parser.add_argument(
        "--out-p12",
        type=Path,
        default=repo_root / "assets" / "geo_p12_2020.bin.zlib",
        help="Output compressed P12 binary path (default: assets/geo_p12_2020.bin.zlib).",
    )
    parser.add_argument(
        "--out-meta",
        type=Path,
        default=repo_root / "assets" / "geo_metadata.json",
        help="Output metadata JSON path (default: assets/geo_metadata.json).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Max parallel state download workers for tracts (default: 8).",
    )
    args = parser.parse_args()

    meta: dict = {}
    if args.out_meta.exists():
        meta = json.loads(args.out_meta.read_text(encoding="utf-8"))

    if args.target in ("all", "p11"):
        meta = build_geo_table(args.out_bin, args.out_meta)

    p11_states: dict[int, tuple[int, tuple[int, int, int, int, int]]] | None = None
    if args.target in ("all", "tracts", "tracts-p12"):
        p11_states = _fetch_dhc_p11_state_counts()
        tracts_meta = build_tracts_table(
            args.out_tracts,
            census_bin=args.out_bin,
            p11_state_counts=p11_states,
            verify_p11_network=False,
            max_workers=args.workers,
        )
        meta["tracts_2020"] = tracts_meta

    if args.target in ("all", "p12", "tracts-p12"):
        p12_meta = build_p12_table(args.out_p12, p11_state_counts=p11_states)
        meta["p12_2020"] = p12_meta

    args.out_meta.parent.mkdir(parents=True, exist_ok=True)
    args.out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[main] Updated {args.out_meta}")


if __name__ == "__main__":
    main()
