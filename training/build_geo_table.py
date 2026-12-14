"""Build the embedded 2020 US Census Voting-Age (18+) geographic prior table.

Streams ONLY the two required members (`usgeo2020.dhc` and `us000062020.dhc`) via
HTTP Range requests from the official Census Bureau 2020 Demographic and Housing
Characteristics (DHC) National archive, requiring no Census API key and no full
2.3 GB download.

Table `P11` ("HISPANIC OR LATINO, AND NOT HISPANIC OR LATINO BY RACE FOR THE
POPULATION 18 YEARS AND OVER") is person-for-person identical to PL 94-171 Table
`P4` (the CFPB Fair Lending & `wru` BISG/BIFSG standard) and covers
all 5-digit ZCTAs (`SUMLEV 860`) alongside States (`040`) and Counties (`050`).

Binary output (`assets/geo_census2020.bin`, little-endian, 16 bytes/record):
    Header (32 bytes):
        magic:      [u8; 8] = b"N2DGEO01"
        version:    u32     = 1
        n_states:   u32     = 52
        n_counties: u32     = 3221
        n_zctas:    u32     = 33615
        reserved:   [u8; 8] = [0; 8]
    Body (3 contiguous arrays sorted strictly ascending by `key: u32`):
        states[n_states], counties[n_counties], zctas[n_zctas]
    Each 16-byte record (`<II4H`):
        key:        u32   (state FIPS 1..72, county FIPS 1001..72153, ZCTA 1..99999)
        pop18:      u32   (2020 Census 18+ voting-age population)
        p_white:    u16   (NH White alone, scaled to 65535 via largest-remainder)
        p_black:    u16   (NH Black alone, scaled to 65535)
        p_hispanic: u16   (Hispanic or Latino, scaled to 65535)
        p_api:      u16   (NH Asian + NHPI alone, scaled to 65535)
        -- p_other is implicitly `65535 - (p_white + p_black + p_hispanic + p_api)`
           (NH AIAN + NH Some Other Race + NH Two or More Races).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Iterator

DHC_NATIONAL_ZIP_URL = (
    "https://www2.census.gov/programs-surveys/decennial/2020/data/"
    "demographic-and-housing-characteristics-file/National/us2020.dhc.zip"
)
USER_AGENT = "name2demo-geo-builder/0.1 (+https://github.com/xiyanzhou/name2demo)"

MAGIC = b"N2DGEO01"
FORMAT_VERSION = 1
SCALE_U16 = 65535

# name2demo-v1 training prior (2020 US Census all-ages 5-class OMB taxonomy)
PI_MODEL: tuple[float, ...] = (0.5784, 0.1205, 0.1873, 0.0613, 0.0525)
RACE_LABELS: tuple[str, ...] = ("white", "black", "hispanic", "api", "other")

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


def _http_range_read(url: str, start: int, end: int, *, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _read_remote_zip_directory(url: str) -> dict[str, tuple[int, int, int]]:
    """Return `{member_name: (local_header_offset, compressed_size, uncompressed_size)}`."""
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(head_req, timeout=30) as resp:
        total_size = int(resp.headers["Content-Length"])
        accept_ranges = resp.headers.get("Accept-Ranges", "")
        if "bytes" not in accept_ranges.lower():
            raise RuntimeError(f"Server does not advertise HTTP Range support: {accept_ranges!r}")

    tail_len = min(65536, total_size)
    tail = _http_range_read(url, total_size - tail_len, total_size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd == -1:
        raise RuntimeError("Could not locate ZIP End of Central Directory (EOCD) record.")

    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
    cd = _http_range_read(url, cd_offset, cd_offset + cd_size - 1)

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


def _stream_remote_zip_lines(
    url: str,
    entries: dict[str, tuple[int, int, int]],
    member: str,
    *,
    retries: int = 3,
) -> Iterator[str]:
    """Stream-decompress a single deflated ZIP member via HTTP Range without saving the archive."""
    lh_off, comp_sz, _ = entries[member]
    lh = _http_range_read(url, lh_off, lh_off + 127)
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
            return
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2.0 * attempt)
            else:
                raise RuntimeError(f"Failed streaming {member} after {retries} attempts") from last_err


def quantize_probs_largest_remainder(counts: tuple[int, int, int, int, int], total: int) -> tuple[int, int, int, int]:
    """Quantize 5 class counts into `u16` values summing to exactly 65535; return first 4."""
    if total <= 0:
        raise ValueError(f"Cannot quantize non-positive population total={total}")
    exact = [c * SCALE_U16 / total for c in counts]
    floors = [int(math.floor(x)) for x in exact]
    remainder = SCALE_U16 - sum(floors)
    if remainder > 0:
        # Largest-remainder allocation (tie-break deterministically by class index)
        order = sorted(range(5), key=lambda i: (-(exact[i] - floors[i]), i))
        for idx in order[:remainder]:
            floors[idx] += 1
    assert sum(floors) == SCALE_U16
    assert all(0 <= v <= SCALE_U16 for v in floors)
    return (floors[0], floors[1], floors[2], floors[3])


def decode_u16_probs(q4: tuple[int, int, int, int]) -> list[float]:
    q_other = SCALE_U16 - sum(q4)
    return [v / SCALE_U16 for v in (*q4, q_other)]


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
        "--out-bin",
        type=Path,
        default=repo_root / "assets" / "geo_census2020.bin",
        help="Output binary path (default: assets/geo_census2020.bin).",
    )
    parser.add_argument(
        "--out-meta",
        type=Path,
        default=repo_root / "assets" / "geo_metadata.json",
        help="Output metadata JSON path (default: assets/geo_metadata.json).",
    )
    args = parser.parse_args()
    build_geo_table(args.out_bin, args.out_meta)


if __name__ == "__main__":
    main()
