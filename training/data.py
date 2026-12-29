"""Architecture-agnostic dataset downloaders, parsers, prior alignment, and splits.

Implements every live-verified open US dataset from `docs/research_and_design.md` §2:
- US Census 2020 Last Names (Race/Hispanic) & First Names (Race/Hispanic, Sex)
- US Census 2010 Surnames (with `(S)` suppressed-cell residual imputation)
- Rosenman, Olivella & Imai (2023) 6-state voter names (with exact Bayes prior-shift
  adjustment to 2020 US national priors via `*_raceNameProbs.tab`)
- NCSBE 2026 Statewide Voter Registration (streaming zip reader, anti-bias filtering,
  unique-pair aggregation, NC -> US national prior-shift importance weights, plus
  stratified held-out real-world test split)
- US SSA Baby Names 1880–2024 (MIT GitHub mirror + fallback, actuarial living-cohort weighting)
- WIPO WGND 2.0 (international/immigrant first-name gender)
- Online Census 2020 Bayes-Composed Joint `(first, last)` Pair Sampler (strictly train-split!)
- External Zero-Shot OOD Benchmarks (never trained on):
  * Tzioumis (2018) HMDA 4,250 first names (Race)
  * `nomquamgender` cultural consensus dictionary (Gender)

All outputs are normalized string-level records (`first`, `last`, soft/hard targets,
weights) decoupled from any specific model architecture, enforcing
deterministic `blake2b` name-disjoint splits (`train < 85`, `val 85..91`, `test 92..99`).
"""

from __future__ import annotations

import csv
import gzip
import html
import io
import json
import math
import os
import random
import shutil
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .normalize import (
    GENDER_LABELS,
    RACE_LABELS,
    US_2020_RACE_PRIORS,
    name_split_bucket,
    normalize_name,
    split_name_pair,
    split_name_single,
)

# =============================================================================
# Verified Live URLs (All HTTP 200 verified)
# =============================================================================

URLS: dict[str, str] = {
    # US Race/Ethnicity
    "census2020_last_race": "https://www2.census.gov/topics/genealogy/2020surnames/Names2020_LastNames_RaceHispanic.xlsx",
    "census2020_first_race": "https://www2.census.gov/topics/genealogy/2020surnames/Names2020_FirstNames_RaceHispanic.xlsx",
    "census2020_first_sex": "https://www2.census.gov/topics/genealogy/2020surnames/Names2020_FirstNames_Sex.xlsx",
    "census2010_last_zip": "https://www2.census.gov/topics/genealogy/2010surnames/names.zip",
    "census2000_last_zip": "https://www2.census.gov/topics/genealogy/2000surnames/names.zip",
    "rosenman_first_parquet": "https://raw.githubusercontent.com/appeler/ethnicolr/master/ethnicolr/data/rosenman/first_name_race.parquet",
    "rosenman_last_parquet": "https://raw.githubusercontent.com/appeler/ethnicolr/master/ethnicolr/data/rosenman/last_name_race.parquet",
    "rosenman_stats_json": "https://raw.githubusercontent.com/appeler/ethnicolr/master/ethnicolr/data/rosenman/rosenman_stats.json",
    "ncsbe_statewide_zip": "https://s3.amazonaws.com/dl.ncsbe.gov/data/ncvoter_Statewide.zip",
    "nyc_baby_names_csv": "https://data.cityofnewyork.us/resource/25th-nujf.csv?$limit=100000",
    # US & International Gender
    "ssa_primary_zip": "https://github.com/dxdc/babynames/archive/refs/heads/main.zip",
    "ssa_fallback_txt": "https://raw.githubusercontent.com/hackerb9/ssa-baby-names/main/alldata.txt",
    "wgnd2_d1_csv_gz": "https://raw.githubusercontent.com/IES-platform/r4r_gender/main/genderit/python/dictionaries/d1.csv.gz",
    "brazil_ibge_gz": "https://data.brasil.io/dataset/genero-nomes/grupos.csv.gz",
    "spain_ine_female_csv": "https://raw.githubusercontent.com/marcboquet/spanish-names/master/mujeres.csv",
    "spain_ine_male_csv": "https://raw.githubusercontent.com/marcboquet/spanish-names/master/hombres.csv",
    "insee_births_2023_zip": "https://www.insee.fr/fr/statistiques/fichier/8205621/prenoms-2023-nat_csv.zip",
    "insee_deaths_2024_csv": "https://huggingface.co/datasets/eltorio/french_first_names_insee_2024/resolve/main/firstnames.csv",
    "uci_gender_zip": "https://archive.ics.uci.edu/static/public/591/gender+by+name.zip",
    "persian_gender_csv": "https://huggingface.co/datasets/farbodbij/persian-gender-by-name/resolve/main/persian-gender-by-name.csv",
    # External Zero-Shot OOD Benchmarks (evaluation-only)
    "tzioumis_2018_xlsx": "https://raw.githubusercontent.com/jacobkap/predictrace/master/data-raw/firstnames.xlsx",
    "nomquamgender_json": "https://raw.githubusercontent.com/ianvanbuskirk/nomquamgender/main/src/nomquamgender/name_data.json",
}

# Summary / aggregate catch-all rows present in Census 2020, Census 2010, and Tzioumis 2018
_SUMMARY_ROW_NAMES: frozenset[str] = frozenset(
    {
        "all other names",
        "all other first names",
        "all other last names",
        "total",
    }
)

US_PI = np.asarray(US_2020_RACE_PRIORS, dtype=np.float64)
# 6-class Census 2010/2020 prior used solely for imputing `(S)` suppressed cells:
# [white, black, hispanic, api, aian, 2prace]
_CENSUS_6CLASS_PI = np.asarray([0.5784, 0.1205, 0.1873, 0.0613, 0.0075, 0.0450], dtype=np.float64)

_USER_AGENT = "name2demo-research-trainer/1.0 (+https://github.com/name2demo)"


# =============================================================================
# Robust HTTP Downloader & Stdlib/OpenPyXL Excel Reader
# =============================================================================


def download_file(
    url: str,
    dest: Path,
    *,
    retries: int = 4,
    timeout: int = 120,
    min_bytes: int = 1024,
    fallback_urls: Sequence[str] = (),
) -> Path:
    """Download `url` to `dest` with caching, atomic rename, retries, and fallbacks."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest

    candidates = [url, *fallback_urls]
    last_err: Exception | None = None

    for cand_url in candidates:
        for attempt in range(1, retries + 1):
            tmp_path = dest.with_suffix(dest.suffix + ".part")
            try:
                req = urllib.request.Request(
                    cand_url,
                    headers={
                        "User-Agent": _USER_AGENT,
                        "Accept": "*/*",
                    },
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    if status >= 400:
                        raise urllib.error.HTTPError(
                            cand_url, status, f"HTTP {status}", resp.headers, None
                        )
                    written = 0
                    with open(tmp_path, "wb") as out_f:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            written += len(chunk)
                if written < min_bytes:
                    raise IOError(
                        f"Downloaded file too small ({written} bytes < {min_bytes}) from {cand_url}"
                    )
                os.replace(tmp_path, dest)
                return dest
            except Exception as exc:
                last_err = exc
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                if attempt < retries:
                    sleep_s = min(2.0 ** attempt, 15.0)
                    print(
                        f"[data] Download attempt {attempt}/{retries} failed for {cand_url} ({exc}); "
                        f"retrying in {sleep_s:.1f}s...",
                        flush=True,
                    )
                    time.sleep(sleep_s)

    raise RuntimeError(f"Failed to download {dest.name} from {candidates}: {last_err}")


def _col_letters_to_idx(ref: str) -> int:
    """Convert Excel cell ref like 'AB12' -> 0-based column index."""
    idx = 0
    for ch in ref:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        elif "a" <= ch <= "z":
            idx = idx * 26 + (ord(ch) - ord("a") + 1)
        else:
            break
    return max(idx - 1, 0)


def iter_xlsx_rows(
    xlsx_path: Path,
    *,
    sheet_name: str | None = None,
) -> Iterator[list[Any]]:
    """Stream rows from an `.xlsx` sheet using `openpyxl` if installed, else pure stdlib XML."""
    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(str(xlsx_path), read_only=True, data_only=True)
        try:
            ws = wb[sheet_name] if (sheet_name and sheet_name in wb.sheetnames) else wb.active
            for row in ws.iter_rows(values_only=True):
                yield list(row)
        finally:
            wb.close()
        return
    except ImportError:
        pass

    # Pure-stdlib streaming OOXML reader (handles sharedStrings + inlineStr + numeric cells)
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        # 1. Load shared strings table if present
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as f:
                for event, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag == f"{{{ns_main}}}si":
                        text_parts = [
                            t.text or ""
                            for t in elem.iter(f"{{{ns_main}}}t")
                        ]
                        shared_strings.append("".join(text_parts))
                        elem.clear()

        # 2. Resolve target worksheet XML path
        sheet_xml_path = "xl/worksheets/sheet1.xml"
        if sheet_name and "xl/workbook.xml" in zf.namelist() and "xl/_rels/workbook.xml.rels" in zf.namelist():
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid_to_target = {
                rel.attrib["Id"]: rel.attrib["Target"]
                for rel in rels_root
                if "Id" in rel.attrib and "Target" in rel.attrib
            }
            for sh in wb_root.iter(f"{{{ns_main}}}sheet"):
                if sh.attrib.get("name") == sheet_name:
                    rid = sh.attrib.get(f"{{{ns_rel}}}id")
                    if rid and rid in rid_to_target:
                        target = rid_to_target[rid].lstrip("/")
                        sheet_xml_path = target if target.startswith("xl/") else f"xl/{target}"
                    break

        # 3. Stream worksheet rows
        with zf.open(sheet_xml_path) as f:
            for event, elem in ET.iterparse(f, events=("end",)):
                if elem.tag == f"{{{ns_main}}}row":
                    cells: dict[int, Any] = {}
                    max_col = -1
                    for c in elem:
                        if c.tag != f"{{{ns_main}}}c":
                            continue
                        ref = c.attrib.get("r", "")
                        col_i = _col_letters_to_idx(ref) if ref else (max_col + 1)
                        if col_i > max_col:
                            max_col = col_i
                        ctype = c.attrib.get("t", "")
                        val: Any = None
                        if ctype == "inlineStr":
                            val = "".join(t.text or "" for t in c.iter(f"{{{ns_main}}}t"))
                        else:
                            v_el = c.find(f"{{{ns_main}}}v")
                            if v_el is not None and v_el.text is not None:
                                raw_v = v_el.text
                                if ctype == "s":
                                    idx = int(raw_v)
                                    val = shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
                                elif ctype in ("str", "e"):
                                    val = raw_v
                                elif ctype == "b":
                                    val = raw_v == "1"
                                else:
                                    try:
                                        val = float(raw_v)
                                    except ValueError:
                                        val = raw_v
                        cells[col_i] = val
                    row_out = [cells.get(i) for i in range(max_col + 1)]
                    elem.clear()
                    yield row_out


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = str(val).strip()
    if not s or s.upper() in ("(S)", "S", "NA", "N/A", "NULL", "-", "."):
        return None
    s = s.replace(",", "").replace("%", "")
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


# =============================================================================
# Core Architecture-Agnostic Dataset Containers
# =============================================================================


@dataclass
class MarginalTable:
    """Single-field name -> soft target distribution + frequency weight."""

    names: list[str]
    probs: np.ndarray  # float32 (N, C)
    counts: np.ndarray  # float32 (N,)
    source: str
    field_kind: str  # "first" | "last"
    task: str  # "race" | "gender"

    def __len__(self) -> int:
        return len(self.names)

    def subset_by_split(self, split: str) -> "MarginalTable":
        idx = [i for i, n in enumerate(self.names) if split_name_single(n) == split]
        return MarginalTable(
            names=[self.names[i] for i in idx],
            probs=self.probs[idx] if idx else np.zeros((0, self.probs.shape[1]), dtype=np.float32),
            counts=self.counts[idx] if idx else np.zeros((0,), dtype=np.float32),
            source=f"{self.source}:{split}",
            field_kind=self.field_kind,
            task=self.task,
        )

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            names=np.asarray(self.names, dtype=object),
            probs=self.probs.astype(np.float32),
            counts=self.counts.astype(np.float32),
            meta=np.asarray([self.source, self.field_kind, self.task], dtype=object),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "MarginalTable":
        d = np.load(path, allow_pickle=True)
        meta = list(d["meta"])
        return cls(
            names=list(d["names"]),
            probs=d["probs"].astype(np.float32),
            counts=d["counts"].astype(np.float32),
            source=str(meta[0]),
            field_kind=str(meta[1]),
            task=str(meta[2]),
        )


@dataclass
class JointTable:
    """Joint `(first, last)` records with optional gender & race targets and sample weights."""

    firsts: list[str]
    lasts: list[str]
    race_probs: np.ndarray  # float32 (N, 5)
    has_race: np.ndarray  # bool (N,)
    gender_probs: np.ndarray  # float32 (N, 2)
    has_gender: np.ndarray  # bool (N,)
    weights: np.ndarray  # float32 (N,)
    source: str

    def __len__(self) -> int:
        return len(self.firsts)

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            firsts=np.asarray(self.firsts, dtype=object),
            lasts=np.asarray(self.lasts, dtype=object),
            race_probs=self.race_probs.astype(np.float32),
            has_race=self.has_race.astype(np.bool_),
            gender_probs=self.gender_probs.astype(np.float32),
            has_gender=self.has_gender.astype(np.bool_),
            weights=self.weights.astype(np.float32),
            source=np.asarray([self.source], dtype=object),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "JointTable":
        d = np.load(path, allow_pickle=True)
        return cls(
            firsts=list(d["firsts"]),
            lasts=list(d["lasts"]),
            race_probs=d["race_probs"].astype(np.float32),
            has_race=d["has_race"].astype(np.bool_),
            gender_probs=d["gender_probs"].astype(np.float32),
            has_gender=d["has_gender"].astype(np.bool_),
            weights=d["weights"].astype(np.float32),
            source=str(d["source"][0]),
        )


# =============================================================================
# Individual Dataset Parsers
# =============================================================================


def parse_census_2020_race_xlsx(
    xlsx_path: Path,
    *,
    field_kind: str,
    source_name: str,
) -> MarginalTable:
    """Parse `Names2020_{First,Last}Names_RaceHispanic.xlsx` (header on row 3)."""
    rows = iter_xlsx_rows(xlsx_path)

    # Locate the exact header row dynamically (skipping single-cell title banner rows)
    header_idx: dict[str, int] = {}
    for row in rows:
        norm_cells = [str(c).strip().upper() if c is not None else "" for c in row]
        if sum(1 for c in norm_cells if c) < 4:
            continue
        if any("FIRST NAME" in c or "LAST NAME" in c for c in norm_cells) and any(
            "HISPANIC" in c for c in norm_cells
        ):
            for i, col in enumerate(norm_cells):
                if "FIRST NAME" in col or "LAST NAME" in col:
                    header_idx["name"] = i
                elif col == "RANK":
                    header_idx["rank"] = i
                elif "FREQUENCY" in col or col == "COUNT":
                    header_idx["count"] = i
                elif "WHITE" in col and "NON-HISPANIC" in col:
                    header_idx["white"] = i
                elif "BLACK" in col and "NON-HISPANIC" in col:
                    header_idx["black"] = i
                elif "AMERICAN INDIAN" in col and "NON-HISPANIC" in col:
                    header_idx["aian"] = i
                elif "ASIAN" in col and "NON-HISPANIC" in col:
                    header_idx["api"] = i
                elif "TWO OR MORE" in col and "NON-HISPANIC" in col:
                    header_idx["twopr"] = i
                elif "HISPANIC" in col and "NON-HISPANIC" not in col:
                    header_idx["hispanic"] = i
            break

    required = ("name", "count", "white", "black", "hispanic", "api", "aian", "twopr")
    missing = [k for k in required if k not in header_idx]
    if missing:
        raise ValueError(
            f"Could not match Census 2020 race columns {missing} in {xlsx_path.name}; found {header_idx}"
        )

    # Accumulate by normalized name in case multiple raw spellings fold identically
    agg_counts: dict[str, np.ndarray] = {}
    agg_totals: dict[str, float] = {}

    for row in rows:
        if len(row) <= header_idx["name"]:
            continue
        raw_name = row[header_idx["name"]]
        if raw_name is None:
            continue
        # Skip aggregate summary row ("ALL OTHER NAMES", which has non-numeric/blank RANK)
        if "rank" in header_idx and header_idx["rank"] < len(row):
            if _to_float(row[header_idx["rank"]]) is None:
                continue
        norm = normalize_name(str(raw_name))
        if not norm or norm in _SUMMARY_ROW_NAMES:
            continue

        def _get(k: str) -> float:
            idx = header_idx[k]
            v = _to_float(row[idx]) if idx < len(row) else None
            return max(v, 0.0) if v is not None else 0.0

        c_white = _get("white")
        c_black = _get("black")
        c_hisp = _get("hispanic")
        c_api = _get("api")
        c_other = _get("aian") + _get("twopr")
        vec = np.array([c_white, c_black, c_hisp, c_api, c_other], dtype=np.float64)
        vec_sum = float(vec.sum())
        if vec_sum <= 0.0:
            continue

        total_cnt = max(_get("count"), vec_sum)
        # Tiny Dirichlet smoothing for noisy small-count DP cells (< 50)
        if vec_sum < 50.0:
            vec = vec + 0.5 * US_PI
        if norm in agg_counts:
            agg_counts[norm] += vec
            agg_totals[norm] += total_cnt
        else:
            agg_counts[norm] = vec
            agg_totals[norm] = total_cnt

    names = sorted(agg_counts.keys())
    probs = np.zeros((len(names), 5), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_counts[name]
        probs[i] = (v / v.sum()).astype(np.float32)
        counts[i] = float(agg_totals[name])

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source=source_name,
        field_kind=field_kind,
        task="race",
    )


def parse_census_2020_sex_xlsx(xlsx_path: Path) -> MarginalTable:
    """Parse `Names2020_FirstNames_Sex.xlsx` (53,616 living US first names)."""
    rows = iter_xlsx_rows(xlsx_path)

    header_idx: dict[str, int] = {}
    for row in rows:
        norm_cells = [str(c).strip().upper() if c is not None else "" for c in row]
        if sum(1 for c in norm_cells if c) < 4:
            continue
        if any("FIRST NAME" in c for c in norm_cells) and any("FEMALE" == c or "FEMALE" in c for c in norm_cells):
            for i, col in enumerate(norm_cells):
                if "FIRST NAME" in col:
                    header_idx["name"] = i
                elif col == "RANK":
                    header_idx["rank"] = i
                elif "FREQUENCY" in col or col == "COUNT":
                    header_idx["count"] = i
                elif col == "FEMALE" or ("FEMALE" in col and "MALE" not in col.replace("FEMALE", "")):
                    header_idx["female"] = i
                elif col == "MALE":
                    header_idx["male"] = i
            break

    required = ("name", "female", "male")
    missing = [k for k in required if k not in header_idx]
    if missing:
        raise ValueError(
            f"Could not match Census 2020 sex columns {missing} in {xlsx_path.name}; found {header_idx}"
        )

    agg_fm: dict[str, np.ndarray] = {}
    agg_cnt: dict[str, float] = {}

    for row in rows:
        if len(row) <= header_idx["name"]:
            continue
        raw_name = row[header_idx["name"]]
        if raw_name is None:
            continue
        if "rank" in header_idx and header_idx["rank"] < len(row):
            if _to_float(row[header_idx["rank"]]) is None:
                continue
        norm = normalize_name(str(raw_name))
        if not norm or norm in _SUMMARY_ROW_NAMES:
            continue

        f_val = _to_float(row[header_idx["female"]]) if header_idx["female"] < len(row) else None
        m_val = _to_float(row[header_idx["male"]]) if header_idx["male"] < len(row) else None
        f_c = max(f_val or 0.0, 0.0)
        m_c = max(m_val or 0.0, 0.0)
        s = f_c + m_c
        if s <= 0.0:
            continue

        cnt = s
        if "count" in header_idx and header_idx["count"] < len(row):
            c_v = _to_float(row[header_idx["count"]])
            if c_v is not None and c_v > cnt:
                cnt = c_v

        vec = np.array([f_c, m_c], dtype=np.float64)
        if s < 20.0:
            vec = vec + 0.25
        if norm in agg_fm:
            agg_fm[norm] += vec
            agg_cnt[norm] += cnt
        else:
            agg_fm[norm] = vec
            agg_cnt[norm] = cnt

    names = sorted(agg_fm.keys())
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_fm[name]
        probs[i] = (v / v.sum()).astype(np.float32)
        counts[i] = float(agg_cnt[name])

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="census2020_first_sex",
        field_kind="first",
        task="gender",
    )


def _parse_census_legacy_last_zip(zip_path: Path, *, source_name: str, prefer_substr: str = "") -> MarginalTable:
    """Parse Census 2000 (`app_c.csv`) or Census 2010 (`Names_2010Census.csv`) with `(S)` imputation."""
    agg_weighted: dict[str, np.ndarray] = {}
    agg_counts: dict[str, float] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if prefer_substr:
            preferred = [m for m in csv_members if prefer_substr.lower() in m.lower()]
            if preferred:
                csv_members = preferred
        if not csv_members:
            raise ValueError(f"No CSV found inside {zip_path}")

        with zf.open(csv_members[0], "r") as raw_f:
            reader = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8", errors="replace"))
            for row in reader:
                norm = normalize_name(row.get("name", ""))
                if not norm or norm in _SUMMARY_ROW_NAMES:
                    continue
                cnt = _to_float(row.get("count"))
                if cnt is None or cnt <= 0.0:
                    continue

                # 6-class raw percentages: [white, black, hispanic, api, aian, 2prace]
                raw_cols = (
                    "pctwhite",
                    "pctblack",
                    "pcthispanic",
                    "pctapi",
                    "pctaian",
                    "pct2prace",
                )
                vals = [_to_float(row.get(c)) for c in raw_cols]
                obs_sum = sum(v for v in vals if v is not None)
                suppressed_idx = [i for i, v in enumerate(vals) if v is None]
                residual = max(0.0, 100.0 - obs_sum)

                p6 = np.zeros(6, dtype=np.float64)
                for i, v in enumerate(vals):
                    if v is not None:
                        p6[i] = max(v, 0.0)
                if suppressed_idx and residual > 0.0:
                    pi_sub = _CENSUS_6CLASS_PI[suppressed_idx]
                    pi_sub = pi_sub / pi_sub.sum()
                    for k_i, share in zip(suppressed_idx, pi_sub):
                        p6[k_i] = residual * float(share)

                total_p = float(p6.sum())
                if total_p <= 0.0:
                    continue
                p6 /= total_p
                p5 = np.array([p6[0], p6[1], p6[2], p6[3], p6[4] + p6[5]], dtype=np.float64)

                if norm in agg_weighted:
                    agg_weighted[norm] += p5 * cnt
                    agg_counts[norm] += cnt
                else:
                    agg_weighted[norm] = p5 * cnt
                    agg_counts[norm] = cnt

    names = sorted(agg_weighted.keys())
    probs = np.zeros((len(names), 5), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        w_vec = agg_weighted[name]
        probs[i] = (w_vec / w_vec.sum()).astype(np.float32)
        counts[i] = float(agg_counts[name])

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source=source_name,
        field_kind="last",
        task="race",
    )


def parse_census_2010_last_zip(zip_path: Path) -> MarginalTable:
    """Parse `Names_2010Census.csv` from `2010surnames/names.zip` with `(S)` imputation."""
    return _parse_census_legacy_last_zip(zip_path, source_name="census2010_last_race", prefer_substr="2010")


def parse_census_2000_last_zip(zip_path: Path) -> MarginalTable:
    """Parse `app_c.csv` from `2000surnames/names.zip` with `(S)` imputation."""
    return _parse_census_legacy_last_zip(zip_path, source_name="census2000_last_race", prefer_substr="app_c")


def parse_rosenman_parquet_prior_shifted(
    parquet_path: Path,
    stats_json_path: Path,
    *,
    field_kind: str,
    source_name: str,
    base_count: float = 12.0,
) -> MarginalTable:
    """Parse Rosenman et al. (2023) `P_ros(race | name)` parquet (CC0 / ethnicolr mirror)
    and apply exact Bayes prior-shift from 6-state voter marginal `pi_ros` to 2020 US national
    prior `US_PI`, with Kish ESS efficiency scaling on the conservative tail count.
    """
    import polars as pl

    stats = json.loads(stats_json_path.read_text(encoding="utf-8"))
    marg = stats["voter_population_marginal"]
    pi_ros = np.asarray(
        [marg["white"], marg["black"], marg["hispanic"], marg["asian"], marg["other"]],
        dtype=np.float64,
    )
    pi_ros /= max(float(pi_ros.sum()), 1e-12)
    # Importance weight ratio w_r = pi_US[r] / pi_ros[r]
    w_ratio = np.clip(US_PI / np.maximum(pi_ros, 1e-6), 0.25, 6.0)

    df = pl.read_parquet(parquet_path)
    raw_names = df["name"].to_list()
    prob_mat = df.select(["white", "black", "hispanic", "asian", "other"]).to_numpy().astype(np.float64)

    agg_p: dict[str, np.ndarray] = {}
    agg_c: dict[str, float] = {}
    for i, raw_n in enumerate(raw_names):
        if raw_n is None:
            continue
        norm = normalize_name(str(raw_n))
        if not norm or len(norm) < 2 or norm in _SUMMARY_ROW_NAMES:
            continue
        p_ros = np.maximum(prob_mat[i], 0.0)
        s_ros = float(p_ros.sum())
        if s_ros <= 0.0:
            continue
        p_ros /= s_ros
        num = p_ros * w_ratio
        denom = float(num.sum())
        if denom <= 0.0:
            continue
        p_us = num / denom
        # Kish efficiency factor in (0, 1] for importance-weighted proportions
        kish_eff = (denom * denom) / max(float(np.sum(p_ros * (w_ratio ** 2))), 1e-12)
        eff_c = max(base_count * kish_eff, 1.0)
        if norm in agg_p:
            agg_p[norm] += p_us * eff_c
            agg_c[norm] += eff_c
        else:
            agg_p[norm] = p_us * eff_c
            agg_c[norm] = eff_c

    names = sorted(agg_p.keys())
    probs = np.zeros((len(names), 5), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_p[name]
        probs[i] = (v / max(float(v.sum()), 1e-12)).astype(np.float32)
        counts[i] = float(agg_c[name])

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source=source_name,
        field_kind=field_kind,
        task="race",
    )


def parse_nyc_baby_names_csv(csv_path: Path) -> tuple[MarginalTable, MarginalTable]:
    """Parse NYC Open Data Popular Baby Names (`25th-nujf.csv`) into `(race_table, sex_table)`.

    Deduplicates exact duplicate rows present in NYC Socrata exports, normalizes legacy
    abbreviated ethnicity labels, and applies NYC -> US national Bayes prior-shift + Kish ESS
    for the 4 reported OMB groups (`white, black, hispanic, api`).
    """
    eth_map = {
        "WHITE NON HISPANIC": 0,
        "WHITE NON HISP": 0,
        "BLACK NON HISPANIC": 1,
        "BLACK NON HISP": 1,
        "HISPANIC": 2,
        "ASIAN AND PACIFIC ISLANDER": 3,
        "ASIAN AND PACI": 3,
    }
    seen_keys: set[tuple[str, str, int, str, int]] = set()
    agg_race: dict[str, np.ndarray] = {}
    agg_sex: dict[str, np.ndarray] = {}

    with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yr = (row.get("brth_yr") or row.get("Year of Birth") or "").strip()
            g_raw = (row.get("gndr") or row.get("Gender") or "").strip().upper()
            e_raw = (row.get("ethcty") or row.get("Ethnicity") or "").strip().upper()
            nm_raw = (row.get("nm") or row.get("Child's First Name") or "").strip()
            cnt_f = _to_float(row.get("cnt") or row.get("Count"))
            if cnt_f is None or cnt_f <= 0.0:
                continue
            cnt = int(round(cnt_f))
            r_id = eth_map.get(e_raw, -1)
            g_id = 0 if g_raw == "FEMALE" else (1 if g_raw == "MALE" else -1)
            norm = normalize_name(nm_raw)
            if not norm or len(norm) < 2 or r_id < 0 or g_id < 0:
                continue
            dedup_key = (yr, g_raw, r_id, norm, cnt)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            if norm not in agg_race:
                agg_race[norm] = np.zeros(5, dtype=np.float64)
            agg_race[norm][r_id] += float(cnt)

            if norm not in agg_sex:
                agg_sex[norm] = np.zeros(2, dtype=np.float64)
            agg_sex[norm][g_id] += float(cnt)

    # NYC empirical prior over the 4 reported classes -> US national 4-class prior
    nyc_tot = np.zeros(5, dtype=np.float64)
    for v in agg_race.values():
        nyc_tot += v
    nyc_pi4 = nyc_tot[:4] / max(float(nyc_tot[:4].sum()), 1.0)
    us_pi4 = US_PI[:4] / float(US_PI[:4].sum())
    w_imp = np.ones(5, dtype=np.float64)
    w_imp[:4] = np.clip(us_pi4 / np.maximum(nyc_pi4, 1e-6), 0.3, 4.0)

    r_names = sorted(agg_race.keys())
    r_probs = np.zeros((len(r_names), 5), dtype=np.float32)
    r_counts = np.zeros(len(r_names), dtype=np.float32)
    for i, name in enumerate(r_names):
        c = agg_race[name]
        cw = c * w_imp
        s1 = float(cw.sum())
        s2 = float(np.sum(c * (w_imp ** 2)))
        if s1 <= 0.0:
            continue
        r_probs[i] = (cw / s1).astype(np.float32)
        # Exact Kish ESS
        r_counts[i] = float((s1 * s1) / max(s2, 1e-12))

    s_names = sorted(agg_sex.keys())
    s_probs = np.zeros((len(s_names), 2), dtype=np.float32)
    s_counts = np.zeros(len(s_names), dtype=np.float32)
    for i, name in enumerate(s_names):
        v = agg_sex[name]
        s = float(v.sum())
        if s <= 0.0:
            continue
        s_probs[i] = (v / s).astype(np.float32)
        s_counts[i] = s

    return (
        MarginalTable(
            names=r_names,
            probs=r_probs,
            counts=r_counts,
            source="nyc_baby_names_race",
            field_kind="first",
            task="race",
        ),
        MarginalTable(
            names=s_names,
            probs=s_probs,
            counts=s_counts,
            source="nyc_baby_names_sex",
            field_kind="first",
            task="gender",
        ),
    )


def parse_rosenman_prior_shifted(
    race_name_probs_path: Path,
    *,
    field_kind: str,
    source_name: str,
    effective_pop_scale: float = 50_000_000.0,
) -> MarginalTable:
    """Parse Rosenman et al. (2023) `*_raceNameProbs.tab` (`P(name | race)`) and apply
    exact Bayes prior-shift adjustment to 2020 US National Census priors `US_PI`.

        P_US(r | n) = (pi_US[r] * P(n | r)) / sum_k (pi_US[k] * P(n | k))
        eff_count(n) = effective_pop_scale * sum_k (pi_US[k] * P(n | k))
    """
    agg_joint: dict[str, np.ndarray] = {}
    with open(race_name_probs_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            norm = normalize_name(row.get("name", ""))
            if not norm:
                continue
            vals = [
                max(_to_float(row.get(c)) or 0.0, 0.0)
                for c in ("whi", "bla", "his", "asi", "oth")
            ]
            p_n_given_r = np.asarray(vals, dtype=np.float64)
            joint_us = US_PI * p_n_given_r  # proportional to P_US(name, race)
            if float(joint_us.sum()) <= 0.0:
                continue
            if norm in agg_joint:
                agg_joint[norm] += joint_us
            else:
                agg_joint[norm] = joint_us

    names = sorted(agg_joint.keys())
    probs = np.zeros((len(names), 5), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        j = agg_joint[name]
        p_n = float(j.sum())
        probs[i] = (j / p_n).astype(np.float32)
        counts[i] = max(float(p_n * effective_pop_scale), 1.0)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source=source_name,
        field_kind=field_kind,
        task="race",
    )


def parse_ssa_babynames(
    ssa_zip_path: Path | None,
    *,
    fallback_txt_path: Path | None = None,
) -> MarginalTable:
    """Parse SSA Baby Names (1880–2024) with actuarial US living-population cohort weights.

    Weight per birth year y:
        w(y) = 1.0                         if y >= 1955
        w(y) = exp(-0.08 * (1955 - y))     if y < 1955
    """
    agg_fm: dict[str, np.ndarray] = {}

    def _year_weight(year: int) -> float:
        return 1.0 if year >= 1955 else math.exp(-0.08 * (1955 - year))

    def _add(raw_name: str, sex: str, count: float, year: int) -> None:
        if sex not in ("F", "M") or count <= 0.0:
            return
        norm = normalize_name(raw_name)
        if not norm:
            return
        w = count * _year_weight(year)
        if norm not in agg_fm:
            agg_fm[norm] = np.zeros(2, dtype=np.float64)
        agg_fm[norm][0 if sex == "F" else 1] += w

    parsed_any = False
    if ssa_zip_path and ssa_zip_path.is_file():
        with zipfile.ZipFile(ssa_zip_path, "r") as zf:
            all_yob = sorted(
                m for m in zf.namelist()
                if Path(m).name.startswith("yob") and m.endswith(".txt")
                and "tests/" not in m.lower() and "fixture" not in m.lower()
            )
            # Prefer `raw/yob*.txt` if present, and guard against duplicate years
            raw_yob = [m for m in all_yob if "/raw/" in m.lower()]
            yob_files = raw_yob if raw_yob else all_yob
            seen_years: set[int] = set()
            for member in yob_files:
                fname = Path(member).name
                try:
                    year = int(fname[3:7])
                except ValueError:
                    continue
                if year in seen_years:
                    continue
                seen_years.add(year)
                with zf.open(member, "r") as raw_f:
                    for line in io.TextIOWrapper(raw_f, encoding="utf-8", errors="replace"):
                        parts = line.strip().split(",")
                        if len(parts) != 3:
                            continue
                        cnt = _to_float(parts[2])
                        if cnt is not None:
                            _add(parts[0], parts[1].strip().upper(), cnt, year)
                            parsed_any = True

    if not parsed_any and fallback_txt_path and fallback_txt_path.is_file():
        with open(fallback_txt_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 4:
                    continue
                # hackerb9/alldata.txt: year,name,sex,count (or name,sex,count,year)
                if parts[0].isdigit() and len(parts[0]) == 4:
                    year = int(parts[0])
                    name_raw, sex_raw, cnt_raw = parts[1], parts[2], parts[3]
                elif parts[3].isdigit() and len(parts[3]) == 4:
                    year = int(parts[3])
                    name_raw, sex_raw, cnt_raw = parts[0], parts[1], parts[2]
                else:
                    continue
                cnt = _to_float(cnt_raw)
                if cnt is not None:
                    _add(name_raw, sex_raw.strip().upper(), cnt, year)
                    parsed_any = True

    if not parsed_any:
        raise RuntimeError("Failed to parse SSA baby names from primary or fallback source")

    names = sorted(agg_fm.keys())
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_fm[name]
        s = float(v.sum())
        if s <= 0.0:
            continue
        probs[i] = (v / s).astype(np.float32)
        counts[i] = float(s)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="ssa_1880_2024_living",
        field_kind="first",
        task="gender",
    )


def parse_wgnd2_code(
    tab_path: Path,
    *,
    max_names: int | None = 500_000,
    delimiter: str | None = None,
) -> MarginalTable:
    """Parse WIPO WGND 2.0 (`d1.csv.gz` or `.tab`, columns `name, code, gender, wgt`).

    Aggregates per-country probability weights (`wgt`) across all ISO country codes to produce
    multi-country soft gender probabilities and genuine cross-country support counts.
    Uses a deterministic blake2b tie-breaker (never alphabetical truncation!) when capping.
    """
    import hashlib

    agg_fm: dict[str, np.ndarray] = {}
    is_gz = str(tab_path).lower().endswith(".gz")
    delim = delimiter if delimiter is not None else ("," if ".csv" in tab_path.name.lower() else "\t")
    opener = (
        (lambda p: gzip.open(p, "rt", encoding="utf-8", errors="replace"))
        if is_gz
        else (lambda p: open(p, "r", encoding="utf-8", errors="replace"))
    )
    with opener(tab_path) as f:
        reader = csv.DictReader(f, delimiter=delim)
        for row in reader:
            g = (row.get("gender") or "").strip().strip('"').strip().upper()
            if g not in ("F", "M"):
                continue
            raw_name = (row.get("name") or "").strip().strip('"')
            norm = normalize_name(raw_name)
            if not norm or len(norm) < 2 or " " in norm:
                continue
            w = _to_float(row.get("wgt"))
            if w is None or w <= 0.0:
                w = 1.0
            if norm not in agg_fm:
                agg_fm[norm] = np.zeros(2, dtype=np.float64)
            agg_fm[norm][0 if g == "F" else 1] += w

    def _tie_key(item: tuple[str, np.ndarray]) -> tuple[float, bytes]:
        name, vec = item
        total = float(vec[0] + vec[1])
        # Prioritize multi-country names; break ties uniformly across a-z via blake2b!
        return (-total, hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest())

    items = list(agg_fm.items())
    if max_names is not None and len(items) > max_names:
        items.sort(key=_tie_key)
        items = items[:max_names]
    items.sort(key=lambda kv: kv[0])

    names = [k for k, _ in items]
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, (_, v) in enumerate(items):
        s = float(v.sum())
        if s <= 0.0:
            continue
        probs[i] = (v / s).astype(np.float32)
        counts[i] = float(s)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="wipo_wgnd2",
        field_kind="first",
        task="gender",
    )


parse_wgnd2_d1_csv_gz = parse_wgnd2_code


def parse_brazil_ibge_gz(gz_path: Path) -> MarginalTable:
    """Parse Brazil IBGE Census 2010 gender-names (`grupos.csv.gz` from brasil.io).

    Canonical group names receive exact `(frequency_female, frequency_male)`;
    spelling variants listed in `names` receive a discounted count only if not
    already present as a canonical group name.
    """
    canonical: dict[str, np.ndarray] = {}
    variants: dict[str, np.ndarray] = {}

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fc = max(_to_float(row.get("frequency_female")) or 0.0, 0.0)
            mc = max(_to_float(row.get("frequency_male")) or 0.0, 0.0)
            tot = fc + mc
            if tot <= 0.0:
                continue
            pf = fc / tot
            pm = mc / tot

            canon_norm = normalize_name(row.get("name") or "")
            if canon_norm and len(canon_norm) >= 2:
                if canon_norm not in canonical:
                    canonical[canon_norm] = np.zeros(2, dtype=np.float64)
                canonical[canon_norm][0] += fc
                canonical[canon_norm][1] += mc

            raw_vars = [v for v in (row.get("names") or "").split("|") if v.strip()]
            if raw_vars:
                v_cnt = min(max(tot / len(raw_vars) * 0.25, 1.0), 20.0)
                for rv in raw_vars:
                    vn = normalize_name(rv)
                    if not vn or len(vn) < 2 or vn == canon_norm:
                        continue
                    if vn not in variants:
                        variants[vn] = np.zeros(2, dtype=np.float64)
                    variants[vn][0] += pf * v_cnt
                    variants[vn][1] += pm * v_cnt

    merged = dict(canonical)
    for k, v in variants.items():
        if k not in merged:
            merged[k] = v

    names = sorted(merged.keys())
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = merged[name]
        s = float(v.sum())
        if s <= 0.0:
            continue
        probs[i] = (v / s).astype(np.float32)
        counts[i] = float(s)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="brazil_ibge_2010",
        field_kind="first",
        task="gender",
    )


def parse_spain_ine_csvs(female_csv: Path, male_csv: Path) -> MarginalTable:
    """Parse Spain INE first names (`mujeres.csv` + `hombres.csv`, columns `nombre,frec,edad_media`)."""
    agg_fm: dict[str, np.ndarray] = {}

    for path, g_idx in ((female_csv, 0), (male_csv, 1)):
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                norm = normalize_name(row.get("nombre") or "")
                if not norm or len(norm) < 2:
                    continue
                cnt = _to_float(row.get("frec"))
                if cnt is None or cnt <= 0.0:
                    continue
                if norm not in agg_fm:
                    agg_fm[norm] = np.zeros(2, dtype=np.float64)
                agg_fm[norm][g_idx] += cnt

    names = sorted(agg_fm.keys())
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_fm[name]
        s = float(v.sum())
        if s <= 0.0:
            continue
        probs[i] = (v / s).astype(np.float32)
        counts[i] = float(s)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="spain_ine_sex",
        field_kind="first",
        task="gender",
    )


def parse_insee_gender(births_zip: Path, deaths_csv: Path | None = None) -> MarginalTable:
    """Parse France INSEE 1900–2023 births (`prenoms-2023-nat_csv.zip`) merged with
    optional INSEE 1970–2024 death records (`firstnames.csv`).
    INSEE sex codes: `1` = Male, `2` = Female.
    """
    agg_fm: dict[str, np.ndarray] = {}

    def _year_w(yr_str: str) -> float:
        if yr_str.isdigit():
            y = int(yr_str)
            return 1.0 if y >= 1955 else math.exp(-0.08 * (1955 - y))
        return 0.5

    with zipfile.ZipFile(births_zip, "r") as zf:
        csv_m = [m for m in zf.namelist() if m.lower().endswith(".csv")][0]
        with zf.open(csv_m, "r") as raw_f:
            reader = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8", errors="replace"), delimiter=";")
            for row in reader:
                raw_n = (row.get("preusuel") or row.get("PRENOM") or "").strip()
                if not raw_n or raw_n == "_PRENOMS_RARES":
                    continue
                sexe = (row.get("sexe") or "").strip()
                if sexe not in ("1", "2"):
                    continue
                cnt = _to_float(row.get("nombre"))
                if cnt is None or cnt <= 0.0:
                    continue
                norm = normalize_name(raw_n)
                if not norm or len(norm) < 2:
                    continue
                w = cnt * _year_w((row.get("annais") or "").strip())
                if norm not in agg_fm:
                    agg_fm[norm] = np.zeros(2, dtype=np.float64)
                agg_fm[norm][0 if sexe == "2" else 1] += w

    if deaths_csv is not None and deaths_csv.is_file():
        with open(deaths_csv, "r", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sexe = (row.get("sexe") or "").strip()
                if sexe not in ("1", "2"):
                    continue
                cnt = _to_float(row.get("occurrences"))
                if cnt is None or cnt <= 0.0:
                    continue
                norm = normalize_name(row.get("firstname") or "")
                if not norm or len(norm) < 2:
                    continue
                w = cnt * 0.35
                if norm not in agg_fm:
                    agg_fm[norm] = np.zeros(2, dtype=np.float64)
                agg_fm[norm][0 if sexe == "2" else 1] += w

    names = sorted(agg_fm.keys())
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_fm[name]
        s = float(v.sum())
        if s <= 0.0:
            continue
        probs[i] = (v / s).astype(np.float32)
        counts[i] = float(s)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="france_insee_sex",
        field_kind="first",
        task="gender",
    )


def parse_uci_gender_zip(zip_path: Path) -> MarginalTable:
    """Parse UCI Gender by Name (`gender+by+name.zip`, US+UK+CA+AU, `utf-8-sig`)."""
    agg_fm: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_m = [m for m in zf.namelist() if m.lower().endswith(".csv")][0]
        with zf.open(csv_m, "r") as raw_f:
            reader = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8-sig", errors="replace"))
            for row in reader:
                g = (row.get("Gender") or "").strip().upper()
                if g not in ("F", "M"):
                    continue
                norm = normalize_name(row.get("Name") or "")
                if not norm or len(norm) < 2:
                    continue
                cnt = _to_float(row.get("Count"))
                if cnt is None or cnt <= 0.0:
                    continue
                if norm not in agg_fm:
                    agg_fm[norm] = np.zeros(2, dtype=np.float64)
                agg_fm[norm][0 if g == "F" else 1] += cnt

    names = sorted(agg_fm.keys())
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_fm[name]
        s = float(v.sum())
        if s <= 0.0:
            continue
        probs[i] = (v / s).astype(np.float32)
        counts[i] = float(s)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="uci_gender_by_name",
        field_kind="first",
        task="gender",
    )


def parse_persian_gender_csv(csv_path: Path, *, unit_count: float = 3.0) -> MarginalTable:
    """Parse Romanized Persian gender names (`persian-gender-by-name.csv`, Apache-2.0)."""
    agg_fm: dict[str, np.ndarray] = {}
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            g = (row.get("gender") or "").strip().lower()
            if g not in ("f", "m"):
                continue
            norm = normalize_name(row.get("english_name") or "")
            if not norm or len(norm) < 2:
                continue
            if norm not in agg_fm:
                agg_fm[norm] = np.zeros(2, dtype=np.float64)
            agg_fm[norm][0 if g == "f" else 1] += unit_count

    names = sorted(agg_fm.keys())
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_fm[name]
        s = float(v.sum())
        if s <= 0.0:
            continue
        probs[i] = (v / s).astype(np.float32)
        counts[i] = float(s)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="persian_romanized_sex",
        field_kind="first",
        task="gender",
    )


def parse_tzioumis_2018_ood(xlsx_path: Path) -> MarginalTable:
    """Parse Tzioumis (2018) HMDA 4,250 first names (sheet `Data`) — STRICT OOD BENCHMARK."""
    rows = iter_xlsx_rows(xlsx_path, sheet_name="Data")

    header_idx: dict[str, int] = {}
    for row in rows:
        norm_cells = [str(c).strip().lower() if c is not None else "" for c in row]
        if "firstname" in norm_cells and "pctwhite" in norm_cells:
            for i, col in enumerate(norm_cells):
                header_idx[col] = i
            break

    required = ("firstname", "obs", "pctwhite", "pctblack", "pcthispanic", "pctapi", "pctaian", "pct2prace")
    missing = [k for k in required if k not in header_idx]
    if missing:
        raise ValueError(
            f"Could not match Tzioumis 2018 columns {missing} in {xlsx_path.name}; found {header_idx}"
        )

    agg_w: dict[str, np.ndarray] = {}
    agg_obs: dict[str, float] = {}
    for row in rows:
        if len(row) <= header_idx["firstname"]:
            continue
        raw = row[header_idx["firstname"]]
        if raw is None:
            continue
        norm = normalize_name(str(raw))
        if not norm or norm in _SUMMARY_ROW_NAMES:
            continue
        obs = max(_to_float(row[header_idx["obs"]]) or 1.0, 1.0)

        def _g(k: str) -> float:
            idx = header_idx[k]
            return max(_to_float(row[idx]) or 0.0, 0.0) if idx < len(row) else 0.0

        p5 = np.array(
            [
                _g("pctwhite"),
                _g("pctblack"),
                _g("pcthispanic"),
                _g("pctapi"),
                _g("pctaian") + _g("pct2prace"),
            ],
            dtype=np.float64,
        )
        s = float(p5.sum())
        if s <= 0.0:
            continue
        p5 /= s
        if norm in agg_w:
            agg_w[norm] += p5 * obs
            agg_obs[norm] += obs
        else:
            agg_w[norm] = p5 * obs
            agg_obs[norm] = obs

    names = sorted(agg_w.keys())
    probs = np.zeros((len(names), 5), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_w[name]
        probs[i] = (v / v.sum()).astype(np.float32)
        counts[i] = float(agg_obs[name])

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="tzioumis_2018_ood",
        field_kind="first",
        task="race",
    )


def parse_nomquamgender_ood(json_path: Path) -> MarginalTable:
    """Parse `nomquamgender` `name_data.json` — STRICT OOD GENDER BENCHMARK."""
    raw_data = json.loads(json_path.read_text(encoding="utf-8"))
    agg_fm: dict[str, np.ndarray] = {}

    # Format in nomquamgender `name_data.json`: dict mapping name -> [p_gf, sources, counts] or dict
    for raw_key, entry in raw_data.items():
        unescaped = html.unescape(str(raw_key))
        # Skip entries containing non-ASCII or broken HTML artifacts before normalization
        norm = normalize_name(unescaped)
        if not norm or len(norm) < 2 or " " in norm:
            continue

        p_female: float | None = None
        weight = 1.0
        if isinstance(entry, dict):
            for k in ("p(gf)", "p_gf", "pf", "female"):
                if k in entry:
                    p_female = _to_float(entry[k])
                    break
            for wk in ("counts", "count", "n", "sources", "used"):
                if wk in entry:
                    wv = _to_float(entry[wk])
                    if wv is not None and wv > 0:
                        weight = wv
                        break
        elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
            # Verified nomquamgender `name_data.json` schema: [sources, counts, p(gf), diag]
            p_female = _to_float(entry[2])
            weight = max(_to_float(entry[1]) or 1.0, 1.0)
        elif isinstance(entry, (int, float)):
            p_female = float(entry)

        if p_female is None or not (0.0 <= p_female <= 1.0):
            continue

        vec = np.array([p_female * weight, (1.0 - p_female) * weight], dtype=np.float64)
        if norm in agg_fm:
            agg_fm[norm] += vec
        else:
            agg_fm[norm] = vec

    names = sorted(agg_fm.keys())
    probs = np.zeros((len(names), 2), dtype=np.float32)
    counts = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        v = agg_fm[name]
        s = float(v.sum())
        probs[i] = (v / s).astype(np.float32)
        counts[i] = float(s)

    return MarginalTable(
        names=names,
        probs=probs,
        counts=counts,
        source="nomquamgender_ood",
        field_kind="first",
        task="gender",
    )


def parse_ncsbe_statewide_zip(
    zip_path: Path,
    *,
    max_rows: int | None = None,
    realworld_test_target: int = 80_000,
    seed: int = 42,
) -> dict[str, JointTable]:
    """Stream-parse `ncvoter_Statewide.zip` (~7.5M–8.5M voters) into leakage-free splits.

    Returns dict of `JointTable`:
      - `train`: strict name-disjoint (`hf < 85 and hl < 85`), unique-pair aggregated,
        sub-linear count weighted (`c^0.5`) * NC->US national prior-shift importance weights!
      - `val`: strict name-disjoint validation & calibration (`max(hf, hl) in [85, 92)`)
      - `test_unseen`: strict unseen-name test (`hf >= 92 or hl >= 92`)
      - `test_realworld`: stratified random 2% voter holdout (excluded from train counts!),
        prior-weighted to 2020 US national priors for real-world deployment benchmarking.
    """
    norm_cache: dict[str, str] = {}

    def _norm_cached(s: str) -> str:
        res = norm_cache.get(s)
        if res is None:
            res = normalize_name(s)
            norm_cache[s] = res
        return res

    # Maps split -> {(first, last): [r0, r1, r2, r3, r4, g0, g1]}
    agg_train: dict[tuple[str, str], list[int]] = {}
    agg_val: dict[tuple[str, str], list[int]] = {}
    agg_unseen: dict[tuple[str, str], list[int]] = {}

    # Reservoir-sampled (Algorithm R) individual real-world test holdout across ALL 100 NC counties.
    # Candidate pool is a strictly disjoint 2% hash slice of train-bucket rows (never enters agg_train!).
    rw_firsts: list[str] = []
    rw_lasts: list[str] = []
    rw_race: list[int] = []
    rw_gender: list[int] = []
    rw_seen = 0

    race_map_nl = {
        "W": 0,
        "B": 1,
        "A": 3,
        "P": 3,
        "I": 4,
        "M": 4,
        "O": 4,
    }

    rng = random.Random(seed)
    n_seen = 0
    n_kept = 0
    n_mixed_skipped = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_members = [m for m in zf.namelist() if m.lower().endswith((".txt", ".tsv", ".csv"))]
        if not txt_members:
            raise ValueError(f"No data file inside {zip_path}")
        target_member = max(txt_members, key=lambda m: zf.getinfo(m).file_size)

        with zf.open(target_member, "r") as raw_f:
            text_f = io.TextIOWrapper(raw_f, encoding="latin-1", errors="replace")
            header_line = text_f.readline().lstrip("\ufeff")
            headers = [h.strip().strip('"').strip().lower() for h in header_line.split("\t")]
            col = {h: i for i, h in enumerate(headers)}

            idx_first = col["first_name"]
            idx_last = col["last_name"]
            idx_race = col["race_code"]
            idx_eth = col["ethnic_code"]
            idx_gen = col["gender_code"]
            idx_conf = col.get("confidential_ind", -1)
            max_idx = max(idx_first, idx_last, idx_race, idx_eth, idx_gen, idx_conf)

            for line in text_f:
                n_seen += 1
                if max_rows is not None and n_seen > max_rows:
                    break
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max_idx:
                    continue

                if idx_conf >= 0 and parts[idx_conf].strip().strip('"').strip().upper() == "Y":
                    continue

                raw_f_name = parts[idx_first].strip().strip('"').strip()
                raw_l_name = parts[idx_last].strip().strip('"').strip()
                if "#" in raw_f_name or "#" in raw_l_name:
                    continue

                eth = parts[idx_eth].strip().strip('"').strip().upper()
                rc = parts[idx_race].strip().strip('"').strip().upper()
                gc = parts[idx_gen].strip().strip('"').strip().upper()

                if eth == "HL":
                    race_id = 2
                elif eth == "NL":
                    race_id = race_map_nl.get(rc, -1)
                else:
                    race_id = -1

                gender_id = 0 if gc == "F" else (1 if gc == "M" else -1)
                if race_id == -1 and gender_id == -1:
                    continue

                nf = _norm_cached(raw_f_name)
                nl = _norm_cached(raw_l_name)
                if not nf or not nl:
                    continue

                n_kept += 1
                sp = split_name_pair(nf, nl)

                if sp == "train":
                    # Reserve a uniform 2% individual-voter slice across ALL counties strictly
                    # for real-world eval (never enters agg_train), downsampled via Algorithm R!
                    if race_id >= 0 and rng.random() < 0.02:
                        rw_seen += 1
                        if len(rw_firsts) < realworld_test_target:
                            rw_firsts.append(nf)
                            rw_lasts.append(nl)
                            rw_race.append(race_id)
                            rw_gender.append(gender_id)
                        else:
                            j = rng.randrange(rw_seen)
                            if j < realworld_test_target:
                                rw_firsts[j] = nf
                                rw_lasts[j] = nl
                                rw_race[j] = race_id
                                rw_gender[j] = gender_id
                        continue
                    bucket = agg_train
                elif sp == "val":
                    bucket = agg_val
                elif sp == "test":
                    bucket = agg_unseen
                else:
                    # Exclude mixed train+val/test pairs to guarantee zero partial-name leakage
                    n_mixed_skipped += 1
                    continue

                key = (nf, nl)
                rec = bucket.get(key)
                if rec is None:
                    rec = [0, 0, 0, 0, 0, 0, 0]
                    bucket[key] = rec
                if race_id >= 0:
                    rec[race_id] += 1
                if gender_id >= 0:
                    rec[5 + gender_id] += 1

    print(
        f"[data] NCSBE parsed {n_seen:,} rows -> kept {n_kept:,} (mixed_skipped={n_mixed_skipped:,}) | "
        f"unique pairs (strict both-in-split): train={len(agg_train):,}, val={len(agg_val):,}, "
        f"unseen={len(agg_unseen):,}, realworld_holdout={len(rw_firsts):,} (from {rw_seen:,})",
        flush=True,
    )

    # Compute empirical NC class prior on train split to compute NC -> US national importance weights
    nc_race_totals = np.zeros(5, dtype=np.float64)
    for rec in agg_train.values():
        nc_race_totals += np.asarray(rec[:5], dtype=np.float64)
    nc_pi = nc_race_totals / max(float(nc_race_totals.sum()), 1.0)
    class_imp_weights = np.clip(US_PI / np.maximum(nc_pi, 1e-6), 0.3, 4.0)
    print(
        f"[data] NCSBE empirical race prior={np.round(nc_pi, 4).tolist()} | "
        f"NC->US importance weights={np.round(class_imp_weights, 3).tolist()}",
        flush=True,
    )

    np_rng = np.random.default_rng(seed)

    def _agg_to_joint(
        agg: dict[tuple[str, str], list[int]],
        *,
        source: str,
        apply_prior_reweight: bool,
        sublinear_power: float = 0.5,
    ) -> JointTable:
        items = list(agg.items())
        n = len(items)
        # Deterministically shuffle to break county insertion order completely!
        perm = np_rng.permutation(n)
        firsts: list[str] = []
        lasts: list[str] = []
        race_probs = np.zeros((n, 5), dtype=np.float32)
        has_race = np.zeros(n, dtype=np.bool_)
        gender_probs = np.zeros((n, 2), dtype=np.float32)
        has_gender = np.zeros(n, dtype=np.bool_)
        weights = np.ones(n, dtype=np.float32)

        for out_i, src_i in enumerate(perm):
            (f, l), rec = items[int(src_i)]
            firsts.append(f)
            lasts.append(l)
            r_cnt = np.asarray(rec[:5], dtype=np.float64)
            r_sum = float(r_cnt.sum())
            g_cnt = np.asarray(rec[5:7], dtype=np.float64)
            g_sum = float(g_cnt.sum())

            base_cnt = max(r_sum, g_sum, 1.0)
            w = base_cnt ** sublinear_power

            if r_sum > 0.0:
                if apply_prior_reweight:
                    # Exact Bayes prior shift on multi-voter aggregated soft targets:
                    # w * p_US[c] = (r_sum ** (alpha - 1)) * r_cnt[c] * class_imp_weights[c]
                    r_adj = r_cnt * class_imp_weights
                    r_adj_sum = float(r_adj.sum())
                    race_probs[out_i] = (r_adj / max(r_adj_sum, 1e-12)).astype(np.float32)
                    w *= r_adj_sum / r_sum
                else:
                    race_probs[out_i] = (r_cnt / r_sum).astype(np.float32)
                has_race[out_i] = True
            if g_sum > 0.0:
                gender_probs[out_i] = (g_cnt / g_sum).astype(np.float32)
                has_gender[out_i] = True

            weights[out_i] = float(w)

        return JointTable(
            firsts=firsts,
            lasts=lasts,
            race_probs=race_probs,
            has_race=has_race,
            gender_probs=gender_probs,
            has_gender=has_gender,
            weights=weights,
            source=source,
        )

    # Build deterministically shuffled individual real-world holdout table with exact NC->US weights
    n_rw = len(rw_firsts)
    rw_perm = np_rng.permutation(n_rw)
    rw_f_shuf: list[str] = []
    rw_l_shuf: list[str] = []
    rw_r_probs = np.zeros((n_rw, 5), dtype=np.float32)
    rw_has_r = np.zeros(n_rw, dtype=np.bool_)
    rw_g_probs = np.zeros((n_rw, 2), dtype=np.float32)
    rw_has_g = np.zeros(n_rw, dtype=np.bool_)
    rw_weights = np.ones(n_rw, dtype=np.float32)
    for out_i, src_i in enumerate(rw_perm):
        si = int(src_i)
        rw_f_shuf.append(rw_firsts[si])
        rw_l_shuf.append(rw_lasts[si])
        r_id = rw_race[si]
        g_id = rw_gender[si]
        if r_id >= 0:
            rw_r_probs[out_i, r_id] = 1.0
            rw_has_r[out_i] = True
            rw_weights[out_i] = float(class_imp_weights[r_id])
        if g_id >= 0:
            rw_g_probs[out_i, g_id] = 1.0
            rw_has_g[out_i] = True

    return {
        "train": _agg_to_joint(agg_train, source="ncsbe_train", apply_prior_reweight=True, sublinear_power=0.5),
        "val": _agg_to_joint(agg_val, source="ncsbe_val", apply_prior_reweight=True, sublinear_power=1.0),
        "test_unseen": _agg_to_joint(agg_unseen, source="ncsbe_test_unseen", apply_prior_reweight=True, sublinear_power=1.0),
        "test_realworld": JointTable(
            firsts=rw_f_shuf,
            lasts=rw_l_shuf,
            race_probs=rw_r_probs,
            has_race=rw_has_r,
            gender_probs=rw_g_probs,
            has_gender=rw_has_g,
            weights=rw_weights,
            source="ncsbe_test_realworld",
        ),
    }


# =============================================================================
# Online Census 2020 Bayes-Composed Joint `(first, last)` Sampler (Train-Only!)
# =============================================================================


class CensusBayesJointSampler:
    """Dynamically composes nationally representative `(first, last)` pairs strictly from
    the TRAIN split (`h < 85`) of Census 2020 First Names (Race & Sex) + Last Names (Race).

    Computes exact closed-form 2020 US national Bayes posterior:
        P_US(r | f, l) proportional to pi_US[r] * P_2020(f | r) * P_2020(l | r)
    """

    def __init__(
        self,
        first_race_train: MarginalTable,
        last_race_train: MarginalTable,
        first_sex_train: MarginalTable | None = None,
        *,
        freq_power: float = 0.72,
        class_sampling_power: float = 0.95,
        seed: int = 42,
    ) -> None:
        if len(first_race_train) == 0 or len(last_race_train) == 0:
            raise ValueError("CensusBayesJointSampler requires non-empty train tables")

        self.rng = np.random.default_rng(seed)
        self.first_names = list(first_race_train.names)
        self.last_names = list(last_race_train.names)

        # Compute P(name | r) proportional to count(name) * P(r | name)
        f_joint = first_race_train.counts[:, None].astype(np.float64) * first_race_train.probs.astype(np.float64)
        l_joint = last_race_train.counts[:, None].astype(np.float64) * last_race_train.probs.astype(np.float64)

        self.p_f_given_r = f_joint / np.maximum(f_joint.sum(axis=0, keepdims=True), 1e-12)
        self.p_l_given_r = l_joint / np.maximum(l_joint.sum(axis=0, keepdims=True), 1e-12)

        # Tempered sampling distributions per class (so rare & common names are both well-sampled)
        f_samp = np.power(np.maximum(self.p_f_given_r, 0.0), freq_power)
        self.f_cdf = np.cumsum(f_samp / np.maximum(f_samp.sum(axis=0, keepdims=True), 1e-12), axis=0)
        l_samp = np.power(np.maximum(self.p_l_given_r, 0.0), freq_power)
        self.l_cdf = np.cumsum(l_samp / np.maximum(l_samp.sum(axis=0, keepdims=True), 1e-12), axis=0)

        # Class draw distribution (mildly tempered toward rare US groups for sharper Macro-F1;
        # targets remain EXACT US-2020 Bayes posteriors!)
        c_probs = np.power(US_PI, class_sampling_power)
        self.class_probs = c_probs / c_probs.sum()

        # Map first name -> Census 2020 sex probability if available
        self.first_has_sex = np.zeros(len(self.first_names), dtype=np.bool_)
        self.first_sex_probs = np.full((len(self.first_names), 2), 0.5, dtype=np.float32)
        if first_sex_train is not None:
            sex_lookup = {
                n: first_sex_train.probs[i] for i, n in enumerate(first_sex_train.names)
            }
            for i, fn in enumerate(self.first_names):
                sp = sex_lookup.get(fn)
                if sp is not None:
                    self.first_has_sex[i] = True
                    self.first_sex_probs[i] = sp

    def sample_batch(
        self, n: int
    ) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(firsts, lasts, race_probs, has_race, gender_probs, has_gender)`."""
        classes = self.rng.choice(5, size=n, p=self.class_probs)
        f_idx = np.empty(n, dtype=np.int64)
        l_idx = np.empty(n, dtype=np.int64)

        for r in range(5):
            mask = classes == r
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            u_f = self.rng.random(cnt)
            u_l = self.rng.random(cnt)
            f_idx[mask] = np.clip(np.searchsorted(self.f_cdf[:, r], u_f), 0, len(self.first_names) - 1)
            l_idx[mask] = np.clip(np.searchsorted(self.l_cdf[:, r], u_l), 0, len(self.last_names) - 1)

        # Exact closed-form Bayes posterior under 2020 US national priors
        # Add tiny floor (1e-12) to prevent 0/0 when a rare first & last never co-occurred in a class
        lik_f = np.maximum(self.p_f_given_r[f_idx], 1e-12)
        lik_l = np.maximum(self.p_l_given_r[l_idx], 1e-12)
        unnorm = US_PI[None, :] * lik_f * lik_l
        race_probs = (unnorm / np.maximum(unnorm.sum(axis=-1, keepdims=True), 1e-30)).astype(np.float32)

        firsts = [self.first_names[int(i)] for i in f_idx]
        lasts = [self.last_names[int(i)] for i in l_idx]
        has_race = np.ones(n, dtype=np.bool_)
        gender_probs = self.first_sex_probs[f_idx]
        has_gender = self.first_has_sex[f_idx]
        return firsts, lasts, race_probs, has_race, gender_probs, has_gender


# =============================================================================
# Unified DataBundle & Full Pipeline Orchestrator
# =============================================================================


@dataclass
class DataBundle:
    """All training, validation, unseen-test, and external OOD tables (architecture-agnostic)."""

    # Race marginals (split into train / val / test)
    census2020_last_train: MarginalTable
    census2020_last_val: MarginalTable
    census2020_last_test: MarginalTable

    census2020_first_train: MarginalTable
    census2020_first_val: MarginalTable
    census2020_first_test: MarginalTable

    race_marginals_last_train: list[MarginalTable] = field(default_factory=list)
    race_marginals_first_train: list[MarginalTable] = field(default_factory=list)

    # Gender marginals
    census2020_sex_train: MarginalTable | None = None
    census2020_sex_val: MarginalTable | None = None
    census2020_sex_test: MarginalTable | None = None
    gender_marginals_train: list[MarginalTable] = field(default_factory=list)
    gender_marginals_val: list[MarginalTable] = field(default_factory=list)
    gender_marginals_test: list[MarginalTable] = field(default_factory=list)

    # Joint `(first, last)` records (NCSBE 2026)
    joint_train: JointTable | None = None
    joint_val: JointTable | None = None
    joint_test_unseen: JointTable | None = None
    joint_test_realworld: JointTable | None = None

    # External zero-shot OOD benchmarks (never used in train/val!)
    ood_tzioumis_race: MarginalTable | None = None
    ood_nomquamgender_gender: MarginalTable | None = None

    # Online Census 2020 Bayes-composed joint pair sampler (strictly train-split)
    bayes_joint_sampler: CensusBayesJointSampler | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "census2020_last": {
                "train": len(self.census2020_last_train),
                "val": len(self.census2020_last_val),
                "test": len(self.census2020_last_test),
            },
            "census2020_first": {
                "train": len(self.census2020_first_train),
                "val": len(self.census2020_first_val),
                "test": len(self.census2020_first_test),
            },
            "race_marginals_last_train": {t.source: len(t) for t in self.race_marginals_last_train},
            "race_marginals_first_train": {t.source: len(t) for t in self.race_marginals_first_train},
            "gender_marginals_train": {t.source: len(t) for t in self.gender_marginals_train},
            "joint_ncsbe": {
                "train": len(self.joint_train) if self.joint_train else 0,
                "val": len(self.joint_val) if self.joint_val else 0,
                "test_unseen": len(self.joint_test_unseen) if self.joint_test_unseen else 0,
                "test_realworld": len(self.joint_test_realworld) if self.joint_test_realworld else 0,
            },
            "ood_benchmarks": {
                "tzioumis_2018_race": len(self.ood_tzioumis_race) if self.ood_tzioumis_race else 0,
                "nomquamgender_gender": len(self.ood_nomquamgender_gender) if self.ood_nomquamgender_gender else 0,
            },
        }


def prepare_datasets(
    data_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    include_ncsbe: bool = True,
    include_wgnd: bool = True,
    include_rosenman: bool = True,
    include_census2010: bool = True,
    ncsbe_max_rows: int | None = None,
) -> DataBundle:
    """Download, cache, parse, prior-align, and leakage-split all verified US datasets."""
    cfg = dict(config or {})
    root = Path(data_dir)
    raw_dir = root / "raw"
    proc_dir = root / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    def _cached_marginal(cache_name: str, builder) -> MarginalTable:
        p = proc_dir / f"{cache_name}.npz"
        if p.is_file():
            return MarginalTable.load_npz(p)
        tbl = builder()
        tbl.save_npz(p)
        return tbl

    print("[data] Preparing US Census 2020 First & Last datasets...", flush=True)
    c20_last = _cached_marginal(
        "census2020_last_race",
        lambda: parse_census_2020_race_xlsx(
            download_file(URLS["census2020_last_race"], raw_dir / "Names2020_LastNames_RaceHispanic.xlsx"),
            field_kind="last",
            source_name="census2020_last_race",
        ),
    )
    c20_first = _cached_marginal(
        "census2020_first_race",
        lambda: parse_census_2020_race_xlsx(
            download_file(URLS["census2020_first_race"], raw_dir / "Names2020_FirstNames_RaceHispanic.xlsx"),
            field_kind="first",
            source_name="census2020_first_race",
        ),
    )
    c20_sex = _cached_marginal(
        "census2020_first_sex",
        lambda: parse_census_2020_sex_xlsx(
            download_file(URLS["census2020_first_sex"], raw_dir / "Names2020_FirstNames_Sex.xlsx")
        ),
    )

    race_last_train = [c20_last.subset_by_split("train")]
    race_first_train = [c20_first.subset_by_split("train")]
    gender_train = [c20_sex.subset_by_split("train")]
    gender_val = [c20_sex.subset_by_split("val")]
    gender_test = [c20_sex.subset_by_split("test")]

    if include_census2010:
        print("[data] Preparing US Census 2010 Surnames...", flush=True)
        c10_last = _cached_marginal(
            "census2010_last_race",
            lambda: parse_census_2010_last_zip(
                download_file(URLS["census2010_last_zip"], raw_dir / "census2010_names.zip")
            ),
        )
        race_last_train.append(c10_last.subset_by_split("train"))

    if include_rosenman:
        print("[data] Preparing Rosenman et al. (2023) 6-state names (Bayes prior-shifted to US 2020)...", flush=True)
        ros_stats = download_file(URLS["rosenman_stats_json"], raw_dir / "rosenman_stats.json", min_bytes=100)
        ros_first = _cached_marginal(
            "rosenman_first_us",
            lambda: parse_rosenman_parquet_prior_shifted(
                download_file(URLS["rosenman_first_parquet"], raw_dir / "rosenman_first_name_race.parquet"),
                ros_stats,
                field_kind="first",
                source_name="rosenman_first_us",
            ),
        )
        ros_last = _cached_marginal(
            "rosenman_last_us",
            lambda: parse_rosenman_parquet_prior_shifted(
                download_file(URLS["rosenman_last_parquet"], raw_dir / "rosenman_last_name_race.parquet"),
                ros_stats,
                field_kind="last",
                source_name="rosenman_last_us",
            ),
        )
        race_first_train.append(ros_first.subset_by_split("train"))
        race_last_train.append(ros_last.subset_by_split("train"))

    print("[data] Preparing US SSA Baby Names (1880-2024, living-cohort weighted)...", flush=True)
    def _build_ssa() -> MarginalTable:
        primary_p: Path | None = None
        fallback_p: Path | None = None
        try:
            primary_p = download_file(URLS["ssa_primary_zip"], raw_dir / "ssa_babynames_dxdc.zip")
        except Exception as exc:
            print(f"[data] Primary SSA mirror failed ({exc}); using fallback mirror...", flush=True)
            fallback_p = download_file(URLS["ssa_fallback_txt"], raw_dir / "ssa_alldata.txt")
        return parse_ssa_babynames(primary_p, fallback_txt_path=fallback_p)

    ssa_tbl = _cached_marginal("ssa_1880_2024_living", _build_ssa)
    gender_train.append(ssa_tbl.subset_by_split("train"))
    gender_val.append(ssa_tbl.subset_by_split("val"))
    gender_test.append(ssa_tbl.subset_by_split("test"))

    if include_wgnd:
        print("[data] Preparing WIPO WGND 2.0 international gender names (with country weights)...", flush=True)
        wgnd_tbl = _cached_marginal(
            "wipo_wgnd2_d1",
            lambda: parse_wgnd2_d1_csv_gz(
                download_file(URLS["wgnd2_d1_csv_gz"], raw_dir / "wgnd_2_0_d1.csv.gz")
            ),
        )
        gender_train.append(wgnd_tbl.subset_by_split("train"))

    joint_train = joint_val = joint_test_unseen = joint_test_realworld = None
    if include_ncsbe:
        print("[data] Preparing NCSBE 2026 Statewide Voter Registration joint records...", flush=True)
        jt_paths = {
            k: proc_dir / f"ncsbe_{k}.npz"
            for k in ("train", "val", "test_unseen", "test_realworld")
        }
        if all(p.is_file() for p in jt_paths.values()):
            joint_train = JointTable.load_npz(jt_paths["train"])
            joint_val = JointTable.load_npz(jt_paths["val"])
            joint_test_unseen = JointTable.load_npz(jt_paths["test_unseen"])
            joint_test_realworld = JointTable.load_npz(jt_paths["test_realworld"])
        else:
            ncsbe_zip = download_file(
                URLS["ncsbe_statewide_zip"],
                raw_dir / "ncvoter_Statewide.zip",
                timeout=300,
                min_bytes=10_000_000,
            )
            splits = parse_ncsbe_statewide_zip(
                ncsbe_zip,
                max_rows=ncsbe_max_rows,
                seed=int(cfg.get("seed", 42)),
            )
            for k, tbl in splits.items():
                tbl.save_npz(jt_paths[k])
            joint_train = splits["train"]
            joint_val = splits["val"]
            joint_test_unseen = splits["test_unseen"]
            joint_test_realworld = splits["test_realworld"]

    print("[data] Preparing external zero-shot OOD benchmarks (Tzioumis 2018 & nomquamgender)...", flush=True)
    ood_tzioumis = _cached_marginal(
        "tzioumis_2018_ood",
        lambda: parse_tzioumis_2018_ood(
            download_file(URLS["tzioumis_2018_xlsx"], raw_dir / "tzioumis_2018.xlsx")
        ),
    )
    ood_nqg = _cached_marginal(
        "nomquamgender_ood",
        lambda: parse_nomquamgender_ood(
            download_file(URLS["nomquamgender_json"], raw_dir / "nomquamgender_name_data.json")
        ),
    )

    c20_last_tr = c20_last.subset_by_split("train")
    c20_first_tr = c20_first.subset_by_split("train")
    c20_sex_tr = c20_sex.subset_by_split("train")

    bayes_sampler = CensusBayesJointSampler(
        first_race_train=c20_first_tr,
        last_race_train=c20_last_tr,
        first_sex_train=c20_sex_tr,
        seed=int(cfg.get("seed", 42)),
    )

    return DataBundle(
        census2020_last_train=c20_last_tr,
        census2020_last_val=c20_last.subset_by_split("val"),
        census2020_last_test=c20_last.subset_by_split("test"),
        census2020_first_train=c20_first_tr,
        census2020_first_val=c20_first.subset_by_split("val"),
        census2020_first_test=c20_first.subset_by_split("test"),
        race_marginals_last_train=race_last_train,
        race_marginals_first_train=race_first_train,
        census2020_sex_train=c20_sex_tr,
        census2020_sex_val=c20_sex.subset_by_split("val"),
        census2020_sex_test=c20_sex.subset_by_split("test"),
        gender_marginals_train=gender_train,
        gender_marginals_val=gender_val,
        gender_marginals_test=gender_test,
        joint_train=joint_train,
        joint_val=joint_val,
        joint_test_unseen=joint_test_unseen,
        joint_test_realworld=joint_test_realworld,
        ood_tzioumis_race=ood_tzioumis,
        ood_nomquamgender_gender=ood_nqg,
        bayes_joint_sampler=bayes_sampler,
    )


# =============================================================================
# Synthetic Smoke-Test DataBundle (Zero Network, Exercises 100% of Pipeline)
# =============================================================================


def build_synthetic_smoke_bundle(seed: int = 42) -> DataBundle:
    """Build a tiny morphologically structured synthetic DataBundle for local CPU smoke tests."""
    rng = np.random.default_rng(seed)

    # Generate distinct morphological families per class so a tiny CPU run visibly learns!
    first_templates = [
        # (prefix/root, race_idx, is_female)
        (["john", "james", "robert", "william", "michael", "david", "thomas", "charles", "henry", "george"], 0, False),
        (["mary", "emily", "sarah", "hannah", "elizabeth", "claire", "abigail", "rachel", "lauren", "megan"], 0, True),
        (["deandre", "darnell", "tyrone", "terrell", "malik", "marquis", "deshawn", "jermaine", "kendre", "lamar"], 1, False),
        (["aaliyah", "shanice", "latoya", "tamika", "ebony", "imani", "keisha", "tanisha", "niya", "briana"], 1, True),
        (["jose", "carlos", "miguel", "juan", "luis", "mateo", "diego", "javier", "alejandro", "rafael"], 2, False),
        (["maria", "sofia", "camila", "valeria", "elena", "lucia", "carmen", "gabriela", "rosa", "isabella"], 2, True),
        (["wei", "ming", "arjun", "rohan", "hiroshi", "kenji", "minjun", "thanh", "vikram", "chen"], 3, False),
        (["priya", "ananya", "mei", "ling", "keiko", "yumi", "linh", "soojin", "divya", "sakura"], 3, True),
        (["chayton", "dakota", "koda", "takah", "navajo", "sequoyah", "elias", "mateus", "kai", "noah"], 4, False),
        (["aya", "winona", "tala", "kaya", "naomi", "leilani", "maya", "aria", "zoe", "sienna"], 4, True),
    ]
    last_templates = [
        (["smith", "johnson", "miller", "anderson", "wilson", "thompson", "o'connor", "muller", "macdonald", "schmidt"], 0),
        (["washington", "jefferson", "jackson", "brooks", "banks", "coleman", "okafor", "mensah", "mosley", "booker"], 1),
        (["garcia", "rodriguez", "martinez", "hernandez", "lopez", "nunez", "de la cruz", "ramirez", "sanchez", "castillo"], 2),
        (["chen", "wang", "nguyen", "patel", "kim", "takahashi", "subramanian", "tran", "zhang", "watanabe"], 3),
        (["begay", "yazzie", "locklear", "tsosie", "chavis", "oxendine", "lowry", "hunt", "sampson", "cummings"], 4),
    ]

    # Expand with synthetic orthographic variants so train/val/test hash buckets all get coverage
    suffix_vars = ["", "a", "o", "s", "son", "ez", "in", "en", "er", "ly", "na", "ta"]
    f_names_all: list[str] = []
    f_race_probs: list[np.ndarray] = []
    f_sex_probs: list[np.ndarray] = []
    f_counts: list[float] = []

    seen_f: set[str] = set()
    for base_list, r_idx, is_fem in first_templates:
        for base in base_list:
            for suf in suffix_vars:
                cand = normalize_name(base + suf)
                if not cand or cand in seen_f:
                    continue
                seen_f.add(cand)
                rp = np.full(5, 0.03, dtype=np.float32)
                rp[r_idx] = 0.88
                rp /= rp.sum()
                gp = np.array([0.94, 0.06] if is_fem else [0.06, 0.94], dtype=np.float32)
                f_names_all.append(cand)
                f_race_probs.append(rp)
                f_sex_probs.append(gp)
                f_counts.append(float(rng.integers(50, 5000)))

    l_names_all: list[str] = []
    l_race_probs: list[np.ndarray] = []
    l_counts: list[float] = []
    seen_l: set[str] = set()
    for base_list, r_idx in last_templates:
        for base in base_list:
            for suf in suffix_vars:
                cand = normalize_name(base + suf)
                if not cand or cand in seen_l:
                    continue
                seen_l.add(cand)
                rp = np.full(5, 0.025, dtype=np.float32)
                rp[r_idx] = 0.90
                rp /= rp.sum()
                l_names_all.append(cand)
                l_race_probs.append(rp)
                l_counts.append(float(rng.integers(50, 10000)))

    c20_first = MarginalTable(
        names=f_names_all,
        probs=np.stack(f_race_probs),
        counts=np.asarray(f_counts, dtype=np.float32),
        source="smoke_census2020_first",
        field_kind="first",
        task="race",
    )
    c20_sex = MarginalTable(
        names=f_names_all,
        probs=np.stack(f_sex_probs),
        counts=np.asarray(f_counts, dtype=np.float32),
        source="smoke_census2020_sex",
        field_kind="first",
        task="gender",
    )
    c20_last = MarginalTable(
        names=l_names_all,
        probs=np.stack(l_race_probs),
        counts=np.asarray(l_counts, dtype=np.float32),
        source="smoke_census2020_last",
        field_kind="last",
        task="race",
    )

    # Synthesize joint pairs across train, val, and unseen test
    def _make_joint(n: int, split_filter: str) -> JointTable:
        f_sub = c20_first.subset_by_split(split_filter)
        s_sub = c20_sex.subset_by_split(split_filter)
        l_sub = c20_last.subset_by_split(split_filter)
        if len(f_sub) == 0:
            f_sub, s_sub = c20_first, c20_sex
        if len(l_sub) == 0:
            l_sub = c20_last
        # Pair same-class names 85% of the time for realistic signal
        f_classes = np.argmax(f_sub.probs, axis=-1)
        l_classes = np.argmax(l_sub.probs, axis=-1)
        firsts, lasts = [], []
        r_p = np.zeros((n, 5), dtype=np.float32)
        g_p = np.zeros((n, 2), dtype=np.float32)
        for i in range(n):
            fi = int(rng.integers(0, len(f_sub)))
            fc = int(f_classes[fi])
            same_l = np.flatnonzero(l_classes == fc)
            if len(same_l) > 0 and rng.random() < 0.85:
                li = int(rng.choice(same_l))
            else:
                li = int(rng.integers(0, len(l_sub)))
            firsts.append(f_sub.names[fi])
            lasts.append(l_sub.names[li])
            p_comb = f_sub.probs[fi] * l_sub.probs[li]
            p_comb /= max(float(p_comb.sum()), 1e-12)
            r_p[i] = p_comb
            g_p[i] = s_sub.probs[fi]
        return JointTable(
            firsts=firsts,
            lasts=lasts,
            race_probs=r_p,
            has_race=np.ones(n, dtype=np.bool_),
            gender_probs=g_p,
            has_gender=np.ones(n, dtype=np.bool_),
            weights=np.ones(n, dtype=np.float32),
            source=f"smoke_joint_{split_filter}",
        )

    c20_first_tr = c20_first.subset_by_split("train")
    c20_last_tr = c20_last.subset_by_split("train")
    c20_sex_tr = c20_sex.subset_by_split("train")
    bayes_sampler = CensusBayesJointSampler(c20_first_tr, c20_last_tr, c20_sex_tr, seed=seed)

    return DataBundle(
        census2020_last_train=c20_last_tr,
        census2020_last_val=c20_last.subset_by_split("val"),
        census2020_last_test=c20_last.subset_by_split("test"),
        census2020_first_train=c20_first_tr,
        census2020_first_val=c20_first.subset_by_split("val"),
        census2020_first_test=c20_first.subset_by_split("test"),
        race_marginals_last_train=[c20_last_tr],
        race_marginals_first_train=[c20_first_tr],
        census2020_sex_train=c20_sex_tr,
        census2020_sex_val=c20_sex.subset_by_split("val"),
        census2020_sex_test=c20_sex.subset_by_split("test"),
        gender_marginals_train=[c20_sex_tr],
        gender_marginals_val=[c20_sex.subset_by_split("val")],
        gender_marginals_test=[c20_sex.subset_by_split("test")],
        joint_train=_make_joint(1200, "train"),
        joint_val=_make_joint(300, "val"),
        joint_test_unseen=_make_joint(300, "test"),
        joint_test_realworld=_make_joint(300, "train"),
        ood_tzioumis_race=c20_first.subset_by_split("test"),
        ood_nomquamgender_gender=c20_sex.subset_by_split("test"),
        bayes_joint_sampler=bayes_sampler,
    )
