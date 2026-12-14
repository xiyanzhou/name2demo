"""Zero-code command-line interface for `name2demo`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import name2demo


def _format_prob(val: float | None) -> str:
    return "null" if val is None else f"{val:.4f}"


def _parse_cli_prior(raw: str | None) -> Any:
    if raw is None:
        return None
    stripped = raw.strip()
    low = stripped.lower()
    if low in ("us_18plus", "us_all"):
        return low
    if stripped.startswith("["):
        return json.loads(stripped)
    if "," in stripped:
        return [float(part.strip()) for part in stripped.split(",")]
    return stripped


def _print_single_prediction(
    *,
    first: str | None = None,
    last: str | None = None,
    full_name: str | None = None,
    zip: str | None = None,
    county: str | None = None,
    state: str | None = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
    gender_threshold: float | None = None,
    race_threshold: float | None = None,
    tasks: tuple[str, ...] = ("gender", "race"),
) -> None:
    geo_parts = [
        f"{k}={v!r}"
        for k, v in (("zip", zip), ("county", county), ("state", state))
        if v is not None
    ]
    geo_suffix = f"  ({', '.join(geo_parts)})" if geo_parts else ""

    if full_name is not None:
        sf, sl = name2demo.split_full_name(full_name)
        print(f"Input:      {full_name!r}  (parsed: first={sf!r}, last={sl!r}){geo_suffix}")
    elif first is not None or last is not None:
        print(f"Input:      first={first!r}, last={last!r}{geo_suffix}")
    else:
        print(f"Input:      {', '.join(geo_parts)}")

    if "gender" in tasks:
        g = name2demo.predict_gender(
            first=first,
            last=last,
            full_name=full_name,
            threshold=gender_threshold,
        )
        print(
            f"Gender:     {g['gender']}  (confidence={_format_prob(g['confidence'])}, "
            f"female={_format_prob(g['prob_female'])}, male={_format_prob(g['prob_male'])})"
        )
    if "race" in tasks:
        r = name2demo.predict_race(
            first=first,
            last=last,
            full_name=full_name,
            threshold=race_threshold,
            zip=zip,
            county=county,
            state=state,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
        )
        geo_info = (
            f", geo_level={r['geo_level']}"
            if include_geo_level and "geo_level" in r
            else ""
        )
        print(
            f"US Race:    {r['race']}  (confidence={_format_prob(r['confidence'])}{geo_info}, "
            f"white={_format_prob(r['prob_white'])}, black={_format_prob(r['prob_black'])}, "
            f"hispanic={_format_prob(r['prob_hispanic'])}, api={_format_prob(r['prob_api'])}, "
            f"other={_format_prob(r['prob_other'])})"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="name2demo",
        description=(
            "Predict gender and US race/ethnicity probabilities from personal names "
            "(with optional Census 2020 Neural-BIFSG geography) or directly from "
            "CSV/TSV/Parquet/NDJSON/Excel/Stata files."
        ),
    )
    parser.add_argument(
        "target",
        nargs="?",
        help=(
            "Input file path (.csv, .tsv, .parquet, .ndjson, .xlsx, .dta) OR a single "
            "person's full name (e.g. 'Ada Lovelace')."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output file path (.csv, .tsv, .parquet, .ndjson, .xlsx, .dta).",
    )
    parser.add_argument(
        "--first",
        help="First-name column name (file mode) or literal first name (single-name mode).",
    )
    parser.add_argument(
        "--last",
        help="Last-name column name (file mode) or literal last name (single-name mode).",
    )
    parser.add_argument(
        "--full-name",
        dest="full_name",
        help="Full-name column name (file mode) or literal full name (single-name mode).",
    )
    parser.add_argument(
        "--zip",
        help="ZIP/ZCTA column name (file mode) or literal ZIP code (single-name mode).",
    )
    parser.add_argument(
        "--county",
        help="County FIPS column name (file mode) or literal county FIPS (single-name mode).",
    )
    parser.add_argument(
        "--state",
        help="State column name (file mode) or literal state code/name (single-name mode).",
    )
    parser.add_argument(
        "--auto-geo",
        action="store_true",
        dest="auto_geo",
        help="Auto-detect common zip/county/state columns in file mode.",
    )
    parser.add_argument(
        "--prior",
        default=None,
        help=(
            "Optional race prior preset ('us_18plus', 'us_all') or 5 comma-separated "
            "weights [white,black,hispanic,api,other]."
        ),
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=None,
        help="Empirical-Bayes geographic Dirichlet smoothing alpha (default: 0.5).",
    )
    parser.add_argument(
        "--include-geo-level",
        action="store_true",
        dest="include_geo_level",
        help="Include matched geography level ('zip'/'county'/'state'/'none') in output.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=("gender", "race"),
        default=["gender", "race"],
        help="Tasks to run (default: gender race).",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional prefix for appended prediction columns.",
    )
    parser.add_argument(
        "--gender-threshold",
        type=float,
        default=None,
        help="Optional confidence threshold below which gender is reported as 'unknown'.",
    )
    parser.add_argument(
        "--race-threshold",
        type=float,
        default=None,
        help="Optional confidence threshold below which race is reported as 'unknown'.",
    )
    parser.add_argument(
        "--sheet",
        default=None,
        help="Excel sheet name or index (for .xlsx/.xls inputs).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"name2demo {name2demo.__version__} ({name2demo.engine_info()})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = tuple(args.tasks)
    parsed_prior = _parse_cli_prior(args.prior)

    # Case 1: target looks like an existing file (or has a known tabular extension / -o passed)
    file_exts = {".csv", ".tsv", ".parquet", ".ndjson", ".jsonl", ".xlsx", ".xls", ".dta"}
    is_file_mode = False
    if args.target is not None:
        p = Path(args.target)
        if p.exists() or p.suffix.lower() in file_exts or args.output is not None:
            is_file_mode = True

    if is_file_mode:
        assert args.target is not None
        t0 = time.perf_counter()
        df = name2demo.predict_file(
            args.target,
            output=args.output,
            first=args.first,
            last=args.last,
            full_name=args.full_name,
            zip=args.zip,
            county=args.county,
            state=args.state,
            auto_geo=args.auto_geo,
            tasks=tasks,
            prefix=args.prefix,
            gender_threshold=args.gender_threshold,
            race_threshold=args.race_threshold,
            prior=parsed_prior,
            smoothing=args.smoothing,
            include_geo_level=args.include_geo_level,
            sheet_name=args.sheet,
        )
        elapsed = time.perf_counter() - t0
        if args.output:
            print(f"Wrote {len(df):,} rows to {args.output} in {elapsed:.3f}s")
        else:
            print(df)
        return 0

    # Case 2: single-name / single-record quick lookup mode
    if args.target is not None:
        _print_single_prediction(
            full_name=args.target,
            zip=args.zip,
            county=args.county,
            state=args.state,
            prior=parsed_prior,
            smoothing=args.smoothing,
            include_geo_level=args.include_geo_level,
            gender_threshold=args.gender_threshold,
            race_threshold=args.race_threshold,
            tasks=tasks,
        )
        return 0
    if any(
        x is not None
        for x in (args.first, args.last, args.full_name, args.zip, args.county, args.state)
    ):
        _print_single_prediction(
            first=args.first,
            last=args.last,
            full_name=args.full_name,
            zip=args.zip,
            county=args.county,
            state=args.state,
            prior=parsed_prior,
            smoothing=args.smoothing,
            include_geo_level=args.include_geo_level,
            gender_threshold=args.gender_threshold,
            race_threshold=args.race_threshold,
            tasks=tasks,
        )
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
