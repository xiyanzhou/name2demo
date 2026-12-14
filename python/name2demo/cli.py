"""Zero-code command-line interface for `name2demo`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import name2demo


def _format_prob(val: float | None) -> str:
    return "null" if val is None else f"{val:.4f}"


def _print_single_prediction(
    *,
    first: str | None = None,
    last: str | None = None,
    full_name: str | None = None,
    tasks: tuple[str, ...] = ("gender", "race"),
) -> None:
    if full_name is not None:
        sf, sl = name2demo.split_full_name(full_name)
        print(f"Input:      {full_name!r}  (parsed: first={sf!r}, last={sl!r})")
    else:
        print(f"Input:      first={first!r}, last={last!r}")

    if "gender" in tasks:
        g = name2demo.predict_gender(first=first, last=last, full_name=full_name)
        print(
            f"Gender:     {g['gender']}  (confidence={_format_prob(g['confidence'])}, "
            f"female={_format_prob(g['prob_female'])}, male={_format_prob(g['prob_male'])})"
        )
    if "race" in tasks:
        r = name2demo.predict_race(first=first, last=last, full_name=full_name)
        print(
            f"US Race:    {r['race']}  (confidence={_format_prob(r['confidence'])}, "
            f"white={_format_prob(r['prob_white'])}, black={_format_prob(r['prob_black'])}, "
            f"hispanic={_format_prob(r['prob_hispanic'])}, api={_format_prob(r['prob_api'])}, "
            f"other={_format_prob(r['prob_other'])})"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="name2demo",
        description=(
            "Predict gender and US race/ethnicity probabilities from personal names "
            "or directly from CSV/TSV/Parquet/NDJSON/Excel/Stata files."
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
            tasks=tasks,
            prefix=args.prefix,
            gender_threshold=args.gender_threshold,
            race_threshold=args.race_threshold,
            sheet_name=args.sheet,
        )
        elapsed = time.perf_counter() - t0
        if args.output:
            print(f"Wrote {len(df):,} rows to {args.output} in {elapsed:.3f}s")
        else:
            print(df)
        return 0

    # Case 2: single-name quick lookup mode
    if args.target is not None:
        _print_single_prediction(full_name=args.target, tasks=tasks)
        return 0
    if args.first is not None or args.last is not None or args.full_name is not None:
        _print_single_prediction(
            first=args.first,
            last=args.last,
            full_name=args.full_name,
            tasks=tasks,
        )
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
