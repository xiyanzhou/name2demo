"""Tabular file I/O and column auto-detection for CSV, Parquet, Excel, and Stata files."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

FIRST_COLUMN_CANDIDATES = (
    "first_name",
    "firstname",
    "fname",
    "first",
    "given_name",
    "givenname",
    "forename",
    "first_nm",
)

LAST_COLUMN_CANDIDATES = (
    "last_name",
    "lastname",
    "lname",
    "last",
    "surname",
    "family_name",
    "familyname",
    "last_nm",
)

FULL_COLUMN_CANDIDATES = (
    "full_name",
    "fullname",
    "name",
    "author_name",
    "author",
    "person_name",
    "respondent_name",
    "candidate_name",
    "student_name",
)

ZIP_COLUMN_CANDIDATES = (
    "zip_code",
    "zipcode",
    "zip",
    "zcta",
    "zcta5",
    "postal_code",
    "postalcode",
    "zip5",
)

COUNTY_COLUMN_CANDIDATES = (
    "county_fips",
    "countyfips",
    "cnty_fips",
    "county",
    "fips",
    "county_code",
    "county_geoid",
)

STATE_COLUMN_CANDIDATES = (
    "state_abbr",
    "state_code",
    "state_fips",
    "state",
    "st",
    "state_name",
)

TRACT_COLUMN_CANDIDATES = (
    "tract",
    "tract_fips",
    "census_tract",
    "tract_code",
    "tract_geoid",
    "tractfips",
)

BLOCK_GROUP_COLUMN_CANDIDATES = (
    "block_group",
    "bg",
    "blockgroup",
    "block_group_fips",
    "bg_fips",
    "block_group_code",
    "blockgroup_fips",
)

BLOCK_COLUMN_CANDIDATES = (
    "block",
    "block_fips",
    "census_block",
    "block_code",
    "blockfips",
    "tabblock",
    "tabblock20",
)


def _match_candidate(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    norm_map = {
        c.strip().lower().replace("_", "").replace(" ", "").replace("-", ""): c
        for c in columns
    }
    for cand in candidates:
        key = cand.replace("_", "")
        if key in norm_map:
            return norm_map[key]
    return None


def resolve_name_columns(
    columns: Sequence[str],
    *,
    first: str | None = None,
    last: str | None = None,
    full_name: str | None = None,
    tasks: Sequence[str] = ("gender", "race"),
) -> tuple[str | None, str | None, str | None]:
    """Validate explicit name columns or auto-detect common social-science column names."""
    col_set = set(columns)

    for arg_name, col in (("first", first), ("last", last), ("full_name", full_name)):
        if col is not None and col not in col_set:
            raise ValueError(
                f"Column {col!r} specified for `{arg_name}` was not found. "
                f"Available columns: {list(columns)}"
            )

    if full_name is not None and (first is not None or last is not None):
        raise ValueError("Specify either `full_name` OR `first`/`last`, not both.")

    if full_name is not None or first is not None or last is not None:
        return first, last, full_name

    # Auto-detect columns
    det_first = _match_candidate(columns, FIRST_COLUMN_CANDIDATES)
    det_last = _match_candidate(columns, LAST_COLUMN_CANDIDATES)
    det_full = _match_candidate(columns, FULL_COLUMN_CANDIDATES)

    if det_first is not None and det_last is not None:
        return det_first, det_last, None
    if det_full is not None:
        return None, None, det_full

    norm_tasks = {t.lower() for t in tasks}
    if norm_tasks == {"gender"} and det_first is not None:
        return det_first, None, None
    if norm_tasks == {"race"} and det_last is not None:
        return None, det_last, None
    if det_first is not None:
        return det_first, None, None
    if det_last is not None:
        return None, det_last, None

    raise ValueError(
        "Could not auto-detect name column(s) from your dataset.\n"
        f"Available columns: {list(columns)}\n"
        "Please pass `first=...`, `last=...`, or `full_name=...` explicitly, e.g.:\n"
        "  name2demo.predict_file('data.csv', first='fname', last='lname', output='out.csv')"
    )


def resolve_geo_columns(
    columns: Sequence[str],
    *,
    zip: str | None = None,
    county: str | None = None,
    state: str | None = None,
    tract: str | None = None,
    block_group: str | None = None,
    block: str | None = None,
    auto_geo: bool = False,
) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None]:
    """Validate explicit geographic columns and optionally auto-detect common geo columns."""
    col_set = set(columns)

    for arg_name, col in (
        ("zip", zip),
        ("county", county),
        ("state", state),
        ("tract", tract),
        ("block_group", block_group),
        ("block", block),
    ):
        if col is not None and col not in col_set:
            raise ValueError(
                f"Column {col!r} specified for `{arg_name}` was not found. "
                f"Available columns: {list(columns)}"
            )

    if not auto_geo:
        return zip, county, state, tract, block_group, block

    res_zip = zip if zip is not None else _match_candidate(columns, ZIP_COLUMN_CANDIDATES)
    res_county = (
        county if county is not None else _match_candidate(columns, COUNTY_COLUMN_CANDIDATES)
    )
    res_state = state if state is not None else _match_candidate(columns, STATE_COLUMN_CANDIDATES)
    res_tract = tract if tract is not None else _match_candidate(columns, TRACT_COLUMN_CANDIDATES)
    res_bg = (
        block_group
        if block_group is not None
        else _match_candidate(columns, BLOCK_GROUP_COLUMN_CANDIDATES)
    )
    res_block = block if block is not None else _match_candidate(columns, BLOCK_COLUMN_CANDIDATES)
    return res_zip, res_county, res_state, res_tract, res_bg, res_block


def resolve_covariate_columns(
    columns: Sequence[str],
    *,
    age: str | None = None,
    sex: str | None = None,
    party: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Validate explicit covariate columns (never auto-detected implicitly)."""
    col_set = set(columns)
    for arg_name, col in (("age", age), ("sex", sex), ("party", party)):
        if col is not None and col not in col_set:
            raise ValueError(
                f"Column {col!r} specified for `{arg_name}` was not found. "
                f"Available columns: {list(columns)}"
            )
    return age, sex, party


def _pl_to_pandas(df: pl.DataFrame) -> Any:
    """Convert a Polars DataFrame to pandas, falling back cleanly when pyarrow is absent."""
    import pandas as pd

    try:
        return df.to_pandas()
    except ImportError:
        is_empty = len(df) == 0
        data: dict[str, Any] = {}
        for name, dtype in df.schema.items():
            vals = [] if is_empty else df[name].to_list()
            has_nulls = not is_empty and df[name].null_count() > 0
            if dtype == pl.Boolean:
                pd_dtype = "boolean" if has_nulls else "bool"
                data[name] = pd.Series(vals, dtype=pd_dtype)
            elif dtype.is_integer():
                if dtype == pl.UInt64:
                    pd_dtype = "UInt64" if has_nulls else "uint64"
                else:
                    pd_dtype = "Int64" if has_nulls else "int64"
                data[name] = pd.Series(vals, dtype=pd_dtype)
            elif dtype.is_float():
                data[name] = pd.Series(vals, dtype="float64")
            else:
                data[name] = pd.Series(vals, dtype="object" if is_empty else None)
        return pd.DataFrame(data)


def _pandas_col_to_pl(name: str, series: Any, pd: Any) -> pl.Series:
    """Convert a single pandas Series to a Polars Series without requiring pyarrow."""
    dt = series.dtype
    if len(series) > 0:
        vals: list[Any] = []
        has_non_null = False
        for v in series.tolist():
            try:
                is_na = bool(pd.isna(v))
            except (TypeError, ValueError):
                is_na = False
            if is_na:
                vals.append(None)
            else:
                vals.append(v)
                has_non_null = True

        if has_non_null:
            try:
                return pl.Series(name, vals)
            except (TypeError, OverflowError, ValueError):
                try:
                    return pl.Series(name, vals, strict=False)
                except (TypeError, OverflowError, ValueError):
                    return pl.Series(
                        name,
                        [None if v is None else str(v) for v in vals],
                        dtype=pl.String,
                    )
    else:
        vals = []

    if pd.api.types.is_bool_dtype(dt):
        return pl.Series(name, vals, dtype=pl.Boolean)
    if pd.api.types.is_integer_dtype(dt):
        return pl.Series(name, vals, dtype=pl.Int64)
    if pd.api.types.is_float_dtype(dt):
        return pl.Series(name, vals, dtype=pl.Float64)
    if pd.api.types.is_datetime64_any_dtype(dt):
        return pl.Series(name, vals, dtype=pl.Datetime)
    if isinstance(dt, pd.StringDtype):
        return pl.Series(name, vals, dtype=pl.String)
    return pl.Series(name, vals, dtype=pl.String if len(vals) == 0 else pl.Null)


def _pandas_to_pl(pdf: Any) -> pl.DataFrame:
    """Convert a pandas DataFrame to Polars, falling back cleanly when pyarrow is absent."""
    try:
        return pl.from_pandas(pdf)
    except ImportError:
        import pandas as pd

        return pl.DataFrame(
            [
                _pandas_col_to_pl(str(col), pdf.iloc[:, idx], pd)
                for idx, col in enumerate(pdf.columns)
            ]
        )


def _read_table(
    path: Path,
    *,
    separator: str | None = None,
    sheet_name: str | int | None = None,
) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(path, separator=separator or ",", infer_schema_length=10_000)
    if suffix == ".tsv":
        return pl.read_csv(path, separator=separator or "\t", infer_schema_length=10_000)
    if suffix == ".parquet":
        return pl.read_parquet(path)
    if suffix in (".ndjson", ".jsonl"):
        return pl.read_ndjson(path)
    if suffix in (".xlsx", ".xls"):
        try:
            kwargs: dict[str, Any] = {}
            if sheet_name is not None:
                kwargs["sheet_name"] = sheet_name
            return pl.read_excel(path, **kwargs)
        except Exception:
            try:
                import openpyxl  # noqa: F401
                import pandas as pd  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "Reading Excel (.xlsx/.xls) files requires `openpyxl` (and optionally `pandas`).\n"
                    "Install with: pip install 'name2demo[excel]'  (or: pip install openpyxl)"
                ) from exc
            import pandas as pd

            pdf = pd.read_excel(path, sheet_name=0 if sheet_name is None else sheet_name)
            return _pandas_to_pl(pdf)
    if suffix == ".dta":
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "Reading Stata (.dta) files requires `pandas`.\n"
                "Install with: pip install 'name2demo[stata]'  (or: pip install pandas)"
            ) from exc
        pdf = pd.read_stata(path)
        return _pandas_to_pl(pdf)

    raise ValueError(
        f"Unsupported file extension {suffix!r} for {path.name!r}. "
        "Supported formats: .csv, .tsv, .parquet, .ndjson/.jsonl, .xlsx/.xls, .dta"
    )


def _write_table(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.write_csv(path)
        return
    if suffix == ".tsv":
        df.write_csv(path, separator="\t")
        return
    if suffix == ".parquet":
        df.write_parquet(path)
        return
    if suffix in (".ndjson", ".jsonl"):
        df.write_ndjson(path)
        return
    if suffix == ".xlsx":
        try:
            import openpyxl  # noqa: F401
            import pandas as pd  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Writing Excel (.xlsx) files requires `openpyxl` and `pandas`.\n"
                "Install with: pip install 'name2demo[all]'"
            ) from exc
        _pl_to_pandas(df).to_excel(path, index=False)
        return
    if suffix == ".dta":
        try:
            import pandas as pd  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Writing Stata (.dta) files requires `pandas`.\n"
                "Install with: pip install 'name2demo[stata]'"
            ) from exc
        pdf = _pl_to_pandas(df)
        for col in pdf.columns:
            s = pdf[col]
            if (
                len(s) > 0
                and (pd.api.types.is_string_dtype(s.dtype) or s.dtype == object)
                and s.isna().all()
            ):
                pdf[col] = ""
        pdf.to_stata(path, write_index=False, version=118)
        return

    raise ValueError(
        f"Unsupported output extension {suffix!r} for {path.name!r}. "
        "Supported formats: .csv, .tsv, .parquet, .ndjson/.jsonl, .xlsx, .dta"
    )


def predict_file(
    input_path: str | Path,
    output: str | Path | None = None,
    *,
    first: str | None = None,
    last: str | None = None,
    full_name: str | None = None,
    zip: str | None = None,
    county: str | None = None,
    state: str | None = None,
    tract: str | None = None,
    block_group: str | None = None,
    block: str | None = None,
    age: str | None = None,
    sex: str | None = None,
    party: str | None = None,
    auto_geo: bool = False,
    tasks: Sequence[str] = ("gender", "race"),
    prefix: str = "",
    gender_threshold: float | None = None,
    race_threshold: float | None = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
    party_priors: Any = None,
    auto_fetch: bool = False,
    separator: str | None = None,
    sheet_name: str | int | None = None,
    return_pandas: bool = False,
) -> Any:
    """Run demographic inference directly on a CSV, TSV, Parquet, NDJSON, Excel, or Stata file.

    Supports optional Neural-BIFSG / BISG geographic fusion via `zip`, `county`, `state`,
    `tract`, `block_group`, `block` (or `auto_geo=True` to detect common geo columns
    automatically), explicit demographic/voter covariates (`age`, `sex`, `party`), custom
    `prior`, `party_priors`, `smoothing`, `include_geo_level`, and `auto_fetch`.

    Best practice for social-science research: prefer the calibrated probability columns
    (`prob_female`, `prob_white`, `prob_black`, `prob_hispanic`, `prob_api`, `prob_other`)
    as weights or continuous covariates in regressions/aggregations rather than hard argmax labels.
    """
    in_path = Path(input_path)
    df = _read_table(in_path, separator=separator, sheet_name=sheet_name)

    res_zip, res_county, res_state, res_tract, res_bg, res_block = resolve_geo_columns(
        df.columns,
        zip=zip,
        county=county,
        state=state,
        tract=tract,
        block_group=block_group,
        block=block,
        auto_geo=auto_geo,
    )
    res_age, res_sex, res_party = resolve_covariate_columns(
        df.columns,
        age=age,
        sex=sex,
        party=party,
    )
    has_geo_or_cov = any(
        x is not None
        for x in (res_zip, res_county, res_state, res_tract, res_bg, res_block, res_age, res_sex, res_party)
    )
    norm_tasks = tuple(t.lower() for t in tasks)

    # Ensure selected name columns are String-typed even if a file had all-null columns.
    if (
        first is None
        and last is None
        and full_name is None
        and norm_tasks == ("race",)
        and has_geo_or_cov
    ):
        try:
            res_first, res_last, res_full = resolve_name_columns(
                df.columns,
                first=first,
                last=last,
                full_name=full_name,
                tasks=tasks,
            )
        except ValueError:
            res_first, res_last, res_full = None, None, None
    else:
        res_first, res_last, res_full = resolve_name_columns(
            df.columns,
            first=first,
            last=last,
            full_name=full_name,
            tasks=tasks,
        )

    cast_exprs = [
        pl.col(c).cast(pl.String)
        for c in (res_first, res_last, res_full)
        if c is not None and df.schema[c] != pl.String
    ]
    if cast_exprs:
        df = df.with_columns(cast_exprs)

    result = df.name2demo.predict(
        first=res_first,
        last=res_last,
        full_name=res_full,
        zip=res_zip,
        county=res_county,
        state=res_state,
        tract=res_tract,
        block_group=res_bg,
        block=res_block,
        age=res_age,
        sex=res_sex,
        party=res_party,
        auto_geo=False,
        tasks=tuple(tasks),
        prefix=prefix,
        gender_threshold=gender_threshold,
        race_threshold=race_threshold,
        prior=prior,
        smoothing=smoothing,
        include_geo_level=include_geo_level,
        party_priors=party_priors,
        auto_fetch=auto_fetch,
    )

    if output is not None:
        _write_table(result, Path(output))

    if return_pandas:
        return _pl_to_pandas(result)
    return result
