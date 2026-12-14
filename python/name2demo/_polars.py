"""Native Polars expression plugins and `.name2demo` namespaces."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
from polars.plugins import register_plugin_function

if TYPE_CHECKING:
    from polars._typing import IntoExpr

PLUGIN_PATH = Path(__file__).parent

GENDER_FIELDS = ("gender", "prob_female", "prob_male", "confidence")
RACE_FIELDS = (
    "race",
    "prob_white",
    "prob_black",
    "prob_hispanic",
    "prob_api",
    "prob_other",
    "confidence",
)
BOTH_FIELDS = (
    "gender",
    "prob_female",
    "prob_male",
    "gender_confidence",
    "race",
    "prob_white",
    "prob_black",
    "prob_hispanic",
    "prob_api",
    "prob_other",
    "race_confidence",
)
GEO_FIELDS = (
    "geo_level",
    "geo_code",
    "pop18",
    "prob_white",
    "prob_black",
    "prob_hispanic",
    "prob_api",
    "prob_other",
)

RACE_KEYS = ("white", "black", "hispanic", "api", "other")
PRIOR_US_18PLUS = [
    157_118_573.0 / 258_343_281.0,
    30_266_080.0 / 258_343_281.0,
    43_322_792.0 / 258_343_281.0,
    16_165_296.0 / 258_343_281.0,
    11_470_540.0 / 258_343_281.0,
]
PRIOR_US_ALL = [0.5784, 0.1205, 0.1873, 0.0613, 0.0525]


def resolve_prior(prior: Any) -> list[float] | None:
    """Validate and normalize a race prior specification to a 5-element list summing to 1.0."""
    if prior is None:
        return None
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key == "us_18plus":
            return list(PRIOR_US_18PLUS)
        if key == "us_all":
            return list(PRIOR_US_ALL)
        raise ValueError(
            f"Unknown prior preset {prior!r}. Expected 'us_18plus', 'us_all', "
            "a 5-element sequence [white, black, hispanic, api, other], or a dict."
        )
    if isinstance(prior, Mapping):
        norm = {str(k).strip().lower(): v for k, v in prior.items()}
        if set(norm.keys()) != set(RACE_KEYS):
            raise ValueError(
                f"Prior dict must contain exact keys {RACE_KEYS}, got {tuple(prior.keys())}."
            )
        raw_vals = [norm[k] for k in RACE_KEYS]
    elif isinstance(prior, (bytes, bytearray)):
        raise TypeError("Unsupported prior type: bytes")
    elif isinstance(prior, Sequence) or hasattr(prior, "__array__") or isinstance(prior, Iterable):
        raw_vals = list(prior)
        if len(raw_vals) != 5:
            raise ValueError(
                f"Prior sequence must have 5 elements {RACE_KEYS}, got {len(raw_vals)}."
            )
    else:
        raise TypeError(f"Unsupported prior type: {type(prior).__name__}")

    vals: list[float] = []
    for item in raw_vals:
        if isinstance(item, bool):
            raise TypeError("Prior weights must be numeric, not bool.")
        try:
            fval = float(item)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Prior weights must be numeric, got {item!r}.") from exc
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"Prior weights must be finite and >= 0, got {item!r}.")
        vals.append(fval)

    total = sum(vals)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Prior weights must have a positive sum > 0.")
    return [v / total for v in vals]


def validate_smoothing(smoothing: Any) -> float | None:
    """Validate optional empirical-Bayes Dirichlet smoothing strength."""
    if smoothing is None:
        return None
    if isinstance(smoothing, bool):
        raise TypeError("smoothing must be a non-negative float or None, not bool.")
    try:
        val = float(smoothing)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"smoothing must be numeric, got {smoothing!r}.") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"smoothing must be finite and >= 0, got {smoothing!r}.")
    return val


def is_sequence_like(obj: Any) -> bool:
    """Return True for non-string sequences and >=1D array-likes (excluding 0-D scalars)."""
    if isinstance(obj, (str, bytes, bytearray)):
        return False
    if isinstance(obj, Sequence):
        return True
    return hasattr(obj, "__array__") and getattr(obj, "ndim", 0) > 0


def _scalar_name_to_opt_str(val: Any) -> str | None:
    """Convert a scalar name value (`str | None | NaN | pd.NA`) to `str | None`."""
    if val is None:
        return None
    tn = type(val).__name__
    if tn in ("NAType", "NaTType"):
        return None
    if hasattr(val, "item") and not isinstance(val, (bytes, bytearray, str)):
        val = val.item()
        if val is None:
            return None
    if isinstance(val, str):
        return val
    if isinstance(val, float) and math.isnan(val):
        return None
    raise TypeError(f"Unsupported name value type: {type(val).__name__}")


def _scalar_geo_to_opt_str(val: Any) -> str | None:
    """Convert a scalar geo value (str/int/float/None/NaN/pd.NA) to `str | None`."""
    if val is None:
        return None
    tn = type(val).__name__
    if tn in ("NAType", "NaTType"):
        return None
    if hasattr(val, "item") and not isinstance(val, (bytes, bytearray, str)):
        val = val.item()
        if val is None:
            return None
    if isinstance(val, bool):
        raise TypeError("Geographic code cannot be a bool.")
    if isinstance(val, str):
        return val
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val):
            return None
        if not math.isfinite(val):
            raise ValueError(f"Geographic code must be finite, got {val!r}.")
        return str(int(val)) if val.is_integer() else str(val)
    raise TypeError(f"Unsupported geographic code type: {type(val).__name__}")


def _to_expr(x: IntoExpr) -> pl.Expr:
    return pl.col(x) if isinstance(x, str) else x  # type: ignore[return-value]


def _to_name_str_expr(x: IntoExpr) -> pl.Expr:
    return _to_expr(x).cast(pl.String)


def _to_geo_expr(x: Any) -> pl.Expr:
    if x is None:
        return pl.lit(None, dtype=pl.String)
    if isinstance(x, pl.Expr):
        return x.cast(pl.String)
    if isinstance(x, str):
        return pl.col(x).cast(pl.String)
    return pl.lit(_scalar_geo_to_opt_str(x), dtype=pl.String)


def normalize_name_expr(name: IntoExpr) -> pl.Expr:
    """Polars expression normalizing personal names (Unicode NFKD, titles/suffixes)."""
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name="normalize_name_expr",
        args=[_to_expr(name)],
        is_elementwise=True,
        is_deterministic=True,
    )


def split_full_name_expr(full_name: IntoExpr) -> pl.Expr:
    """Polars expression splitting messy full names into `Struct{first, last}`."""
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name="split_full_name_expr",
        args=[_to_expr(full_name)],
        is_elementwise=True,
        is_deterministic=True,
    )


def lookup_geo_expr(
    zip: IntoExpr | int | float | None = None,
    county: IntoExpr | int | float | None = None,
    state: IntoExpr | int | float | None = None,
) -> pl.Expr:
    """Polars expression looking up 2020 Census 18+ geographic demographic priors."""
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name="lookup_geo_expr",
        args=[_to_geo_expr(zip), _to_geo_expr(county), _to_geo_expr(state)],
        is_elementwise=False,
        is_deterministic=True,
    )


def _apply_struct_threshold(
    expr: pl.Expr,
    *,
    label_field: str,
    conf_field: str,
    threshold: float | None,
) -> pl.Expr:
    if threshold is None or threshold <= 0.0:
        return expr
    return expr.struct.with_fields(
        pl.when(pl.field(conf_field).is_not_null() & (pl.field(conf_field) < threshold))
        .then(pl.lit("unknown"))
        .otherwise(pl.field(label_field))
        .alias(label_field)
    )


def predict_gender_expr(
    first: IntoExpr,
    last: IntoExpr | None = None,
    *,
    full_name: bool = False,
    threshold: float | None = None,
) -> pl.Expr:
    """Polars expression predicting gender probabilities and label as a `Struct`."""
    if full_name:
        if last is not None:
            raise ValueError("Cannot pass `last` when `full_name=True`.")
        e = register_plugin_function(
            plugin_path=PLUGIN_PATH,
            function_name="predict_gender_full_name",
            args=[_to_expr(first)],
            is_elementwise=False,
            is_deterministic=True,
        )
    else:
        args = [_to_expr(first)] if last is None else [_to_expr(first), _to_expr(last)]
        e = register_plugin_function(
            plugin_path=PLUGIN_PATH,
            function_name="predict_gender",
            args=args,
            is_elementwise=False,
            is_deterministic=True,
        )
    return _apply_struct_threshold(
        e, label_field="gender", conf_field="confidence", threshold=threshold
    )


def predict_race_expr(
    name_or_first: IntoExpr | None = None,
    last: IntoExpr | None = None,
    *,
    first: IntoExpr | None = None,
    full_name: bool = False,
    threshold: float | None = None,
    zip: IntoExpr | int | float | None = None,
    county: IntoExpr | int | float | None = None,
    state: IntoExpr | int | float | None = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
) -> pl.Expr:
    """Polars expression predicting US race/ethnicity (optional BIFSG geo/prior fusion)."""
    if name_or_first is not None and first is not None:
        raise ValueError("Cannot pass both positional `name_or_first` and keyword `first`.")

    resolved_prior = resolve_prior(prior)
    resolved_smoothing = validate_smoothing(smoothing)
    use_geo = (
        any(x is not None for x in (zip, county, state, resolved_prior, resolved_smoothing))
        or bool(include_geo_level)
    )

    if full_name:
        if last is not None:
            raise ValueError("Cannot pass `last` when `full_name=True`.")
        fn_arg = name_or_first if name_or_first is not None else first
        if fn_arg is None:
            raise ValueError("Provide a full_name expression when `full_name=True`.")
        if use_geo:
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_race_full_name_geo",
                args=[
                    _to_name_str_expr(fn_arg),
                    _to_geo_expr(zip),
                    _to_geo_expr(county),
                    _to_geo_expr(state),
                ],
                kwargs={
                    "prior": resolved_prior,
                    "smoothing": resolved_smoothing,
                    "include_geo_level": bool(include_geo_level),
                },
                is_elementwise=False,
                is_deterministic=True,
            )
        else:
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_race_full_name",
                args=[_to_expr(fn_arg)],
                is_elementwise=False,
                is_deterministic=True,
            )
        return _apply_struct_threshold(
            e, label_field="race", conf_field="confidence", threshold=threshold
        )

    if name_or_first is not None:
        if last is None:
            resolved_first: IntoExpr | None = None
            resolved_last: IntoExpr | None = name_or_first
        else:
            resolved_first = name_or_first
            resolved_last = last
    else:
        resolved_first = first
        resolved_last = last

    if resolved_first is None and resolved_last is None and not use_geo:
        raise ValueError(
            "Provide at least one name expression (`first`, `last`, `full_name`) "
            "or geographic expression (`zip`, `county`, `state`)."
        )

    if use_geo:
        f_expr = (
            pl.lit(None, dtype=pl.String)
            if resolved_first is None
            else _to_name_str_expr(resolved_first)
        )
        l_expr = (
            pl.lit(None, dtype=pl.String)
            if resolved_last is None
            else _to_name_str_expr(resolved_last)
        )
        e = register_plugin_function(
            plugin_path=PLUGIN_PATH,
            function_name="predict_race_geo",
            args=[
                f_expr,
                l_expr,
                _to_geo_expr(zip),
                _to_geo_expr(county),
                _to_geo_expr(state),
            ],
            kwargs={
                "prior": resolved_prior,
                "smoothing": resolved_smoothing,
                "include_geo_level": bool(include_geo_level),
            },
            is_elementwise=False,
            is_deterministic=True,
        )
    else:
        if resolved_first is not None and resolved_last is not None:
            args = [_to_expr(resolved_first), _to_expr(resolved_last)]
        elif resolved_last is not None:
            args = [_to_expr(resolved_last)]
        else:
            assert resolved_first is not None
            args = [_to_expr(resolved_first), pl.lit(None, dtype=pl.String)]
        e = register_plugin_function(
            plugin_path=PLUGIN_PATH,
            function_name="predict_race",
            args=args,
            is_elementwise=False,
            is_deterministic=True,
        )
    return _apply_struct_threshold(
        e, label_field="race", conf_field="confidence", threshold=threshold
    )


def predict_both_expr(
    first_or_full: IntoExpr | None = None,
    last: IntoExpr | None = None,
    *,
    first: IntoExpr | None = None,
    full_name: bool = False,
    gender_threshold: float | None = None,
    race_threshold: float | None = None,
    zip: IntoExpr | int | float | None = None,
    county: IntoExpr | int | float | None = None,
    state: IntoExpr | int | float | None = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
) -> pl.Expr:
    """Polars expression predicting both gender and US race/ethnicity in a single pass.

    When 1 positional argument is passed (`last=None`, `first=None`), treats it as a
    `full_name` column and auto-splits it in Rust. When 2 arguments are passed (or
    `first`/`last` keyword args), treats them as `(first, last)`.
    """
    if first_or_full is not None and first is not None:
        raise ValueError("Cannot pass both positional `first_or_full` and keyword `first`.")

    resolved_prior = resolve_prior(prior)
    resolved_smoothing = validate_smoothing(smoothing)
    use_geo = (
        any(x is not None for x in (zip, county, state, resolved_prior, resolved_smoothing))
        or bool(include_geo_level)
    )

    if full_name or (first_or_full is not None and last is None and first is None):
        if full_name and last is not None:
            raise ValueError("Cannot pass `last` when `full_name=True`.")
        fn_arg = first_or_full if first_or_full is not None else first
        if fn_arg is None:
            raise ValueError("Provide a full_name expression when `full_name=True`.")
        if use_geo:
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_both_full_name_geo",
                args=[
                    _to_name_str_expr(fn_arg),
                    _to_geo_expr(zip),
                    _to_geo_expr(county),
                    _to_geo_expr(state),
                ],
                kwargs={
                    "prior": resolved_prior,
                    "smoothing": resolved_smoothing,
                    "include_geo_level": bool(include_geo_level),
                },
                is_elementwise=False,
                is_deterministic=True,
            )
        else:
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_both",
                args=[_to_expr(fn_arg)],
                is_elementwise=False,
                is_deterministic=True,
            )
    else:
        resolved_first = first_or_full if first_or_full is not None else first
        resolved_last = last
        if resolved_first is None and resolved_last is None and not use_geo:
            raise ValueError(
                "Provide at least one name expression (`first`, `last`, `full_name`) "
                "or geographic expression (`zip`, `county`, `state`)."
            )
        if use_geo:
            f_expr = (
                pl.lit(None, dtype=pl.String)
                if resolved_first is None
                else _to_name_str_expr(resolved_first)
            )
            l_expr = (
                pl.lit(None, dtype=pl.String)
                if resolved_last is None
                else _to_name_str_expr(resolved_last)
            )
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_both_geo",
                args=[
                    f_expr,
                    l_expr,
                    _to_geo_expr(zip),
                    _to_geo_expr(county),
                    _to_geo_expr(state),
                ],
                kwargs={
                    "prior": resolved_prior,
                    "smoothing": resolved_smoothing,
                    "include_geo_level": bool(include_geo_level),
                },
                is_elementwise=False,
                is_deterministic=True,
            )
        else:
            f_expr = (
                pl.lit(None, dtype=pl.String)
                if resolved_first is None
                else _to_expr(resolved_first)
            )
            l_expr = (
                pl.lit(None, dtype=pl.String)
                if resolved_last is None
                else _to_expr(resolved_last)
            )
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_both",
                args=[f_expr, l_expr],
                is_elementwise=False,
                is_deterministic=True,
            )

    e = _apply_struct_threshold(
        e, label_field="gender", conf_field="gender_confidence", threshold=gender_threshold
    )
    e = _apply_struct_threshold(
        e, label_field="race", conf_field="race_confidence", threshold=race_threshold
    )
    return e


def _eval_series_expr(
    s: pl.Series,
    expr_builder,
    other: pl.Series | None = None,
) -> pl.Series:
    if other is None:
        col_name = s.name or "_name"
        df = pl.DataFrame({col_name: s})
        return df.select(expr_builder(pl.col(col_name)).alias(s.name or "prediction")).to_series()
    c1 = s.name or "_first"
    c2 = other.name or "_last"
    if c1 == c2:
        c2 = f"{c2}_2"
    df = pl.DataFrame({c1: s, c2: other})
    return df.select(
        expr_builder(pl.col(c1), pl.col(c2)).alias(s.name or "prediction")
    ).to_series()


def _eval_series_columns(
    items: list[tuple[str, Any]],
    expr_builder,
    *,
    default_name: str = "prediction",
) -> pl.Series:
    """Evaluate a Polars plugin expression over mixed `pl.Series` / sequence / scalar args."""
    geo_keys = {"zip", "county", "state"}
    coerced: list[tuple[str, Any]] = []
    for key, val in items:
        if isinstance(val, pl.Series) or val is None:
            coerced.append((key, val))
        elif is_sequence_like(val):
            raw_items = val.tolist() if hasattr(val, "tolist") else list(val)
            conv = _scalar_geo_to_opt_str if key in geo_keys else _scalar_name_to_opt_str
            coerced.append(
                (key, pl.Series(key, [conv(x) for x in raw_items], dtype=pl.String))
            )
        else:
            coerced.append((key, val))

    series_items = [(k, v) for k, v in coerced if isinstance(v, pl.Series)]
    if not series_items:
        raise ValueError("Expected at least one pl.Series argument.")

    lengths = [len(s) for _, s in series_items]
    non_one = [length for length in lengths if length != 1]
    target_len = non_one[0] if non_one else 1
    for length in lengths:
        if length not in (1, target_len):
            raise ValueError(
                f"All input Series must have the same length (or length 1), got lengths {lengths}."
            )

    df_cols: dict[str, pl.Series] = {}
    expr_args: dict[str, pl.Expr] = {}
    for key, val in coerced:
        if isinstance(val, pl.Series):
            if len(val) == target_len:
                col_name = f"__n2d_{key}"
                df_cols[col_name] = val
                expr_args[key] = pl.col(col_name)
            elif target_len == 0:
                col_name = f"__n2d_{key}"
                df_cols[col_name] = val.slice(0, 0)
                expr_args[key] = pl.col(col_name)
            else:
                scalar_str = val.cast(pl.String).item()
                expr_args[key] = pl.lit(scalar_str, dtype=pl.String)
        else:
            conv = _scalar_geo_to_opt_str if key in geo_keys else _scalar_name_to_opt_str
            expr_args[key] = pl.lit(conv(val), dtype=pl.String)

    out_name = series_items[0][1].name or default_name
    df = pl.DataFrame(df_cols)
    return df.select(expr_builder(expr_args).alias(out_name)).to_series()


def _resolve_frame_geo(
    columns: list[str],
    *,
    zip: str | int | float | pl.Expr | None = None,
    county: str | int | float | pl.Expr | None = None,
    state: str | int | float | pl.Expr | None = None,
    auto_geo: bool = False,
) -> tuple[Any, Any, Any]:
    from name2demo._io import resolve_geo_columns

    col_zip = zip if isinstance(zip, str) else None
    col_county = county if isinstance(county, str) else None
    col_state = state if isinstance(state, str) else None

    det_zip, det_county, det_state = resolve_geo_columns(
        columns,
        zip=col_zip,
        county=col_county,
        state=col_state,
        auto_geo=auto_geo,
    )
    res_zip = det_zip if isinstance(zip, str) or zip is None else zip
    res_county = det_county if isinstance(county, str) or county is None else county
    res_state = det_state if isinstance(state, str) or state is None else state
    return res_zip, res_county, res_state


def _append_geo_lookup(
    frame: pl.DataFrame | pl.LazyFrame,
    columns: Iterable[str],
    *,
    zip: str | int | float | pl.Expr | None = None,
    county: str | int | float | pl.Expr | None = None,
    state: str | int | float | pl.Expr | None = None,
    prefix: str = "",
):
    col_list = list(columns)
    all_omitted = zip is None and county is None and state is None
    res_zip, res_county, res_state = _resolve_frame_geo(
        col_list,
        zip=zip,
        county=county,
        state=state,
        auto_geo=all_omitted,
    )
    if res_zip is None and res_county is None and res_state is None:
        raise ValueError(
            "Could not auto-detect geographic column(s) from your dataset.\n"
            f"Available columns: {col_list}\n"
            "Please pass `zip=...`, `county=...`, or `state=...` explicitly."
        )

    tmp_col = "__name2demo_geo_tmp__"
    struct_expr = lookup_geo_expr(res_zip, res_county, res_state).alias(tmp_col)
    out_exprs = [pl.col(tmp_col).struct.field(f).alias(f"{prefix}{f}") for f in GEO_FIELDS]
    return frame.with_columns(struct_expr).with_columns(out_exprs).drop(tmp_col)


def _append_flat_predictions(
    frame: pl.DataFrame | pl.LazyFrame,
    columns: Iterable[str],
    *,
    first: str | None = None,
    last: str | None = None,
    full_name: str | None = None,
    zip: str | int | float | pl.Expr | None = None,
    county: str | int | float | pl.Expr | None = None,
    state: str | int | float | pl.Expr | None = None,
    auto_geo: bool = False,
    tasks: tuple[str, ...] = ("gender", "race"),
    prefix: str = "",
    gender_threshold: float | None = None,
    race_threshold: float | None = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
):
    from name2demo._io import resolve_name_columns

    col_list = list(columns)
    norm_tasks = tuple(t.lower() for t in tasks)
    valid = {"gender", "race"}
    bad = [t for t in norm_tasks if t not in valid]
    if bad:
        raise ValueError(f"Unknown task(s): {bad}. Choose from 'gender', 'race'.")

    resolved_prior = resolve_prior(prior)
    resolved_smoothing = validate_smoothing(smoothing)

    res_zip, res_county, res_state = _resolve_frame_geo(
        col_list,
        zip=zip,
        county=county,
        state=state,
        auto_geo=auto_geo,
    )
    has_geo = any(x is not None for x in (res_zip, res_county, res_state))

    want_gender = "gender" in norm_tasks
    want_race = "race" in norm_tasks

    if first is None and last is None and full_name is None and not want_gender and want_race and has_geo:
        try:
            res_first, res_last, res_full = resolve_name_columns(
                col_list,
                first=first,
                last=last,
                full_name=full_name,
                tasks=norm_tasks,
            )
        except ValueError:
            res_first, res_last, res_full = None, None, None
    else:
        res_first, res_last, res_full = resolve_name_columns(
            col_list,
            first=first,
            last=last,
            full_name=full_name,
            tasks=norm_tasks,
        )

    tmp_col = "__name2demo_struct_tmp__"

    if want_gender and want_race:
        if res_full is not None:
            struct_expr = predict_both_expr(
                pl.col(res_full),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                zip=res_zip,
                county=res_county,
                state=res_state,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
            ).alias(tmp_col)
        elif res_first is not None and res_last is not None:
            struct_expr = predict_both_expr(
                pl.col(res_first),
                pl.col(res_last),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                zip=res_zip,
                county=res_county,
                state=res_state,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
            ).alias(tmp_col)
        elif res_first is not None:
            struct_expr = predict_both_expr(
                pl.col(res_first),
                pl.lit(None, dtype=pl.String),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                zip=res_zip,
                county=res_county,
                state=res_state,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
            ).alias(tmp_col)
        else:
            assert res_last is not None
            struct_expr = predict_both_expr(
                pl.lit(None, dtype=pl.String),
                pl.col(res_last),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                zip=res_zip,
                county=res_county,
                state=res_state,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
            ).alias(tmp_col)

        fields = BOTH_FIELDS + (("geo_level",) if include_geo_level else ())
        out_exprs = [pl.col(tmp_col).struct.field(f).alias(f"{prefix}{f}") for f in fields]
        return frame.with_columns(struct_expr).with_columns(out_exprs).drop(tmp_col)

    if want_gender:
        if res_full is not None:
            struct_expr = predict_gender_expr(
                pl.col(res_full), full_name=True, threshold=gender_threshold
            ).alias(tmp_col)
        elif res_first is not None and res_last is not None:
            struct_expr = predict_gender_expr(
                pl.col(res_first), pl.col(res_last), threshold=gender_threshold
            ).alias(tmp_col)
        elif res_first is not None:
            struct_expr = predict_gender_expr(
                pl.col(res_first), threshold=gender_threshold
            ).alias(tmp_col)
        else:
            assert res_last is not None
            struct_expr = predict_gender_expr(
                pl.col(res_last), threshold=gender_threshold
            ).alias(tmp_col)

        rename_map = {
            "gender": f"{prefix}gender",
            "prob_female": f"{prefix}prob_female",
            "prob_male": f"{prefix}prob_male",
            "confidence": f"{prefix}gender_confidence",
        }
        out_exprs = [
            pl.col(tmp_col).struct.field(src).alias(dst) for src, dst in rename_map.items()
        ]
        return frame.with_columns(struct_expr).with_columns(out_exprs).drop(tmp_col)

    # race only
    if res_full is not None:
        struct_expr = predict_race_expr(
            pl.col(res_full),
            full_name=True,
            threshold=race_threshold,
            zip=res_zip,
            county=res_county,
            state=res_state,
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=include_geo_level,
        ).alias(tmp_col)
    elif res_first is not None and res_last is not None:
        struct_expr = predict_race_expr(
            pl.col(res_first),
            pl.col(res_last),
            threshold=race_threshold,
            zip=res_zip,
            county=res_county,
            state=res_state,
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=include_geo_level,
        ).alias(tmp_col)
    elif res_last is not None:
        struct_expr = predict_race_expr(
            pl.col(res_last),
            threshold=race_threshold,
            zip=res_zip,
            county=res_county,
            state=res_state,
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=include_geo_level,
        ).alias(tmp_col)
    elif res_first is not None:
        struct_expr = predict_race_expr(
            pl.col(res_first),
            pl.lit(None, dtype=pl.String),
            threshold=race_threshold,
            zip=res_zip,
            county=res_county,
            state=res_state,
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=include_geo_level,
        ).alias(tmp_col)
    else:
        struct_expr = predict_race_expr(
            threshold=race_threshold,
            zip=res_zip,
            county=res_county,
            state=res_state,
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=include_geo_level,
        ).alias(tmp_col)

    rename_map = {
        "race": f"{prefix}race",
        "prob_white": f"{prefix}prob_white",
        "prob_black": f"{prefix}prob_black",
        "prob_hispanic": f"{prefix}prob_hispanic",
        "prob_api": f"{prefix}prob_api",
        "prob_other": f"{prefix}prob_other",
        "confidence": f"{prefix}race_confidence",
    }
    if include_geo_level:
        rename_map["geo_level"] = f"{prefix}geo_level"
    out_exprs = [
        pl.col(tmp_col).struct.field(src).alias(dst) for src, dst in rename_map.items()
    ]
    return frame.with_columns(struct_expr).with_columns(out_exprs).drop(tmp_col)


@pl.api.register_expr_namespace("name2demo")
class Name2DemoExprNamespace:
    """Polars Expr namespace: `pl.col("first").name2demo.predict_gender()`."""

    def __init__(self, expr: pl.Expr) -> None:
        self._expr = expr

    def normalize(self) -> pl.Expr:
        return normalize_name_expr(self._expr)

    def split_full_name(self) -> pl.Expr:
        return split_full_name_expr(self._expr)

    def lookup_geo(
        self,
        county: IntoExpr | int | float | None = None,
        state: IntoExpr | int | float | None = None,
    ) -> pl.Expr:
        return lookup_geo_expr(self._expr, county, state)

    def predict_gender(
        self,
        last: IntoExpr | None = None,
        *,
        full_name: bool = False,
        threshold: float | None = None,
    ) -> pl.Expr:
        return predict_gender_expr(
            self._expr, last, full_name=full_name, threshold=threshold
        )

    def predict_race(
        self,
        last: IntoExpr | None = None,
        *,
        full_name: bool = False,
        threshold: float | None = None,
        zip: IntoExpr | int | float | None = None,
        county: IntoExpr | int | float | None = None,
        state: IntoExpr | int | float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.Expr:
        return predict_race_expr(
            self._expr,
            last,
            full_name=full_name,
            threshold=threshold,
            zip=zip,
            county=county,
            state=state,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
        )

    def predict(
        self,
        last: IntoExpr | None = None,
        *,
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
        zip: IntoExpr | int | float | None = None,
        county: IntoExpr | int | float | None = None,
        state: IntoExpr | int | float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.Expr:
        return predict_both_expr(
            self._expr,
            last,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
            zip=zip,
            county=county,
            state=state,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
        )

    def predict_from_full_name(
        self,
        *,
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
        zip: IntoExpr | int | float | None = None,
        county: IntoExpr | int | float | None = None,
        state: IntoExpr | int | float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.Expr:
        return predict_both_expr(
            self._expr,
            full_name=True,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
            zip=zip,
            county=county,
            state=state,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
        )


@pl.api.register_series_namespace("name2demo")
class Name2DemoSeriesNamespace:
    """Polars Series namespace: `series.name2demo.predict_gender()`."""

    def __init__(self, series: pl.Series) -> None:
        self._series = series

    def normalize(self) -> pl.Series:
        return _eval_series_expr(self._series, normalize_name_expr)

    def split_full_name(self) -> pl.Series:
        return _eval_series_expr(self._series, split_full_name_expr)

    def lookup_geo(
        self,
        county: Any = None,
        state: Any = None,
    ) -> pl.Series:
        return _eval_series_columns(
            [("zip", self._series), ("county", county), ("state", state)],
            lambda cols: lookup_geo_expr(cols["zip"], cols["county"], cols["state"]),
            default_name="geo",
        )

    def predict_gender(
        self,
        last: pl.Series | None = None,
        *,
        full_name: bool = False,
        threshold: float | None = None,
    ) -> pl.Series:
        if last is None:
            return _eval_series_expr(
                self._series,
                lambda e: predict_gender_expr(e, full_name=full_name, threshold=threshold),
            )
        return _eval_series_expr(
            self._series,
            lambda e1, e2: predict_gender_expr(e1, e2, threshold=threshold),
            other=last,
        )

    def predict_race(
        self,
        last: pl.Series | None = None,
        *,
        full_name: bool = False,
        threshold: float | None = None,
        zip: Any = None,
        county: Any = None,
        state: Any = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.Series:
        if (
            zip is None
            and county is None
            and state is None
            and prior is None
            and smoothing is None
            and not include_geo_level
        ):
            if last is None:
                return _eval_series_expr(
                    self._series,
                    lambda e: predict_race_expr(e, full_name=full_name, threshold=threshold),
                )
            return _eval_series_expr(
                self._series,
                lambda e1, e2: predict_race_expr(e1, e2, threshold=threshold),
                other=last,
            )

        if full_name:
            if last is not None:
                raise ValueError("Cannot pass `last` when `full_name=True`.")
            return _eval_series_columns(
                [
                    ("full_name", self._series),
                    ("zip", zip),
                    ("county", county),
                    ("state", state),
                ],
                lambda cols: predict_race_expr(
                    cols["full_name"],
                    full_name=True,
                    threshold=threshold,
                    zip=cols["zip"],
                    county=cols["county"],
                    state=cols["state"],
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                ),
            )

        if last is None:
            return _eval_series_columns(
                [
                    ("last", self._series),
                    ("zip", zip),
                    ("county", county),
                    ("state", state),
                ],
                lambda cols: predict_race_expr(
                    cols["last"],
                    threshold=threshold,
                    zip=cols["zip"],
                    county=cols["county"],
                    state=cols["state"],
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                ),
            )

        return _eval_series_columns(
            [
                ("first", self._series),
                ("last", last),
                ("zip", zip),
                ("county", county),
                ("state", state),
            ],
            lambda cols: predict_race_expr(
                cols["first"],
                cols["last"],
                threshold=threshold,
                zip=cols["zip"],
                county=cols["county"],
                state=cols["state"],
                prior=prior,
                smoothing=smoothing,
                include_geo_level=include_geo_level,
            ),
        )

    def predict(
        self,
        last: pl.Series | None = None,
        *,
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
        zip: Any = None,
        county: Any = None,
        state: Any = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.Series:
        if (
            zip is None
            and county is None
            and state is None
            and prior is None
            and smoothing is None
            and not include_geo_level
        ):
            if last is None:
                return _eval_series_expr(
                    self._series,
                    lambda e: predict_both_expr(
                        e, gender_threshold=gender_threshold, race_threshold=race_threshold
                    ),
                )
            return _eval_series_expr(
                self._series,
                lambda e1, e2: predict_both_expr(
                    e1,
                    e2,
                    gender_threshold=gender_threshold,
                    race_threshold=race_threshold,
                ),
                other=last,
            )

        if last is None:
            return _eval_series_columns(
                [
                    ("full_name", self._series),
                    ("zip", zip),
                    ("county", county),
                    ("state", state),
                ],
                lambda cols: predict_both_expr(
                    cols["full_name"],
                    full_name=True,
                    gender_threshold=gender_threshold,
                    race_threshold=race_threshold,
                    zip=cols["zip"],
                    county=cols["county"],
                    state=cols["state"],
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                ),
            )

        return _eval_series_columns(
            [
                ("first", self._series),
                ("last", last),
                ("zip", zip),
                ("county", county),
                ("state", state),
            ],
            lambda cols: predict_both_expr(
                cols["first"],
                cols["last"],
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                zip=cols["zip"],
                county=cols["county"],
                state=cols["state"],
                prior=prior,
                smoothing=smoothing,
                include_geo_level=include_geo_level,
            ),
        )


@pl.api.register_dataframe_namespace("name2demo")
class Name2DemoDataFrameNamespace:
    """Polars DataFrame namespace appending flat demographic prediction columns."""

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df

    def lookup_geo(
        self,
        zip: str | int | float | pl.Expr | None = None,
        county: str | int | float | pl.Expr | None = None,
        state: str | int | float | pl.Expr | None = None,
        *,
        prefix: str = "",
    ) -> pl.DataFrame:
        return _append_geo_lookup(
            self._df,
            self._df.columns,
            zip=zip,
            county=county,
            state=state,
            prefix=prefix,
        )

    def predict_gender(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        prefix: str = "",
        threshold: float | None = None,
    ) -> pl.DataFrame:
        return _append_flat_predictions(
            self._df,
            self._df.columns,
            first=first,
            last=last,
            full_name=full_name,
            tasks=("gender",),
            prefix=prefix,
            gender_threshold=threshold,
        )

    def predict_race(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        zip: str | int | float | pl.Expr | None = None,
        county: str | int | float | pl.Expr | None = None,
        state: str | int | float | pl.Expr | None = None,
        auto_geo: bool = False,
        prefix: str = "",
        threshold: float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.DataFrame:
        return _append_flat_predictions(
            self._df,
            self._df.columns,
            first=first,
            last=last,
            full_name=full_name,
            zip=zip,
            county=county,
            state=state,
            auto_geo=auto_geo,
            tasks=("race",),
            prefix=prefix,
            race_threshold=threshold,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
        )

    def predict(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        zip: str | int | float | pl.Expr | None = None,
        county: str | int | float | pl.Expr | None = None,
        state: str | int | float | pl.Expr | None = None,
        auto_geo: bool = False,
        tasks: tuple[str, ...] = ("gender", "race"),
        prefix: str = "",
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.DataFrame:
        return _append_flat_predictions(
            self._df,
            self._df.columns,
            first=first,
            last=last,
            full_name=full_name,
            zip=zip,
            county=county,
            state=state,
            auto_geo=auto_geo,
            tasks=tasks,
            prefix=prefix,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
        )


@pl.api.register_lazyframe_namespace("name2demo")
class Name2DemoLazyFrameNamespace:
    """Polars LazyFrame namespace appending flat demographic prediction columns."""

    def __init__(self, lf: pl.LazyFrame) -> None:
        self._lf = lf

    def lookup_geo(
        self,
        zip: str | int | float | pl.Expr | None = None,
        county: str | int | float | pl.Expr | None = None,
        state: str | int | float | pl.Expr | None = None,
        *,
        prefix: str = "",
    ) -> pl.LazyFrame:
        return _append_geo_lookup(
            self._lf,
            self._lf.collect_schema().names(),
            zip=zip,
            county=county,
            state=state,
            prefix=prefix,
        )

    def predict_gender(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        prefix: str = "",
        threshold: float | None = None,
    ) -> pl.LazyFrame:
        return _append_flat_predictions(
            self._lf,
            self._lf.collect_schema().names(),
            first=first,
            last=last,
            full_name=full_name,
            tasks=("gender",),
            prefix=prefix,
            gender_threshold=threshold,
        )

    def predict_race(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        zip: str | int | float | pl.Expr | None = None,
        county: str | int | float | pl.Expr | None = None,
        state: str | int | float | pl.Expr | None = None,
        auto_geo: bool = False,
        prefix: str = "",
        threshold: float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.LazyFrame:
        return _append_flat_predictions(
            self._lf,
            self._lf.collect_schema().names(),
            first=first,
            last=last,
            full_name=full_name,
            zip=zip,
            county=county,
            state=state,
            auto_geo=auto_geo,
            tasks=("race",),
            prefix=prefix,
            race_threshold=threshold,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
        )

    def predict(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        zip: str | int | float | pl.Expr | None = None,
        county: str | int | float | pl.Expr | None = None,
        state: str | int | float | pl.Expr | None = None,
        auto_geo: bool = False,
        tasks: tuple[str, ...] = ("gender", "race"),
        prefix: str = "",
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
    ) -> pl.LazyFrame:
        return _append_flat_predictions(
            self._lf,
            self._lf.collect_schema().names(),
            first=first,
            last=last,
            full_name=full_name,
            zip=zip,
            county=county,
            state=state,
            auto_geo=auto_geo,
            tasks=tasks,
            prefix=prefix,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
        )
