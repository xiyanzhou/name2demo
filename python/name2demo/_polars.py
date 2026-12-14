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
_GEO_OR_COV_KEYS = {
    "zip",
    "county",
    "state",
    "tract",
    "block_group",
    "block",
    "age",
    "sex",
    "party",
}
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


def _extract_five_race_floats(raw_vec: Any, context: str) -> list[float]:
    if isinstance(raw_vec, Mapping):
        norm = {str(k).strip().lower(): v for k, v in raw_vec.items()}
        if set(norm.keys()) != set(RACE_KEYS):
            raise ValueError(
                f"{context} dict must contain exact keys {RACE_KEYS}, got {tuple(raw_vec.keys())}."
            )
        raw_vals = [norm[k] for k in RACE_KEYS]
    elif isinstance(raw_vec, (str, bytes, bytearray)):
        raise TypeError(f"Unsupported {context} type: {type(raw_vec).__name__}")
    elif isinstance(raw_vec, Sequence) or hasattr(raw_vec, "__array__") or isinstance(raw_vec, Iterable):
        raw_vals = list(raw_vec)
        if len(raw_vals) != 5:
            raise ValueError(
                f"{context} sequence must have 5 elements {RACE_KEYS}, got {len(raw_vals)}."
            )
    else:
        raise TypeError(f"Unsupported {context} type: {type(raw_vec).__name__}")

    vals: list[float] = []
    for item in raw_vals:
        if isinstance(item, bool):
            raise TypeError(f"{context} weights must be numeric, not bool.")
        try:
            fval = float(item)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{context} weights must be numeric, got {item!r}.") from exc
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(
                f"{context} weights must be finite and > 0, got {item!r}."
            )
        vals.append(fval)
    return vals


def resolve_party_priors(party_priors: Any) -> dict[str, list[float]] | None:
    """Validate and normalize custom `P(party | race)` likelihood overrides.

    Keys are normalized to stripped lowercase party codes (e.g. `"DEM"` -> `"dem"`).
    Each value must be a 5-element sequence or race-keyed dict `[white, black, hispanic, api, other]`
    of finite positive numbers `> 0`.
    """
    if party_priors is None:
        return None
    if not isinstance(party_priors, Mapping):
        raise TypeError(
            f"Unsupported party_priors type: {type(party_priors).__name__}; expected dict."
        )
    if len(party_priors) == 0:
        raise ValueError("party_priors must not be empty.")

    resolved: dict[str, list[float]] = {}
    for raw_key, raw_vec in party_priors.items():
        if raw_key is None or isinstance(raw_key, bool):
            raise ValueError(f"Invalid party_priors key: {raw_key!r}")
        key = str(raw_key).strip().lower()
        if not key:
            raise ValueError("party_priors keys must be non-empty strings.")
        if key in resolved:
            raise ValueError(f"Duplicate party_priors key after normalization: {key!r}")
        resolved[key] = _extract_five_race_floats(raw_vec, f"party_priors[{raw_key!r}]")
    return resolved


def _uses_bifsg(
    *,
    zip: Any = None,
    county: Any = None,
    state: Any = None,
    tract: Any = None,
    block_group: Any = None,
    block: Any = None,
    age: Any = None,
    sex: Any = None,
    party: Any = None,
    resolved_prior: Any = None,
    resolved_smoothing: Any = None,
    resolved_party_priors: Any = None,
    include_geo_level: bool = False,
) -> bool:
    return any(
        x is not None
        for x in (
            zip,
            county,
            state,
            tract,
            block_group,
            block,
            age,
            sex,
            party,
            resolved_prior,
            resolved_smoothing,
            resolved_party_priors,
        )
    ) or bool(include_geo_level)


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


def _maybe_wrap_auto_fetch_exprs(
    *,
    county_expr: pl.Expr,
    state_expr: pl.Expr,
    tract_expr: pl.Expr,
    block_group_expr: pl.Expr,
    block_expr: pl.Expr,
    has_block: bool,
    has_block_group: bool,
    auto_fetch: bool,
) -> tuple[pl.Expr, pl.Expr]:
    if not auto_fetch or (not has_block and not has_block_group):
        return block_group_expr, block_expr

    target_field = "block" if has_block else "block_group"

    def _auto_fetch_hook(series: pl.Series) -> pl.Series:
        from name2demo._fetch import ensure_geo_cache_for_inputs

        ensure_geo_cache_for_inputs(
            block=series.struct.field("block"),
            block_group=series.struct.field("block_group"),
            tract=series.struct.field("tract"),
            county=series.struct.field("county"),
            state=series.struct.field("state"),
        )
        return series.struct.field(target_field)

    wrapped = pl.struct(
        [
            block_expr.alias("block"),
            block_group_expr.alias("block_group"),
            tract_expr.alias("tract"),
            county_expr.alias("county"),
            state_expr.alias("state"),
        ]
    ).map_batches(_auto_fetch_hook, return_dtype=pl.String)
    if has_block:
        return block_group_expr, wrapped
    return wrapped, block_expr


def lookup_geo_expr(
    zip: IntoExpr | int | float | None = None,
    county: IntoExpr | int | float | None = None,
    state: IntoExpr | int | float | None = None,
    tract: IntoExpr | int | float | None = None,
    block_group: IntoExpr | int | float | None = None,
    block: IntoExpr | int | float | None = None,
    *,
    auto_fetch: bool = False,
) -> pl.Expr:
    """Polars expression looking up 2020 Census 18+ geographic demographic priors."""
    z_expr = _to_geo_expr(zip)
    c_expr = _to_geo_expr(county)
    s_expr = _to_geo_expr(state)
    t_expr = _to_geo_expr(tract)
    bg_expr = _to_geo_expr(block_group)
    b_expr = _to_geo_expr(block)
    bg_expr, b_expr = _maybe_wrap_auto_fetch_exprs(
        county_expr=c_expr,
        state_expr=s_expr,
        tract_expr=t_expr,
        block_group_expr=bg_expr,
        block_expr=b_expr,
        has_block=block is not None,
        has_block_group=block_group is not None,
        auto_fetch=auto_fetch,
    )
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name="lookup_geo_expr",
        args=[z_expr, c_expr, s_expr, t_expr, bg_expr, b_expr],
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


def _prepare_geo_cov_exprs(
    *,
    zip: Any,
    county: Any,
    state: Any,
    tract: Any,
    block_group: Any,
    block: Any,
    age: Any,
    sex: Any,
    party: Any,
    auto_fetch: bool,
) -> list[pl.Expr]:
    z_expr = _to_geo_expr(zip)
    c_expr = _to_geo_expr(county)
    s_expr = _to_geo_expr(state)
    t_expr = _to_geo_expr(tract)
    bg_expr = _to_geo_expr(block_group)
    b_expr = _to_geo_expr(block)
    bg_expr, b_expr = _maybe_wrap_auto_fetch_exprs(
        county_expr=c_expr,
        state_expr=s_expr,
        tract_expr=t_expr,
        block_group_expr=bg_expr,
        block_expr=b_expr,
        has_block=block is not None,
        has_block_group=block_group is not None,
        auto_fetch=auto_fetch,
    )
    return [
        z_expr,
        c_expr,
        s_expr,
        t_expr,
        bg_expr,
        b_expr,
        _to_geo_expr(age),
        _to_geo_expr(sex),
        _to_geo_expr(party),
    ]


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
    tract: IntoExpr | int | float | None = None,
    block_group: IntoExpr | int | float | None = None,
    block: IntoExpr | int | float | None = None,
    age: IntoExpr | int | float | None = None,
    sex: IntoExpr | int | float | None = None,
    party: IntoExpr | int | float | None = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
    party_priors: Any = None,
    auto_fetch: bool = False,
) -> pl.Expr:
    """Polars expression predicting US race/ethnicity (optional BIFSG geo/covariate fusion)."""
    if name_or_first is not None and first is not None:
        raise ValueError("Cannot pass both positional `name_or_first` and keyword `first`.")

    resolved_prior = resolve_prior(prior)
    resolved_smoothing = validate_smoothing(smoothing)
    resolved_party_priors = resolve_party_priors(party_priors)
    use_geo = _uses_bifsg(
        zip=zip,
        county=county,
        state=state,
        tract=tract,
        block_group=block_group,
        block=block,
        age=age,
        sex=sex,
        party=party,
        resolved_prior=resolved_prior,
        resolved_smoothing=resolved_smoothing,
        resolved_party_priors=resolved_party_priors,
        include_geo_level=include_geo_level,
    )

    bifsg_kwargs = {
        "prior": resolved_prior,
        "smoothing": resolved_smoothing,
        "include_geo_level": bool(include_geo_level),
        "party_priors": resolved_party_priors,
    }

    if full_name:
        if last is not None:
            raise ValueError("Cannot pass `last` when `full_name=True`.")
        fn_arg = name_or_first if name_or_first is not None else first
        if fn_arg is None:
            raise ValueError("Provide a full_name expression when `full_name=True`.")
        if use_geo:
            tail_exprs = _prepare_geo_cov_exprs(
                zip=zip,
                county=county,
                state=state,
                tract=tract,
                block_group=block_group,
                block=block,
                age=age,
                sex=sex,
                party=party,
                auto_fetch=auto_fetch,
            )
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_race_full_name_geo",
                args=[_to_name_str_expr(fn_arg), *tail_exprs],
                kwargs=bifsg_kwargs,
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
            "Provide at least one name expression (`first`, `last`, `full_name`), "
            "geographic expression (`zip`, `county`, `state`, `tract`, `block_group`, `block`), "
            "or covariate (`age`, `sex`, `party`)."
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
        tail_exprs = _prepare_geo_cov_exprs(
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            auto_fetch=auto_fetch,
        )
        e = register_plugin_function(
            plugin_path=PLUGIN_PATH,
            function_name="predict_race_geo",
            args=[f_expr, l_expr, *tail_exprs],
            kwargs=bifsg_kwargs,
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
    tract: IntoExpr | int | float | None = None,
    block_group: IntoExpr | int | float | None = None,
    block: IntoExpr | int | float | None = None,
    age: IntoExpr | int | float | None = None,
    sex: IntoExpr | int | float | None = None,
    party: IntoExpr | int | float | None = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
    party_priors: Any = None,
    auto_fetch: bool = False,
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
    resolved_party_priors = resolve_party_priors(party_priors)
    use_geo = _uses_bifsg(
        zip=zip,
        county=county,
        state=state,
        tract=tract,
        block_group=block_group,
        block=block,
        age=age,
        sex=sex,
        party=party,
        resolved_prior=resolved_prior,
        resolved_smoothing=resolved_smoothing,
        resolved_party_priors=resolved_party_priors,
        include_geo_level=include_geo_level,
    )

    bifsg_kwargs = {
        "prior": resolved_prior,
        "smoothing": resolved_smoothing,
        "include_geo_level": bool(include_geo_level),
        "party_priors": resolved_party_priors,
    }

    if full_name or (first_or_full is not None and last is None and first is None):
        if full_name and last is not None:
            raise ValueError("Cannot pass `last` when `full_name=True`.")
        fn_arg = first_or_full if first_or_full is not None else first
        if fn_arg is None:
            raise ValueError("Provide a full_name expression when `full_name=True`.")
        if use_geo:
            tail_exprs = _prepare_geo_cov_exprs(
                zip=zip,
                county=county,
                state=state,
                tract=tract,
                block_group=block_group,
                block=block,
                age=age,
                sex=sex,
                party=party,
                auto_fetch=auto_fetch,
            )
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_both_full_name_geo",
                args=[_to_name_str_expr(fn_arg), *tail_exprs],
                kwargs=bifsg_kwargs,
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
                "Provide at least one name expression (`first`, `last`, `full_name`), "
                "geographic expression (`zip`, `county`, `state`, `tract`, `block_group`, `block`), "
                "or covariate (`age`, `sex`, `party`)."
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
            tail_exprs = _prepare_geo_cov_exprs(
                zip=zip,
                county=county,
                state=state,
                tract=tract,
                block_group=block_group,
                block=block,
                age=age,
                sex=sex,
                party=party,
                auto_fetch=auto_fetch,
            )
            e = register_plugin_function(
                plugin_path=PLUGIN_PATH,
                function_name="predict_both_geo",
                args=[f_expr, l_expr, *tail_exprs],
                kwargs=bifsg_kwargs,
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
    coerced: list[tuple[str, Any]] = []
    for key, val in items:
        if isinstance(val, pl.Series) or val is None:
            coerced.append((key, val))
        elif is_sequence_like(val):
            raw_items = val.tolist() if hasattr(val, "tolist") else list(val)
            conv = _scalar_geo_to_opt_str if key in _GEO_OR_COV_KEYS else _scalar_name_to_opt_str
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
            conv = _scalar_geo_to_opt_str if key in _GEO_OR_COV_KEYS else _scalar_name_to_opt_str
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
    tract: str | int | float | pl.Expr | None = None,
    block_group: str | int | float | pl.Expr | None = None,
    block: str | int | float | pl.Expr | None = None,
    auto_geo: bool = False,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    from name2demo._io import resolve_geo_columns

    det_zip, det_county, det_state, det_tract, det_bg, det_block = resolve_geo_columns(
        columns,
        zip=zip if isinstance(zip, str) else None,
        county=county if isinstance(county, str) else None,
        state=state if isinstance(state, str) else None,
        tract=tract if isinstance(tract, str) else None,
        block_group=block_group if isinstance(block_group, str) else None,
        block=block if isinstance(block, str) else None,
        auto_geo=auto_geo,
    )
    res_zip = det_zip if isinstance(zip, str) or zip is None else zip
    res_county = det_county if isinstance(county, str) or county is None else county
    res_state = det_state if isinstance(state, str) or state is None else state
    res_tract = det_tract if isinstance(tract, str) or tract is None else tract
    res_bg = det_bg if isinstance(block_group, str) or block_group is None else block_group
    res_block = det_block if isinstance(block, str) or block is None else block
    return res_zip, res_county, res_state, res_tract, res_bg, res_block


def _resolve_frame_covariates(
    columns: list[str],
    *,
    age: str | int | float | pl.Expr | None = None,
    sex: str | int | float | pl.Expr | None = None,
    party: str | int | float | pl.Expr | None = None,
) -> tuple[Any, Any, Any]:
    from name2demo._io import resolve_covariate_columns

    det_age, det_sex, det_party = resolve_covariate_columns(
        columns,
        age=age if isinstance(age, str) else None,
        sex=sex if isinstance(sex, str) else None,
        party=party if isinstance(party, str) else None,
    )
    res_age = det_age if isinstance(age, str) or age is None else age
    res_sex = det_sex if isinstance(sex, str) or sex is None else sex
    res_party = det_party if isinstance(party, str) or party is None else party
    return res_age, res_sex, res_party


def _maybe_eager_fetch_frame(
    frame: pl.DataFrame | pl.LazyFrame,
    *,
    state: Any,
    county: Any,
    tract: Any,
    block_group: Any,
    block: Any,
    auto_fetch: bool,
) -> bool:
    """If `frame` is an eager DataFrame and `auto_fetch=True`, prefetch needed `.n2dblk` files once."""
    if not auto_fetch or not isinstance(frame, pl.DataFrame):
        return auto_fetch
    if block is None and block_group is None:
        return False

    from name2demo._fetch import ensure_geo_cache_for_inputs

    def _materialize(val: Any) -> Any:
        if isinstance(val, str):
            return frame[val]
        if isinstance(val, pl.Expr):
            return frame.select(val.alias("_v")).to_series()
        return val

    ensure_geo_cache_for_inputs(
        state=_materialize(state),
        county=_materialize(county),
        tract=_materialize(tract),
        block_group=_materialize(block_group),
        block=_materialize(block),
    )
    return False


def _append_geo_lookup(
    frame: pl.DataFrame | pl.LazyFrame,
    columns: Iterable[str],
    *,
    zip: str | int | float | pl.Expr | None = None,
    county: str | int | float | pl.Expr | None = None,
    state: str | int | float | pl.Expr | None = None,
    tract: str | int | float | pl.Expr | None = None,
    block_group: str | int | float | pl.Expr | None = None,
    block: str | int | float | pl.Expr | None = None,
    prefix: str = "",
    auto_fetch: bool = False,
):
    col_list = list(columns)
    all_omitted = all(x is None for x in (zip, county, state, tract, block_group, block))
    res_zip, res_county, res_state, res_tract, res_bg, res_block = _resolve_frame_geo(
        col_list,
        zip=zip,
        county=county,
        state=state,
        tract=tract,
        block_group=block_group,
        block=block,
        auto_geo=all_omitted,
    )
    if all(x is None for x in (res_zip, res_county, res_state, res_tract, res_bg, res_block)):
        raise ValueError(
            "Could not auto-detect geographic column(s) from your dataset.\n"
            f"Available columns: {col_list}\n"
            "Please pass `zip=...`, `county=...`, `state=...`, `tract=...`, "
            "`block_group=...`, or `block=...` explicitly."
        )

    eff_auto_fetch = _maybe_eager_fetch_frame(
        frame,
        state=res_state,
        county=res_county,
        tract=res_tract,
        block_group=res_bg,
        block=res_block,
        auto_fetch=auto_fetch,
    )

    tmp_col = "__name2demo_geo_tmp__"
    struct_expr = lookup_geo_expr(
        res_zip,
        res_county,
        res_state,
        res_tract,
        res_bg,
        res_block,
        auto_fetch=eff_auto_fetch,
    ).alias(tmp_col)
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
    tract: str | int | float | pl.Expr | None = None,
    block_group: str | int | float | pl.Expr | None = None,
    block: str | int | float | pl.Expr | None = None,
    age: str | int | float | pl.Expr | None = None,
    sex: str | int | float | pl.Expr | None = None,
    party: str | int | float | pl.Expr | None = None,
    auto_geo: bool = False,
    tasks: tuple[str, ...] = ("gender", "race"),
    prefix: str = "",
    gender_threshold: float | None = None,
    race_threshold: float | None = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
    party_priors: Any = None,
    auto_fetch: bool = False,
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
    resolved_party_priors = resolve_party_priors(party_priors)

    res_zip, res_county, res_state, res_tract, res_bg, res_block = _resolve_frame_geo(
        col_list,
        zip=zip,
        county=county,
        state=state,
        tract=tract,
        block_group=block_group,
        block=block,
        auto_geo=auto_geo,
    )
    res_age, res_sex, res_party = _resolve_frame_covariates(
        col_list,
        age=age,
        sex=sex,
        party=party,
    )
    has_geo_or_cov = any(
        x is not None
        for x in (
            res_zip,
            res_county,
            res_state,
            res_tract,
            res_bg,
            res_block,
            res_age,
            res_sex,
            res_party,
        )
    )

    want_gender = "gender" in norm_tasks
    want_race = "race" in norm_tasks

    if (
        first is None
        and last is None
        and full_name is None
        and not want_gender
        and want_race
        and has_geo_or_cov
    ):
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

    eff_auto_fetch = _maybe_eager_fetch_frame(
        frame,
        state=res_state,
        county=res_county,
        tract=res_tract,
        block_group=res_bg,
        block=res_block,
        auto_fetch=auto_fetch,
    )

    tmp_col = "__name2demo_struct_tmp__"
    shared_kw = {
        "zip": res_zip,
        "county": res_county,
        "state": res_state,
        "tract": res_tract,
        "block_group": res_bg,
        "block": res_block,
        "age": res_age,
        "sex": res_sex,
        "party": res_party,
        "prior": resolved_prior,
        "smoothing": resolved_smoothing,
        "include_geo_level": include_geo_level,
        "party_priors": resolved_party_priors,
        "auto_fetch": eff_auto_fetch,
    }

    if want_gender and want_race:
        if res_full is not None:
            struct_expr = predict_both_expr(
                pl.col(res_full),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                **shared_kw,
            ).alias(tmp_col)
        elif res_first is not None and res_last is not None:
            struct_expr = predict_both_expr(
                pl.col(res_first),
                pl.col(res_last),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                **shared_kw,
            ).alias(tmp_col)
        elif res_first is not None:
            struct_expr = predict_both_expr(
                pl.col(res_first),
                pl.lit(None, dtype=pl.String),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                **shared_kw,
            ).alias(tmp_col)
        else:
            assert res_last is not None
            struct_expr = predict_both_expr(
                pl.lit(None, dtype=pl.String),
                pl.col(res_last),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                **shared_kw,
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
            **shared_kw,
        ).alias(tmp_col)
    elif res_first is not None and res_last is not None:
        struct_expr = predict_race_expr(
            pl.col(res_first),
            pl.col(res_last),
            threshold=race_threshold,
            **shared_kw,
        ).alias(tmp_col)
    elif res_last is not None:
        struct_expr = predict_race_expr(
            pl.col(res_last),
            threshold=race_threshold,
            **shared_kw,
        ).alias(tmp_col)
    elif res_first is not None:
        struct_expr = predict_race_expr(
            pl.col(res_first),
            pl.lit(None, dtype=pl.String),
            threshold=race_threshold,
            **shared_kw,
        ).alias(tmp_col)
    else:
        struct_expr = predict_race_expr(
            threshold=race_threshold,
            **shared_kw,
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
        tract: IntoExpr | int | float | None = None,
        block_group: IntoExpr | int | float | None = None,
        block: IntoExpr | int | float | None = None,
        *,
        auto_fetch: bool = False,
    ) -> pl.Expr:
        return lookup_geo_expr(
            self._expr,
            county,
            state,
            tract=tract,
            block_group=block_group,
            block=block,
            auto_fetch=auto_fetch,
        )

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
        tract: IntoExpr | int | float | None = None,
        block_group: IntoExpr | int | float | None = None,
        block: IntoExpr | int | float | None = None,
        age: IntoExpr | int | float | None = None,
        sex: IntoExpr | int | float | None = None,
        party: IntoExpr | int | float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
    ) -> pl.Expr:
        return predict_race_expr(
            self._expr,
            last,
            full_name=full_name,
            threshold=threshold,
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
            party_priors=party_priors,
            auto_fetch=auto_fetch,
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
        tract: IntoExpr | int | float | None = None,
        block_group: IntoExpr | int | float | None = None,
        block: IntoExpr | int | float | None = None,
        age: IntoExpr | int | float | None = None,
        sex: IntoExpr | int | float | None = None,
        party: IntoExpr | int | float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
    ) -> pl.Expr:
        return predict_both_expr(
            self._expr,
            last,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
            party_priors=party_priors,
            auto_fetch=auto_fetch,
        )

    def predict_from_full_name(
        self,
        *,
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
        zip: IntoExpr | int | float | None = None,
        county: IntoExpr | int | float | None = None,
        state: IntoExpr | int | float | None = None,
        tract: IntoExpr | int | float | None = None,
        block_group: IntoExpr | int | float | None = None,
        block: IntoExpr | int | float | None = None,
        age: IntoExpr | int | float | None = None,
        sex: IntoExpr | int | float | None = None,
        party: IntoExpr | int | float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
    ) -> pl.Expr:
        return predict_both_expr(
            self._expr,
            full_name=True,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
            party_priors=party_priors,
            auto_fetch=auto_fetch,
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
        tract: Any = None,
        block_group: Any = None,
        block: Any = None,
        *,
        auto_fetch: bool = False,
    ) -> pl.Series:
        if auto_fetch and (block is not None or block_group is not None):
            from name2demo._fetch import ensure_geo_cache_for_inputs

            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )
        return _eval_series_columns(
            [
                ("zip", self._series),
                ("county", county),
                ("state", state),
                ("tract", tract),
                ("block_group", block_group),
                ("block", block),
            ],
            lambda cols: lookup_geo_expr(
                cols["zip"],
                cols["county"],
                cols["state"],
                cols["tract"],
                cols["block_group"],
                cols["block"],
            ),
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
        tract: Any = None,
        block_group: Any = None,
        block: Any = None,
        age: Any = None,
        sex: Any = None,
        party: Any = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
    ) -> pl.Series:
        resolved_prior = resolve_prior(prior)
        resolved_smoothing = validate_smoothing(smoothing)
        resolved_party_priors = resolve_party_priors(party_priors)
        use_geo = _uses_bifsg(
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            resolved_prior=resolved_prior,
            resolved_smoothing=resolved_smoothing,
            resolved_party_priors=resolved_party_priors,
            include_geo_level=include_geo_level,
        )
        if not use_geo:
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

        if auto_fetch and (block is not None or block_group is not None):
            from name2demo._fetch import ensure_geo_cache_for_inputs

            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )

        extra_items = [
            ("zip", zip),
            ("county", county),
            ("state", state),
            ("tract", tract),
            ("block_group", block_group),
            ("block", block),
            ("age", age),
            ("sex", sex),
            ("party", party),
        ]

        def _call_expr(cols: dict[str, pl.Expr], *name_args: pl.Expr, fn: bool = False) -> pl.Expr:
            return predict_race_expr(
                *name_args,
                full_name=fn,
                threshold=threshold,
                zip=cols["zip"],
                county=cols["county"],
                state=cols["state"],
                tract=cols["tract"],
                block_group=cols["block_group"],
                block=cols["block"],
                age=cols["age"],
                sex=cols["sex"],
                party=cols["party"],
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
                party_priors=resolved_party_priors,
            )

        if full_name:
            if last is not None:
                raise ValueError("Cannot pass `last` when `full_name=True`.")
            return _eval_series_columns(
                [("full_name", self._series), *extra_items],
                lambda cols: _call_expr(cols, cols["full_name"], fn=True),
            )

        if last is None:
            return _eval_series_columns(
                [("last", self._series), *extra_items],
                lambda cols: _call_expr(cols, cols["last"]),
            )

        return _eval_series_columns(
            [("first", self._series), ("last", last), *extra_items],
            lambda cols: _call_expr(cols, cols["first"], cols["last"]),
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
        tract: Any = None,
        block_group: Any = None,
        block: Any = None,
        age: Any = None,
        sex: Any = None,
        party: Any = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
    ) -> pl.Series:
        resolved_prior = resolve_prior(prior)
        resolved_smoothing = validate_smoothing(smoothing)
        resolved_party_priors = resolve_party_priors(party_priors)
        use_geo = _uses_bifsg(
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            resolved_prior=resolved_prior,
            resolved_smoothing=resolved_smoothing,
            resolved_party_priors=resolved_party_priors,
            include_geo_level=include_geo_level,
        )
        if not use_geo:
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

        if auto_fetch and (block is not None or block_group is not None):
            from name2demo._fetch import ensure_geo_cache_for_inputs

            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )

        extra_items = [
            ("zip", zip),
            ("county", county),
            ("state", state),
            ("tract", tract),
            ("block_group", block_group),
            ("block", block),
            ("age", age),
            ("sex", sex),
            ("party", party),
        ]

        def _call_both(cols: dict[str, pl.Expr], *name_args: pl.Expr, fn: bool = False) -> pl.Expr:
            return predict_both_expr(
                *name_args,
                full_name=fn,
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                zip=cols["zip"],
                county=cols["county"],
                state=cols["state"],
                tract=cols["tract"],
                block_group=cols["block_group"],
                block=cols["block"],
                age=cols["age"],
                sex=cols["sex"],
                party=cols["party"],
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
                party_priors=resolved_party_priors,
            )

        if last is None:
            return _eval_series_columns(
                [("full_name", self._series), *extra_items],
                lambda cols: _call_both(cols, cols["full_name"], fn=True),
            )

        return _eval_series_columns(
            [("first", self._series), ("last", last), *extra_items],
            lambda cols: _call_both(cols, cols["first"], cols["last"]),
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
        tract: str | int | float | pl.Expr | None = None,
        block_group: str | int | float | pl.Expr | None = None,
        block: str | int | float | pl.Expr | None = None,
        *,
        prefix: str = "",
        auto_fetch: bool = False,
    ) -> pl.DataFrame:
        return _append_geo_lookup(
            self._df,
            self._df.columns,
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            prefix=prefix,
            auto_fetch=auto_fetch,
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
        tract: str | int | float | pl.Expr | None = None,
        block_group: str | int | float | pl.Expr | None = None,
        block: str | int | float | pl.Expr | None = None,
        age: str | int | float | pl.Expr | None = None,
        sex: str | int | float | pl.Expr | None = None,
        party: str | int | float | pl.Expr | None = None,
        auto_geo: bool = False,
        prefix: str = "",
        threshold: float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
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
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            auto_geo=auto_geo,
            tasks=("race",),
            prefix=prefix,
            race_threshold=threshold,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
            party_priors=party_priors,
            auto_fetch=auto_fetch,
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
        tract: str | int | float | pl.Expr | None = None,
        block_group: str | int | float | pl.Expr | None = None,
        block: str | int | float | pl.Expr | None = None,
        age: str | int | float | pl.Expr | None = None,
        sex: str | int | float | pl.Expr | None = None,
        party: str | int | float | pl.Expr | None = None,
        auto_geo: bool = False,
        tasks: tuple[str, ...] = ("gender", "race"),
        prefix: str = "",
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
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
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            auto_geo=auto_geo,
            tasks=tasks,
            prefix=prefix,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
            party_priors=party_priors,
            auto_fetch=auto_fetch,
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
        tract: str | int | float | pl.Expr | None = None,
        block_group: str | int | float | pl.Expr | None = None,
        block: str | int | float | pl.Expr | None = None,
        *,
        prefix: str = "",
        auto_fetch: bool = False,
    ) -> pl.LazyFrame:
        return _append_geo_lookup(
            self._lf,
            self._lf.collect_schema().names(),
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            prefix=prefix,
            auto_fetch=auto_fetch,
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
        tract: str | int | float | pl.Expr | None = None,
        block_group: str | int | float | pl.Expr | None = None,
        block: str | int | float | pl.Expr | None = None,
        age: str | int | float | pl.Expr | None = None,
        sex: str | int | float | pl.Expr | None = None,
        party: str | int | float | pl.Expr | None = None,
        auto_geo: bool = False,
        prefix: str = "",
        threshold: float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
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
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            auto_geo=auto_geo,
            tasks=("race",),
            prefix=prefix,
            race_threshold=threshold,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
            party_priors=party_priors,
            auto_fetch=auto_fetch,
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
        tract: str | int | float | pl.Expr | None = None,
        block_group: str | int | float | pl.Expr | None = None,
        block: str | int | float | pl.Expr | None = None,
        age: str | int | float | pl.Expr | None = None,
        sex: str | int | float | pl.Expr | None = None,
        party: str | int | float | pl.Expr | None = None,
        auto_geo: bool = False,
        tasks: tuple[str, ...] = ("gender", "race"),
        prefix: str = "",
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
        prior: Any = None,
        smoothing: float | None = None,
        include_geo_level: bool = False,
        party_priors: Any = None,
        auto_fetch: bool = False,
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
            tract=tract,
            block_group=block_group,
            block=block,
            age=age,
            sex=sex,
            party=party,
            auto_geo=auto_geo,
            tasks=tasks,
            prefix=prefix,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
            prior=prior,
            smoothing=smoothing,
            include_geo_level=include_geo_level,
            party_priors=party_priors,
            auto_fetch=auto_fetch,
        )
