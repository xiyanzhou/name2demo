"""name2demo: Pure-Rust and Polars/pandas demographic inference from names, geography, and covariates.

Bundles the `name2demo-v1` Transformer (6 layers, 3.63M params, 7.05 MB FP16 ONNX,
4096-token Unigram vocabulary) alongside embedded 2020 US Census tables in Rust
(`tract-onnx` and Rayon):
- 52 states/DC/PR, 3,221 counties, and 33,615 inhabited 5-digit ZCTAs (`geo_census2020.bin`)
- 84,761 inhabited Census tracts (`geo_tracts2020.bin.zlib`)
- 53 US/state and 3,221 county P12H-P12O Age x Sex x Race tables (`geo_p12_2020.bin.zlib`)

Block Group and Block priors stream on demand from US Census 2020 PL 94-171 via
`fetch_geo()` with no Census API key.

Quick examples:
    >>> import polars as pl
    >>> import name2demo
    >>> name2demo.predict_gender("Ada")
    >>> name2demo.predict_race("Maria", "Garcia")
    >>> name2demo.predict_race("Maria", "Garcia", tract="37063000101", age=30, sex="F")
    >>> df = pl.DataFrame({"first": ["Ada", "José"], "last": ["Lovelace", "Nuñez"]})
    >>> df.with_columns(
    ...     gender=name2demo.predict_gender(pl.col("first")),
    ...     race=name2demo.predict_race(pl.col("first"), pl.col("last")),
    ... )

Social-science best practice:
    Prefer the calibrated probability columns (`prob_female`, `prob_white`, `prob_black`,
    `prob_hispanic`, `prob_api`, `prob_other`) for weighted regressions and group aggregations
    instead of hard argmax labels. Do not condition on `party` when party registration or
    voting behavior is a downstream outcome.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any

import polars as pl

from name2demo import _name2demo as _rust
from name2demo._fetch import (
    _effective_cache_dir,
    ensure_geo_cache_for_inputs,
    fetch_geo,
    geo_cache_info,
    register_geo_table,
)
from name2demo._io import predict_file
from name2demo._pandas import (
    is_pandas_series,
    lookup_geo_pandas,
    normalize_pandas,
    predict_both_pandas,
    predict_gender_pandas,
    predict_race_pandas,
    register_pandas_accessors,
    split_full_name_pandas,
)
from name2demo._polars import (
    _eval_series_columns,
    _eval_series_expr,
    _scalar_geo_to_opt_str,
    _scalar_name_to_opt_str,
    _uses_bifsg,
    is_sequence_like as _is_sequence_like,
    lookup_geo_expr,
    normalize_name_expr,
    predict_both_expr,
    predict_gender_expr,
    predict_race_expr,
    resolve_party_priors,
    resolve_prior,
    split_full_name_expr,
    validate_smoothing,
)

__version__ = "0.1.0"

# Activate Pandas `.name2demo` accessors automatically if pandas is installed.
register_pandas_accessors()

# Explicit Polars expression namespace for column-name string arguments:
# e.g. `df.with_columns(name2demo.expr.predict_race("first", "last", zip="zip"))`
expr = SimpleNamespace(
    normalize_name=normalize_name_expr,
    split_full_name=split_full_name_expr,
    lookup_geo=lookup_geo_expr,
    predict_gender=predict_gender_expr,
    predict_race=predict_race_expr,
    predict=predict_both_expr,
)

_AUDIT_EXPORTS = (
    "calibration_summary",
    "estimate_disparity",
    "estimate_group_shares",
    "proxy_diagnostics",
)

try:
    from name2demo.audit import (  # type: ignore[import-not-found]
        calibration_summary,
        estimate_disparity,
        estimate_group_shares,
        proxy_diagnostics,
    )
except ImportError:

    def __getattr__(name: str) -> Any:
        if name == "audit":
            return importlib.import_module("name2demo.audit")
        if name in _AUDIT_EXPORTS:
            mod = importlib.import_module("name2demo.audit")
            return getattr(mod, name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _cols_dict_to_row_dicts(cols: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(cols.keys())
    if not keys:
        return []
    n = len(cols[keys[0]])
    return [{k: cols[k][i] for k in keys} for i in range(n)]


def _sequence_target_len(*args: Any) -> int:
    for arg in args:
        if _is_sequence_like(arg):
            return len(arg)
    raise ValueError("Expected at least one sequence argument.")


def _name_seq_or_scalar_to_batch(val: Any, target_len: int) -> list[Any] | None:
    if val is None:
        return None
    if _is_sequence_like(val):
        vals = val.tolist() if hasattr(val, "tolist") else list(val)
        if len(vals) != target_len:
            raise ValueError(
                f"All input sequences must have the same length, got {len(vals)} vs {target_len}."
            )
        return vals
    scalar = _scalar_name_to_opt_str(val)
    return [scalar] * target_len


def _geo_seq_or_scalar_to_batch(val: Any, target_len: int) -> list[Any] | None:
    if val is None:
        return None
    if _is_sequence_like(val):
        vals = val.tolist() if hasattr(val, "tolist") else list(val)
        if target_len == 0:
            if len(vals) not in (0, 1):
                raise ValueError(
                    f"Geographic sequence length {len(vals)} does not match length 0."
                )
            return []
        if len(vals) not in (1, target_len):
            raise ValueError(
                f"Geographic sequence length {len(vals)} does not match length {target_len}."
            )
        return vals
    scalar = _scalar_geo_to_opt_str(val)
    if scalar is None:
        return None
    return [] if target_len == 0 else [scalar]


def engine_info() -> str:
    """Return the active Rust inference backend description."""
    return _rust.engine_info()


def geo_info() -> dict[str, Any]:
    """Return counts and metadata for embedded 2020 US Census tables and cached block states."""
    states, counties, zctas, tracts = _rust.geo_info_py()
    cache_info = geo_cache_info(_effective_cache_dir())
    return {
        "states": states,
        "counties": counties,
        "zctas": zctas,
        "tracts": tracts,
        "cached_block_states": sorted(cache_info["states"].keys()),
        "source": "US Census 2020 DHC P11/P12 & PL 94-171 P4",
    }


def normalize_name(name: Any) -> Any:
    """Normalize personal name(s) using Unicode NFKD diacritic folding and title/suffix stripping.

    Supports `str`, `Sequence[str | None]`, `pl.Expr`, `pl.Series`, and `pd.Series`.
    """
    if isinstance(name, pl.Expr):
        return normalize_name_expr(name)
    if isinstance(name, pl.Series):
        return name.name2demo.normalize()
    if is_pandas_series(name):
        return normalize_pandas(name)
    if name is None:
        return None
    if isinstance(name, str):
        return _rust.normalize_name_py(name)
    if _is_sequence_like(name):
        return [_rust.normalize_name_py(x) if isinstance(x, str) else None for x in name]
    raise TypeError(f"Unsupported type for normalize_name: {type(name).__name__}")


def split_full_name(full_name: Any) -> Any:
    """Split messy full name(s) into normalized `(first, last)` components.

    Handles `"Last, First"`, trailing suffix commas (`"John Smith, Jr."`), honorifics,
    leading initials (`"J. Robert Oppenheimer"`), and compound surnames (`"De La Cruz"`).
    Supports `str`, `Sequence[str | None]`, `pl.Expr`, `pl.Series`, and `pd.Series`.
    """
    if isinstance(full_name, pl.Expr):
        return split_full_name_expr(full_name)
    if isinstance(full_name, pl.Series):
        return full_name.name2demo.split_full_name()
    if is_pandas_series(full_name):
        return split_full_name_pandas(full_name)
    if full_name is None:
        return ("", "")
    if isinstance(full_name, str):
        return _rust.split_full_name_py(full_name)
    if _is_sequence_like(full_name):
        firsts, lasts = _rust.split_full_name_batch_py(full_name)
        return list(zip(firsts, lasts))
    raise TypeError(f"Unsupported type for split_full_name: {type(full_name).__name__}")


def lookup_geo(
    zip: Any = None,
    county: Any = None,
    state: Any = None,
    tract: Any = None,
    block_group: Any = None,
    block: Any = None,
    *,
    auto_fetch: bool = False,
) -> Any:
    """Look up 2020 US Census 18+ geographic racial/ethnic composition.

    Resolves hierarchically ``block -> block_group -> tract -> zip -> county -> state -> none``.
    Supports `str`, `int`, `float`, `Sequence`, `pl.Expr`, `pl.Series`, and `pd.Series`.
    """
    all_geo = (zip, county, state, tract, block_group, block)
    if all(x is None for x in all_geo):
        return _rust.lookup_geo_scalar()

    if any(isinstance(x, pl.Expr) for x in all_geo):
        return lookup_geo_expr(
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            auto_fetch=auto_fetch,
        )

    if any(isinstance(x, pl.Series) for x in all_geo):
        if auto_fetch and (block is not None or block_group is not None):
            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )
        return _eval_series_columns(
            [
                ("zip", zip),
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

    if any(is_pandas_series(x) for x in all_geo):
        return lookup_geo_pandas(
            zip=zip,
            county=county,
            state=state,
            tract=tract,
            block_group=block_group,
            block=block,
            auto_fetch=auto_fetch,
        )

    if any(_is_sequence_like(x) for x in all_geo):
        if auto_fetch and (block is not None or block_group is not None):
            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )
        target_len = _sequence_target_len(*all_geo)
        cols = _rust.lookup_geo_batch_py(
            zip=_geo_seq_or_scalar_to_batch(zip, target_len),
            county=_geo_seq_or_scalar_to_batch(county, target_len),
            state=_geo_seq_or_scalar_to_batch(state, target_len),
            tract=_geo_seq_or_scalar_to_batch(tract, target_len),
            block_group=_geo_seq_or_scalar_to_batch(block_group, target_len),
            block=_geo_seq_or_scalar_to_batch(block, target_len),
        )
        return _cols_dict_to_row_dicts(cols)

    if auto_fetch and (block is not None or block_group is not None):
        ensure_geo_cache_for_inputs(
            state=state,
            county=county,
            tract=tract,
            block_group=block_group,
            block=block,
        )
    return _rust.lookup_geo_scalar(
        zip=_scalar_geo_to_opt_str(zip),
        county=_scalar_geo_to_opt_str(county),
        state=_scalar_geo_to_opt_str(state),
        tract=_scalar_geo_to_opt_str(tract),
        block_group=_scalar_geo_to_opt_str(block_group),
        block=_scalar_geo_to_opt_str(block),
    )


def _apply_dict_threshold(
    row: dict[str, Any],
    *,
    label_key: str,
    conf_key: str,
    threshold: float | None,
) -> dict[str, Any]:
    if threshold is not None and threshold > 0.0:
        conf = row.get(conf_key)
        if conf is not None and conf < threshold:
            row[label_key] = "unknown"
    return row


def predict_gender(
    first: Any = None,
    last: Any = None,
    *,
    full_name: Any = None,
    threshold: float | None = None,
) -> Any:
    """Predict gender probabilities and label from personal name(s).

    Supports:
    - Polars `pl.Expr` -> returns `pl.Expr` (Struct with `gender`, `prob_female`, `prob_male`, `confidence`)
    - Polars `pl.Series` -> returns `pl.Series` (Struct)
    - Pandas `pd.Series` -> returns `pd.DataFrame` aligned to input index
    - `str` (or `None`) -> returns `dict[str, Any]`
    - `Sequence[str | None]` / NumPy array -> returns `list[dict[str, Any]]`
    """
    if full_name is not None and (first is not None or last is not None):
        raise ValueError("Pass either `full_name` OR `first`/`last`, not both.")

    if full_name is not None:
        if isinstance(full_name, pl.Expr):
            return predict_gender_expr(full_name, full_name=True, threshold=threshold)
        if isinstance(full_name, pl.Series):
            return _eval_series_expr(
                full_name,
                lambda x: predict_gender_expr(x, full_name=True, threshold=threshold),
            )
        if is_pandas_series(full_name):
            return predict_gender_pandas(full_name=full_name, threshold=threshold)
        if isinstance(full_name, str):
            return _apply_dict_threshold(
                _rust.predict_gender_scalar(full_name=full_name),
                label_key="gender",
                conf_key="confidence",
                threshold=threshold,
            )
        if _is_sequence_like(full_name):
            rows = _cols_dict_to_row_dicts(_rust.predict_gender_batch_py(full_name=full_name))
            return [
                _apply_dict_threshold(
                    r, label_key="gender", conf_key="confidence", threshold=threshold
                )
                for r in rows
            ]
        raise TypeError(f"Unsupported type for full_name: {type(full_name).__name__}")

    if first is None and last is None:
        return _rust.predict_gender_scalar(first=None, last=None)

    if isinstance(first, pl.Expr) or isinstance(last, pl.Expr):
        if first is None:
            return predict_gender_expr(
                pl.lit(None, dtype=pl.String), last, threshold=threshold
            )
        return predict_gender_expr(first, last, threshold=threshold)

    if isinstance(first, pl.Series) or isinstance(last, pl.Series):
        if first is None:
            assert isinstance(last, pl.Series)
            first = pl.Series("_first", [None] * len(last), dtype=pl.String)
        if last is None:
            return _eval_series_expr(
                first, lambda x: predict_gender_expr(x, threshold=threshold)
            )
        return _eval_series_expr(
            first,
            lambda x, y: predict_gender_expr(x, y, threshold=threshold),
            other=last,
        )

    if is_pandas_series(first) or is_pandas_series(last):
        return predict_gender_pandas(first=first, last=last, threshold=threshold)

    if (first is None or isinstance(first, str)) and (last is None or isinstance(last, str)):
        return _apply_dict_threshold(
            _rust.predict_gender_scalar(first=first, last=last),
            label_key="gender",
            conf_key="confidence",
            threshold=threshold,
        )

    if _is_sequence_like(first) or _is_sequence_like(last):
        cols = _rust.predict_gender_batch_py(first=first, last=last)
        rows = _cols_dict_to_row_dicts(cols)
        return [
            _apply_dict_threshold(
                r, label_key="gender", conf_key="confidence", threshold=threshold
            )
            for r in rows
        ]

    raise TypeError(
        f"Unsupported input types for predict_gender: "
        f"first={type(first).__name__}, last={type(last).__name__}"
    )


def predict_race(
    name_or_first: Any = None,
    last: Any = None,
    *,
    first: Any = None,
    full_name: Any = None,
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
) -> Any:
    """Predict US race/ethnicity probabilities and label from personal name(s) and/or geography.

    Call patterns:
    - `predict_race("Garcia")` or `predict_race(last="Garcia")` (surname / single name)
    - `predict_race("Maria", "Garcia")` or `predict_race(first="Maria", last="Garcia")`
    - `predict_race(first="Maria")` (first-name-only)
    - `predict_race(full_name="Dr. María De La Cruz")` (auto-split full name)
    - Neural-BIFSG / BISG: pass `zip`, `county`, `state`, `tract`, `block_group`, `block`,
      `age`, `sex`, `party`, `prior`, `party_priors`, `smoothing`, `include_geo_level`, `auto_fetch`
    - Geo-only: `predict_race(county=pl.col("county"))` or `predict_race(tract="37063000101")`
    - Works identically with `pl.Expr`, `pl.Series`, `pd.Series`, `str`/`int`, and `list`.
    """
    if full_name is not None and (
        name_or_first is not None or first is not None or last is not None
    ):
        raise ValueError("Pass either `full_name` OR name arguments, not both.")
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

    if full_name is not None:
        all_inputs = (
            full_name,
            zip,
            county,
            state,
            tract,
            block_group,
            block,
            age,
            sex,
            party,
        )
        if any(isinstance(x, pl.Expr) for x in all_inputs):
            return predict_race_expr(
                full_name,
                full_name=True,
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
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
                party_priors=resolved_party_priors,
                auto_fetch=auto_fetch,
            )
        if any(isinstance(x, pl.Series) for x in all_inputs):
            if auto_fetch and (block is not None or block_group is not None):
                ensure_geo_cache_for_inputs(
                    state=state,
                    county=county,
                    tract=tract,
                    block_group=block_group,
                    block=block,
                )
            return _eval_series_columns(
                [
                    ("full_name", full_name),
                    ("zip", zip),
                    ("county", county),
                    ("state", state),
                    ("tract", tract),
                    ("block_group", block_group),
                    ("block", block),
                    ("age", age),
                    ("sex", sex),
                    ("party", party),
                ],
                lambda cols: predict_race_expr(
                    cols["full_name"],
                    full_name=True,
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
                ),
            )
        if any(is_pandas_series(x) for x in all_inputs):
            return predict_race_pandas(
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
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
                party_priors=resolved_party_priors,
                auto_fetch=auto_fetch,
            )
        if any(_is_sequence_like(x) for x in all_inputs):
            if auto_fetch and (block is not None or block_group is not None):
                ensure_geo_cache_for_inputs(
                    state=state,
                    county=county,
                    tract=tract,
                    block_group=block_group,
                    block=block,
                )
            target_len = _sequence_target_len(*all_inputs)
            fn_arg = _name_seq_or_scalar_to_batch(full_name, target_len)
            if use_geo:
                cols = _rust.predict_race_batch_py(
                    full_name=fn_arg,
                    zip=_geo_seq_or_scalar_to_batch(zip, target_len),
                    county=_geo_seq_or_scalar_to_batch(county, target_len),
                    state=_geo_seq_or_scalar_to_batch(state, target_len),
                    tract=_geo_seq_or_scalar_to_batch(tract, target_len),
                    block_group=_geo_seq_or_scalar_to_batch(block_group, target_len),
                    block=_geo_seq_or_scalar_to_batch(block, target_len),
                    age=_geo_seq_or_scalar_to_batch(age, target_len),
                    sex=_geo_seq_or_scalar_to_batch(sex, target_len),
                    party=_geo_seq_or_scalar_to_batch(party, target_len),
                    prior=resolved_prior,
                    smoothing=resolved_smoothing,
                    include_geo_level=bool(include_geo_level),
                    party_priors=resolved_party_priors,
                )
            else:
                cols = _rust.predict_race_batch_py(full_name=fn_arg)
            rows = _cols_dict_to_row_dicts(cols)
            return [
                _apply_dict_threshold(
                    r, label_key="race", conf_key="confidence", threshold=threshold
                )
                for r in rows
            ]
        if isinstance(full_name, str):
            if use_geo:
                if auto_fetch and (block is not None or block_group is not None):
                    ensure_geo_cache_for_inputs(
                        state=state,
                        county=county,
                        tract=tract,
                        block_group=block_group,
                        block=block,
                    )
                row = _rust.predict_race_scalar(
                    full_name=full_name,
                    zip=_scalar_geo_to_opt_str(zip),
                    county=_scalar_geo_to_opt_str(county),
                    state=_scalar_geo_to_opt_str(state),
                    tract=_scalar_geo_to_opt_str(tract),
                    block_group=_scalar_geo_to_opt_str(block_group),
                    block=_scalar_geo_to_opt_str(block),
                    age=_scalar_geo_to_opt_str(age),
                    sex=_scalar_geo_to_opt_str(sex),
                    party=_scalar_geo_to_opt_str(party),
                    prior=resolved_prior,
                    smoothing=resolved_smoothing,
                    include_geo_level=bool(include_geo_level),
                    party_priors=resolved_party_priors,
                )
            else:
                row = _rust.predict_race_scalar(full_name=full_name)
            return _apply_dict_threshold(
                row, label_key="race", conf_key="confidence", threshold=threshold
            )
        raise TypeError(f"Unsupported type for full_name: {type(full_name).__name__}")

    # Disambiguate positional single-argument call `predict_race(surname)` vs `(first, last)`
    if name_or_first is not None:
        if last is None:
            resolved_first, resolved_last = None, name_or_first
        else:
            resolved_first, resolved_last = name_or_first, last
    else:
        resolved_first, resolved_last = first, last

    all_inputs = (
        resolved_first,
        resolved_last,
        zip,
        county,
        state,
        tract,
        block_group,
        block,
        age,
        sex,
        party,
    )

    if all(x is None for x in all_inputs):
        if not use_geo:
            return _rust.predict_race_scalar(first=None, last=None)
        return _apply_dict_threshold(
            _rust.predict_race_scalar(
                first=None,
                last=None,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
                party_priors=resolved_party_priors,
            ),
            label_key="race",
            conf_key="confidence",
            threshold=threshold,
        )

    if any(isinstance(x, pl.Expr) for x in all_inputs):
        expr_kw = {
            "threshold": threshold,
            "zip": zip,
            "county": county,
            "state": state,
            "tract": tract,
            "block_group": block_group,
            "block": block,
            "age": age,
            "sex": sex,
            "party": party,
            "prior": resolved_prior,
            "smoothing": resolved_smoothing,
            "include_geo_level": include_geo_level,
            "party_priors": resolved_party_priors,
            "auto_fetch": auto_fetch,
        }
        if not use_geo:
            if resolved_first is not None and resolved_last is not None:
                return predict_race_expr(resolved_first, resolved_last, threshold=threshold)
            if resolved_last is not None:
                return predict_race_expr(resolved_last, threshold=threshold)
            return predict_race_expr(
                resolved_first, pl.lit(None, dtype=pl.String), threshold=threshold
            )
        if resolved_first is None and resolved_last is None:
            return predict_race_expr(**expr_kw)
        if resolved_first is not None and resolved_last is not None:
            return predict_race_expr(resolved_first, resolved_last, **expr_kw)
        if resolved_last is not None:
            return predict_race_expr(resolved_last, **expr_kw)
        return predict_race_expr(
            resolved_first, pl.lit(None, dtype=pl.String), **expr_kw
        )

    if any(isinstance(x, pl.Series) for x in all_inputs):
        if not use_geo and (
            (resolved_first is None or isinstance(resolved_first, pl.Series))
            and (resolved_last is None or isinstance(resolved_last, pl.Series))
        ):
            if resolved_first is not None and resolved_last is not None:
                return _eval_series_expr(
                    resolved_first,
                    lambda x, y: predict_race_expr(x, y, threshold=threshold),
                    other=resolved_last,
                )
            if resolved_last is not None:
                return _eval_series_expr(
                    resolved_last, lambda x: predict_race_expr(x, threshold=threshold)
                )
            assert isinstance(resolved_first, pl.Series)
            empty_last = pl.Series("_last", [None] * len(resolved_first), dtype=pl.String)
            return _eval_series_expr(
                resolved_first,
                lambda x, y: predict_race_expr(x, y, threshold=threshold),
                other=empty_last,
            )
        if auto_fetch and (block is not None or block_group is not None):
            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )
        return _eval_series_columns(
            [
                ("first", resolved_first),
                ("last", resolved_last),
                ("zip", zip),
                ("county", county),
                ("state", state),
                ("tract", tract),
                ("block_group", block_group),
                ("block", block),
                ("age", age),
                ("sex", sex),
                ("party", party),
            ],
            lambda cols: predict_race_expr(
                first=None if resolved_first is None else cols["first"],
                last=None if resolved_last is None else cols["last"],
                threshold=threshold,
                zip=cols["zip"] if use_geo else None,
                county=cols["county"] if use_geo else None,
                state=cols["state"] if use_geo else None,
                tract=cols["tract"] if use_geo else None,
                block_group=cols["block_group"] if use_geo else None,
                block=cols["block"] if use_geo else None,
                age=cols["age"] if use_geo else None,
                sex=cols["sex"] if use_geo else None,
                party=cols["party"] if use_geo else None,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
                party_priors=resolved_party_priors,
            ),
        )

    if any(is_pandas_series(x) for x in all_inputs):
        return predict_race_pandas(
            first=resolved_first,
            last=resolved_last,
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
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=include_geo_level,
            party_priors=resolved_party_priors,
            auto_fetch=auto_fetch,
        )

    if any(_is_sequence_like(x) for x in all_inputs):
        if auto_fetch and (block is not None or block_group is not None):
            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )
        target_len = _sequence_target_len(*all_inputs)
        f_arg = _name_seq_or_scalar_to_batch(resolved_first, target_len)
        if resolved_first is not None and resolved_last is None:
            l_arg: list[Any] | None = [None] * target_len
        else:
            l_arg = _name_seq_or_scalar_to_batch(resolved_last, target_len)

        if use_geo:
            cols = _rust.predict_race_batch_py(
                first=f_arg,
                last=l_arg,
                zip=_geo_seq_or_scalar_to_batch(zip, target_len),
                county=_geo_seq_or_scalar_to_batch(county, target_len),
                state=_geo_seq_or_scalar_to_batch(state, target_len),
                tract=_geo_seq_or_scalar_to_batch(tract, target_len),
                block_group=_geo_seq_or_scalar_to_batch(block_group, target_len),
                block=_geo_seq_or_scalar_to_batch(block, target_len),
                age=_geo_seq_or_scalar_to_batch(age, target_len),
                sex=_geo_seq_or_scalar_to_batch(sex, target_len),
                party=_geo_seq_or_scalar_to_batch(party, target_len),
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
                party_priors=resolved_party_priors,
            )
        else:
            cols = _rust.predict_race_batch_py(first=f_arg, last=l_arg)
        rows = _cols_dict_to_row_dicts(cols)
        return [
            _apply_dict_threshold(
                r, label_key="race", conf_key="confidence", threshold=threshold
            )
            for r in rows
        ]

    if (resolved_first is None or isinstance(resolved_first, str)) and (
        resolved_last is None or isinstance(resolved_last, str)
    ):
        if use_geo:
            if auto_fetch and (block is not None or block_group is not None):
                ensure_geo_cache_for_inputs(
                    state=state,
                    county=county,
                    tract=tract,
                    block_group=block_group,
                    block=block,
                )
            row = _rust.predict_race_scalar(
                first=resolved_first,
                last=resolved_last,
                zip=_scalar_geo_to_opt_str(zip),
                county=_scalar_geo_to_opt_str(county),
                state=_scalar_geo_to_opt_str(state),
                tract=_scalar_geo_to_opt_str(tract),
                block_group=_scalar_geo_to_opt_str(block_group),
                block=_scalar_geo_to_opt_str(block),
                age=_scalar_geo_to_opt_str(age),
                sex=_scalar_geo_to_opt_str(sex),
                party=_scalar_geo_to_opt_str(party),
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
                party_priors=resolved_party_priors,
            )
        else:
            row = _rust.predict_race_scalar(first=resolved_first, last=resolved_last)
        return _apply_dict_threshold(
            row, label_key="race", conf_key="confidence", threshold=threshold
        )

    raise TypeError(
        f"Unsupported input types for predict_race: "
        f"first={type(resolved_first).__name__}, last={type(resolved_last).__name__}"
    )


def predict(
    first_or_full: Any = None,
    last: Any = None,
    *,
    first: Any = None,
    full_name: Any = None,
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
) -> Any:
    """Predict gender and US race/ethnicity in a single deduplicated Rust pass.

    Call patterns:
    - `predict("Ada Lovelace")` or `predict(full_name="Ada Lovelace")` (auto-split full name)
    - `predict("Ada", "Lovelace")` or `predict(first="Ada", last="Lovelace")`
    - `predict(pl.col("first"), pl.col("last"), zip=pl.col("zip"))`
    - Works identically with `pl.Expr`, `pl.Series`, `pd.Series`, `str`/`int`, and `list`.
    """
    if full_name is not None and (
        first_or_full is not None or first is not None or last is not None
    ):
        raise ValueError("Pass either `full_name` OR name arguments, not both.")
    if first_or_full is not None and first is not None:
        raise ValueError("Cannot pass both positional `first_or_full` and keyword `first`.")

    if first_or_full is not None and last is None and first is None and full_name is None:
        full_name = first_or_full
    elif first_or_full is not None:
        first = first_or_full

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

    def _apply_both(r: dict[str, Any]) -> dict[str, Any]:
        _apply_dict_threshold(
            r, label_key="gender", conf_key="gender_confidence", threshold=gender_threshold
        )
        _apply_dict_threshold(
            r, label_key="race", conf_key="race_confidence", threshold=race_threshold
        )
        return r

    if full_name is not None:
        all_inputs = (
            full_name,
            zip,
            county,
            state,
            tract,
            block_group,
            block,
            age,
            sex,
            party,
        )
        if any(isinstance(x, pl.Expr) for x in all_inputs):
            return predict_both_expr(
                full_name,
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
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
                party_priors=resolved_party_priors,
                auto_fetch=auto_fetch,
            )
        if any(isinstance(x, pl.Series) for x in all_inputs):
            if auto_fetch and (block is not None or block_group is not None):
                ensure_geo_cache_for_inputs(
                    state=state,
                    county=county,
                    tract=tract,
                    block_group=block_group,
                    block=block,
                )
            return _eval_series_columns(
                [
                    ("full_name", full_name),
                    ("zip", zip),
                    ("county", county),
                    ("state", state),
                    ("tract", tract),
                    ("block_group", block_group),
                    ("block", block),
                    ("age", age),
                    ("sex", sex),
                    ("party", party),
                ],
                lambda cols: predict_both_expr(
                    cols["full_name"],
                    full_name=True,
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
                ),
            )
        if any(is_pandas_series(x) for x in all_inputs):
            return predict_both_pandas(
                full_name=full_name,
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
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
                party_priors=resolved_party_priors,
                auto_fetch=auto_fetch,
            )
        if any(_is_sequence_like(x) for x in all_inputs):
            if auto_fetch and (block is not None or block_group is not None):
                ensure_geo_cache_for_inputs(
                    state=state,
                    county=county,
                    tract=tract,
                    block_group=block_group,
                    block=block,
                )
            target_len = _sequence_target_len(*all_inputs)
            fn_arg = _name_seq_or_scalar_to_batch(full_name, target_len)
            if use_geo:
                cols = _rust.predict_both_batch_py(
                    full_name=fn_arg,
                    zip=_geo_seq_or_scalar_to_batch(zip, target_len),
                    county=_geo_seq_or_scalar_to_batch(county, target_len),
                    state=_geo_seq_or_scalar_to_batch(state, target_len),
                    tract=_geo_seq_or_scalar_to_batch(tract, target_len),
                    block_group=_geo_seq_or_scalar_to_batch(block_group, target_len),
                    block=_geo_seq_or_scalar_to_batch(block, target_len),
                    age=_geo_seq_or_scalar_to_batch(age, target_len),
                    sex=_geo_seq_or_scalar_to_batch(sex, target_len),
                    party=_geo_seq_or_scalar_to_batch(party, target_len),
                    prior=resolved_prior,
                    smoothing=resolved_smoothing,
                    include_geo_level=bool(include_geo_level),
                    party_priors=resolved_party_priors,
                )
            else:
                cols = _rust.predict_both_batch_py(full_name=fn_arg)
            return [_apply_both(r) for r in _cols_dict_to_row_dicts(cols)]
        if isinstance(full_name, str):
            if use_geo:
                if auto_fetch and (block is not None or block_group is not None):
                    ensure_geo_cache_for_inputs(
                        state=state,
                        county=county,
                        tract=tract,
                        block_group=block_group,
                        block=block,
                    )
                row = _rust.predict_both_scalar(
                    full_name=full_name,
                    zip=_scalar_geo_to_opt_str(zip),
                    county=_scalar_geo_to_opt_str(county),
                    state=_scalar_geo_to_opt_str(state),
                    tract=_scalar_geo_to_opt_str(tract),
                    block_group=_scalar_geo_to_opt_str(block_group),
                    block=_scalar_geo_to_opt_str(block),
                    age=_scalar_geo_to_opt_str(age),
                    sex=_scalar_geo_to_opt_str(sex),
                    party=_scalar_geo_to_opt_str(party),
                    prior=resolved_prior,
                    smoothing=resolved_smoothing,
                    include_geo_level=bool(include_geo_level),
                    party_priors=resolved_party_priors,
                )
            else:
                row = _rust.predict_both_scalar(full_name=full_name)
            return _apply_both(row)
        raise TypeError(f"Unsupported type for full_name: {type(full_name).__name__}")

    all_inputs = (
        first,
        last,
        zip,
        county,
        state,
        tract,
        block_group,
        block,
        age,
        sex,
        party,
    )

    if all(x is None for x in all_inputs):
        if not use_geo:
            return _rust.predict_both_scalar(first=None, last=None)
        return _apply_both(
            _rust.predict_both_scalar(
                first=None,
                last=None,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
                party_priors=resolved_party_priors,
            )
        )

    if any(isinstance(x, pl.Expr) for x in all_inputs):
        if not use_geo:
            e_f = first if first is not None else pl.lit(None, dtype=pl.String)
            e_l = last if last is not None else pl.lit(None, dtype=pl.String)
            return predict_both_expr(
                e_f,
                e_l,
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
            )
        return predict_both_expr(
            first=first,
            last=last,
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
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=include_geo_level,
            party_priors=resolved_party_priors,
            auto_fetch=auto_fetch,
        )

    if any(isinstance(x, pl.Series) for x in all_inputs):
        if not use_geo and (
            (first is None or isinstance(first, pl.Series))
            and (last is None or isinstance(last, pl.Series))
        ):
            if first is None:
                assert isinstance(last, pl.Series)
                first = pl.Series("_first", [None] * len(last), dtype=pl.String)
            if last is None:
                assert isinstance(first, pl.Series)
                last = pl.Series("_last", [None] * len(first), dtype=pl.String)
            return _eval_series_expr(
                first,
                lambda x, y: predict_both_expr(
                    x, y, gender_threshold=gender_threshold, race_threshold=race_threshold
                ),
                other=last,
            )
        if auto_fetch and (block is not None or block_group is not None):
            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )
        return _eval_series_columns(
            [
                ("first", first),
                ("last", last),
                ("zip", zip),
                ("county", county),
                ("state", state),
                ("tract", tract),
                ("block_group", block_group),
                ("block", block),
                ("age", age),
                ("sex", sex),
                ("party", party),
            ],
            lambda cols: predict_both_expr(
                first=None if first is None else cols["first"],
                last=None if last is None else cols["last"],
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                zip=cols["zip"] if use_geo else None,
                county=cols["county"] if use_geo else None,
                state=cols["state"] if use_geo else None,
                tract=cols["tract"] if use_geo else None,
                block_group=cols["block_group"] if use_geo else None,
                block=cols["block"] if use_geo else None,
                age=cols["age"] if use_geo else None,
                sex=cols["sex"] if use_geo else None,
                party=cols["party"] if use_geo else None,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=include_geo_level,
                party_priors=resolved_party_priors,
            ),
        )

    if any(is_pandas_series(x) for x in all_inputs):
        return predict_both_pandas(
            first=first,
            last=last,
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
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=include_geo_level,
            party_priors=resolved_party_priors,
            auto_fetch=auto_fetch,
        )

    if any(_is_sequence_like(x) for x in all_inputs):
        if auto_fetch and (block is not None or block_group is not None):
            ensure_geo_cache_for_inputs(
                state=state,
                county=county,
                tract=tract,
                block_group=block_group,
                block=block,
            )
        target_len = _sequence_target_len(*all_inputs)
        f_arg = _name_seq_or_scalar_to_batch(first, target_len)
        l_arg = _name_seq_or_scalar_to_batch(last, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(
                first=f_arg,
                last=l_arg,
                zip=_geo_seq_or_scalar_to_batch(zip, target_len),
                county=_geo_seq_or_scalar_to_batch(county, target_len),
                state=_geo_seq_or_scalar_to_batch(state, target_len),
                tract=_geo_seq_or_scalar_to_batch(tract, target_len),
                block_group=_geo_seq_or_scalar_to_batch(block_group, target_len),
                block=_geo_seq_or_scalar_to_batch(block, target_len),
                age=_geo_seq_or_scalar_to_batch(age, target_len),
                sex=_geo_seq_or_scalar_to_batch(sex, target_len),
                party=_geo_seq_or_scalar_to_batch(party, target_len),
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
                party_priors=resolved_party_priors,
            )
        else:
            cols = _rust.predict_both_batch_py(first=f_arg, last=l_arg)
        return [_apply_both(r) for r in _cols_dict_to_row_dicts(cols)]

    if (first is None or isinstance(first, str)) and (last is None or isinstance(last, str)):
        if use_geo:
            if auto_fetch and (block is not None or block_group is not None):
                ensure_geo_cache_for_inputs(
                    state=state,
                    county=county,
                    tract=tract,
                    block_group=block_group,
                    block=block,
                )
            row = _rust.predict_both_scalar(
                first=first,
                last=last,
                zip=_scalar_geo_to_opt_str(zip),
                county=_scalar_geo_to_opt_str(county),
                state=_scalar_geo_to_opt_str(state),
                tract=_scalar_geo_to_opt_str(tract),
                block_group=_scalar_geo_to_opt_str(block_group),
                block=_scalar_geo_to_opt_str(block),
                age=_scalar_geo_to_opt_str(age),
                sex=_scalar_geo_to_opt_str(sex),
                party=_scalar_geo_to_opt_str(party),
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
                party_priors=resolved_party_priors,
            )
        else:
            row = _rust.predict_both_scalar(first=first, last=last)
        return _apply_both(row)

    raise TypeError(
        f"Unsupported input types for predict: "
        f"first={type(first).__name__}, last={type(last).__name__}"
    )


__all__ = [
    "__version__",
    "calibration_summary",
    "engine_info",
    "estimate_disparity",
    "estimate_group_shares",
    "expr",
    "fetch_geo",
    "geo_cache_info",
    "geo_info",
    "lookup_geo",
    "normalize_name",
    "predict",
    "predict_file",
    "predict_gender",
    "predict_race",
    "proxy_diagnostics",
    "register_geo_table",
    "register_pandas_accessors",
    "split_full_name",
]
