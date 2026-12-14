"""name2demo: Blazing-fast Rust + Polars/Pandas demographic inference from personal names.

Powered by the embedded `name2demo-v1` Transformer (6 layers, 3.63M params, 7.05 MB FP16 ONNX,
4096-token Unigram vocabulary) running natively in pure Rust (`tract-onnx` + Rayon).

Quick examples:
    >>> import polars as pl
    >>> import name2demo
    >>> name2demo.predict_gender("Ada")
    >>> name2demo.predict_race("Maria", "Garcia")
    >>> df = pl.DataFrame({"first": ["Ada", "José"], "last": ["Lovelace", "Nuñez"]})
    >>> df.with_columns(
    ...     gender=name2demo.predict_gender(pl.col("first")),
    ...     race=name2demo.predict_race(pl.col("first"), pl.col("last")),
    ... )

Social-science best practice:
    Prefer the calibrated probability columns (`prob_female`, `prob_white`, `prob_black`,
    `prob_hispanic`, `prob_api`, `prob_other`) for weighted regressions and group aggregations
    rather than hard argmax labels.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import polars as pl

from name2demo import _name2demo as _rust
from name2demo._io import predict_file
from name2demo._pandas import (
    is_pandas_series,
    normalize_pandas,
    predict_both_pandas,
    predict_gender_pandas,
    predict_race_pandas,
    register_pandas_accessors,
    split_full_name_pandas,
)
from name2demo._polars import (
    normalize_name_expr,
    predict_both_expr,
    predict_gender_expr,
    predict_race_expr,
    split_full_name_expr,
)

__version__ = "0.1.0"

# Activate Pandas `.name2demo` accessors automatically if pandas is installed.
register_pandas_accessors()

# Explicit Polars expression namespace for column-name string arguments:
# e.g. `df.with_columns(name2demo.expr.predict_race("first", "last"))`
expr = SimpleNamespace(
    normalize_name=normalize_name_expr,
    split_full_name=split_full_name_expr,
    predict_gender=predict_gender_expr,
    predict_race=predict_race_expr,
    predict=predict_both_expr,
)


def _cols_dict_to_row_dicts(cols: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(cols.keys())
    if not keys:
        return []
    n = len(cols[keys[0]])
    return [{k: cols[k][i] for k in keys} for i in range(n)]


def _is_sequence_like(obj: Any) -> bool:
    if isinstance(obj, (str, bytes)):
        return False
    return isinstance(obj, Sequence) or hasattr(obj, "__array__")


def engine_info() -> str:
    """Return the active Rust inference backend description."""
    return _rust.engine_info()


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
            e = lambda x: predict_gender_expr(x, full_name=True, threshold=threshold)
            from name2demo._polars import _eval_series_expr

            return _eval_series_expr(full_name, e)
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
        from name2demo._polars import _eval_series_expr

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
) -> Any:
    """Predict US race/ethnicity probabilities and label from personal name(s).

    Call patterns:
    - `predict_race("Garcia")` or `predict_race(last="Garcia")` (surname / single name)
    - `predict_race("Maria", "Garcia")` or `predict_race(first="Maria", last="Garcia")`
    - `predict_race(first="Maria")` (first-name-only)
    - `predict_race(full_name="Dr. María De La Cruz")` (auto-split full name)
    - Works identically with `pl.Expr`, `pl.Series`, `pd.Series`, `str`, and `list[str]`.
    """
    if full_name is not None and (
        name_or_first is not None or first is not None or last is not None
    ):
        raise ValueError("Pass either `full_name` OR name arguments, not both.")
    if name_or_first is not None and first is not None:
        raise ValueError("Cannot pass both positional `name_or_first` and keyword `first`.")

    if full_name is not None:
        if isinstance(full_name, pl.Expr):
            return predict_race_expr(full_name, full_name=True, threshold=threshold)
        if isinstance(full_name, pl.Series):
            from name2demo._polars import _eval_series_expr

            return _eval_series_expr(
                full_name, lambda x: predict_race_expr(x, full_name=True, threshold=threshold)
            )
        if is_pandas_series(full_name):
            return predict_race_pandas(full_name=full_name, threshold=threshold)
        if isinstance(full_name, str):
            return _apply_dict_threshold(
                _rust.predict_race_scalar(full_name=full_name),
                label_key="race",
                conf_key="confidence",
                threshold=threshold,
            )
        if _is_sequence_like(full_name):
            rows = _cols_dict_to_row_dicts(_rust.predict_race_batch_py(full_name=full_name))
            return [
                _apply_dict_threshold(
                    r, label_key="race", conf_key="confidence", threshold=threshold
                )
                for r in rows
            ]
        raise TypeError(f"Unsupported type for full_name: {type(full_name).__name__}")

    # Disambiguate positional single-argument call `predict_race(surname)` vs `(first, last)`
    if name_or_first is not None:
        if last is None:
            resolved_first, resolved_last = None, name_or_first
        else:
            resolved_first, resolved_last = name_or_first, last
    else:
        resolved_first, resolved_last = first, last

    if resolved_first is None and resolved_last is None:
        return _rust.predict_race_scalar(first=None, last=None)

    if isinstance(resolved_first, pl.Expr) or isinstance(resolved_last, pl.Expr):
        if resolved_first is not None and resolved_last is not None:
            return predict_race_expr(resolved_first, resolved_last, threshold=threshold)
        if resolved_last is not None:
            return predict_race_expr(resolved_last, threshold=threshold)
        return predict_race_expr(
            resolved_first, pl.lit(None, dtype=pl.String), threshold=threshold
        )

    if isinstance(resolved_first, pl.Series) or isinstance(resolved_last, pl.Series):
        from name2demo._polars import _eval_series_expr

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

    if is_pandas_series(resolved_first) or is_pandas_series(resolved_last):
        return predict_race_pandas(
            first=resolved_first, last=resolved_last, threshold=threshold
        )

    if (resolved_first is None or isinstance(resolved_first, str)) and (
        resolved_last is None or isinstance(resolved_last, str)
    ):
        return _apply_dict_threshold(
            _rust.predict_race_scalar(first=resolved_first, last=resolved_last),
            label_key="race",
            conf_key="confidence",
            threshold=threshold,
        )

    if _is_sequence_like(resolved_first) or _is_sequence_like(resolved_last):
        if resolved_first is not None and resolved_last is None:
            cols = _rust.predict_race_batch_py(
                first=resolved_first,
                last=[None] * len(resolved_first),
            )
        else:
            cols = _rust.predict_race_batch_py(first=resolved_first, last=resolved_last)
        rows = _cols_dict_to_row_dicts(cols)
        return [
            _apply_dict_threshold(
                r, label_key="race", conf_key="confidence", threshold=threshold
            )
            for r in rows
        ]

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
) -> Any:
    """Predict BOTH gender and US race/ethnicity in a single deduplicated Rust pass.

    Call patterns:
    - `predict("Ada Lovelace")` or `predict(full_name="Ada Lovelace")` (auto-split full name)
    - `predict("Ada", "Lovelace")` or `predict(first="Ada", last="Lovelace")`
    - `predict(pl.col("first"), pl.col("last"))` or `predict(pl.col("full_name"))`
    - Works identically with `pl.Expr`, `pl.Series`, `pd.Series`, `str`, and `list[str]`.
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

    def _apply_both(r: dict[str, Any]) -> dict[str, Any]:
        _apply_dict_threshold(
            r, label_key="gender", conf_key="gender_confidence", threshold=gender_threshold
        )
        _apply_dict_threshold(
            r, label_key="race", conf_key="race_confidence", threshold=race_threshold
        )
        return r

    if full_name is not None:
        if isinstance(full_name, pl.Expr):
            return predict_both_expr(
                full_name,
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
            )
        if isinstance(full_name, pl.Series):
            from name2demo._polars import _eval_series_expr

            return _eval_series_expr(
                full_name,
                lambda x: predict_both_expr(
                    x, gender_threshold=gender_threshold, race_threshold=race_threshold
                ),
            )
        if is_pandas_series(full_name):
            return predict_both_pandas(
                full_name=full_name,
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
            )
        if isinstance(full_name, str):
            return _apply_both(_rust.predict_both_scalar(full_name=full_name))
        if _is_sequence_like(full_name):
            return [
                _apply_both(r)
                for r in _cols_dict_to_row_dicts(_rust.predict_both_batch_py(full_name=full_name))
            ]
        raise TypeError(f"Unsupported type for full_name: {type(full_name).__name__}")

    if first is None and last is None:
        return _rust.predict_both_scalar(first=None, last=None)

    if isinstance(first, pl.Expr) or isinstance(last, pl.Expr):
        e_f = first if first is not None else pl.lit(None, dtype=pl.String)
        e_l = last if last is not None else pl.lit(None, dtype=pl.String)
        return predict_both_expr(
            e_f,
            e_l,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
        )

    if isinstance(first, pl.Series) or isinstance(last, pl.Series):
        from name2demo._polars import _eval_series_expr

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

    if is_pandas_series(first) or is_pandas_series(last):
        return predict_both_pandas(
            first=first,
            last=last,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
        )

    if (first is None or isinstance(first, str)) and (last is None or isinstance(last, str)):
        return _apply_both(_rust.predict_both_scalar(first=first, last=last))

    if _is_sequence_like(first) or _is_sequence_like(last):
        cols = _rust.predict_both_batch_py(first=first, last=last)
        return [_apply_both(r) for r in _cols_dict_to_row_dicts(cols)]

    raise TypeError(
        f"Unsupported input types for predict: "
        f"first={type(first).__name__}, last={type(last).__name__}"
    )


__all__ = [
    "__version__",
    "engine_info",
    "expr",
    "normalize_name",
    "predict",
    "predict_file",
    "predict_gender",
    "predict_race",
    "register_pandas_accessors",
    "split_full_name",
]
