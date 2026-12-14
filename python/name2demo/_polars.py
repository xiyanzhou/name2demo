"""Native Polars expression plugins and `.name2demo` namespaces."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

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


def _to_expr(x: IntoExpr) -> pl.Expr:
    return pl.col(x) if isinstance(x, str) else x  # type: ignore[return-value]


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
    name_or_first: IntoExpr,
    last: IntoExpr | None = None,
    *,
    full_name: bool = False,
    threshold: float | None = None,
) -> pl.Expr:
    """Polars expression predicting US race/ethnicity probabilities and label as a `Struct`."""
    if full_name:
        if last is not None:
            raise ValueError("Cannot pass `last` when `full_name=True`.")
        e = register_plugin_function(
            plugin_path=PLUGIN_PATH,
            function_name="predict_race_full_name",
            args=[_to_expr(name_or_first)],
            is_elementwise=False,
            is_deterministic=True,
        )
    else:
        args = (
            [_to_expr(name_or_first)]
            if last is None
            else [_to_expr(name_or_first), _to_expr(last)]
        )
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
    first_or_full: IntoExpr,
    last: IntoExpr | None = None,
    *,
    gender_threshold: float | None = None,
    race_threshold: float | None = None,
) -> pl.Expr:
    """Polars expression predicting both gender and US race/ethnicity in a single pass.

    When 1 argument is passed, treats it as a `full_name` column and auto-splits it in Rust.
    When 2 arguments are passed, treats them as `(first, last)`.
    """
    args = (
        [_to_expr(first_or_full)]
        if last is None
        else [_to_expr(first_or_full), _to_expr(last)]
    )
    e = register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name="predict_both",
        args=args,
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


def _append_flat_predictions(
    frame: pl.DataFrame | pl.LazyFrame,
    columns: Iterable[str],
    *,
    first: str | None = None,
    last: str | None = None,
    full_name: str | None = None,
    tasks: tuple[str, ...] = ("gender", "race"),
    prefix: str = "",
    gender_threshold: float | None = None,
    race_threshold: float | None = None,
):
    from name2demo._io import resolve_name_columns

    norm_tasks = tuple(t.lower() for t in tasks)
    valid = {"gender", "race"}
    bad = [t for t in norm_tasks if t not in valid]
    if bad:
        raise ValueError(f"Unknown task(s): {bad}. Choose from 'gender', 'race'.")

    res_first, res_last, res_full = resolve_name_columns(
        list(columns),
        first=first,
        last=last,
        full_name=full_name,
        tasks=norm_tasks,
    )

    tmp_col = "__name2demo_struct_tmp__"
    want_gender = "gender" in norm_tasks
    want_race = "race" in norm_tasks

    if want_gender and want_race:
        if res_full is not None:
            struct_expr = predict_both_expr(
                pl.col(res_full),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
            ).alias(tmp_col)
        elif res_first is not None and res_last is not None:
            struct_expr = predict_both_expr(
                pl.col(res_first),
                pl.col(res_last),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
            ).alias(tmp_col)
        elif res_first is not None:
            struct_expr = predict_both_expr(
                pl.col(res_first),
                pl.lit(None, dtype=pl.String),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
            ).alias(tmp_col)
        else:
            assert res_last is not None
            struct_expr = predict_both_expr(
                pl.lit(None, dtype=pl.String),
                pl.col(res_last),
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
            ).alias(tmp_col)

        out_exprs = [
            pl.col(tmp_col).struct.field(f).alias(f"{prefix}{f}") for f in BOTH_FIELDS
        ]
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
            pl.col(res_full), full_name=True, threshold=race_threshold
        ).alias(tmp_col)
    elif res_first is not None and res_last is not None:
        struct_expr = predict_race_expr(
            pl.col(res_first), pl.col(res_last), threshold=race_threshold
        ).alias(tmp_col)
    elif res_last is not None:
        struct_expr = predict_race_expr(
            pl.col(res_last), threshold=race_threshold
        ).alias(tmp_col)
    else:
        assert res_first is not None
        struct_expr = predict_race_expr(
            pl.col(res_first), pl.lit(None, dtype=pl.String), threshold=race_threshold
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
    ) -> pl.Expr:
        return predict_race_expr(
            self._expr, last, full_name=full_name, threshold=threshold
        )

    def predict(
        self,
        last: IntoExpr | None = None,
        *,
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
    ) -> pl.Expr:
        return predict_both_expr(
            self._expr,
            last,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
        )

    def predict_from_full_name(
        self,
        *,
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
    ) -> pl.Expr:
        return predict_both_expr(
            self._expr,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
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

    def predict_gender(
        self,
        last: pl.Series | None = None,
        *,
        full_name: bool = False,
    ) -> pl.Series:
        if last is None:
            return _eval_series_expr(
                self._series,
                lambda e: predict_gender_expr(e, full_name=full_name),
            )
        return _eval_series_expr(
            self._series,
            lambda e1, e2: predict_gender_expr(e1, e2),
            other=last,
        )

    def predict_race(
        self,
        last: pl.Series | None = None,
        *,
        full_name: bool = False,
    ) -> pl.Series:
        if last is None:
            return _eval_series_expr(
                self._series,
                lambda e: predict_race_expr(e, full_name=full_name),
            )
        return _eval_series_expr(
            self._series,
            lambda e1, e2: predict_race_expr(e1, e2),
            other=last,
        )

    def predict(self, last: pl.Series | None = None) -> pl.Series:
        if last is None:
            return _eval_series_expr(self._series, predict_both_expr)
        return _eval_series_expr(self._series, predict_both_expr, other=last)


@pl.api.register_dataframe_namespace("name2demo")
class Name2DemoDataFrameNamespace:
    """Polars DataFrame namespace appending flat demographic prediction columns."""

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df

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
        prefix: str = "",
        threshold: float | None = None,
    ) -> pl.DataFrame:
        return _append_flat_predictions(
            self._df,
            self._df.columns,
            first=first,
            last=last,
            full_name=full_name,
            tasks=("race",),
            prefix=prefix,
            race_threshold=threshold,
        )

    def predict(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        tasks: tuple[str, ...] = ("gender", "race"),
        prefix: str = "",
        gender_threshold: float | None = None,
        race_threshold: float | None = None,
    ) -> pl.DataFrame:
        return _append_flat_predictions(
            self._df,
            self._df.columns,
            first=first,
            last=last,
            full_name=full_name,
            tasks=tasks,
            prefix=prefix,
            gender_threshold=gender_threshold,
            race_threshold=race_threshold,
        )


@pl.api.register_lazyframe_namespace("name2demo")
class Name2DemoLazyFrameNamespace:
    """Polars LazyFrame namespace appending flat demographic prediction columns."""

    def __init__(self, lf: pl.LazyFrame) -> None:
        self._lf = lf

    def predict_gender(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        prefix: str = "",
    ) -> pl.LazyFrame:
        return _append_flat_predictions(
            self._lf,
            self._lf.collect_schema().names(),
            first=first,
            last=last,
            full_name=full_name,
            tasks=("gender",),
            prefix=prefix,
        )

    def predict_race(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        prefix: str = "",
    ) -> pl.LazyFrame:
        return _append_flat_predictions(
            self._lf,
            self._lf.collect_schema().names(),
            first=first,
            last=last,
            full_name=full_name,
            tasks=("race",),
            prefix=prefix,
        )

    def predict(
        self,
        first: str | None = None,
        last: str | None = None,
        *,
        full_name: str | None = None,
        tasks: tuple[str, ...] = ("gender", "race"),
        prefix: str = "",
    ) -> pl.LazyFrame:
        return _append_flat_predictions(
            self._lf,
            self._lf.collect_schema().names(),
            first=first,
            last=last,
            full_name=full_name,
            tasks=tasks,
            prefix=prefix,
        )
