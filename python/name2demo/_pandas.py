"""Optional first-class Pandas integration backed directly by the Rust engine."""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from name2demo import _name2demo as _rust
from name2demo._polars import (
    _scalar_geo_to_opt_str,
    _scalar_name_to_opt_str,
    is_sequence_like,
    resolve_prior,
    validate_smoothing,
)

_REGISTERED = False


def is_pandas_series(obj: Any) -> bool:
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(obj, pd.Series)


def is_pandas_dataframe(obj: Any) -> bool:
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(obj, pd.DataFrame)


def _series_to_py_values(series: Any) -> list[Any]:
    if is_pandas_series(series):
        return series.tolist()
    if hasattr(series, "to_list"):
        return series.to_list()
    if hasattr(series, "tolist"):
        return series.tolist()
    return list(series)


def _find_ref_and_len(*args: Any) -> tuple[Any, int]:
    for arg in args:
        if is_pandas_series(arg):
            return arg, len(arg)
    for arg in args:
        if arg is not None and is_sequence_like(arg):
            return arg, len(arg)
    raise ValueError("Expected at least one Series or sequence argument.")


def _name_to_batch_arg(val: Any, target_len: int) -> list[Any] | None:
    if val is None:
        return None
    if is_pandas_series(val) or is_sequence_like(val):
        vals = _series_to_py_values(val)
        if len(vals) != target_len:
            raise ValueError(
                f"All input sequences must have the same length, got {len(vals)} vs {target_len}."
            )
        return vals
    scalar = _scalar_name_to_opt_str(val)
    return [scalar] * target_len


def _geo_to_batch_arg(val: Any, target_len: int) -> list[Any] | None:
    if val is None:
        return None
    if is_pandas_series(val) or is_sequence_like(val):
        vals = _series_to_py_values(val)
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


def _apply_pd_threshold(
    df: Any,
    *,
    label_col: str,
    conf_col: str,
    threshold: float | None,
) -> Any:
    if threshold is not None and threshold > 0.0:
        mask = df[conf_col].notna() & (df[conf_col] < threshold)
        if mask.any():
            df[label_col] = df[label_col].where(~mask, "unknown")
    return df


def lookup_geo_pandas(
    zip: Any = None,
    county: Any = None,
    state: Any = None,
) -> Any:
    import pandas as pd

    ref, target_len = _find_ref_and_len(zip, county, state)
    index = ref.index if is_pandas_series(ref) else None

    z_vals = _geo_to_batch_arg(zip, target_len)
    c_vals = _geo_to_batch_arg(county, target_len)
    s_vals = _geo_to_batch_arg(state, target_len)
    cols = _rust.lookup_geo_batch_py(zip=z_vals, county=c_vals, state=s_vals)
    return pd.DataFrame(cols, index=index)


def predict_gender_pandas(
    first: Any = None,
    last: Any = None,
    *,
    full_name: Any = None,
    threshold: float | None = None,
) -> Any:
    import pandas as pd

    ref = full_name if full_name is not None else (first if first is not None else last)
    index = ref.index if isinstance(ref, pd.Series) else None

    if full_name is not None:
        cols = _rust.predict_gender_batch_py(full_name=_series_to_py_values(full_name))
    elif first is not None and last is not None:
        cols = _rust.predict_gender_batch_py(
            first=_series_to_py_values(first),
            last=_series_to_py_values(last),
        )
    elif first is not None:
        cols = _rust.predict_gender_batch_py(first=_series_to_py_values(first))
    else:
        raise ValueError("Provide `first` (with optional `last`) or `full_name`.")

    return _apply_pd_threshold(
        pd.DataFrame(cols, index=index),
        label_col="gender",
        conf_col="confidence",
        threshold=threshold,
    )


def predict_race_pandas(
    first: Any = None,
    last: Any = None,
    *,
    full_name: Any = None,
    threshold: float | None = None,
    zip: Any = None,
    county: Any = None,
    state: Any = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
) -> Any:
    import pandas as pd

    resolved_prior = resolve_prior(prior)
    resolved_smoothing = validate_smoothing(smoothing)
    use_geo = (
        any(
            x is not None
            for x in (zip, county, state, resolved_prior, resolved_smoothing)
        )
        or bool(include_geo_level)
    )

    ref, target_len = _find_ref_and_len(full_name, first, last, zip, county, state)
    index = ref.index if is_pandas_series(ref) else None

    z_vals = _geo_to_batch_arg(zip, target_len)
    c_vals = _geo_to_batch_arg(county, target_len)
    s_vals = _geo_to_batch_arg(state, target_len)

    if full_name is not None:
        fn_vals = _name_to_batch_arg(full_name, target_len)
        if use_geo:
            cols = _rust.predict_race_batch_py(
                full_name=fn_vals,
                zip=z_vals,
                county=c_vals,
                state=s_vals,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
            )
        else:
            cols = _rust.predict_race_batch_py(full_name=fn_vals)
    elif first is not None and last is not None:
        f_vals = _name_to_batch_arg(first, target_len)
        l_vals = _name_to_batch_arg(last, target_len)
        if use_geo:
            cols = _rust.predict_race_batch_py(
                first=f_vals,
                last=l_vals,
                zip=z_vals,
                county=c_vals,
                state=s_vals,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
            )
        else:
            cols = _rust.predict_race_batch_py(first=f_vals, last=l_vals)
    elif last is not None:
        l_vals = _name_to_batch_arg(last, target_len)
        if use_geo:
            cols = _rust.predict_race_batch_py(
                last=l_vals,
                zip=z_vals,
                county=c_vals,
                state=s_vals,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
            )
        else:
            cols = _rust.predict_race_batch_py(last=l_vals)
    elif first is not None:
        # Explicit first-only race inference: pair with empty last names.
        f_vals = _name_to_batch_arg(first, target_len)
        assert f_vals is not None
        empty_last = [None] * len(f_vals)
        if use_geo:
            cols = _rust.predict_race_batch_py(
                first=f_vals,
                last=empty_last,
                zip=z_vals,
                county=c_vals,
                state=s_vals,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
            )
        else:
            cols = _rust.predict_race_batch_py(first=f_vals, last=empty_last)
    elif any(x is not None for x in (zip, county, state)):
        cols = _rust.predict_race_batch_py(
            zip=z_vals,
            county=c_vals,
            state=s_vals,
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=bool(include_geo_level),
        )
    else:
        raise ValueError("Provide `last`, `(first, last)`, `full_name`, or geographic inputs.")

    return _apply_pd_threshold(
        pd.DataFrame(cols, index=index),
        label_col="race",
        conf_col="confidence",
        threshold=threshold,
    )


def predict_both_pandas(
    first: Any = None,
    last: Any = None,
    *,
    full_name: Any = None,
    gender_threshold: float | None = None,
    race_threshold: float | None = None,
    zip: Any = None,
    county: Any = None,
    state: Any = None,
    prior: Any = None,
    smoothing: float | None = None,
    include_geo_level: bool = False,
) -> Any:
    import pandas as pd

    resolved_prior = resolve_prior(prior)
    resolved_smoothing = validate_smoothing(smoothing)
    use_geo = (
        any(
            x is not None
            for x in (zip, county, state, resolved_prior, resolved_smoothing)
        )
        or bool(include_geo_level)
    )

    ref, target_len = _find_ref_and_len(full_name, first, last, zip, county, state)
    index = ref.index if is_pandas_series(ref) else None

    z_vals = _geo_to_batch_arg(zip, target_len)
    c_vals = _geo_to_batch_arg(county, target_len)
    s_vals = _geo_to_batch_arg(state, target_len)

    if full_name is not None:
        fn_vals = _name_to_batch_arg(full_name, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(
                full_name=fn_vals,
                zip=z_vals,
                county=c_vals,
                state=s_vals,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
            )
        else:
            cols = _rust.predict_both_batch_py(full_name=fn_vals)
    elif first is not None and last is not None:
        f_vals = _name_to_batch_arg(first, target_len)
        l_vals = _name_to_batch_arg(last, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(
                first=f_vals,
                last=l_vals,
                zip=z_vals,
                county=c_vals,
                state=s_vals,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
            )
        else:
            cols = _rust.predict_both_batch_py(first=f_vals, last=l_vals)
    elif first is not None:
        f_vals = _name_to_batch_arg(first, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(
                first=f_vals,
                zip=z_vals,
                county=c_vals,
                state=s_vals,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
            )
        else:
            cols = _rust.predict_both_batch_py(first=f_vals)
    elif last is not None:
        l_vals = _name_to_batch_arg(last, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(
                last=l_vals,
                zip=z_vals,
                county=c_vals,
                state=s_vals,
                prior=resolved_prior,
                smoothing=resolved_smoothing,
                include_geo_level=bool(include_geo_level),
            )
        else:
            cols = _rust.predict_both_batch_py(last=l_vals)
    elif any(x is not None for x in (zip, county, state)):
        cols = _rust.predict_both_batch_py(
            zip=z_vals,
            county=c_vals,
            state=s_vals,
            prior=resolved_prior,
            smoothing=resolved_smoothing,
            include_geo_level=bool(include_geo_level),
        )
    else:
        raise ValueError(
            "Provide `first`, `last`, `(first, last)`, `full_name`, or geographic inputs."
        )

    df = pd.DataFrame(cols, index=index)
    _apply_pd_threshold(
        df, label_col="gender", conf_col="gender_confidence", threshold=gender_threshold
    )
    _apply_pd_threshold(
        df, label_col="race", conf_col="race_confidence", threshold=race_threshold
    )
    return df


def normalize_pandas(series: Any) -> Any:
    import pandas as pd

    vals = [
        _rust.normalize_name_py(v) if isinstance(v, str) else None
        for v in series.tolist()
    ]
    return pd.Series(vals, index=series.index, name=series.name)


def split_full_name_pandas(series: Any) -> Any:
    import pandas as pd

    firsts, lasts = _rust.split_full_name_batch_py(series.tolist())
    return pd.DataFrame({"first": firsts, "last": lasts}, index=series.index)


def register_pandas_accessors() -> bool:
    """Register `.name2demo` Series & DataFrame accessors if `pandas` is installed."""
    global _REGISTERED
    if _REGISTERED:
        return True
    if "pandas" not in sys.modules and importlib.util.find_spec("pandas") is None:
        return False

    import pandas as pd

    from name2demo._io import resolve_geo_columns, resolve_name_columns

    def _resolve_pd_geo_input(df: pd.DataFrame, col_names: list[str], val: Any) -> Any:
        if val is None or isinstance(val, str):
            return df[val] if val is not None else None
        return val

    @pd.api.extensions.register_series_accessor("name2demo")
    class Name2DemoPandasSeriesAccessor:
        def __init__(self, pandas_obj: pd.Series) -> None:
            self._obj = pandas_obj

        def normalize(self) -> pd.Series:
            return normalize_pandas(self._obj)

        def split_full_name(self) -> pd.DataFrame:
            return split_full_name_pandas(self._obj)

        def lookup_geo(
            self,
            county: Any = None,
            state: Any = None,
        ) -> pd.DataFrame:
            return lookup_geo_pandas(zip=self._obj, county=county, state=state)

        def predict_gender(
            self,
            last: pd.Series | None = None,
            *,
            full_name: bool = False,
            threshold: float | None = None,
        ) -> pd.DataFrame:
            if full_name:
                if last is not None:
                    raise ValueError("Cannot pass `last` when `full_name=True`.")
                return predict_gender_pandas(full_name=self._obj, threshold=threshold)
            return predict_gender_pandas(first=self._obj, last=last, threshold=threshold)

        def predict_race(
            self,
            last: pd.Series | None = None,
            *,
            full_name: bool = False,
            threshold: float | None = None,
            zip: Any = None,
            county: Any = None,
            state: Any = None,
            prior: Any = None,
            smoothing: float | None = None,
            include_geo_level: bool = False,
        ) -> pd.DataFrame:
            if full_name:
                if last is not None:
                    raise ValueError("Cannot pass `last` when `full_name=True`.")
                return predict_race_pandas(
                    full_name=self._obj,
                    threshold=threshold,
                    zip=zip,
                    county=county,
                    state=state,
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                )
            if last is None:
                return predict_race_pandas(
                    last=self._obj,
                    threshold=threshold,
                    zip=zip,
                    county=county,
                    state=state,
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                )
            return predict_race_pandas(
                first=self._obj,
                last=last,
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
            last: pd.Series | None = None,
            *,
            gender_threshold: float | None = None,
            race_threshold: float | None = None,
            zip: Any = None,
            county: Any = None,
            state: Any = None,
            prior: Any = None,
            smoothing: float | None = None,
            include_geo_level: bool = False,
        ) -> pd.DataFrame:
            if last is None:
                return predict_both_pandas(
                    full_name=self._obj,
                    gender_threshold=gender_threshold,
                    race_threshold=race_threshold,
                    zip=zip,
                    county=county,
                    state=state,
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                )
            return predict_both_pandas(
                first=self._obj,
                last=last,
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
                zip=zip,
                county=county,
                state=state,
                prior=prior,
                smoothing=smoothing,
                include_geo_level=include_geo_level,
            )

    @pd.api.extensions.register_dataframe_accessor("name2demo")
    class Name2DemoPandasDataFrameAccessor:
        def __init__(self, pandas_obj: pd.DataFrame) -> None:
            self._obj = pandas_obj

        def lookup_geo(
            self,
            zip: str | int | float | None = None,
            county: str | int | float | None = None,
            state: str | int | float | None = None,
            *,
            prefix: str = "",
        ) -> pd.DataFrame:
            col_names = [str(c) for c in self._obj.columns]
            all_omitted = zip is None and county is None and state is None
            res_zip, res_county, res_state = resolve_geo_columns(
                col_names,
                zip=zip if isinstance(zip, str) else None,
                county=county if isinstance(county, str) else None,
                state=state if isinstance(state, str) else None,
                auto_geo=all_omitted,
            )
            z_in = _resolve_pd_geo_input(self._obj, col_names, res_zip if isinstance(zip, str) or zip is None else zip)
            c_in = _resolve_pd_geo_input(self._obj, col_names, res_county if isinstance(county, str) or county is None else county)
            s_in = _resolve_pd_geo_input(self._obj, col_names, res_state if isinstance(state, str) or state is None else state)
            if z_in is None and c_in is None and s_in is None:
                raise ValueError(
                    "Could not auto-detect geographic column(s) from your dataset.\n"
                    f"Available columns: {col_names}"
                )
            # Ensure at least one Series provides index when scalar literals were passed
            if not any(is_pandas_series(x) for x in (z_in, c_in, s_in)):
                n = len(self._obj)
                if z_in is not None:
                    z_in = pd.Series([_scalar_geo_to_opt_str(z_in)] * n, index=self._obj.index)
                elif c_in is not None:
                    c_in = pd.Series([_scalar_geo_to_opt_str(c_in)] * n, index=self._obj.index)
                else:
                    s_in = pd.Series([_scalar_geo_to_opt_str(s_in)] * n, index=self._obj.index)
            geo_df = lookup_geo_pandas(zip=z_in, county=c_in, state=s_in)
            df_out = self._obj.copy()
            for col in geo_df.columns:
                df_out[f"{prefix}{col}"] = geo_df[col]
            return df_out

        def predict_gender(
            self,
            first: str | None = None,
            last: str | None = None,
            *,
            full_name: str | None = None,
            prefix: str = "",
            threshold: float | None = None,
        ) -> pd.DataFrame:
            return self.predict(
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
            zip: str | int | float | None = None,
            county: str | int | float | None = None,
            state: str | int | float | None = None,
            auto_geo: bool = False,
            prefix: str = "",
            threshold: float | None = None,
            prior: Any = None,
            smoothing: float | None = None,
            include_geo_level: bool = False,
        ) -> pd.DataFrame:
            return self.predict(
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
            zip: str | int | float | None = None,
            county: str | int | float | None = None,
            state: str | int | float | None = None,
            auto_geo: bool = False,
            tasks: tuple[str, ...] = ("gender", "race"),
            prefix: str = "",
            gender_threshold: float | None = None,
            race_threshold: float | None = None,
            prior: Any = None,
            smoothing: float | None = None,
            include_geo_level: bool = False,
        ) -> pd.DataFrame:
            col_names = [str(c) for c in self._obj.columns]
            norm_tasks = tuple(t.lower() for t in tasks)
            want_g = "gender" in norm_tasks
            want_r = "race" in norm_tasks
            if not want_g and not want_r:
                raise ValueError(f"Unknown task(s): {tasks}. Choose from 'gender', 'race'.")
            bad = [t for t in norm_tasks if t not in {"gender", "race"}]
            if bad:
                raise ValueError(f"Unknown task(s): {bad}. Choose from 'gender', 'race'.")

            det_zip, det_county, det_state = resolve_geo_columns(
                col_names,
                zip=zip if isinstance(zip, str) else None,
                county=county if isinstance(county, str) else None,
                state=state if isinstance(state, str) else None,
                auto_geo=auto_geo,
            )
            z_arg = _resolve_pd_geo_input(
                self._obj, col_names, det_zip if isinstance(zip, str) or zip is None else zip
            )
            c_arg = _resolve_pd_geo_input(
                self._obj,
                col_names,
                det_county if isinstance(county, str) or county is None else county,
            )
            s_arg = _resolve_pd_geo_input(
                self._obj,
                col_names,
                det_state if isinstance(state, str) or state is None else state,
            )
            has_geo = any(x is not None for x in (z_arg, c_arg, s_arg))

            if (
                first is None
                and last is None
                and full_name is None
                and not want_g
                and want_r
                and has_geo
            ):
                try:
                    res_first, res_last, res_full = resolve_name_columns(
                        col_names,
                        first=first,
                        last=last,
                        full_name=full_name,
                        tasks=norm_tasks,
                    )
                except ValueError:
                    res_first, res_last, res_full = None, None, None
            else:
                res_first, res_last, res_full = resolve_name_columns(
                    col_names,
                    first=first,
                    last=last,
                    full_name=full_name,
                    tasks=norm_tasks,
                )

            df_out = self._obj.copy()

            if want_g and want_r:
                preds = predict_both_pandas(
                    first=self._obj[res_first] if res_first is not None else None,
                    last=self._obj[res_last] if res_last is not None else None,
                    full_name=self._obj[res_full] if res_full is not None else None,
                    gender_threshold=gender_threshold,
                    race_threshold=race_threshold,
                    zip=z_arg,
                    county=c_arg,
                    state=s_arg,
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                )
            elif want_g:
                preds = predict_gender_pandas(
                    first=self._obj[res_first] if res_first is not None else None,
                    last=self._obj[res_last] if res_last is not None else None,
                    full_name=self._obj[res_full] if res_full is not None else None,
                    threshold=gender_threshold,
                ).rename(columns={"confidence": "gender_confidence"})
            else:
                # If geo-only with scalar literals only, wrap one geo arg as Series for index/length
                if (
                    res_first is None
                    and res_last is None
                    and res_full is None
                    and not any(is_pandas_series(x) for x in (z_arg, c_arg, s_arg))
                ):
                    n = len(self._obj)
                    if z_arg is not None:
                        z_arg = pd.Series([_scalar_geo_to_opt_str(z_arg)] * n, index=self._obj.index)
                    elif c_arg is not None:
                        c_arg = pd.Series([_scalar_geo_to_opt_str(c_arg)] * n, index=self._obj.index)
                    elif s_arg is not None:
                        s_arg = pd.Series([_scalar_geo_to_opt_str(s_arg)] * n, index=self._obj.index)
                preds = predict_race_pandas(
                    first=self._obj[res_first] if res_first is not None else None,
                    last=self._obj[res_last] if res_last is not None else None,
                    full_name=self._obj[res_full] if res_full is not None else None,
                    threshold=race_threshold,
                    zip=z_arg,
                    county=c_arg,
                    state=s_arg,
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                ).rename(columns={"confidence": "race_confidence"})

            for col in preds.columns:
                df_out[f"{prefix}{col}"] = preds[col]
            return df_out

    _REGISTERED = True
    return True
