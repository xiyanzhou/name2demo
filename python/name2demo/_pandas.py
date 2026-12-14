"""Optional pandas integration backed by the Rust engine."""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from name2demo import _name2demo as _rust
from name2demo._polars import (
    _scalar_geo_to_opt_str,
    _scalar_name_to_opt_str,
    _uses_bifsg,
    is_sequence_like,
    resolve_party_priors,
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
    tract: Any = None,
    block_group: Any = None,
    block: Any = None,
    *,
    auto_fetch: bool = False,
) -> Any:
    import pandas as pd

    if auto_fetch and (block is not None or block_group is not None):
        from name2demo._fetch import ensure_geo_cache_for_inputs

        ensure_geo_cache_for_inputs(
            state=state,
            county=county,
            tract=tract,
            block_group=block_group,
            block=block,
        )

    ref, target_len = _find_ref_and_len(zip, county, state, tract, block_group, block)
    index = ref.index if is_pandas_series(ref) else None

    cols = _rust.lookup_geo_batch_py(
        zip=_geo_to_batch_arg(zip, target_len),
        county=_geo_to_batch_arg(county, target_len),
        state=_geo_to_batch_arg(state, target_len),
        tract=_geo_to_batch_arg(tract, target_len),
        block_group=_geo_to_batch_arg(block_group, target_len),
        block=_geo_to_batch_arg(block, target_len),
    )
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


def _prepare_pd_bifsg_kwargs(
    *,
    target_len: int,
    zip: Any,
    county: Any,
    state: Any,
    tract: Any,
    block_group: Any,
    block: Any,
    age: Any,
    sex: Any,
    party: Any,
    resolved_prior: Any,
    resolved_smoothing: Any,
    include_geo_level: bool,
    resolved_party_priors: Any,
    auto_fetch: bool,
) -> dict[str, Any]:
    if auto_fetch and (block is not None or block_group is not None):
        from name2demo._fetch import ensure_geo_cache_for_inputs

        ensure_geo_cache_for_inputs(
            state=state,
            county=county,
            tract=tract,
            block_group=block_group,
            block=block,
        )
    return {
        "zip": _geo_to_batch_arg(zip, target_len),
        "county": _geo_to_batch_arg(county, target_len),
        "state": _geo_to_batch_arg(state, target_len),
        "tract": _geo_to_batch_arg(tract, target_len),
        "block_group": _geo_to_batch_arg(block_group, target_len),
        "block": _geo_to_batch_arg(block, target_len),
        "age": _geo_to_batch_arg(age, target_len),
        "sex": _geo_to_batch_arg(sex, target_len),
        "party": _geo_to_batch_arg(party, target_len),
        "prior": resolved_prior,
        "smoothing": resolved_smoothing,
        "include_geo_level": bool(include_geo_level),
        "party_priors": resolved_party_priors,
    }


def predict_race_pandas(
    first: Any = None,
    last: Any = None,
    *,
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
    import pandas as pd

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

    ref, target_len = _find_ref_and_len(
        full_name,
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
    index = ref.index if is_pandas_series(ref) else None
    bifsg_kw = _prepare_pd_bifsg_kwargs(
        target_len=target_len,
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
        include_geo_level=include_geo_level,
        resolved_party_priors=resolved_party_priors,
        auto_fetch=auto_fetch,
    )

    if full_name is not None:
        fn_vals = _name_to_batch_arg(full_name, target_len)
        if use_geo:
            cols = _rust.predict_race_batch_py(full_name=fn_vals, **bifsg_kw)
        else:
            cols = _rust.predict_race_batch_py(full_name=fn_vals)
    elif first is not None and last is not None:
        f_vals = _name_to_batch_arg(first, target_len)
        l_vals = _name_to_batch_arg(last, target_len)
        if use_geo:
            cols = _rust.predict_race_batch_py(first=f_vals, last=l_vals, **bifsg_kw)
        else:
            cols = _rust.predict_race_batch_py(first=f_vals, last=l_vals)
    elif last is not None:
        l_vals = _name_to_batch_arg(last, target_len)
        if use_geo:
            cols = _rust.predict_race_batch_py(last=l_vals, **bifsg_kw)
        else:
            cols = _rust.predict_race_batch_py(last=l_vals)
    elif first is not None:
        # Explicit first-only race inference: pair with empty last names.
        f_vals = _name_to_batch_arg(first, target_len)
        assert f_vals is not None
        empty_last = [None] * len(f_vals)
        if use_geo:
            cols = _rust.predict_race_batch_py(first=f_vals, last=empty_last, **bifsg_kw)
        else:
            cols = _rust.predict_race_batch_py(first=f_vals, last=empty_last)
    elif any(
        x is not None
        for x in (zip, county, state, tract, block_group, block, age, sex, party)
    ):
        cols = _rust.predict_race_batch_py(**bifsg_kw)
    else:
        raise ValueError(
            "Provide `last`, `(first, last)`, `full_name`, geographic inputs, or covariates."
        )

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
    import pandas as pd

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

    ref, target_len = _find_ref_and_len(
        full_name,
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
    index = ref.index if is_pandas_series(ref) else None
    bifsg_kw = _prepare_pd_bifsg_kwargs(
        target_len=target_len,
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
        include_geo_level=include_geo_level,
        resolved_party_priors=resolved_party_priors,
        auto_fetch=auto_fetch,
    )

    if full_name is not None:
        fn_vals = _name_to_batch_arg(full_name, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(full_name=fn_vals, **bifsg_kw)
        else:
            cols = _rust.predict_both_batch_py(full_name=fn_vals)
    elif first is not None and last is not None:
        f_vals = _name_to_batch_arg(first, target_len)
        l_vals = _name_to_batch_arg(last, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(first=f_vals, last=l_vals, **bifsg_kw)
        else:
            cols = _rust.predict_both_batch_py(first=f_vals, last=l_vals)
    elif first is not None:
        f_vals = _name_to_batch_arg(first, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(first=f_vals, **bifsg_kw)
        else:
            cols = _rust.predict_both_batch_py(first=f_vals)
    elif last is not None:
        l_vals = _name_to_batch_arg(last, target_len)
        if use_geo:
            cols = _rust.predict_both_batch_py(last=l_vals, **bifsg_kw)
        else:
            cols = _rust.predict_both_batch_py(last=l_vals)
    elif any(
        x is not None
        for x in (zip, county, state, tract, block_group, block, age, sex, party)
    ):
        cols = _rust.predict_both_batch_py(**bifsg_kw)
    else:
        raise ValueError(
            "Provide `first`, `last`, `(first, last)`, `full_name`, geographic inputs, or covariates."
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

    from name2demo._io import resolve_covariate_columns, resolve_geo_columns, resolve_name_columns

    def _resolve_pd_col_or_val(df: pd.DataFrame, resolved_col: str | None, orig_val: Any) -> Any:
        if isinstance(orig_val, str) or orig_val is None:
            return df[resolved_col] if resolved_col is not None else None
        return orig_val

    def _broadcast_first_scalar_for_df(df: pd.DataFrame, args: dict[str, Any]) -> None:
        if any(is_pandas_series(v) for v in args.values()):
            return
        n = len(df)
        for key, val in args.items():
            if val is not None:
                args[key] = pd.Series([_scalar_geo_to_opt_str(val)] * n, index=df.index)
                return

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
            tract: Any = None,
            block_group: Any = None,
            block: Any = None,
            *,
            auto_fetch: bool = False,
        ) -> pd.DataFrame:
            return lookup_geo_pandas(
                zip=self._obj,
                county=county,
                state=state,
                tract=tract,
                block_group=block_group,
                block=block,
                auto_fetch=auto_fetch,
            )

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
        ) -> pd.DataFrame:
            kw = {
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
                "prior": prior,
                "smoothing": smoothing,
                "include_geo_level": include_geo_level,
                "party_priors": party_priors,
                "auto_fetch": auto_fetch,
            }
            if full_name:
                if last is not None:
                    raise ValueError("Cannot pass `last` when `full_name=True`.")
                return predict_race_pandas(full_name=self._obj, **kw)
            if last is None:
                return predict_race_pandas(last=self._obj, **kw)
            return predict_race_pandas(first=self._obj, last=last, **kw)

        def predict(
            self,
            last: pd.Series | None = None,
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
        ) -> pd.DataFrame:
            kw = {
                "gender_threshold": gender_threshold,
                "race_threshold": race_threshold,
                "zip": zip,
                "county": county,
                "state": state,
                "tract": tract,
                "block_group": block_group,
                "block": block,
                "age": age,
                "sex": sex,
                "party": party,
                "prior": prior,
                "smoothing": smoothing,
                "include_geo_level": include_geo_level,
                "party_priors": party_priors,
                "auto_fetch": auto_fetch,
            }
            if last is None:
                return predict_both_pandas(full_name=self._obj, **kw)
            return predict_both_pandas(first=self._obj, last=last, **kw)

    @pd.api.extensions.register_dataframe_accessor("name2demo")
    class Name2DemoPandasDataFrameAccessor:
        def __init__(self, pandas_obj: pd.DataFrame) -> None:
            self._obj = pandas_obj

        def lookup_geo(
            self,
            zip: str | int | float | None = None,
            county: str | int | float | None = None,
            state: str | int | float | None = None,
            tract: str | int | float | None = None,
            block_group: str | int | float | None = None,
            block: str | int | float | None = None,
            *,
            prefix: str = "",
            auto_fetch: bool = False,
        ) -> pd.DataFrame:
            col_names = [str(c) for c in self._obj.columns]
            all_omitted = all(
                x is None for x in (zip, county, state, tract, block_group, block)
            )
            det_zip, det_county, det_state, det_tract, det_bg, det_block = resolve_geo_columns(
                col_names,
                zip=zip if isinstance(zip, str) else None,
                county=county if isinstance(county, str) else None,
                state=state if isinstance(state, str) else None,
                tract=tract if isinstance(tract, str) else None,
                block_group=block_group if isinstance(block_group, str) else None,
                block=block if isinstance(block, str) else None,
                auto_geo=all_omitted,
            )
            geo_args = {
                "zip": _resolve_pd_col_or_val(self._obj, det_zip, zip),
                "county": _resolve_pd_col_or_val(self._obj, det_county, county),
                "state": _resolve_pd_col_or_val(self._obj, det_state, state),
                "tract": _resolve_pd_col_or_val(self._obj, det_tract, tract),
                "block_group": _resolve_pd_col_or_val(self._obj, det_bg, block_group),
                "block": _resolve_pd_col_or_val(self._obj, det_block, block),
            }
            if all(v is None for v in geo_args.values()):
                raise ValueError(
                    "Could not auto-detect geographic column(s) from your dataset.\n"
                    f"Available columns: {col_names}"
                )
            _broadcast_first_scalar_for_df(self._obj, geo_args)
            geo_df = lookup_geo_pandas(**geo_args, auto_fetch=auto_fetch)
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
            tract: str | int | float | None = None,
            block_group: str | int | float | None = None,
            block: str | int | float | None = None,
            age: str | int | float | None = None,
            sex: str | int | float | None = None,
            party: str | int | float | None = None,
            auto_geo: bool = False,
            prefix: str = "",
            threshold: float | None = None,
            prior: Any = None,
            smoothing: float | None = None,
            include_geo_level: bool = False,
            party_priors: Any = None,
            auto_fetch: bool = False,
        ) -> pd.DataFrame:
            return self.predict(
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
            zip: str | int | float | None = None,
            county: str | int | float | None = None,
            state: str | int | float | None = None,
            tract: str | int | float | None = None,
            block_group: str | int | float | None = None,
            block: str | int | float | None = None,
            age: str | int | float | None = None,
            sex: str | int | float | None = None,
            party: str | int | float | None = None,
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

            det_zip, det_county, det_state, det_tract, det_bg, det_block = resolve_geo_columns(
                col_names,
                zip=zip if isinstance(zip, str) else None,
                county=county if isinstance(county, str) else None,
                state=state if isinstance(state, str) else None,
                tract=tract if isinstance(tract, str) else None,
                block_group=block_group if isinstance(block_group, str) else None,
                block=block if isinstance(block, str) else None,
                auto_geo=auto_geo,
            )
            det_age, det_sex, det_party = resolve_covariate_columns(
                col_names,
                age=age if isinstance(age, str) else None,
                sex=sex if isinstance(sex, str) else None,
                party=party if isinstance(party, str) else None,
            )
            geo_cov_args = {
                "zip": _resolve_pd_col_or_val(self._obj, det_zip, zip),
                "county": _resolve_pd_col_or_val(self._obj, det_county, county),
                "state": _resolve_pd_col_or_val(self._obj, det_state, state),
                "tract": _resolve_pd_col_or_val(self._obj, det_tract, tract),
                "block_group": _resolve_pd_col_or_val(self._obj, det_bg, block_group),
                "block": _resolve_pd_col_or_val(self._obj, det_block, block),
                "age": _resolve_pd_col_or_val(self._obj, det_age, age),
                "sex": _resolve_pd_col_or_val(self._obj, det_sex, sex),
                "party": _resolve_pd_col_or_val(self._obj, det_party, party),
            }
            has_geo_or_cov = any(v is not None for v in geo_cov_args.values())

            if (
                first is None
                and last is None
                and full_name is None
                and not want_g
                and want_r
                and has_geo_or_cov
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
                    **geo_cov_args,
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                    party_priors=party_priors,
                    auto_fetch=auto_fetch,
                )
            elif want_g:
                preds = predict_gender_pandas(
                    first=self._obj[res_first] if res_first is not None else None,
                    last=self._obj[res_last] if res_last is not None else None,
                    full_name=self._obj[res_full] if res_full is not None else None,
                    threshold=gender_threshold,
                ).rename(columns={"confidence": "gender_confidence"})
            else:
                if res_first is None and res_last is None and res_full is None:
                    _broadcast_first_scalar_for_df(self._obj, geo_cov_args)
                preds = predict_race_pandas(
                    first=self._obj[res_first] if res_first is not None else None,
                    last=self._obj[res_last] if res_last is not None else None,
                    full_name=self._obj[res_full] if res_full is not None else None,
                    threshold=race_threshold,
                    **geo_cov_args,
                    prior=prior,
                    smoothing=smoothing,
                    include_geo_level=include_geo_level,
                    party_priors=party_priors,
                    auto_fetch=auto_fetch,
                ).rename(columns={"confidence": "race_confidence"})

            for col in preds.columns:
                df_out[f"{prefix}{col}"] = preds[col]
            return df_out

    _REGISTERED = True
    return True
