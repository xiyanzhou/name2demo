"""Optional first-class Pandas integration backed directly by the Rust engine."""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from name2demo import _name2demo as _rust

_REGISTERED = False


def is_pandas_series(obj: Any) -> bool:
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(obj, pd.Series)


def is_pandas_dataframe(obj: Any) -> bool:
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(obj, pd.DataFrame)


def _series_to_py_values(series: Any) -> list[Any]:
    return series.tolist()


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
) -> Any:
    import pandas as pd

    ref = full_name if full_name is not None else (first if first is not None else last)
    index = ref.index if isinstance(ref, pd.Series) else None

    if full_name is not None:
        cols = _rust.predict_race_batch_py(full_name=_series_to_py_values(full_name))
    elif first is not None and last is not None:
        cols = _rust.predict_race_batch_py(
            first=_series_to_py_values(first),
            last=_series_to_py_values(last),
        )
    elif last is not None:
        cols = _rust.predict_race_batch_py(last=_series_to_py_values(last))
    elif first is not None:
        # Explicit first-only race inference: pair with empty last names.
        vals = _series_to_py_values(first)
        cols = _rust.predict_race_batch_py(first=vals, last=[None] * len(vals))
    else:
        raise ValueError("Provide `last`, `(first, last)`, or `full_name`.")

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
) -> Any:
    import pandas as pd

    ref = full_name if full_name is not None else (first if first is not None else last)
    index = ref.index if isinstance(ref, pd.Series) else None

    if full_name is not None:
        cols = _rust.predict_both_batch_py(full_name=_series_to_py_values(full_name))
    elif first is not None and last is not None:
        cols = _rust.predict_both_batch_py(
            first=_series_to_py_values(first),
            last=_series_to_py_values(last),
        )
    elif first is not None:
        cols = _rust.predict_both_batch_py(first=_series_to_py_values(first))
    elif last is not None:
        cols = _rust.predict_both_batch_py(last=_series_to_py_values(last))
    else:
        raise ValueError("Provide `first`, `last`, `(first, last)`, or `full_name`.")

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

    from name2demo._io import resolve_name_columns

    @pd.api.extensions.register_series_accessor("name2demo")
    class Name2DemoPandasSeriesAccessor:
        def __init__(self, pandas_obj: pd.Series) -> None:
            self._obj = pandas_obj

        def normalize(self) -> pd.Series:
            return normalize_pandas(self._obj)

        def split_full_name(self) -> pd.DataFrame:
            return split_full_name_pandas(self._obj)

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
        ) -> pd.DataFrame:
            if full_name:
                if last is not None:
                    raise ValueError("Cannot pass `last` when `full_name=True`.")
                return predict_race_pandas(full_name=self._obj, threshold=threshold)
            if last is None:
                return predict_race_pandas(last=self._obj, threshold=threshold)
            return predict_race_pandas(first=self._obj, last=last, threshold=threshold)

        def predict(
            self,
            last: pd.Series | None = None,
            *,
            gender_threshold: float | None = None,
            race_threshold: float | None = None,
        ) -> pd.DataFrame:
            if last is None:
                return predict_both_pandas(
                    full_name=self._obj,
                    gender_threshold=gender_threshold,
                    race_threshold=race_threshold,
                )
            return predict_both_pandas(
                first=self._obj,
                last=last,
                gender_threshold=gender_threshold,
                race_threshold=race_threshold,
            )

    @pd.api.extensions.register_dataframe_accessor("name2demo")
    class Name2DemoPandasDataFrameAccessor:
        def __init__(self, pandas_obj: pd.DataFrame) -> None:
            self._obj = pandas_obj

        def predict_gender(
            self,
            first: str | None = None,
            last: str | None = None,
            *,
            full_name: str | None = None,
            prefix: str = "",
        ) -> pd.DataFrame:
            return self.predict(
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
        ) -> pd.DataFrame:
            return self.predict(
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
        ) -> pd.DataFrame:
            norm_tasks = tuple(t.lower() for t in tasks)
            res_first, res_last, res_full = resolve_name_columns(
                [str(c) for c in self._obj.columns],
                first=first,
                last=last,
                full_name=full_name,
                tasks=norm_tasks,
            )
            df_out = self._obj.copy()
            want_g = "gender" in norm_tasks
            want_r = "race" in norm_tasks

            if want_g and want_r:
                preds = predict_both_pandas(
                    first=self._obj[res_first] if res_first is not None else None,
                    last=self._obj[res_last] if res_last is not None else None,
                    full_name=self._obj[res_full] if res_full is not None else None,
                )
            elif want_g:
                preds = predict_gender_pandas(
                    first=self._obj[res_first] if res_first is not None else None,
                    last=self._obj[res_last] if res_last is not None else None,
                    full_name=self._obj[res_full] if res_full is not None else None,
                ).rename(columns={"confidence": "gender_confidence"})
            elif want_r:
                preds = predict_race_pandas(
                    first=self._obj[res_first] if res_first is not None else None,
                    last=self._obj[res_last] if res_last is not None else None,
                    full_name=self._obj[res_full] if res_full is not None else None,
                ).rename(columns={"confidence": "race_confidence"})
            else:
                raise ValueError(f"Unknown task(s): {tasks}. Choose from 'gender', 'race'.")

            for col in preds.columns:
                df_out[f"{prefix}{col}"] = preds[col]
            return df_out

    _REGISTERED = True
    return True
