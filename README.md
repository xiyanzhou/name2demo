<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/name2demo/main/docs/assets/name2demo-banner.png" alt="name2demo: Demographic inference from personal names" width="960"></p>

<p align="center">
  <a href="https://pypi.org/project/name2demo/"><img src="https://img.shields.io/pypi/v/name2demo.svg" alt="PyPI"></a>
  <a href="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml"><img src="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/xiyanzhou/name2demo/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

`name2demo` estimates gender and US race/ethnicity probabilities from personal names, US geography, and optional demographic covariates. It runs locally in Python without PyTorch, TensorFlow, or a Census API key.

## Installation

`name2demo` requires Python 3.11 or newer:

```bash
pip install name2demo
```

Optional extras add pandas, Stata (`.dta`), and Excel (`.xlsx`) support:

```bash
pip install "name2demo[pandas]"
pip install "name2demo[all]"
```

## Usage

### Command line

Score a single name, add geography or covariates, download Census block data, or process tabular files directly:

```bash
name2demo "Dr. María Elena De La Cruz Jr."
name2demo --first Andrea --last Rossi
name2demo "Maria Garcia" --zip 02138 --include-geo-level
name2demo --first Maria --last Garcia --tract 37063000101 --age 30 --sex F --party DEM
name2demo --fetch-geo DC

name2demo respondents.csv -o respondents_scored.csv
name2demo voters.csv --auto-geo --include-geo-level -o voters_scored.csv
name2demo authors.tsv --full-name author_name -o authors_scored.csv
name2demo panel.parquet --first fname --last lname --gender-threshold 0.7 -o panel_scored.parquet
```

### Files

`predict_file` reads `.csv`, `.tsv`, `.parquet`, `.ndjson`, `.xlsx`, and `.dta` files and detects common name columns (`first_name`, `last_name`, `full_name`, and variants) automatically. Pass `auto_geo=True` or specific geographic column names to add location priors, and pass `age`, `sex`, or `party` explicitly when needed:

```python
import name2demo

df = name2demo.predict_file("survey.csv", output="survey_scored.csv")
geo_df = name2demo.predict_file("voters.csv", auto_geo=True, include_geo_level=True)
cov_df = name2demo.predict_file("voters.csv", auto_geo=True, age="age", sex="sex")
pdf = name2demo.predict_file("panel.parquet", first="fname", last="lname", return_pandas=True)
```

### Polars

Expressions work on both `DataFrame` and `LazyFrame`:

```python
import polars as pl
import name2demo

df = pl.DataFrame({
    "first": ["María", "Wei", "DeAndre", "Andrea"],
    "last": ["De La Cruz", "Chen", "Washington", "Rossi"],
    "zip": ["10027", "90210", "27601", "02138"],
})

out = df.lazy().with_columns(
    demo=name2demo.predict(pl.col("first"), pl.col("last"), zip=pl.col("zip"))
).unnest("demo").collect()

out = df.with_columns(
    g=pl.col("first").name2demo.predict_gender(pl.col("last"), threshold=0.7),
    r=pl.col("first").name2demo.predict_race("last", zip="zip", include_geo_level=True),
)

# Append flat prediction columns directly to a DataFrame
out = df.name2demo.predict(first="first", last="last", auto_geo=True)
```

### pandas

With `name2demo[pandas]` installed, module functions and `.name2demo` accessors preserve the input index:

```python
import pandas as pd
import name2demo

df = pd.DataFrame({
    "first_name": ["Ada", "José", "Wei"],
    "last_name": ["Lovelace", "Nuñez", "Chen"],
    "zip_code": [2138, 27601, 90210],
})

g_df = name2demo.predict_gender(df["first_name"])
r_df = name2demo.predict_race(df["first_name"], df["last_name"], zip=df["zip_code"])

# Auto-detect name and geographic columns
scored = df.name2demo.predict(auto_geo=True, include_geo_level=True)
```

### Single names, lists, and geography

`predict_gender`, `predict_race`, and `predict` accept strings, lists, and optional geography (`block`, `block_group`, `tract`, `zip`, `county`, `state`). State, county, ZIP/ZCTA, and Census tract lookups work offline, and finer locations fall back to coarser ones when a code is missing. Pass `include_geo_level=True` to include the matched level in the output, or pass `prior` and `smoothing` to override the baseline race distribution. `lookup_geo` returns the geographic distribution on its own.

```python
import name2demo

name2demo.predict_gender("Ada")
name2demo.predict_race("María", "García")
name2demo.predict_race(["Ada", "Wei"], ["Lovelace", "Chen"])
name2demo.predict_race("María", "García", zip="02138", include_geo_level=True)
name2demo.predict("Smith, John A., Jr.", county="37063", state="NC")
name2demo.lookup_geo(tract="37063000101")
name2demo.split_full_name("Dr. María Elena De La Cruz Jr.")
```

### Census block and block group data

For 12-digit Census Block Group or 15-digit Block lookups, download state data with `fetch_geo` without a Census API key, or pass `auto_fetch=True` (CLI `--fetch-geo`) to download missing states during inference. Downloads go to `~/.cache/name2demo/geo` by default (override with `NAME2DEMO_GEO_CACHE` or `cache_dir`), and `geo_cache_info` lists cached states.

To use your own local counts or priors, pass a Polars DataFrame, pandas DataFrame, or dict to `register_geo_table` with a `geoid` column and either `white`, `black`, `hispanic`, `api`, `other` counts or `prob_white`, `prob_black`, `prob_hispanic`, `prob_api`, `prob_other` columns.

```python
import polars as pl
import name2demo

name2demo.fetch_geo("DC")
name2demo.geo_cache_info()

name2demo.predict_race(
    "Maria",
    "Garcia",
    block="110010001011000",
    auto_fetch=True,
    include_geo_level=True,
)

custom = pl.DataFrame({
    "geoid": ["110010001011"],
    "white": [400],
    "black": [100],
    "hispanic": [80],
    "api": [60],
    "other": [20],
})
name2demo.register_geo_table("DC", custom)
```

### Covariates

Pass `age`, `sex`, and `party` explicitly when your data include those fields (`auto_geo=True` detects geographic columns only). Use `party_priors` (or `--party-priors` JSON on the CLI) to supply custom party weights for `[white, black, hispanic, api, other]` or a race-keyed dict.

> [!WARNING]
> Do not pass `party` when analyzing partisan registration, voting, political donations, or other party-linked outcomes.

```python
import name2demo

name2demo.predict_race(
    "Maria",
    "Garcia",
    tract="37063000101",
    age=30,
    sex="F",
    party="DEM",
)

name2demo.predict_race(
    "Maria",
    "Garcia",
    party="DEM",
    party_priors={"dem": [0.4, 0.7, 0.5, 0.5, 0.4]},
)
```

```bash
name2demo voters.csv --auto-geo --age age --sex sex --party party \
  --party-priors '{"dem":[0.4,0.7,0.5,0.5,0.4]}' -o voters_cov.csv
```

### Fair-lending and group summary helpers

Four helpers summarize scored Polars or pandas DataFrames:

- `estimate_group_shares`: weighted group shares, confidence intervals, and hard-classification shares.
- `estimate_disparity`: group outcome means and Adverse Impact Ratios relative to a reference group.
- `proxy_diagnostics`: coverage, confidence, entropy, and matched geographic level counts.
- `calibration_summary`: accuracy, macro F1, log-loss, Brier score, and group share errors against a ground-truth column.

```python
import polars as pl
import name2demo

df = pl.DataFrame({
    "first": ["María", "Wei", "DeAndre", "Andrea"],
    "last": ["De La Cruz", "Chen", "Washington", "Rossi"],
    "zip": ["10027", "90210", "27601", "02138"],
    "approved": [1, 1, 0, 1],
    "race_true": ["hispanic", "api", "black", "white"],
})

scored = df.name2demo.predict(auto_geo=True, include_geo_level=True)

shares = name2demo.estimate_group_shares(scored, task="race")
disp = name2demo.estimate_disparity(scored, outcome="approved", reference="white")
diag = name2demo.proxy_diagnostics(scored, task="race")
cal = name2demo.calibration_summary(scored, true_col="race_true", task="race")
```

## Responsible use

Use `name2demo` for aggregate population research and equity audits when self-reported demographic data are unavailable. Do not treat predictions as verified individual identity or use them for decisions about individuals in hiring, credit, housing, healthcare, or policing. For regressions and group summaries, use the probability columns (`prob_female`, `prob_white`, `prob_black`, `prob_hispanic`, `prob_api`, `prob_other`) and avoid hard argmax labels.

## Citation and license

If you use `name2demo` in academic work, please cite:

```bibtex
@software{zhou2026name2demo,
  author  = {Zhou, Xiyan},
  title   = {name2demo: Demographic Inference from Personal Names},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/xiyanzhou/name2demo}
}
```

Licensed under MIT; see [LICENSE](https://github.com/xiyanzhou/name2demo/blob/main/LICENSE).
