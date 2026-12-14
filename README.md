<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/name2demo/main/docs/assets/name2demo-banner.png" alt="name2demo: Demographic inference from personal names" width="960"></p>

<p align="center">
  <a href="https://pypi.org/project/name2demo/"><img src="https://img.shields.io/pypi/v/name2demo.svg" alt="PyPI"></a>
  <a href="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml"><img src="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/xiyanzhou/name2demo/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

`name2demo` is a Python package for estimating gender and US Census/OMB race/ethnicity probabilities from personal names and US geography. It bundles a 7.05 MB ONNX Transformer (`name2demo-v1`, 3.63M parameters) and a 576 KB 2020 US Census DHC Table P11 geographic lookup table (`assets/geo_census2020.bin`) executed in Rust (`tract-onnx` and Rayon). It runs offline with no PyTorch, TensorFlow, C++ ONNX Runtime, Census API key, or network downloads. Pass a Polars or pandas DataFrame, a file path (`.csv`, `.tsv`, `.parquet`, `.ndjson`, `.xlsx`, `.dta`), a single string, or run the `name2demo` CLI.

## Installation

`name2demo` requires Python 3.11 or newer:

```bash
pip install name2demo
```

Optional extras add pandas, Stata `.dta`, and Excel `.xlsx` support:

```bash
# pandas integration and Stata (.dta) files
pip install "name2demo[pandas]"

# pandas, Stata (.dta), and Excel (.xlsx) files
pip install "name2demo[all]"
```

## Quickstart

### Command line

Look up a single name or score a CSV, TSV, Parquet, Excel, or Stata file directly:

```bash
name2demo "Dr. María Elena De La Cruz Jr."
name2demo --first Andrea --last Rossi
name2demo "Maria Garcia" --zip 02138 --include-geo-level
name2demo --first Jordan --last Taylor --county 37063 --state NC

name2demo respondents.csv -o respondents_scored.csv
name2demo voters.csv --auto-geo --include-geo-level -o voters_scored.csv
name2demo authors.xlsx --full-name author_name -o authors_scored.csv
name2demo panel.dta --first fname --last lname --gender-threshold 0.7 -o panel_scored.dta
```

### Files

`predict_file` detects the file format and common name columns (`first_name`/`fname`, `last_name`/`lname`, `full_name`/`name`) automatically. Pass `zip`, `county`, `state`, or `auto_geo=True` for Neural-BIFSG / BISG inference:

```python
import name2demo

df = name2demo.predict_file("survey.csv", output="survey_scored.csv")
bifsg = name2demo.predict_file("voters.csv", auto_geo=True, include_geo_level=True)
pdf = name2demo.predict_file("panel.dta", first="fname", last="lname", return_pandas=True)
```

### Polars

Expressions work on both `DataFrame` and `LazyFrame`. Joint prediction returns gender and race probabilities in one forward pass:

```python
import polars as pl
import name2demo

df = pl.DataFrame({
    "first": ["María", "Wei", "DeAndre", "Andrea"],
    "last":  ["De La Cruz", "Chen", "Washington", "Rossi"],
    "zip":   ["10027", "90210", "27601", "02138"],
})

out = df.lazy().with_columns(
    demo=name2demo.predict(pl.col("first"), pl.col("last"), zip=pl.col("zip"))
).unnest("demo").collect()

# Expr namespace accessors support (first, last), last-only, first-only, and full_name
out = df.with_columns(
    g=pl.col("first").name2demo.predict_gender(pl.col("last"), threshold=0.7),
    r=pl.col("first").name2demo.predict_race("last", zip="zip", include_geo_level=True),
)

# Append flat output columns directly to a DataFrame (auto_geo detects zip/county/state)
out = df.name2demo.predict(first="first", last="last", auto_geo=True)
```

### Pandas

When installed with `pip install "name2demo[pandas]"`, functional helpers and `.name2demo` accessors run through the Rust batch engine and preserve the input index:

```python
import pandas as pd
import name2demo

df = pd.DataFrame({
    "first_name": ["Ada", "José", "Wei"],
    "last_name":  ["Lovelace", "Nuñez", "Chen"],
    "zip_code":   [2138, 27601, 90210],
})

g_df = name2demo.predict_gender(df["first_name"])
r_df = name2demo.predict_race(df["first_name"], df["last_name"], zip=df["zip_code"])

# Auto-detects name and geographic columns when auto_geo=True
scored = df.name2demo.predict(auto_geo=True, include_geo_level=True)
```

### Single names, geography, and lists

```python
import name2demo

name2demo.predict_gender("Ada")
name2demo.predict_race("María", "García")
name2demo.predict_race("María", "García", zip="02138", include_geo_level=True)
name2demo.predict("Smith, John A., Jr.", county="37063", state="NC")
name2demo.lookup_geo(zip="02138")
name2demo.geo_info()  # {'states': 52, 'counties': 3221, 'zctas': 33615, ...}
name2demo.split_full_name("Dr. María Elena De La Cruz Jr.")  # ("maria", "de la cruz")
```

## Geographic priors (Neural-BIFSG and Neural-BISG)

`assets/geo_census2020.bin` stores voting-age (18+) race and ethnicity counts from the 2020 US Census Demographic and Housing Characteristics (DHC) Summary File, Table P11 (identical on 18+ totals to PL 94-171 P4). It covers 52 states/DC/PR, 3,221 counties, and 33,615 inhabited 5-digit ZCTAs with no Census API key or runtime download.

`lookup_geo(zip=..., county=..., state=...)` resolves each row in `zip -> county -> state -> none` order. The Rust parser accepts zero-padded strings, unpadded integers (`2138`), float-encoded strings (`"2138.0"`), ZIP+4 codes (`"02138-1234"`), 5-digit county FIPS (`"37063"`), Census GEOIDs, 3-digit intra-state county FIPS paired with a state (`county="063", state="NC"`), USPS state abbreviations, and full state names.

Passing `zip`, `county`, or `state` to `predict_race`, `predict`, or `predict_file` multiplies the `name2demo-v1` name likelihood ratio by the smoothed geographic prior:

- `(first, last)` with geography runs Neural-BIFSG.
- `last` with geography runs Neural-BISG.
- Geography without names returns geo-only probabilities (`predict_race(zip="02138")` or `predict_race(county=pl.col("county"))`).
- Omitting all geographic options preserves the exact `name2demo-v1` probabilities and output columns.
- `smoothing` (default `0.5`) shrinks small or zero-count cells toward the 2020 US 18+ prior (`PI_US_18PLUS`). `prior` accepts `"us_18plus"`, `"us_all"`, a 5-element sequence, or a dict for `[white, black, hispanic, api, other]`. `include_geo_level=True` adds a `geo_level` column (`"zip"`, `"county"`, `"state"`, or `"none"`).

## Fair-lending and wru audit helpers

`name2demo` exports four Polars-backed helpers (also in `name2demo.audit`) for CFPB fair-lending and `wru`-style proxy analysis on Polars `DataFrame`/`LazyFrame` or pandas `DataFrame` objects:

- `estimate_group_shares(data, ...)`: computes CFPB probability-weighted group shares (`sum(w * p) / sum(w)`), analytic standard errors, Wald confidence intervals, hard `argmax_share`, and confidence-thresholded shares (default `0.80`).
- `estimate_disparity(data, outcome, ...)`: computes group outcome means `sum(w * p * y) / sum(w * p)`, influence-function sandwich standard errors accounting for covariance with the `reference` group, Wald difference tests, and Adverse Impact Ratios (`air`, log-ratio confidence intervals, and `below_four_fifths` when `air < 0.80`).
- `proxy_diagnostics(data, ...)`: summarizes row counts, scored coverage, mean maximum probability, normalized Shannon entropy, share `>= 0.80`, and `geo_level` counts when present.
- `calibration_summary(data, true_col, ...)`: evaluates accuracy, macro F1, log-loss, Brier score, CFPB weighted share MAE, argmax share MAE, and per-class true vs predicted shares.

```python
import polars as pl
import name2demo

scored = df.name2demo.predict(auto_geo=True, include_geo_level=True)
shares = name2demo.estimate_group_shares(scored, task="race")
disp = name2demo.estimate_disparity(scored, outcome="approved", reference="white")
diag = name2demo.proxy_diagnostics(scored, task="race")
```

## Model and evaluation

`name2demo-v1` pairs a 4,096-token morphological Unigram subword tokenizer (0% OOV, `max_seq_len = 24`) with a 6-layer Transformer encoder (`d_model = 192`, 6 heads, `head_dim = 32`, `d_ff = 512`, Pre-RMSNorm, RoPE, QK-Norm, SwiGLU) and dual task-query attention pooling. The model is trained with Muon + AdamW, US-2020 Iterative Proportional Fitting (IPF) prior alignment, and post-hoc temperature calibration, then exported to a 7.05 MB FP16-weight ONNX graph. At inference time, the Rust backend applies Unicode NFKD normalization, deduplicates repeated names with `ahash`, buckets sequences at lengths `10`, `16`, and `24`, runs parallel batches on Rayon threads, and scatters results back into Arrow buffers.

### Accuracy and calibration

Metrics below are weighted to 2020 US national demographic priors:

| Benchmark | Mode | Metrics |
| :--- | :--- | :--- |
| NCSBE real-world stratified voters (`n = 50,000`) | `(first, last)` race | Acc 81.66%, Top-2 93.06%, 4-class Macro-F1 0.765, 5-class Macro-F1 0.651, Macro AUROC 0.889 (W-AUROC 0.908), ECE 0.0081 |
| NCSBE real-world stratified voters (`n = 49,085`) | `(first, last)` gender | Acc 97.34%, Macro-F1 0.973, AUROC 0.9958, ECE 0.0044 |
| Census 2020 strictly unseen surnames (`n = 12,313`) | `last_only` race | Top-1 agreement 91.63%, MAE 0.0545, White/Black/Hispanic mean bias within ±0.0006 |
| Census 2020 strictly unseen first names (`n = 4,303`) | `first_only` race | Top-1 agreement 88.01%, KL 0.1739, MAE 0.0785 |
| Tzioumis (2018) HMDA external OOD (`n = 4,250` / unseen `357`) | `first_only` race | Top-1 agreement 96.86% (strictly unseen 94.59%), API R² 0.898 |
| `nomquamgender` external OOD (`Top-50k`) | `first_only` gender | Top-1 agreement 96.64%, R² 0.935, MAE 0.0458 |

### Geographic fusion (NCSBE Durham and Alamance)

Evaluated on North Carolina State Board of Elections (NCSBE) voter rolls for Durham County (`37063`) and Alamance County (`37001`), using both the strictly unseen name holdout (`n = 1,750`, zero overlap with `name2demo-v1` training or validation names; 91.1% ZCTA match, 8.9% county fallback) and a stratified sample of all eligible voters (`n = 50,000`; 89.2% ZCTA match, 10.8% county fallback). Unlike the national prior-weighted table above, these counts reflect the unweighted local demographics (28.3% Black on unseen and 26.9% on 50k vs. 12.1% US national prior), so name-only models underpredict local Black share until geographic priors shift the baseline.

Strictly unseen names holdout (`n = 1,750`):

| Configuration | Accuracy | Macro-F1 | Macro AUROC | NLL | Brier | CFPB Share MAE | Argmax Share MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `geo_only_county` | 53.26% | 0.1390 | 0.5544 | 1.1550 | 0.6124 | 0.0086 | 0.1870 |
| `geo_only_zip` | 54.63% | 0.2176 | 0.5947 | 1.1349 | 0.5978 | 0.0089 | 0.1097 |
| `name_only_last` | 65.03% | 0.4461 | 0.7775 | 0.9468 | 0.5047 | 0.0578 | 0.1150 |
| `name_only_first_last` | 72.23% | 0.5323 | 0.8337 | 0.7935 | 0.4062 | 0.0434 | 0.0779 |
| `neural_bisg_last_zip` | 66.17% | 0.4978 | 0.8050 | 0.8247 | 0.4519 | 0.0083 | 0.0336 |
| `neural_bifsg_county` | 72.11% | 0.5626 | 0.8446 | 0.7181 | 0.3816 | 0.0163 | 0.0185 |
| `neural_bifsg_zip` | 73.09% | 0.5654 | 0.8478 | 0.7092 | 0.3745 | 0.0154 | 0.0165 |

Stratified all eligible voters (`n = 50,000`):

| Configuration | Accuracy | Macro-F1 | Macro AUROC | NLL | Brier | CFPB Share MAE | Argmax Share MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `geo_only_county` | 58.38% | 0.1474 | 0.5619 | 1.0885 | 0.5768 | 0.0301 | 0.1665 |
| `geo_only_zip` | 58.67% | 0.2204 | 0.6114 | 1.0652 | 0.5592 | 0.0287 | 0.0905 |
| `name_only_last` | 69.62% | 0.5164 | 0.8230 | 0.7547 | 0.4087 | 0.0379 | 0.0919 |
| `name_only_first_last` | 77.37% | 0.6038 | 0.8745 | 0.6293 | 0.3279 | 0.0343 | 0.0609 |
| `neural_bisg_last_zip` | 73.11% | 0.5848 | 0.8394 | 0.6865 | 0.3735 | 0.0256 | 0.0125 |
| `neural_bifsg_county` | 79.07% | 0.6302 | 0.8834 | 0.5748 | 0.3044 | 0.0198 | 0.0142 |
| `neural_bifsg_zip` | 79.74% | 0.6324 | 0.8840 | 0.5651 | 0.2966 | 0.0186 | 0.0119 |

### CPU throughput

Measured on CPU with a local release build (no GPU, no PyTorch):

| Workload | Elapsed | Throughput |
| :--- | ---: | ---: |
| Cold engine initialization (compile `L = 10, 16, 24` plans once) | `229.5 ms` | n/a |
| `10,000` strictly unique `(first, last)` pairs (joint race and gender) | `1.986 s` | 5,036 unique pairs/sec |
| `1,000,000` rows `(first, last)` Polars `LazyFrame` (5k unique pairs) | `1.237 s` | 808,377 rows/sec |
| `1,000,000` rows `first_only` gender Polars `LazyFrame` (2k unique names) | `0.473 s` | 2,116,102 rows/sec |

## Documentation

- [Evaluation and calibration report](https://github.com/xiyanzhou/name2demo/blob/main/docs/eval_report.md): full calibration tables, per-class breakdowns, and NCSBE Neural-BIFSG / BISG geographic fusion benchmarks.
- [Research and architecture notes](https://github.com/xiyanzhou/name2demo/blob/main/docs/research_and_design.md): dataset sources, prior-shift alignment, `name2demo-v1` architecture, embedded Census 2020 geography, and fair-lending audit formulas.

## Responsible use

`name2demo` is intended for aggregate population-level research, scientometrics, and equity auditing when self-reported demographic data are unavailable. Predictions are probabilistic estimates derived from US Census and administrative reference populations. Do not treat them as verified individual identity or use them for individual decisions such as hiring, credit, housing, healthcare, or policing. In downstream regressions and group aggregations, use the calibrated probability columns (`prob_female`, `prob_white`, `prob_black`, `prob_hispanic`, `prob_api`, `prob_other`) instead of hard argmax labels.

## Citation and license

If you use `name2demo` in academic work, please cite:

```bibtex
@software{zhou2026name2demo,
  author  = {Zhou, Xiyan},
  title   = {name2demo: Pure-Rust ONNX Demographic Inference from Personal Names},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/xiyanzhou/name2demo}
}
```

Licensed under MIT; see [LICENSE](https://github.com/xiyanzhou/name2demo/blob/main/LICENSE).
