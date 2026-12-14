<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/name2demo/main/docs/assets/name2demo-banner.png" alt="name2demo: Demographic inference from personal names" width="960"></p>

<p align="center">
  <a href="https://pypi.org/project/name2demo/"><img src="https://img.shields.io/pypi/v/name2demo.svg" alt="PyPI"></a>
  <a href="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml"><img src="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/xiyanzhou/name2demo/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

`name2demo` is a Python package for estimating gender and US Census/OMB race/ethnicity probabilities from personal names, US geography, and optional demographic covariates. It runs offline in Rust (`tract-onnx` and Rayon) with no PyTorch, TensorFlow, C++ ONNX Runtime, or Census API key, bundling:

- `assets/name2demo.onnx` (7.05 MB FP16-weight ONNX Transformer `name2demo-v1`, 3.63M parameters)
- `assets/geo_census2020.bin` (576 KB 2020 US Census DHC Table P11: 52 states/DC/PR, 3,221 counties, 33,615 inhabited ZCTAs)
- `assets/geo_tracts2020.bin.zlib` (1.07 MB compressed 2020 US Census PL 94-171 Table P4: 84,761 inhabited Census tracts)
- `assets/geo_p12_2020.bin.zlib` (563 KB compressed 2020 US Census DHC Tables P12H-P12O: 53 US/state and 3,221 county Age x Sex x Race tables)

Pass a Polars or pandas DataFrame, a file path (`.csv`, `.tsv`, `.parquet`, `.ndjson`, `.xlsx`, `.dta`), a single string, or run the `name2demo` CLI. For finer geography, `name2demo.fetch_geo()` downloads Census 2020 Block Group and Block tables on demand with no Census API key.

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
name2demo --first Maria --last Garcia --tract 37063000101 --age 30 --sex F --party DEM --include-geo-level
name2demo --first Jordan --last Taylor --county 37063 --state NC
name2demo --fetch-geo DC

name2demo respondents.csv -o respondents_scored.csv
name2demo voters.csv --auto-geo --include-geo-level -o voters_scored.csv
name2demo voters.csv --auto-geo --age age --sex sex --party party --party-priors '{"dem":[0.32,0.75,0.45,0.43,0.44]}' -o voters_cov.csv
name2demo authors.xlsx --full-name author_name -o authors_scored.csv
name2demo panel.dta --first fname --last lname --gender-threshold 0.7 -o panel_scored.dta
```

### Files

`predict_file` detects the file format and common name columns (`first_name`/`fname`, `last_name`/`lname`, `full_name`/`name`) automatically. Pass `zip`, `county`, `state`, `tract`, `block_group`, `block`, or `auto_geo=True` for Neural-BIFSG / BISG inference, and pass `age`, `sex`, or `party` explicitly when covariate conditioning is needed (`auto_geo=True` detects geographic columns only):

```python
import name2demo

df = name2demo.predict_file("survey.csv", output="survey_scored.csv")
bifsg = name2demo.predict_file("voters.csv", auto_geo=True, include_geo_level=True)
cov = name2demo.predict_file("voters.csv", auto_geo=True, age="age", sex="sex")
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

# Append flat output columns directly to a DataFrame (auto_geo detects zip/county/state/tract/block_group/block)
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
name2demo.predict_race("María", "García", tract="37063000101", age=30, sex="F", include_geo_level=True)
name2demo.predict("Smith, John A., Jr.", county="37063", state="NC")
name2demo.lookup_geo(tract="37063000101")
name2demo.geo_info()
# {'states': 52, 'counties': 3221, 'zctas': 33615, 'tracts': 84761, 'cached_block_states': [], 'source': 'US Census 2020 DHC P11/P12 & PL 94-171 P4'}
name2demo.split_full_name("Dr. María Elena De La Cruz Jr.")  # ("maria", "de la cruz")
```

## Geographic priors (Neural-BIFSG and Neural-BISG)

Three embedded tables run offline with no Census API key or runtime download:

- `assets/geo_census2020.bin` (576 KB): 2020 US Census DHC Table P11 (18+ voting-age counts, matching PL 94-171 Table P4) for 52 states/DC/PR, 3,221 counties, and 33,615 inhabited 5-digit ZCTAs.
- `assets/geo_tracts2020.bin.zlib` (1.07 MB compressed): 2020 US Census PL 94-171 Table P4 for all 84,761 inhabited 11-digit Census tracts.
- `assets/geo_p12_2020.bin.zlib` (563 KB compressed): 2020 US Census DHC Tables P12H-P12O (Age x Sex x Race) for 53 US/state records (23 age bins) and 3,221 counties (10 age bins).

`lookup_geo(zip=..., county=..., state=..., tract=..., block_group=..., block=...)` resolves each row hierarchically in `block -> block_group -> tract -> zip -> county -> state -> none` order. The Rust parser accepts zero-padded strings, unpadded integers (`2138`, `6037207303`), float-encoded strings (`"2138.0"`), ZIP+4 codes (`"02138-1234"`), 5-digit county FIPS (`"37063"`), Census GEOID prefixes (`"1400000US37063000101"`), `wru`-style split fields (`county="063", state="NC"`, `tract="000101", county="37063"`, `block_group="1", tract="37063000101"`, `block="1001", tract="37063000101"`), USPS state abbreviations, and full state names.

Passing `zip`, `county`, `state`, `tract`, `block_group`, `block`, `age`, `sex`, or `party` to `predict_race`, `predict`, or `predict_file` multiplies the `name2demo-v1` name likelihood ratio by the smoothed geographic and covariate likelihoods:

- `(first, last)` with geography runs Neural-BIFSG.
- `last` with geography runs Neural-BISG.
- Geography or covariates without names returns prior-based probabilities (`predict_race(zip="02138")` or `predict_race(tract="37063000101")` or `predict_race(age=30, sex="F")`).
- Omitting all geographic, covariate, and prior options preserves the exact `name2demo-v1` probabilities and output columns.
- `smoothing` (default `0.5`) shrinks small or zero-count cells toward the 2020 US 18+ prior (`PI_US_18PLUS`). `prior` accepts `"us_18plus"`, `"us_all"`, a 5-element sequence, or a dict for `[white, black, hispanic, api, other]`. `include_geo_level=True` adds a `geo_level` column (`"block"`, `"block_group"`, `"tract"`, `"zip"`, `"county"`, `"state"`, or `"none"`).

### Block Group and Block support (zero API key)

Block Group (`12`-digit FIPS) and Block (`15`-digit FIPS) lookups use compact per-state `.n2dblk` files (`N2DBLK01`) stored in `~/.cache/name2demo/geo/<fips>.n2dblk` (override with `$NAME2DEMO_GEO_CACHE` or `cache_dir`). No Census API key is required:

- `name2demo.fetch_geo(states, level="block")`: streams `<st>geo2020.pl` and `<st>000022020.pl` via HTTP Range requests from the US Census 2020 PL 94-171 archives (`states` accepts postal codes like `"DC"`, FIPS codes, state names, lists, or `"all"`). Verified live against `DC`: `fetch_geo("DC")` writes `11.n2dblk` (`101,204` bytes) containing `562` block groups and `4,497` blocks.
- `auto_fetch=True` (or `--fetch-geo` on the CLI): downloads missing state `.n2dblk` files on demand when `block` or `block_group` inputs are passed.
- `name2demo.register_geo_table(state, data, geoid_col="geoid")` and `name2demo.geo_cache_info()`: build and register a `.n2dblk` cache table directly from an in-memory Polars/pandas DataFrame or dict, and inspect cached state files, byte sizes, and record counts.

```python
import name2demo

# Fetch DC 2020 Census PL 94-171 block groups and blocks (no API key required)
name2demo.fetch_geo("DC")
name2demo.geo_cache_info()

# Or download missing state caches automatically during inference
name2demo.predict_race("Maria", "Garcia", block="110010001011000", auto_fetch=True, include_geo_level=True)
```

### Age, sex, and party covariates

- `age` (`0..=125`) and `sex` (`"F"`/`"female"`/`1`, `"M"`/`"male"`/`0`; `"U"`/empty/null omitted) multiply by `L(age, sex | race, geo)` from the embedded Census 2020 `P12H-P12O` tables, resolving `County (10 age bins) -> State (23 age bins) -> US National (23 age bins)` with a `1e-4` per-race floor. They also work without geography via US National P12.
- `party` (`"DEM"`, `"REP"`, `"IND"`/`"UNA"`/`"NPA"`, and full names) multiplies by `P(party | race)` using built-in US empirical registered-voter likelihoods (`[white, black, hispanic, api, other]`: `[0.32, 0.75, 0.45, 0.43, 0.44]` for `dem`, `[0.41, 0.05, 0.21, 0.20, 0.22]` for `rep`, `[0.27, 0.20, 0.34, 0.37, 0.34]` for `ind`). Pass `party_priors` (dict mapping lowercase party names to 5 positive floats or race dicts, or `--party-priors` JSON on the CLI) to supply custom likelihoods.
- Covariates are always explicit: `auto_geo=True` detects geographic columns only and never silently conditions on `age`, `sex`, or `party`.

> [!WARNING]
> Do not condition on `party` when partisan registration, vote choice, political donations, or other party-linked behaviors are the downstream outcome or correlate of interest. Conditioning race proxies on a variable correlated with the outcome induces endogeneity and collider bias. Keep `party` for settings where downstream outcomes are unrelated to party registration (for example, clinical or consumer audits), or compare results with and without `party`.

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

### Geographic fusion and covariates (NCSBE Durham and Alamance)

Evaluated on North Carolina State Board of Elections (NCSBE) voter rolls for Durham County (`37063`) and Alamance County (`37001`), using both the strictly unseen name holdout (`n = 1,750`, zero overlap with `name2demo-v1` training or validation names; 91.1% ZCTA match, 8.9% county fallback) and a stratified sample of all eligible voters (`n = 50,000`; 89.2% ZCTA match, 10.8% county fallback). Unlike the national prior-weighted table above, these counts reflect the unweighted local demographics (28.3% Black on unseen and 26.9% on 50k vs. 12.1% US national prior), so name-only models underpredict local Black share until geographic priors shift the baseline. Adding Census P12 `age` + `sex` improves log-loss, AUROC, and CFPB weighted share MAE (halving `CFPB Share MAE` from `0.0154` to `0.0079` on `strict_unseen` and from `0.0186` to `0.0078` on `all_voters`), while `party` adds signal only when downstream outcomes do not depend on political affiliation.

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
| `neural_bifsg_zip_sex` | 73.31% | 0.5650 | 0.8475 | 0.7078 | 0.3733 | 0.0155 | 0.0146 |
| `neural_bifsg_zip_age` | 73.26% | 0.5650 | 0.8592 | 0.7022 | 0.3744 | 0.0079 | 0.0235 |
| `neural_bifsg_zip_age_sex` | 73.60% | 0.5664 | 0.8585 | 0.7007 | 0.3726 | 0.0079 | 0.0235 |
| `neural_bifsg_zip_age_sex_party` | 76.86% | 0.5876 | 0.8770 | 0.6406 | 0.3326 | 0.0111 | 0.0135 |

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
| `neural_bifsg_zip_sex` | 79.77% | 0.6333 | 0.8840 | 0.5649 | 0.2964 | 0.0185 | 0.0118 |
| `neural_bifsg_zip_age` | 80.03% | 0.6315 | 0.8916 | 0.5551 | 0.2930 | 0.0079 | 0.0221 |
| `neural_bifsg_zip_age_sex` | 80.06% | 0.6309 | 0.8914 | 0.5549 | 0.2927 | 0.0078 | 0.0222 |
| `neural_bifsg_zip_age_sex_party` | 82.21% | 0.6446 | 0.9025 | 0.5130 | 0.2640 | 0.0139 | 0.0110 |

Live Census PL 94-171 fetch check (`name2demo.fetch_geo("DC")`): downloaded `11.n2dblk` (`101,204` bytes, `562` block groups, `4,497` blocks), matching `lookup_geo` and `predict_race` at tract (`11001000101`, `pop18 = 1,288`), block group (`110010001011`), and block (`110010001011000`, `pop18 = 579`) resolution with no API key.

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
