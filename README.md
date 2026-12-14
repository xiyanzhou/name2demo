<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/name2demo/main/docs/assets/name2demo-banner.png" alt="name2demo: Demographic inference from personal names" width="960"></p>

<p align="center">
  <a href="https://pypi.org/project/name2demo/"><img src="https://img.shields.io/pypi/v/name2demo.svg" alt="PyPI"></a>
  <a href="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml"><img src="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/xiyanzhou/name2demo/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

`name2demo` is a Python package for estimating gender and US Census/OMB race/ethnicity probabilities from personal names. It bundles a 7.05 MB ONNX Transformer (`name2demo-v1`, 3.63M parameters) executed in Rust (`tract-onnx` and Rayon), so it runs offline with no PyTorch, TensorFlow, C++ ONNX Runtime, or network downloads. Pass a Polars or pandas DataFrame, a file path (`.csv`, `.tsv`, `.parquet`, `.ndjson`, `.xlsx`, `.dta`), a single string, or run the `name2demo` CLI.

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

name2demo respondents.csv -o respondents_scored.csv
name2demo authors.xlsx --full-name author_name -o authors_scored.csv
name2demo panel.dta --first fname --last lname --gender-threshold 0.7 -o panel_scored.dta
```

### Files

`predict_file` detects the file format and common name columns (`first_name`/`fname`, `last_name`/`lname`, `full_name`/`name`) automatically:

```python
import name2demo

df = name2demo.predict_file("survey.csv", output="survey_scored.csv")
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
})

out = df.lazy().with_columns(
    demo=name2demo.predict(pl.col("first"), pl.col("last"))
).unnest("demo").collect()

# Expr namespace accessors support (first, last), last-only, first-only, and full_name
out = df.with_columns(
    g=pl.col("first").name2demo.predict_gender(pl.col("last"), threshold=0.7),
    r=pl.col("first").name2demo.predict_race("last"),
)

# Append flat output columns directly to a DataFrame
out = df.name2demo.predict(first="first", last="last")
```

### Pandas

When installed with `pip install "name2demo[pandas]"`, functional helpers and `.name2demo` accessors run through the Rust batch engine and preserve the input index:

```python
import pandas as pd
import name2demo

df = pd.DataFrame({
    "first_name": ["Ada", "José", "Wei"],
    "last_name":  ["Lovelace", "Nuñez", "Chen"],
})

g_df = name2demo.predict_gender(df["first_name"])
r_df = name2demo.predict_race(df["first_name"], df["last_name"])

# Auto-detects first_name and last_name columns
scored = df.name2demo.predict()
```

### Single names and lists

```python
import name2demo

name2demo.predict_gender("Ada")
name2demo.predict_race("María", "García")
name2demo.predict("Smith, John A., Jr.")
name2demo.split_full_name("Dr. María Elena De La Cruz Jr.")  # ("maria", "de la cruz")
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

### CPU throughput

Measured on CPU with a local release build (no GPU, no PyTorch):

| Workload | Elapsed | Throughput |
| :--- | ---: | ---: |
| Cold engine initialization (compile `L = 10, 16, 24` plans once) | `229.5 ms` | n/a |
| `10,000` strictly unique `(first, last)` pairs (joint race and gender) | `1.986 s` | 5,036 unique pairs/sec |
| `1,000,000` rows `(first, last)` Polars `LazyFrame` (5k unique pairs) | `1.237 s` | 808,377 rows/sec |
| `1,000,000` rows `first_only` gender Polars `LazyFrame` (2k unique names) | `0.473 s` | 2,116,102 rows/sec |

## Documentation

- [Evaluation and calibration report](https://github.com/xiyanzhou/name2demo/blob/main/docs/eval_report.md): full calibration tables and per-class breakdowns across all held-out and external OOD benchmarks.
- [Research and architecture notes](https://github.com/xiyanzhou/name2demo/blob/main/docs/research_and_design.md): dataset sources, prior-shift alignment, `name2demo-v1` architecture specification, and ONNX runtime contract.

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
