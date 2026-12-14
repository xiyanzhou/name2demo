# `name2demo`

[![PyPI version](https://img.shields.io/pypi/v/name2demo.svg)](https://pypi.org/project/name2demo/)
[![CI](https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml/badge.svg)](https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml)
[![Python >=3.11](https://img.shields.io/pypi/pyversions/name2demo.svg)](https://pypi.org/project/name2demo/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/xiyanzhou/name2demo/blob/main/LICENSE)

Fast, zero-PyTorch demographic (**gender** and **US Census/OMB race/ethnicity**) inference from personal names — powered by an embedded **7.05 MB ONNX Transformer (`name2demo-v1`, 3.63M parameters)** executed natively in pure Rust (`tract-onnx` + Rayon) with first-class **Polars**, **Pandas**, **direct file I/O**, and **CLI** support.

## Highlights

- **Single `pip install name2demo`:** Zero PyTorch, TensorFlow, C++ ONNX Runtime, or runtime network downloads. 100% offline and deterministic for IRB / PII research workflows.
- **Compact Modern Transformer (`name2demo-v1`):** Morphological Unigram subword tokenizer (`4,096` vocab, 0% OOV, `max_seq_len = 24`) + 6-layer Transformer encoder (`d_model = 192`, `6` heads, `head_dim = 32`, `d_ff = 512`, Pre-RMSNorm, RoPE, QK-Norm, SwiGLU) with dual task-query attention pooling, trained with **Muon + AdamW**, US-2020 IPF prior alignment, and post-hoc temperature calibration.
- **Multi-Million-Row CPU Throughput:** Zero-allocation Unicode NFKD normalization, `ahash` deduplication, length-bucketed (`L = 10, 16, 24`) Rayon parallel inference, and zero-copy Arrow `Struct` scatter.
- **Built for Data Engineers & Social Scientists:** Native `pyo3-polars` expressions (`DataFrame` & `LazyFrame`), optional Pandas `Series`/`DataFrame` accessors, one-line file scoring (`.csv`, `.tsv`, `.parquet`, `.ndjson`, `.xlsx`, Stata `.dta`), smart Rust `split_full_name()`, and a zero-code `name2demo` CLI.

## Installation

```bash
# Core package (pure-Rust embedded model, Polars, CLI, CSV/TSV/Parquet/NDJSON)
pip install name2demo

# With Pandas integration & Stata (.dta) support
pip install "name2demo[pandas]"

# With all optional integrations (Pandas, Stata .dta, Excel .xlsx)
pip install "name2demo[all]"
```

## Benchmarks & Evaluation (`name2demo-v1`)

Full calibration and multi-mode evaluation tables are available in [docs/eval_report.md](https://github.com/xiyanzhou/name2demo/blob/main/docs/eval_report.md). Architecture and data design details are in [docs/research_and_design.md](https://github.com/xiyanzhou/name2demo/blob/main/docs/research_and_design.md).

### Accuracy & Calibration (US-2020 National Prior-Weighted)

| Benchmark | Mode | Key Metrics |
| :--- | :--- | :--- |
| **NCSBE Real-World Stratified Voters** (`n = 50,000`) | `(first, last)` Race | Acc **81.66%**, Top-2 **93.06%**, 4-class Macro-F1 **0.765**, 5-class Macro-F1 **0.651**, Macro AUROC **0.889** (W-AUROC **0.908**), **ECE 0.0081** |
| **NCSBE Real-World Stratified Voters** (`n = 49,085`) | `(first, last)` Gender | Acc **97.34%**, Macro-F1 **0.973**, AUROC **0.9958**, **ECE 0.0044** |
| **Census 2020 Strictly Unseen Surnames** (`n = 12,313`) | `last_only` Race | Top-1 Agreement **91.63%**, MAE **0.0545**, White/Black/Hispanic mean bias **within ±0.0006** |
| **Census 2020 Strictly Unseen First Names** (`n = 4,303`) | `first_only` Race | Top-1 Agreement **88.01%**, KL **0.1739**, MAE **0.0785** |
| **Tzioumis (2018) HMDA External OOD** (`n = 4,250` / unseen `357`) | `first_only` Race | Top-1 Agreement **96.86%** (strictly unseen **94.59%**), API $R^2$ **0.898** |
| **`nomquamgender` External OOD** (`Top-50k`) | `first_only` Gender | Top-1 Agreement **96.64%**, $R^2$ **0.935**, MAE **0.0458** |

### Pure-Rust CPU Throughput (Local Release Build, Zero GPU / Zero PyTorch)

| Workload | Elapsed | Throughput |
| :--- | ---: | ---: |
| Cold engine initialization (compile `L = 10, 16, 24` plans once) | `229.5 ms` | — |
| `10,000` strictly unique `(first, last)` pairs (joint race + gender) | `1.986 s` | **5,036 unique pairs/sec** |
| `1,000,000` rows `(first, last)` Polars `LazyFrame` (5k unique pairs) | `1.237 s` | **808,377 rows/sec** |
| `1,000,000` rows `first_only` gender Polars `LazyFrame` (2k unique names) | `0.473 s` | **2,116,102 rows/sec** |

## Quickstart

### Zero-Code CLI

```bash
# Quick single-name lookup
name2demo "Dr. María Elena De La Cruz Jr."
name2demo --first Andrea --last Rossi

# Score a CSV, TSV, Parquet, Excel (.xlsx), or Stata (.dta) file directly
name2demo respondents.csv -o respondents_scored.csv
name2demo authors.xlsx --full-name author_name -o authors_scored.csv
name2demo panel.dta --first fname --last lname --gender-threshold 0.7 -o panel_scored.dta
```

### One-Line File API (Social Science Workflows)

```python
import name2demo

# Auto-detects file format and common column names (first_name/fname, last_name/lname, full_name/name)
df = name2demo.predict_file("survey.csv", output="survey_scored.csv")
pdf = name2demo.predict_file("panel.dta", first="fname", last="lname", return_pandas=True)
```

### Native Polars Expressions (`DataFrame` & `LazyFrame`)

```python
import polars as pl
import name2demo

df = pl.DataFrame({
    "first": ["María", "Wei", "DeAndre", "Andrea"],
    "last":  ["De La Cruz", "Chen", "Washington", "Rossi"],
})

# Single-pass joint inference (returns both gender & US race in 1 forward pass)
out = df.lazy().with_columns(
    demo=name2demo.predict(pl.col("first"), pl.col("last"))
).unnest("demo").collect()

# Expr namespace accessors (supports (first, last), last-only, first-only, and full_name)
out = df.with_columns(
    g=pl.col("first").name2demo.predict_gender(pl.col("last"), threshold=0.7),
    r=pl.col("first").name2demo.predict_race("last"),
)

# Beginner-friendly flat DataFrame helper
out = df.name2demo.predict(first="first", last="last")
```

### First-Class Pandas Integration (`pip install "name2demo[pandas]"`)

```python
import pandas as pd
import name2demo

df = pd.DataFrame({
    "first_name": ["Ada", "José", "Wei"],
    "last_name":  ["Lovelace", "Nuñez", "Chen"],
})

# Functional API aligned to input index
g_df = name2demo.predict_gender(df["first_name"])
r_df = name2demo.predict_race(df["first_name"], df["last_name"])

# Custom DataFrame/Series accessors (zero Python row loops)
scored = df.name2demo.predict()  # auto-detects first_name & last_name
```

### Scalar & List Helpers

```python
import name2demo

name2demo.predict_gender("Ada")
name2demo.predict_race("María", "García")
name2demo.predict("Smith, John A., Jr.")
name2demo.split_full_name("Dr. María Elena De La Cruz Jr.")  # ("maria", "de la cruz")
```

## Responsible Research Notice

`name2demo` is designed for **aggregate population-level statistical research, scientometrics, and equity auditing** where self-reported demographic attributes are unavailable. Name-based predictions are probabilistic proxies tied to US Census / administrative reference populations and must **never** be treated as verified individual identity or used for individual-level decisions (hiring, credit, housing, healthcare, policing). In downstream regressions and group aggregations, always prefer the **calibrated probability columns** (`prob_female`, `prob_white`, `prob_black`, `prob_hispanic`, `prob_api`, `prob_other`) over hard argmax labels.

## Citation & License

If you use `name2demo` in academic research, please cite:

```bibtex
@software{zhou2026name2demo,
  author  = {Zhou, Xiyan},
  title   = {name2demo: Pure-Rust ONNX Demographic Inference from Personal Names},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/xiyanzhou/name2demo}
}
```

Released under the [MIT License](https://github.com/xiyanzhou/name2demo/blob/main/LICENSE).
