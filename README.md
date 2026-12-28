<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/name2demo/main/docs/assets/name2demo-banner.png" alt="name2demo" width="960"></p>

<p align="center">
  <a href="https://pypi.org/project/name2demo/"><img src="https://img.shields.io/pypi/v/name2demo.svg" alt="PyPI"></a>
  <a href="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml"><img src="https://github.com/xiyanzhou/name2demo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/xiyanzhou/name2demo/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

Gender and US race/ethnicity probabilities from names, US Census geography, and covariates. Pure Rust, offline.

## Install

```bash
pip install name2demo
pip install "name2demo[all]"  # optional: pandas, Excel, Stata
```

## Usage

```python
import polars as pl
import name2demo

# Single names & lists
name2demo.predict_gender("Ada")
name2demo.predict_race("María", "García", zip="02138", include_geo_level=True)
name2demo.predict("Dr. María Elena De La Cruz Jr.", tract="37063000101", age=30, sex="F")

# Polars
df = pl.DataFrame({"first": ["María", "Wei"], "last": ["García", "Chen"], "zip": ["10027", "90210"]})
scored = df.name2demo.predict(auto_geo=True, include_geo_level=True)

# pandas (with name2demo[pandas])
# scored = pdf.name2demo.predict(auto_geo=True, include_geo_level=True)

# Files (.csv, .tsv, .parquet, .ndjson, .xlsx, .dta)
name2demo.predict_file("voters.csv", output="voters_scored.csv", auto_geo=True)

# Audit helpers
name2demo.estimate_group_shares(scored, task="race")
name2demo.estimate_disparity(scored, outcome="approved", reference="white")
```

```bash
# CLI
name2demo "Dr. María Elena De La Cruz Jr."
name2demo --first Maria --last Garcia --tract 37063000101 --age 30 --sex F
name2demo voters.csv --auto-geo --include-geo-level -o voters_scored.csv
name2demo --fetch-geo DC  # optional Census block/block-group cache
```

## Notes

- Intended for aggregate research and equity audits; use probability columns rather than hard argmax labels. Do not use for individual decisions, and do not pass `party` when analyzing political outcomes.
- MIT License — see [LICENSE](https://github.com/xiyanzhou/name2demo/blob/main/LICENSE).
