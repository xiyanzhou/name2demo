# `name2demo`: Research survey, data sources, model architecture, and API specification

> Model version: `name2demo-v1` (`v0.1.0`)
> Package: `name2demo`, pure-Rust ONNX + Polars/pandas/file/CLI demographic inference (gender and US Census/OMB race/ethnicity) from personal names, US geography, and covariates.
>
> Core constraints:
> 1. Single `pip install name2demo` with no PyTorch or TensorFlow runtime dependency and no required Census API key.
> 2. Bundled 7.05 MB `fp16_weights` ONNX model (`3.63M` parameters, ~88 KB `tokenizer.json`, constant-folded to native FP32 SIMD at load time) plus embedded 2020 US Census tables (`assets/geo_census2020.bin`, `assets/geo_tracts2020.bin.zlib`, and `assets/geo_p12_2020.bin.zlib`).
> 3. Multithreaded Rust inference via unique-name deduplication, length bucketing, SIMD microkernels, and Rayon parallelism.
> 4. Native Polars (`pyo3-polars`) and optional pandas support, direct file I/O (CSV, TSV, Parquet, NDJSON, Excel, Stata `.dta`), and a `name2demo` CLI.

## 1. Survey of existing name-to-demographic packages

Open-source and commercial name-to-demographic tools fall into three groups: lookup dictionaries (`gender-guesser`, `predictrace`, `wru`, `nomquamgender`), sequential recurrent neural networks (`ethnicolr`, `ethnicolr2`, `rethnicity`, `chicksexer`), and pretrained Transformers (`raceBERT`). None combines calibrated neural accuracy, zero deep-learning runtime bloat, Polars and pandas ergonomics, and multi-million-row CPU throughput.

### 1.1 Comparative package matrix

| Package | Lang | Tasks | Architecture | Primary training data | US race taxonomy | Runtime deps and footprint | Throughput and calibration limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ethnicolr` v2.1.0 (Dec 2026) | Python (`>=3.13`) | Race / origin | Lookup tables + PyTorch Char-LSTM (`models/*/lstm/`) | US Census (2000/2010/2020 tables), FL & NC voter files, Wikipedia | 4-class (Census/FL) or 5-class (NC/FL), varies by fn | `torch>=2.5`, `pandas`, `pyarrow`, `huggingface_hub` (`>1.5 GB` install + HF weight download) | Heavy PyTorch dependency, requires Python `>=3.13` (excludes 3.11/3.12), sequential LSTM CPU bottleneck, pandas-only, no gender head. |
| `ethnicolr2` (maintenance mode) | Python | Race | 3 PyTorch Char-LSTM models | US Census 2010 surnames + FL voter registration | 5-class (`white`, `black`, `hispanic`, `asian`, `other`) | `torch`, `pandas` (`>1.5 GB`) | Maintenance mode; FL voter prior skews Hispanic (~26%, Cuban-heavy); no Polars; slow CPU LSTM inference; poor OOD calibration. |
| `rethnicity` (CRAN / R) | R (`Rcpp`) | Race | Bi-LSTM exported to `Rcpp` C++ | Florida Voter Registration (class-balanced subsample) | 4-class (`asian`, `black`, `hispanic`, `white`) | R + `Rcpp` / Eigen (~5-15 MB) | Drops AIAN/Multiracial (`other`); class-balanced FL training distorts posterior probabilities without prior re-adjustment; R-only; no gender. |
| `raceBERT` | Python | Race & 13-class ethnicity | Fine-tuned RoBERTa (~125M params) | Florida Voter Registration (race) + Wikipedia/prism (ethnicity) | 5-class (`nh_white`, `nh_black`, `hispanic`, `api`, `aian`) | `torch` + `transformers` (`>2 GB` + ~500 MB HF weights) | 125M-parameter GPU-bound model for short name strings; slow on CPU (~200-500 names/sec); unmaintained since 2022; FL prior bias; no gender. |
| `wru` (Imai & Khanna 2016; Imai et al. 2022) | R | Race (BISG / fBISG) | Exact Bayesian lookup ($P(r \mid \text{name}, \text{geo})$) | Census 2010/2020 surnames + Rosenman et al. 2023 voter names + Census geo | 5-class (`white`, `black`, `hispanic`, `api`, `other`) | R + lookup tables | Standard statistical framework when geolocation is available, but exact lookup fails on OOV, misspelled, hyphenated, or transliterated names (falls back to uniform or geo prior); R-only; no gender. |
| `predictrace` | R | Race + gender | Exact frequency lookup | Census 2010 surnames + Tzioumis 2018 (4,250 first names) + SSA baby names | 6-class (Census OMB) | R + bundled CSVs | Lookup-only; small first-name race coverage (4,250 names); ignores surname context for gender; unweighted historical SSA counts misclassify names that shifted gender (e.g., *Ashley*, *Madison*); R-only. |
| `gender-guesser` | Python | Gender | Static dictionary (`nam_dict.txt`, ~45k entries) | Jörg Michael's European/US dictionary (2007) | N/A | Pure Python (~2 MB) | No calibrated probabilities (only 6 discrete buckets: `male`, `mostly_male`, `female`, `mostly_female`, `andy`, `unknown`); frozen in 2007; misses modern US and non-European names; fails on typos/hyphens. |
| `chicksexer` | Python | Gender | Character Multi-Layer LSTM (TensorFlow/Keras) | US SSA + DBpedia + curated lists | N/A | `tensorflow` (`>1 GB`; broken on Python 3.11+) | Unmaintained legacy TF dependency; slow sequential LSTM; no race model; no Polars/pandas vectorized backend. |
| `nomquamgender` (`nqg`) | Python | Gender | Cultural Consensus Theory (CCT) dictionary lookup | 36 global sources across 150+ countries (~22 MB JSON) | N/A | Pure Python | Good international lookup coverage and $p(\text{gf})$ framing, but lookup-only (returns `NaN` for OOV/variants/typos); raw keys contain HTML entities; Python loop overhead; no race. |
| `NamSor` | SaaS API | Gender, race, origin, diaspora | Proprietary ML / Onomastics | Proprietary global records | US Census 6-class / granular diaspora | Paid cloud API (network + per-name fees) | Privacy and IRB blocker (cannot upload PII, medical, or administrative records to third-party servers); expensive at million-row scale; network latency; non-reproducible. |

### 1.2 Architectural and ecosystem gaps addressed by `name2demo`

1. No deep-learning runtime bloat and full offline reproducibility: Social-science, economics, and healthcare pipelines often cannot install 1.5-2 GB PyTorch/TensorFlow stacks or send PII to external SaaS APIs (`NamSor`). `name2demo` bundles a 7.05 MB ONNX model executed by pure-Rust `tract-onnx` with bit-identical offline reproducibility.
2. 2020 US Census first and last name coverage: Prior neural packages (`ethnicolr2`, `rethnicity`, `raceBERT`) rely on 2010 Census surnames and single-state (Florida) voter rolls. In April-May 2026, the US Census Bureau published 2020 Census Frequently Occurring First Names (by Sex and by Race/Hispanic) and 2020 Census Last Names (by Race/Hispanic), the first national Census first-name release since 1990. `name2demo` trains jointly on 2020 Census national marginals, 2010 Census surnames, 6-state Rosenman et al. (2023) tables, 2026 North Carolina joint voter records, SSA (1880-2024), and WIPO WGND 2.0.
3. Prior-shift correction and probability calibration: State voter files distort national race priors (for example, NC is ~22% Black, ~7% Hispanic, and ~3% API vs. US 2020 national ~12.4% Black, ~18.7% Hispanic, and ~6.3% API). `name2demo` aligns joint training to 2020 US national demographic priors via Iterative Proportional Fitting (IPF), trains on soft probability distributions via KL divergence, and applies post-hoc damped-Newton temperature scaling on strict name-disjoint holdouts to reduce Expected Calibration Error (ECE) and Brier score.
4. Modern Transformer encoder: Replaces sequential LSTMs and CNNs with `NameTransformer` (`name2demo-v1`), combining a Unigram Subword Tokenizer (SentencePiece family, `VOCAB_SIZE = 4096`, 0% OOV, `MAX_SEQ_LEN = 24`) with a 6-layer Transformer Encoder (`d_model=192`, `n_heads=6`, `head_dim=32`, `d_ff=512`, ~3.63M params; Pre-RMSNorm, Half-Rotation RoPE, QK-RMSNorm Multi-Head Self-Attention, SwiGLU FFN, LayerScale, and Learned Task-Query Attention Pooling).
5. Python, Polars, pandas, file, and CLI APIs: Native `pyo3-polars` expressions (`LazyFrame` and streaming), vectorized pandas accessors (`df.name2demo.*`), direct file I/O (`predict_file()` for `.csv`, `.tsv`, `.parquet`, `.xlsx`, and Stata `.dta`), Rust `split_full_name()`, and the `name2demo` CLI all share the same Rust engine.

## 2. Verified open US datasets for Colab training and benchmarking

Every URL below was live-tested on 2026-12-14 via HTTP `HEAD`/`GET` (and in-memory schema inspection) without authentication.

### 2.1 Master table of verified live URLs

| # | Dataset | Role | Live verified direct download URL | HTTP status | Size | Verified row count | License / source |
| :-: | :--- | :--- | :--- | :-: | --: | --: | :--- |
| 1 | US Census 2020 Last Names (Race/Hispanic) | Race (Primary National Last) | `https://www2.census.gov/topics/genealogy/2020surnames/Names2020_LastNames_RaceHispanic.xlsx` | `200 OK` | 11.36 MB | 156,622 surnames | US Gov Public Domain (May 14, 2026) |
| 2 | US Census 2020 First Names (Race/Hispanic) | Race (Primary National First) | `https://www2.census.gov/topics/genealogy/2020surnames/Names2020_FirstNames_RaceHispanic.xlsx` | `200 OK` | 4.10 MB | 53,616 first names | US Gov Public Domain (Apr 14, 2026) |
| 3 | US Census 2020 First Names (Sex) | Gender (Primary Living US) | `https://www2.census.gov/topics/genealogy/2020surnames/Names2020_FirstNames_Sex.xlsx` | `200 OK` | 3.02 MB | 53,616 first names | US Gov Public Domain (Apr 14, 2026) |
| 4 | US Census 2010 Surnames | Race (Complementary Last) | `https://www2.census.gov/topics/genealogy/2010surnames/names.zip` (inner: `Names_2010Census.csv`) | `200 OK` | 12.87 MB | 162,253 surnames | US Gov Public Domain (Dec 2016) |
| 5 | US Census 2000 Surnames | Race (Optional Rare-Tail) | `https://www2.census.gov/topics/genealogy/2000surnames/names.zip` | `200 OK` | 12.25 MB | 151,671 surnames | US Gov Public Domain |
| 6a | Rosenman, Olivella & Imai (2023): First $P(r\mid n)$ | Race (6-State First) | `https://dataverse.harvard.edu/api/access/datafile/7060179` (`first_nameRaceProbs.tab`) | `200/206` | 7.64 MB | 135,777 first names | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| 6b | Rosenman et al. (2023): First $P(n\mid r)$ | Freq Weights for 6a | `https://dataverse.harvard.edu/api/access/datafile/7060181` (`first_raceNameProbs.tab`) | `200/206` | 9.26 MB | 135,777 first names | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| 6c | Rosenman et al. (2023): Last $P(r\mid n)$ | Race (6-State Last) | `https://dataverse.harvard.edu/api/access/datafile/7060183` (`last_nameRaceProbs.tab`) | `200/206` | 15.32 MB | 338,169 surnames | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| 6d | Rosenman et al. (2023): Last $P(n\mid r)$ | Freq Weights for 6c | `https://dataverse.harvard.edu/api/access/datafile/7060185` (`last_raceNameProbs.tab`) | `200/206` | 19.84 MB | 338,169 surnames | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| 6e | Rosenman et al. (2023): Middle $P(r\mid n)$ | Race (Aux First-like) | `https://dataverse.harvard.edu/api/access/datafile/7060187` (`middle_nameRaceProbs.tab`) | `200/206` | 6.57 MB | 125,256 middle names | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| 7 | NCSBE Statewide Voter Registration | Joint `(First, Last)` Race + Gender | `https://s3.amazonaws.com/dl.ncsbe.gov/data/ncvoter_Statewide.zip` (layout: `.../layout_ncvoter.txt`) | `200 OK` | 513.38 MB | ~7.5M-8.5M voters | NC Public Record (weekly; verified Dec 14, 2026) |
| 8 | Tzioumis (2018) HMDA First Names | Independent OOD Race Benchmark | `https://dataverse.harvard.edu/api/access/datafile/3078263?format=original` (sheet: `Data`) | `200/206` | 0.26 MB | 4,250 first names | CC0 (`doi:10.7910/DVN/TYJKEZ`, v1.3) |
| 9a | US SSA Baby Names (1880-2024), Primary Mirror | Gender (Long-Tail US Births) | `https://github.com/dxdc/babynames/archive/refs/heads/main.zip` (`raw/yob1880.txt`-`yob2024.txt`; also `https://raw.githubusercontent.com/dxdc/babynames/main/data/all-names.csv`, 7.03 MB) | `200 OK` | ~10 MB | 145 yrs (~104k unique names) | MIT mirror of US SSA Public Domain (updated Nov 2026) |
| 9b | US SSA Baby Names (1880-2020), Backup Mirror | Gender (Fallback Mirror) | `https://raw.githubusercontent.com/hackerb9/ssa-baby-names/main/alldata.txt` | `200/206` | 34.15 MB | ~2.02M year-name rows | LGPL-2.1 repo / SSA Public Domain data |
| 10a | WIPO WGND 2.0 (With Country Codes) | Gender (Immigrant / Global Names) | `https://dataverse.harvard.edu/api/access/datafile/4750348` (`wgnd_2_0_name-gender-code.tab`) | `200/206` | 116.08 MB | ~3.4M name-country pairs | CC-BY 4.0 (`doi:10.7910/DVN/MSEGSJ`, v1.1) |
| 10b | WIPO WGND 2.0 (Country-Agnostic) | Gender (Global Compact) | `https://dataverse.harvard.edu/api/access/datafile/4750351` (`wgnd_2_0_name-gender_nocode.tab`) | `200/206` | 56.96 MB | ~1.9M unique names | CC-BY 4.0 (`doi:10.7910/DVN/MSEGSJ`, v1.1) |
| 11 | `nomquamgender` Cultural Consensus | Independent OOD Gender Benchmark | `https://raw.githubusercontent.com/ianvanbuskirk/nomquamgender/main/src/nomquamgender/name_data.json` | `200/206` | 22.43 MB | ~145k+ names | MIT (`ianvanbuskirk/nomquamgender`) |

### 2.2 Live-verification findings and parsing notes

1. `www.ssa.gov` blocks programmatic clients (`HTTP 403 Forbidden`): Direct requests to `https://www.ssa.gov/oact/babynames/names.zip` return `403 Forbidden` (Akamai WAF) from standard Python/curl/Colab clients. Therefore `training/data.py` fetches SSA 1880-2024 from the MIT GitHub mirror `dxdc/babynames` (`raw/yob1880.txt`..`yob2024.txt` inside `main.zip`), falling back to `hackerb9/ssa-baby-names/main/alldata.txt` if needed.
2. Tzioumis (2018) requires `?format=original` + `GET`: Harvard Dataverse returns `403` on `HEAD` and serves a 452-byte `.tab` stub without `?format=original`. Always use `GET https://dataverse.harvard.edu/api/access/datafile/3078263?format=original` and parse Excel sheet `Data` (columns: `firstname`, `obs`, `pcthispanic`, `pctwhite`, `pctblack`, `pctapi`, `pctaian`, `pct2prace`; percentages on a `0-100` scale). Tzioumis (2018) is reserved as an external OOD evaluation benchmark (mortgage applicants) and excluded from training.
3. Census 2020 `.xlsx` format and differential privacy:
   - All three `Names2020_*.xlsx` files have 2 title/blank rows, with the column header on row 3 (`skiprows=2` in pandas/openpyxl) and data starting on row 4.
   - Verified columns (First/Last RaceHispanic): `FIRST NAME` (or `LAST NAME`), `RANK`, `FREQUENCY (COUNT)`, `PROPORTION PER 100,000 POPULATION`, `CUMULATIVE PROPORTION`, `NON-HISPANIC OR LATINO WHITE ALONE`, `NON-HISPANIC OR LATINO BLACK OR AFRICAN AMERICAN ALONE`, `NON-HISPANIC OR LATINO AMERICAN INDIAN AND ALASKA NATIVE ALONE`, `NON-HISPANIC OR LATINO ASIAN AND NATIVE HAWAIIAN AND OTHER PACIFIC ISLANDER ALONE`, `NON-HISPANIC OR LATINO TWO OR MORE RACES`, `HISPANIC OR LATINO ORIGIN`.
   - Verified columns (FirstNames Sex): `FIRST NAME`, `RANK`, `FREQUENCY (COUNT)`, `PROPORTION PER 100,000 POPULATION`, `CUMULATIVE PROPORTION`, `MALE`, `FEMALE`.
   - Values are non-negative integer counts produced under the 2020 Census TopDown Disclosure Avoidance System (negative noisy cells clipped to `0` in the standard files; raw `*_WithNegatives.xlsx` exist for macro totals). Each row's 5-class counts are normalized by their row sum (adding Dirichlet smoothing $\epsilon = 0.5$ only when row sum $< 50$, else direct ratio) to produce probability targets.
4. Census 2010 `(S)` suppressed cells: `Names_2010Census.csv` has columns `name,rank,count,prop100k,cum_prop100k,pctwhite,pctblack,pctapi,pctaian,pct2prace,pcthispanic` where cells with $<5$ individuals are masked as `"(S)"`. Suppressed mass is reconstructed by computing the residual $r = \max(0, 100 - \sum_{\text{obs}} \text{pct}_k)$, distributing $r$ across the suppressed classes proportional to US 2010 national priors (or uniformly if tiny), and renormalizing to `1.0`.
5. Rosenman, Olivella & Imai (2023) naming convention and frequency recovery:
   - Built from voter files across 6 US states (`AL`, `FL`, `GA`, `LA`, `NC`, `SC`).
   - Do not confuse the two table types: `*_nameRaceProbs.tab` (`id=7060179`, `7060183`, `7060187`) stores $P(\text{race} \mid \text{name})$ (rows sum to 1.0; columns `name, whi, bla, his, asi, oth`), while `*_raceNameProbs.tab` (`id=7060181`, `7060185`, `7060189`) stores $P(\text{name} \mid \text{race})$ (columns sum to 1.0).
   - Using the 6-state empirical marginal race shares $\pi^{\text{6st}} \approx [0.64, 0.21, 0.11, 0.02, 0.02]$ (or 2020 US national priors $\pi^{\text{US}}$ for prior-corrected reweighting), compute:
     $$P(n) = \sum_{r=1}^{5} \pi_r \, P(n \mid r)$$
     and apply Bayes prior-shift correction from 6-state southern voter priors to 2020 US National Census priors ($\pi^{\text{US}} = [0.5784, 0.1205, 0.1873, 0.0613, 0.0525]$ for `[white, black, hispanic, api, other]`):
     $$P_{\text{US}}(r \mid n) = \frac{\pi^{\text{US}}_r \, P(n \mid r)}{\sum_{r'=1}^{5} \pi^{\text{US}}_{r'} \, P(n \mid r')}$$
     This removes the Southern-state Black/White skew and under-representation of API and Hispanic voters in Rosenman et al. (2023) before training.
6. NCSBE 2026 voter file parsing and filtering:
   - Tab-delimited (`\t`), Latin-1/UTF-8 safe reading; filters out masked county-review rows containing `#` in name fields and confidential records (`confidential_ind == 'Y'`).
   - Verified fields from `layout_ncvoter.txt` (updated Feb 2, 2026): `first_name`, `middle_name`, `last_name`, `name_suffix_lbl`, `race_code`, `ethnic_code`, `gender_code`, `birth_year`.
   - For training, keep rows with non-empty `(first_name, last_name)`. For race, require `ethnic_code == 'HL'` (Hispanic) OR (`ethnic_code == 'NL'` AND `race_code in {'W','B','A','P','I','M','O'}`). Drop `race_code == 'U'` or `ethnic_code == 'UN'` (unless `ethnic_code == 'HL'`). For gender, keep `gender_code in {'F', 'M'}` and mask out `'U'` in the multi-task gender loss.
   - Importance reweighting for geographic prior shift computes empirical class priors $\hat{\pi}^{\text{NC}}$ in the cleaned NCSBE training split and applies importance weights $w_r = \pi^{\text{US}}_r / \hat{\pi}^{\text{NC}}_r$ (clipped to `[0.3, 4.0]` for variance stability) alongside Census 2020 Bayes-Composed Joint Pairs (§4.4) so the model's marginal prediction distribution matches the 2020 US national population.
7. Living-population cohort weighting for SSA gender: Historical SSA counts (1880-1940) give outdated male priors to names that shifted female (*Ashley*, *Leslie*, *Madison*, *Courtney*, *Lauren*, *Aubrey*, *Kelly*, *Shannon*). Each SSA birth year $y \in [1880, 2024]$ is weighted by a US living-population survival weight ($w(y) = 1.0$ for $y \ge 1955$, exponential decay $\exp(-0.08(1955 - y))$ for $y < 1955$) and combined with 2020 Census First Names by Sex (53,616 living-population names).
8. `nomquamgender` cleaning note: Keys in `name_data.json` contain occasional HTML entities (e.g., `&#26519;`, `&amp;me`). Filter to normalized alphabetic strings matching `src/normalize.rs` before using as an external gender OOD benchmark.

## 3. Target taxonomies and cross-dataset mapping

### 3.1 US race/ethnicity taxonomy comparison

| Granularity | Classes | Coverage across datasets | Pros | Cons | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 4-class | `white`, `black`, `hispanic`, `api` | All datasets (drops AIAN + 2+ races) | Simplest; matches legacy `rethnicity` / `ethnicolr` Census 4-class | Omits ~5.25% of the US population (AIAN + Multiracial); breaks probability calibration on national datasets and `wru`/Rosenman benchmarks. | Reject |
| 5-class (OMB / BISG standard) | `white`, `black`, `hispanic`, `api`, `other` | Full lossless alignment across Census 2020, Census 2010, Rosenman (2023), NCSBE, and Tzioumis (2018) | Matches `wru`, Rosenman et al. 2023 *Scientific Data*, and `ethnicolr2` 5-class; absorbs `aian + 2prace + other` so probabilities sum to 1.0 over the full US population. | Combines AIAN (~0.7% US) and Two-or-More-Races (~4.5% US) into `other`. | Canonical standard |
| 6-class (full Census surname) | `white`, `black`, `hispanic`, `api`, `aian`, `2prace` | Census 2020, Census 2010, Tzioumis, NCSBE; incompatible with Rosenman (2023) | Matches raw Census surname columns verbatim. | Incompatible with Rosenman et al.'s 5-class 6-state voter dataset (338k surnames + 136k first names); `2prace` is nearly uniform across surnames, causing Macro-F1 collapse without geography. | Reject |

Canonical 5-class US race/ethnicity index order:

| Index | Canonical label | OMB / US Census definition | 2020 US national prior ($\pi^{\text{US}}$) |
| :-: | :--- | :--- | --: |
| `0` | `white` | Non-Hispanic White alone | `0.5784` |
| `1` | `black` | Non-Hispanic Black or African American alone | `0.1205` |
| `2` | `hispanic` | Hispanic or Latino (of any race) | `0.1873` |
| `3` | `api` | Non-Hispanic Asian alone + Native Hawaiian and Other Pacific Islander alone | `0.0613` |
| `4` | `other` | Non-Hispanic American Indian/Alaska Native alone + Two or More Races + Some Other Race alone | `0.0525` |

Dataset-to-taxonomy mapping:

| Source dataset | `0: white` | `1: black` | `2: hispanic` | `3: api` | `4: other` | Dropped / masked |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Census 2020 (First & Last) | `NON-HISPANIC ... WHITE ALONE` | `NON-HISPANIC ... BLACK ... ALONE` | `HISPANIC OR LATINO ORIGIN` | `NON-HISPANIC ... ASIAN AND NHPI ALONE` | `AIAN ALONE` + `TWO OR MORE RACES` | None |
| Census 2010 Surnames | `pctwhite` | `pctblack` | `pcthispanic` | `pctapi` | `pctaian` + `pct2prace` | `(S)` imputed via residual |
| Rosenman et al. (2023) | `whi` | `bla` | `his` | `asi` | `oth` | Prior-adjusted to $\pi^{\text{US}}$ |
| NCSBE Voter File (2026) | `ethnic='NL' & race='W'` | `ethnic='NL' & race='B'` | `ethnic='HL'` (any `race`) | `ethnic='NL' & race in {'A','P'}` | `ethnic='NL' & race in {'I','M','O'}` | `race='U'` or (`ethnic='UN'` & `ethnic!='HL'`) |
| Tzioumis (2018) (OOD eval) | `pctwhite` | `pctblack` | `pcthispanic` | `pctapi` | `pctaian` + `pct2prace` | None |

### 3.2 Gender taxonomy and uncertainty handling

Following Van Buskirk, Clauset & Larremore (2023, *nomquamgender*), `name2demo` models name-associated administrative gender probability $p_f = P(\text{female} \mid \text{name}) \in [0, 1]$ and $p_m = 1 - p_f$, not self-identified gender identity.

| Index | Canonical label | Probability field | Hard label rule (with configurable `threshold`, default `0.5`) |
| :-: | :--- | :--- | :--- |
| `0` | `female` | `prob_female` | `"female"` if `prob_female >= threshold` (and `prob_female >= prob_male`) |
| `1` | `male` | `prob_male` | `"male"` if `prob_male >= threshold` (and `prob_male > prob_female`) |
| N/A | `unknown` | `confidence = max(prob_female, prob_male)` | `"unknown"` if `confidence < threshold` (active when caller sets `threshold > 0.5`, e.g., `threshold=0.7` or `0.8` for unisex abstention); `null` if input is null or empty. |

For regressions, group shares, and disparity audits, use the calibrated continuous probabilities (`prob_female`, `prob_white`, ..., `prob_other`) directly. Under calibration, probability-weighted averages are unbiased, whereas hard argmax thresholding introduces attenuation and majority-class amplification bias. When discrete labels are required, pass `threshold=0.7` (gender) or check `confidence` to flag unisex names (*Taylor, Jordan, Casey, Riley, Avery, Morgan, Alex*) as `"unknown"`.

## 4. Neural architecture (`NameTransformer` / `name2demo-v1`) and Rust ONNX specification

### 4.1 Unified multi-task model

`name2demo` ships one unified multi-task `NameTransformer` ONNX model (`name2demo-v1`, stored as `name2demo.onnx`) instead of separate gender and race models:

1. Cross-cultural gender disambiguation via surname context: Passing `(first, last)` lets the gender head use surname cultural priors for cross-cultural first names (*Andrea Rossi* vs. *Andrea Smith*; *Nikita Petrov* vs. *Nikita Patel*; *Jean Moreau* vs. *Jean Johnson*; *Simone Bianchi* vs. *Simone Williams*).
2. Shared subword representations: Subword morphemes (prefixes, suffixes, stems, and transliteration patterns across Spanish, Chinese Pinyin, Korean, Vietnamese, South Asian, Slavic, Arabic, and Anglo-Celtic names) carry signal for both US race/ethnicity and cultural gender priors.
3. Single-pass joint inference and smaller wheel: Calling `predict(first, last)` runs one ONNX forward pass returning both `gender_probs` and `race_probs`, packing 3.63M parameters into a 7.05 MB `fp16_weights` ONNX file.
4. Single-field inputs via structured `[MASK]` field dropout: `(first, last)`, `(last only)`, and `(first only)` are trained with matching `[MASK]` tokens and dedicated learned task queries (`q_gender`, `q_race`) in the attention pooling layer.

### 4.2 Unigram subword tokenizer and input tensor contract

All inputs pass through `src/normalize.rs` (NFKD Unicode diacritic and ligature folding, lowercase ASCII, honorific/suffix stripping, whitespace collapse), yielding normalized strings over `[a-z '\-]`.

Instead of character-level tokenization (which yields longer `L <= 48` sequences and needs Conv1d stems), `NameTransformer` uses a Unigram Subword Tokenizer (SentencePiece family, `VOCAB_SIZE = 4096`) trained on the normalized US name corpus (Census 2020 + Rosenman + SSA + WGND):

1. Special tokens and base alphabet (0% OOV):
   - `0 = [PAD]`, `1 = [CLS]`, `2 = [SEP]`, `3 = [EOS]`, `4 = [MASK]`, `5 = [UNK]`
   - All single normalized ASCII characters (`a-z`, `' '`, `'-'`, `'\''`) stay in the vocabulary so any typo, foreign transliteration, or unseen name decomposes with 0% OOV.
   - The remaining ~4,061 slots hold frequent name subwords (`-ez`, `-son`, `-ski`, `-ova`, `-chen`, `-patel`, `mc`, `al-`, `de `, `mar`, `ia`, `andr`, `rodrig`, `uez`, etc.).
2. Deterministic Viterbi DP decoder (`tokenizer.json`, ~88 KB embedded in Rust):
   - Given `piece -> (id, log_prob)` in `tokenizer.json`, Viterbi DP finds $\arg\max_{t_1\dots t_k} \sum_j \log P(t_j)$ with deterministic tie-breaking (longer piece first, then lower token ID).
   - Because personal names are $\le 32$ chars, exact Viterbi DP takes ~40 lines of zero-dependency Rust executing in `< 300 ns/name` with bit-for-bit parity against Python (`training/tokenizer_golden.json`).
3. Shorter sequence lengths (`MAX_SEQ_LEN = 24`):
   - Typical US names like `"maria garcia"` tokenize into 6-8 tokens (`[CLS] mar ia [SEP] gar cia [EOS]`), fitting in Rust length bucket `L = 10` (vs. `L = 16-48` for character encoders), reducing attention FLOPs by 3x-9x.

Segment IDs (`NUM_SEGMENTS = 4`) and sequence formatting (`MAX_SEQ_LEN = 24`):

- `segment_id = 0`: Special tokens (`[CLS]`, `[SEP]`, `[EOS]`)
- `segment_id = 1`: First-name subword tokens (or `[MASK]` when first name is omitted)
- `segment_id = 2`: Last-name subword tokens (or `[MASK]` when last name is omitted)
- `segment_id = 3`: Padding positions (`[PAD]`)

Truncation limits: `MAX_FIRST_TOKENS = 10`, `MAX_LAST_TOKENS = 11`, giving worst-case unpadded length `1 ([CLS]) + 10 + 1 ([SEP]) + 11 + 1 ([EOS]) = 24 = MAX_SEQ_LEN`.

| Input mode | Token sequence (`input_ids`) | `segment_ids` | `attention_mask` (`f32`) |
| :--- | :--- | :--- | :--- |
| Joint `(first, last)` | `[CLS] f_1..f_m [SEP] l_1..l_n [EOS] [PAD]*` | `0 1..1 0 2..2 0 3*` | `1.0 ... 1.0 0.0*` |
| First only `(first, None)` | `[CLS] f_1..f_m [SEP] [MASK] [EOS] [PAD]*` | `0 1..1 0 2 0 3*` | `1.0 ... 1.0 0.0*` |
| Last only `(None, last)` | `[CLS] [MASK] [SEP] l_1..l_n [EOS] [PAD]*` | `0 1 0 2..2 0 3*` | `1.0 ... 1.0 0.0*` |
| Both empty / null | Bypassed in Rust before ONNX, returns `null` | N/A | N/A |

### 4.3 `NameTransformer` (`name2demo-v1`) architecture

Follows the modern Transformer encoder layout used in ModernBERT, Qwen3, Gemma-3, and OLMo-2, without convolutions or RNNs:

```mermaid
flowchart TD
    IN["input_ids (B,L) + segment_ids (B,L) + attention_mask f32 (B,L) [L <= 24]"] --> EMB["TokEmb(4096,192) + SegEmb(4,192) + RMSNorm"]
    EMB --> BLK["6x Modern Transformer Encoder Blocks (d=192, n_heads=6, d_head=32, d_ff=512)"]
    subgraph BLK_INNER ["Each NameTransformer Block (ModernBERT / Qwen3 / Gemma-3 Style)"]
        direction TB
        B1["1. Pre-RMSNorm -> Q/K/V Projections -> QK-RMSNorm + RoPE(theta=1000)"]
        B2["2. Multi-Head Self-Attention: softmax(Q K^T / sqrt(32) + mask) @ V -> W_o + LayerScale + Residual"]
        B3["3. Pre-RMSNorm -> SwiGLU FFN: W_down(SiLU(W_gate(u)) * W_up(u)) + LayerScale + Residual"]
        B1 --> B2 --> B3
    end
    BLK --> FNORM["Final RMSNorm -> h (B, L, 192)"]
    FNORM --> XPOOL["Task-Query Multi-Head Attention Pooling (q_gender, q_race over K,V of h)"]
    FNORM --> CLS["h[:, 0, :] ([CLS] token)"]
    XPOOL --> GHEAD["Concat(pool_gender, cls) (384) -> Linear(96) -> SiLU -> Linear(2) -> /T_gender -> Softmax"]
    CLS --> GHEAD
    XPOOL --> RHEAD["Concat(pool_race, cls) (384) -> Linear(96) -> SiLU -> Linear(5) -> /T_race -> Softmax"]
    CLS --> RHEAD
    GHEAD --> GOUT["gender_probs: f32 (B, 2) [female, male]"]
    RHEAD --> ROUT["race_probs: f32 (B, 5) [white, black, hispanic, api, other]"]
```

Modern Transformer design choices:

1. Pre-RMSNorm (`eps = 1e-6`) + LayerScale (`init = 0.1`): Pre-normalization before both Attention and SwiGLU FFN, plus an Embedding RMSNorm and Final RMSNorm. Decomposes into 5 opset-17 ONNX ops (`Mul`, `ReduceMean`, `Add`, `Sqrt`, `Div`) with no custom ops.
2. Multi-Head Self-Attention with QK-RMSNorm and Half-Rotation RoPE (`theta = 1000.0`):
   - 6 heads x `head_dim = 32` (`192` total, even head dim so RoPE half-dim is `16`).
   - QK-RMSNorm (per-head RMSNorm on `Q` and `K` prior to RoPE) keeps attention logits conditioned across 2-token to 24-token names and stabilizes FP16 weight storage.
   - Precomputed Half-Rotation RoPE (`rope_cos` / `rope_sin` constant buffers `(1, 1, 24, 16)` sliced dynamically to `L`, `ROPE_THETA = 1000.0` tuned to `MAX_SEQ_LEN = 24`) using pure opset 17 ops (`Slice`, `Mul`, `Sub`, `Add`, `Concat`).
   - Additive attention mask $M = (1.0 - \text{attention\_mask}) \times (-10^4)$ avoids `-inf` NaNs and PyTorch SDPA custom ops during ONNX export.
3. SwiGLU FFN (`d_ff = 512`, bias-free): Three-matrix gated FFN (`W_down(SiLU(W_gate(u)) * W_up(u))`, multiple of 32 for AVX2/NEON/TensorCore throughput).
4. Task-query attention pooling + baked temperature scaling: Two learned task queries $Q_{\text{task}} = [q_{\text{gender}}; q_{\text{race}}] \in \mathbb{R}^{2 \times 192}$ perform 6-head masked cross-attention over the sequence $h$, concatenated with `h[:, 0, :]` (`[CLS]`, 384-dim) -> `Linear(384->96) -> SiLU -> Linear(96->C)` -> multiplied by baked post-hoc inverse temperature scalar `inv_temp` -> `Softmax`.

Layer-by-layer parameter, FLOP, and ONNX size budget:

| Stage | Tensor / layer specification | Parameters | Share |
| :--- | :--- | --: | --: |
| Token Embedding | `Embedding(4096, 192)` (Unigram Subword) | `786,432` | 21.7% |
| Segment Embedding | `Embedding(4, 192)` (`special, first, last, pad`) | `768` | 0.0% |
| Embed RMSNorm | `RMSNorm(192)` | `192` | 0.0% |
| 6x Block: Multi-Head Self-Attention | `6 × [Pre-RMSNorm(192) + Q/K/V/O(192×192) + QK-RMSNorm(2×32) + LayerScale(192)]` | `887,424` | 24.4% |
| 6x Block: SwiGLU FFN (`d_ff=512`) | `6 × [Pre-RMSNorm(192) + 3×(192×512) + LayerScale(192)]` | `1,771,776` | 48.8% |
| Final Norm + Task Attention Pooling | `RMSNorm(192) + 2×Queries(192) + K/V/O(192×192)` | `111,168` | 3.1% |
| Gender Head | `Linear(384->96)+b + Linear(96->2)+b` | `37,154` | 1.0% |
| US Race Head | `Linear(384->96)+b + Linear(96->5)+b` | `37,445` | 1.0% |
| Total trainable parameters | `NameTransformer` (`name2demo-v1`) | `3,632,359` | 100.0% |
| Non-trainable buffers | `rope_cos`, `rope_sin` `(1, 1, 24, 16)` + `inv_temp_{gender,race}` FP32 | `770` (3.0 KB) | N/A |

| Export precision | ONNX file size | Compute cost (`L=10` typical / `L=16` long) | Verified parity vs. PyTorch | Notes |
| :--- | --: | --: | --: | :--- |
| `fp16_weights` (shipped) | 7.05 MB (+ ~88 KB `tokenizer.json`) | 55.3 / 88.8 MFLOPs/name | `max_abs_diff <= 2.2e-4` (`100%` argmax agreement, `tract_friendly=True`, `ort_compatible=True`) | Primary shipped artifact; `tract-onnx` constant-folds `Constant(FP16) -> Cast(FP32)` once at startup for native FP32 AVX2/NEON execution. |
| FP32 (reference) | 13.97 MB | 55.3 / 88.8 MFLOPs/name | `< 3e-7` | Used during training and parity verification (`fp16_weights` vs `fp32`). |
| `int8_weights` (per-channel dequant) | ~3.6 MB | 55.3 / 88.8 MFLOPs/name | `< 1e-3` | Optional smaller fallback (`tract_friendly=True`). |

### 4.4 Training, anti-leakage split, and calibration recipe (Colab A100)

#### 1. Multi-source training mixture and US national prior alignment

Training combines five supervision streams in a multi-task loader (with task masks `has_gender`, `has_race` and `sample_weight`):

| Stream | Mode | Tasks supervised | Target type | Weighting / prior alignment |
| :--- | :--- | :--- | :--- | :--- |
| A. Real joint records (NCSBE 2026) | `(first, last)` + 25% random field dropout | Gender + race | Hard label (label smoothing $\epsilon=0.02$) | Per-class importance weight $w_r = \text{clip}(\pi^{\text{US}}_r / \hat{\pi}^{\text{NC}}_r, 0.3, 4.0)$ so NC skew does not bias national priors; sub-linear unique-pair deduplication ($w \propto c^{0.5}$). |
| B. Census 2020 Bayes-composed joint pairs | `(first, last)` | Gender + race | Bayes soft posterior $P_{\text{US}}(r \mid f, l) \propto \pi^{\text{US}}_r P_{2020}(f\mid r) P_{2020}(l\mid r)$ + Census 2020 Sex soft $P(\text{sex}\mid f)$ | Sampled online across GPU/CPU workers to generate US Hispanic, API, White, Black, and Other `(first, last)` pairs matching 2020 US national priors. |
| C. Marginal race distributions (Census 2020 First + Last, Census 2010 Last, Rosenman 2023 First + Last prior-adjusted to $\pi^{\text{US}}$) | `(first, [MASK])` and `([MASK], last)` | Race only (`has_gender=0`) | Soft distribution (KL Divergence) | Sub-linear population weight $w(n) \propto \log(1 + \text{count}(n))$ or $\text{count}(n)^{0.35}$ balancing frequent US names and long-tail surnames. |
| D. US living-population gender marginals (Census 2020 First Sex + living-weighted SSA 1880-2024) | `(first, [MASK])` | Gender only (`has_race=0`) | Soft distribution (Binary KL Divergence) | Census 2020 Sex (53.6k living US residents) + survival-weighted SSA (104k names, emphasizing 1955-2024 births). |
| E. International gender marginals (WIPO WGND 2.0) | `(first, [MASK])` | Gender only (`has_race=0`) | Soft/hard distribution (filtered to normalized ASCII) | ~10% of gender batches so rare East Asian, South Asian, Middle Eastern, African, and Eastern European names generalize without overriding US conventions (*Andrea*, *Robin*, *Shannon*). |

#### 2. Name-disjoint anti-leakage evaluation split

To avoid random row-level leakage where `"garcia"` or `"smith"` appears in both train and test, `name2demo` enforces a hash-based name-disjoint split across all datasets:
- Compute `h_first = blake2b(norm_first) % 100` and `h_last = blake2b(norm_last) % 100`.
- Train: `h_first < 85` AND `h_last < 85` (for joint pairs); `< 85` for single-field marginals.
- Validation and calibration: `85 <= h < 92` (unseen names used for early stopping and post-hoc temperature scaling).
- In-distribution unseen-name test: `h >= 92` (unseen surnames and unseen first names across Census 2020, Rosenman, NCSBE, SSA).
- In-distribution seen-name real-world test: held-out NCSBE voters measuring real-world deployment accuracy on common and rare names.
- External zero-shot OOD benchmarks (excluded from training):
  1. Tzioumis (2018): 4,250 HMDA mortgage applicant first names (Race KL, Brier, ECE, Macro-F1).
  2. `nomquamgender`: cleaned cultural-consensus gender probabilities (Gender Brier, ECE, AUROC, F1).

#### 3. Loss function, augmentation, optimization, and post-hoc calibration

- Multi-task loss:
  $$\mathcal{L} = \lambda_{\text{race}} \cdot \mathbb{1}_{\text{has\_race}} \cdot D_{\text{KL}}(q_{\text{race}} \,\|\, p_{\text{race}}) + \lambda_{\text{gender}} \cdot \mathbb{1}_{\text{has\_gender}} \cdot D_{\text{KL}}(q_{\text{gender}} \,\|\, p_{\text{gender}})$$
  with $\lambda_{\text{race}} = 1.0$, $\lambda_{\text{gender}} = 0.8$ (for hard labels, $q$ is the label-smoothed one-hot distribution).
- On-the-fly data augmentation (train only):
  - Structured field dropout: on joint `(first, last)` records, drop `first -> [MASK]` with prob `0.20` and `last -> [MASK]` with prob `0.20` (for gender-only inputs, drop `last` `0.50` of the time).
  - Typo and formatting noise (prob `0.08`): random single-char typo/transposition, truncated first initial (`"j"` + surname), hyphenated compound surname concatenation (`"smith-jones"`), or space-separated compound first name (`"mary ann"`).
- Optimizer and schedule (Colab A100 BF16):
  - `MuonAdamW`: Newton-Schulz orthogonalized Muon updates on 2D hidden Transformer matrices paired with AdamW (`betas = (0.9, 0.95)`, zero weight decay on embeddings, RMSNorm, LayerScale, and biases); gradient clipping `1.0`, BF16 AMP, `batch_size = 4096`, linear warmup + cosine decay, US-2020 IPF prior alignment, and EMA weight averaging (`decay = 0.999`).
- Post-hoc damped-Newton temperature scaling:
  Freeze EMA weights; optimize scalar $T_{\text{gender}} > 0$ and $T_{\text{race}} > 0$ via damped Newton-Raphson minimizing NLL on the US-prior-weighted validation set (shipped `name2demo-v1` values: `T_gender = 1.0265`, `T_race = 1.0373`, verified across `(first, last)`, `(last only)`, and `(first only)` modes). Bake `1.0 / T_gender` and `1.0 / T_race` as scalar ONNX `Mul` constants before `Softmax`.

#### 4. Target quality thresholds

- US Race (5-class, US-prior-weighted joint test): Macro-F1 `> 0.72` (overall weighted F1 `> 0.84`), Brier score `< 0.22`, ECE `< 0.015` (15-bin).
- US Race (last-only Census 2020 held-out surnames): Weighted KL divergence `< 0.25`, ECE `< 0.02`.
- Gender (Census 2020 + SSA held-out + NCSBE): AUROC `> 0.985`, Macro-F1 `> 0.945`, Brier score `< 0.045`, ECE `< 0.010`.

### 4.5 Rust ONNX runtime evaluation: `tract-onnx` vs. `ort`

| Criterion | `tract-onnx` `0.23.11` (Pure Rust) | `ort` `2.0.0-rc.15` (C++ ONNX Runtime bindings) |
| :--- | :--- | :--- |
| Packaging and install | Single self-contained Rust `.so`/`.pyd` wheel (~11-12 MB total including 7.05 MB ONNX and compressed Census assets). Passes `auditwheel` (`manylinux`), `delocate` (macOS arm64/x86_64), Windows MSVC, and `musllinux`. | Requires bundling 25-45 MB platform-specific `libonnxruntime` C++ shared libraries (`auditwheel`/`delocate` + `load-dynamic` + `ORT_DYLIB_PATH`), or pulling a ~30 MB `onnxruntime` Python dependency. Pre-release `2.0.0-rc.15` API churn. |
| Offline / embedded model | Native `include_bytes!()` with no runtime filesystem or network I/O. | Native `commit_from_memory()`, still needs `libonnxruntime` shared library on disk. |
| Opset 17 support | Full support for the 15-op opset-17 allowlist (avoids opset-18 `ReduceMean` input-axes schema change). | Full opset 17-21 support. |
| CPU throughput and SIMD | `tract-linalg` includes x86_64 AVX2/FMA and ARM64 NEON GEMM microkernels. Combined with deduplication, length-bucketed plans (`L=10, 16, 24`), and Rayon threads, scores 1M rows in ~0.5-1.3s on CPU. | ~1.5-2.5x faster on dense GEMMs (MLAS/AVX-512), plus optional CUDA/CoreML EPs, useful mainly for >10M-param server models. |
| Compile and maintenance risk | Pure Cargo build; deterministic cross-compilation. | C++ binary download and ABI mismatch risks across OSes. |

Decision: `tract-onnx` (`0.23.11`) is the built-in Rust runtime for `pip install name2demo`.

ONNX export and Rust execution contract:

- ONNX opset: Opset `17` (exported with `dynamo=False` in PyTorch 2.x; avoids the opset-18 `ReduceMean` axes-as-input schema change).
- Allowed ONNX operators (pure-Transformer opset-17 allowlist, `tract_ok=True` & `ort_ok=True`):
  `Gather`, `MatMul`, `Add`, `Sub`, `Mul`, `Div`, `Sqrt`, `Sigmoid`, `ReduceMean` (opset-17 static attribute `axes`), `Softmax`, `Transpose`, `Reshape`, `Slice`, `Concat`, `Cast` (FP16 constant -> FP32, folded once at load time). Excludes `Conv`, `LSTM`, `GRU`, `LayerNormalization`, `Gelu`, `Where`, `Expand`, `ScatterND`, `NonZero`, `Loop`, `DynamicQuantizeLinear`, and custom SDPA ops.
- ONNX graph inputs:
  1. `input_ids`: `int64`, shape `[batch, seq_len]` (`batch >= 1`, `1 <= seq_len <= 24`)
  2. `segment_ids`: `int64`, shape `[batch, seq_len]`
  3. `attention_mask`: `float32`, shape `[batch, seq_len]` (`1.0` for active tokens, `0.0` for `[PAD]`)
- ONNX graph outputs:
  1. `gender_probs`: `float32`, shape `[batch, 2]`, calibrated `[prob_female, prob_male]`, rows sum to `1.0`
  2. `race_probs`: `float32`, shape `[batch, 5]`, calibrated `[prob_white, prob_black, prob_hispanic, prob_api, prob_other]`, rows sum to `1.0`
- Rust execution pipeline (`src/tokenizer.rs` & `src/model.rs`):
  1. Load once via `OnceLock` from embedded `include_bytes!("../assets/tokenizer.json")` (~88 KB) and `include_bytes!("../assets/name2demo.onnx")` (7.05 MB `fp16_weights`).
  2. Compile 3 length-bucketed `tract` optimized plans from the ONNX file at startup (~230 ms total; `Constant(FP16)->Cast(FP32)` and RoPE `Slice` constants fold statically once):
     - Bucket S: `seq_len = 10` (covers ~80-85% of US names, e.g., `[CLS] mar ia [SEP] gar cia [EOS]` = 7 subwords)
     - Bucket M: `seq_len = 16` (covers ~14-18% longer or compound names)
     - Bucket L: `seq_len = 24` (covers remaining ~1-3% long hyphenated names)
  3. Deduplicate normalized inputs using `ahash` (`src/dedup.rs`) so repeated names run inference once.
  4. Tokenize via exact Viterbi DP (`src/tokenizer.rs`, `< 300 ns/name`), bucket unique names into `L = 10 / 16 / 24`, chunk into micro-batches of `128`, execute across Rayon worker threads (`par_chunks`), and scatter `[f32; 2]` / `[f32; 5]` predictions back into contiguous Arrow/Polars buffers or Python lists/dicts.

Numerical parity gate: PyTorch FP32 vs. ONNX Runtime and Rust `tract-onnx` across diverse test names (joint, first-only, last-only, Unicode, hyphens, max-length) passes `max_abs_diff < 5e-4` (`fp16_weights`, verified `<= 2.2e-4`) and `< 1e-5` (`fp32`, verified `< 3e-7`).

## 5. Python, Polars, pandas, file I/O, and CLI API (`name2demo`)

All frontends call the same multithreaded Rust engine:
1. Data pipelines: zero-copy Polars expressions (`pyo3-polars`, `DataFrame`, `LazyFrame`, streaming) and vectorized pandas `Series`/`DataFrame` accessors.
2. Social-science workflows: one-line file I/O (`predict_file` for CSV/TSV/Parquet/NDJSON/Excel/Stata `.dta`), column auto-detection, messy `full_name` splitting (`"Smith, John A."`, `"Dr. María De La Cruz Jr."`), flat output columns, and the `name2demo` CLI.

### 5.1 Output schema contract

Polars expression outputs (`pl.Struct`, zero-copy columnar):

- `predict_gender(...)` returns `pl.Struct`:
  ```python
  {
      "gender": pl.String,        # "female" | "male" | "unknown" (if threshold > 0.5) | null
      "prob_female": pl.Float32,  # calibrated P(female | name)
      "prob_male": pl.Float32,    # calibrated P(male | name) = 1 - prob_female
      "confidence": pl.Float32,   # max(prob_female, prob_male)
  }
  ```
- `predict_race(...)` returns `pl.Struct`:
  ```python
  {
      "race": pl.String,          # "white" | "black" | "hispanic" | "api" | "other" | "unknown" | null
      "prob_white": pl.Float32,
      "prob_black": pl.Float32,
      "prob_hispanic": pl.Float32,
      "prob_api": pl.Float32,
      "prob_other": pl.Float32,
      "confidence": pl.Float32,   # max(prob_white, ..., prob_other)
      # plus "geo_level": pl.String when include_geo_level=True
  }
  ```
- `predict(...)` (single forward pass) returns `pl.Struct` combining:
  `gender, prob_female, prob_male, gender_confidence, race, prob_white, prob_black, prob_hispanic, prob_api, prob_other, race_confidence` (plus `geo_level` when `include_geo_level=True`).

Call `.struct.unnest()` in Polars; flat DataFrame, pandas, and `predict_file` helpers unpack these fields into top-level columns automatically.

### 5.2 Polars API (`pyo3-polars`)

```python
import polars as pl
import name2demo

df = pl.DataFrame({
    "first": ["María", "Wei", "DeAndre", "Andrea"],
    "last":  ["De La Cruz", "Chen", "Washington", "Rossi"],
    "tract": ["37063000101", "06037207303", "37063001501", "36061013700"],
    "age":   [30, 45, 22, 61],
    "sex":   ["F", "M", "M", "M"],
})

# 1. Functional Polars expressions (DataFrame & LazyFrame)
out = df.with_columns(
    name2demo.predict_gender(pl.col("first"), pl.col("last")).alias("g"),
    name2demo.predict_race(
        pl.col("first"), pl.col("last"),
        tract=pl.col("tract"), age=pl.col("age"), sex=pl.col("sex"), include_geo_level=True,
    ).alias("r"),
).unnest("g", "r")

# 2. Single-pass joint prediction
out = df.with_columns(
    name2demo.predict(pl.col("first"), pl.col("last"), tract=pl.col("tract")).alias("demo")
).unnest("demo")

# 3. Polars Expr namespace accessor (.name2demo.*)
out = df.lazy().with_columns(
    pl.col("first").name2demo.predict_gender(threshold=0.7).alias("g"),
    pl.col("last").name2demo.predict_race().alias("r"),
    pl.col("first").name2demo.predict_race(last=pl.col("last"), tract="tract").alias("r_full"),
).collect()

# 4. Single full-name column (auto-split in Rust)
authors = pl.DataFrame({"author": ["Smith, John A.", "Dr. Elena García-López Jr."]})
authors.with_columns(
    pl.col("author").name2demo.predict_from_full_name().alias("demo")
).unnest("demo")
```

### 5.3 Pandas API

Registered automatically when `pandas` is installed (`try: import pandas` guard; `pandas` is an optional extra `pip install name2demo[pandas]`):

```python
import pandas as pd
import name2demo

df = pd.DataFrame({
    "first_name": ["Ada", "José", "Aaliyah"],
    "last_name":  ["Lovelace", "Nuñez", "Brooks"],
    "tract":      ["36061013700", "06037207303", "37063001501"],
})

# 1. Functional API accepting pd.Series -> returns pd.DataFrame aligned to input index
g_df = name2demo.predict_gender(df["first_name"])
r_df = name2demo.predict_race(df["first_name"], df["last_name"], tract=df["tract"])

# 2. Pandas Series & DataFrame accessors (.name2demo.*)
g_df = df["first_name"].name2demo.predict_gender(threshold=0.7)
full = df.name2demo.predict(first="first_name", last="last_name", auto_geo=True)
full = df.name2demo.predict_race("first_name", "last_name", tract="tract", include_geo_level=True)
```

Pandas `Series` values pass directly to the Rust PyO3 batch engine (`predict_race_batch_py` / `predict_both_batch_py`) and return index-aligned columns without Python row loops.

### 5.4 Scalar and sequence API

```python
# Single string -> dict
name2demo.predict_gender("María")
name2demo.predict_race("José", "Nuñez")
name2demo.predict_race("Maria", "Garcia", tract="37063000101", age=30, sex="F", include_geo_level=True)
name2demo.predict("Dr. Ada Lovelace")

# Sequence -> list[dict]
name2demo.predict_gender(["Alice", "Bob", "Taylor"])
```

### 5.5 File I/O (`predict_file`) and CLI

`predict_file` reads and writes `.csv`, `.tsv`, `.parquet`, `.ndjson`/`.jsonl`, `.xlsx`/`.xls`, and Stata `.dta` files:

```python
import name2demo

name2demo.predict_file("survey_respondents.dta", output="survey_with_demo.dta")
name2demo.predict_file("authors.xlsx", full_name="author_name", output="authors_scored.xlsx")
df = name2demo.predict_file(
    "voters.csv", first="fname", last="lname", auto_geo=True, age="age", sex="sex", tasks=("gender", "race")
)
```

Column auto-detection order (when `first`, `last`, `full_name` are all `None`):

1. Case-insensitive normalized match (`strip().lower()`, ignoring underscores, spaces, and hyphens):
   - First name candidates: `first_name`, `firstname`, `fname`, `first`, `given_name`, `givenname`, `forename`, `first_nm`.
   - Last name candidates: `last_name`, `lastname`, `lname`, `last`, `surname`, `family_name`, `familyname`, `last_nm`.
   - Full name candidates (used only if neither first nor last matched): `full_name`, `fullname`, `name`, `author_name`, `author`, `person_name`, `respondent_name`, `candidate_name`, `student_name`.
2. When `auto_geo=True`, geographic columns (`zip`, `county`, `state`, `tract`, `block_group`, `block`) are also auto-detected; `age`, `sex`, and `party` are never auto-detected implicitly and must be passed explicitly.
3. Missing optional format dependencies (`.xlsx` needing `openpyxl`, `.dta` needing `pandas`) raise an `ImportError` showing the `pip install` command.

CLI (`name2demo`):

```bash
# Single-name and covariate/geo lookup
name2demo "Ada Lovelace"
name2demo --first "Andrea" --last "Rossi"
name2demo --first Maria --last Garcia --tract 37063000101 --age 30 --sex F --party DEM --include-geo-level
name2demo --first Maria --last Garcia --block 110010001011000 --fetch-geo --include-geo-level
name2demo --fetch-geo DC

# Batch file scoring (CSV, TSV, Parquet, NDJSON, Excel, Stata .dta)
name2demo input.csv --auto-geo --include-geo-level -o output.csv
name2demo voters.csv --auto-geo --age age --sex sex --party party --party-priors '{"dem":[0.32,0.75,0.45,0.43,0.44]}' -o voters_cov.csv
name2demo authors.xlsx --full-name author_name -o out.csv
name2demo panel.dta --first fname --last lname --tasks race -o panel_race.dta
name2demo voters.parquet --gender-threshold 0.7 -o voters_scored.parquet
```

Rust full-name splitter (`split_full_name` in `src/normalize.rs`):

- Comma-inverted (`"Last, First [Middle]"`): `"Smith, John A."` -> `("john", "smith")`; `"De La Cruz, Dr. María Elena Jr."` -> `("maria", "de la cruz")`.
- Standard order (`"[Prefix] First [Middle] Last [Suffix]"`): strips leading honorifics (`dr`, `mr`, `mrs`, `ms`, `prof`, `rev`, `hon`, ...) and trailing suffixes (`jr`, `sr`, `ii`, `iii`, `iv`, `phd`, `md`, `esq`, ...), preserves multi-word compound surname particles (`de`, `del`, `de la`, `de los`, `de las`, `van`, `van der`, `van den`, `von`, `la`, `le`, `da`, `dos`, `das`, `di`, `du`, `st`, `saint`, `san`, `santa`, `ben`, `bin`, `ibn`, `al`, `el`, `mac`, `mc`, `o'`), and drops middle initials (`"J. Robert Oppenheimer"` -> `("robert", "oppenheimer")`, `"John A. Smith"` -> `("john", "smith")`).

## 6. Ethical scope and responsible research notice

`name2demo` is intended for aggregate population-level statistical analysis, equity audits, scientometrics, and social-science research where self-reported demographic data are unavailable. Because name-based estimates are probabilistic proxies tied to US Census and administrative reference populations:
- Do not treat predictions as verified individual identity, ancestry, or self-reported race/gender.
- Do not use `name2demo` for individual profiling or decisions affecting individuals (hiring, credit, housing, policing, healthcare eligibility, or access to services).
- Prefer calibrated probabilities (`prob_female`, `prob_white`, ..., `prob_other`) over hard labels in downstream statistical estimators, and report uncertainty and sensitivity checks.

## 7. Embedded 2020 Census assets, block cache, covariates, and fair-lending audit helpers

### 7.1 Embedded 2020 Census assets (`geo_census2020.bin`, `geo_tracts2020.bin.zlib`, `geo_p12_2020.bin.zlib`)

`training/build_geo_table.py` streams required members via HTTP Range requests from official US Census Bureau 2020 archives (`us2020.dhc.zip` and 52 PL 94-171 state archives) with no Census API key and compiles three offline assets (`assets/geo_metadata.json`):

1. `assets/geo_census2020.bin` (`N2DGEO01` v1, `590,240` bytes / 576 KB, uncompressed):
   - Source: 2020 Census DHC Table P11 (voting-age 18+ race and ethnicity counts, exact integer parity with PL 94-171 Table P4).
   - Coverage (`geocomp == "00"`): `52` states/DC/PR (`SUMLEV 040`), `3,221` counties (`050`), and `33,615` inhabited 5-digit ZCTAs (`860`, excluding 159 uninhabited ZCTAs), totaling `36,888` 16-byte `<II4H` records (`max_u16_quantization_abs_error = 1.1715e-05`).
   - Priors: 50-state + DC 18+ national marginal (`258,343,281` adults) `PI_US_18PLUS = [0.60817751, 0.11715451, 0.16769467, 0.06257293, 0.04440038]`; `name2demo-v1` training prior `PI_MODEL = [0.5784, 0.1205, 0.1873, 0.0613, 0.0525]`.
2. `assets/geo_tracts2020.bin.zlib` (`N2DTRK01` v1, `1,122,185` bytes / 1.07 MB compressed; `1,695,240` bytes uncompressed):
   - Source: 2020 Census PL 94-171 Table P4 (`SUMLEV 140`, `GEOCOMP == "00"`), streamed across all 52 states/DC/PR.
   - Coverage: `84,761` inhabited 11-digit Census tracts (634 uninhabited excluded), stored as 20-byte `<QI4H` records sorted ascending by 11-digit `u64` FIPS (`max_u16_quantization_abs_error = 1.1808e-05`; 4,096 tracts have at least one zero-count cell). Verified exact single-person parity against `SUMLEV 040` P4, `geo_census2020.bin`, and DHC P11 on all 52 states/DC/PR.
3. `assets/geo_p12_2020.bin.zlib` (`N2DP1201` v1, `577,053` bytes / 563 KB compressed; `694,792` bytes uncompressed):
   - Source: 2020 Census DHC Tables `P12H-P12O` (Sex by Age by Race/Ethnicity, all ages), streamed from `usgeo2020.dhc` and segments `us000092020.dhc`-`us000112020.dhc`.
   - Coverage: `53` US/state records (`key=0` US total `331,449,281` + 52 states/DC/PR, 468 bytes `<II230H`: 5 races x 2 sexes `[male, female]` x 23 age bins) and `3,221` county records (208 bytes `<II100H`: 5 races x 2 sexes `[male, female]` x 10 collapsed age bins). Zero state cells and 89 county zero-race cells fall back to national `P(sex, age | race)` during build.
   - Runtime lookup (`P12Table::likelihood` in `src/geo.rs`): resolves `County (10 age bins) -> State (23 age bins) -> US National (23 age bins)` and clamps each race likelihood at `P12_EPS = 1e-4` so sparse cells never cause `0/0` NaNs.

Both `.bin.zlib` tables decompress lazily once via `flate2::read::ZlibDecoder` in `OnceLock` on first use.

### 7.2 On-demand Block Group and Block cache (`N2DBLK01`)

`python/name2demo/_fetch.py` implements zero-API-key Block Group (`SUMLEV 150`, 12-digit FIPS) and Block (`SUMLEV 750`, 15-digit FIPS) support using per-state `.n2dblk` files (`N2DBLK01` v1: 24-byte `<8sIIII` header followed by sorted `<QI4H` 20-byte Block Group and Block records):

- Cache directory: `~/.cache/name2demo/geo/<fips_2>.n2dblk` by default, or `$NAME2DEMO_GEO_CACHE` / `cache_dir` override. In Rust (`src/geo.rs`), `RwLock<AHashMap<u32, Option<Arc<StateBlockTable>>>>` caches loaded state tables in memory and updates cleanly via `set_geo_cache_dir_py` and `clear_geo_cache_py`.
- `fetch_geo(states, level="block", cache_dir=None, overwrite=False)`: reads the remote ZIP Central Directory via HTTP Range requests and streams `<st>geo2020.pl` and `<st>000022020.pl` from the US Census 2020 PL 94-171 archive without downloading whole state archives or requiring an API key. Verified live with `fetch_geo("DC")`, which writes `11.n2dblk` (`101,204` bytes, `562` block groups, `4,497` blocks).
- `auto_fetch=True` (and CLI `--fetch-geo`): automatically downloads missing state `.n2dblk` files when `block` or `block_group` inputs are passed, including inside lazy Polars expressions (`map_batches`).
- `register_geo_table(state, data, geoid_col="geoid", cache_dir=None)` and `geo_cache_info(cache_dir=None)`: build and register a `.n2dblk` cache table directly from a Polars DataFrame/LazyFrame, pandas DataFrame, or column dict, and inspect cached state files, byte sizes, and counts.
- Hierarchical lookup (`GeoTable::lookup` in `src/geo.rs`): resolves `block -> block_group -> tract -> zip -> county -> state -> none` using O(1) arrays for states and ZCTAs and binary search for counties, tracts, block groups, and blocks. Accepts unpadded integers, `.0` floats, ZIP+4 codes, Census GEOID prefixes (`0400000US...`, `0500000US...`, `1400000US...`, `1500000US...`, `7500000US...`), and `wru`-style split fields (`county="063"` + `state="NC"`, `tract="000101"` + `county`, `block_group="1"` + `tract`, `block="1001"` + `tract`).

### 7.3 Exact Bayesian fusion with geography and covariates (`src/bifsg.rs`)

For each class $r \in \{\text{white}, \text{black}, \text{hispanic}, \text{api}, \text{other}\}$, `fuse_race` combines the `name2demo-v1` name posterior, empirical-Bayes smoothed geography priors, Census P12 demographic likelihoods (`age`, `sex`), and party registration likelihoods (`party`):

$$P_{\text{geo}}(r \mid g, \alpha) = \frac{\text{pop}_{18}(g) \cdot P_{\text{raw}}(r \mid g) + \alpha \cdot \pi^{\text{US}, 18+}_r}{\text{pop}_{18}(g) + \alpha}$$

$$\text{unnorm}_r = \pi_r \cdot \frac{P_{\text{model}}(r \mid \text{name})}{\pi^{\text{model}}_r} \cdot \frac{P_{\text{geo}}(r \mid g, \alpha)}{\pi^{\text{US}, 18+}_r} \cdot L_{\text{demo}}(\text{age}, \text{sex} \mid r, g_{\text{P12}}) \cdot L_{\text{party}}(\text{party} \mid r)$$

- Smoothing and priors: Default $\alpha = 0.5$ (`DEFAULT_SMOOTHING_ALPHA`) shifts populous geographies by less than `1e-4` while protecting zero-count cells (`9,341` ZCTAs, `116` counties, and `4,096` tracts have at least one zero-count cell). When geography matches and no custom `prior` is passed, $\pi = \pi^{\text{US}, 18+}$ so $\pi_r / \pi^{\text{US}, 18+}_r$ cancels to $P_{\text{geo}}(r \mid g, \alpha)$. When geography does not match (`GeoLevel::None`), covariates are absent, and no custom `prior` is passed, $\pi = \pi^{\text{model}}$, giving exact parity with `name2demo-v1`. If `smoothing=0.0` or zero cells produce a `0/0` zero-sum posterior, `fuse_race` falls back to $P_{\text{model}}$ (or $P_{\text{geo}}$ / prior).
- `age` and `sex`: `parse_age` accepts integers `0..=125`; `parse_sex` maps `"F"`/`"female"`/`1` and `"M"`/`"male"`/`0` (omitting `"U"` or empty/null values). $L_{\text{demo}}$ multiplies in `P(age, sex | race, geo)` from `P12Table::likelihood`, working with or without geography.
- `party` and `party_priors`: `canonical_party` maps common registration codes (`dem`/`d`/`democrat`/`democratic`, `rep`/`r`/`republican`/`gop`, and `ind`/`i`/`independent`/`una`/`unaffiliated`/`npa`/`lib`/`libertarian`/`grn`/`green`/`other`/`oth`). Built-in Pew/US empirical registered-voter likelihoods $P(\text{party} \mid r)$ in `[white, black, hispanic, api, other]` order are `[0.32, 0.75, 0.45, 0.43, 0.44]` (`dem`), `[0.41, 0.05, 0.21, 0.20, 0.22]` (`rep`), and `[0.27, 0.20, 0.34, 0.37, 0.34]` (`ind`). Passing `party_priors` overrides or extends per lowercase party key with positive finite 5-element likelihood vectors or race-keyed dicts.
- Explicit-only covariate policy: `auto_geo=True` detects geographic columns only (`zip`, `county`, `state`, `tract`, `block_group`, `block`) and never silently conditions on `age`, `sex`, or `party`.
- Methodological warning on `party` (endogeneity): Do not condition on `party` when partisan registration, vote choice, political donations, or other party-linked behaviors are the downstream outcome or correlate of interest. Conditioning race proxies on a variable correlated with the outcome introduces endogeneity and collider bias. Keep `party` for settings where downstream outcomes are unrelated to party registration, or report sensitivity checks with and without `party`.

### 7.4 Geography, BIFSG, covariate, and audit APIs

- `geo_info()` returns `{"states": 52, "counties": 3221, "zctas": 33615, "tracts": 84761, "cached_block_states": [...], "source": "US Census 2020 DHC P11/P12 & PL 94-171 P4"}`.
- `lookup_geo(zip=None, county=None, state=None, tract=None, block_group=None, block=None, auto_fetch=False)` exposes the 6-level lookup table across scalars, lists, Polars `Expr`/`Series`/`DataFrame`/`LazyFrame`, and pandas `Series`/`DataFrame`.
- `fetch_geo`, `register_geo_table`, and `geo_cache_info` manage zero-API-key Block Group / Block `.n2dblk` caches.
- `predict_race`, `predict`, `predict_file`, and the `name2demo` CLI accept `zip`, `county`, `state`, `tract`, `block_group`, `block`, `age`, `sex`, `party`, `prior`, `party_priors`, `smoothing`, `include_geo_level`, and `auto_fetch` (`--fetch-geo`, `--party-priors`).
- `python/name2demo/audit.py` (re-exported from `name2demo`) provides four Polars-backed estimators with pandas `DataFrame` interop: `estimate_group_shares` (CFPB probability-weighted share, analytic SE, Wald CI, `argmax_share`, and confidence-thresholded comparison), `estimate_disparity` (CFPB weighted outcome mean `mu_r`, joint influence-function sandwich SEs accounting for covariance with `reference`, Wald gap test, and Adverse Impact Ratio `air` with log-ratio CI and `below_four_fifths` for `air < 0.80`), `proxy_diagnostics`, and `calibration_summary`.
