# `name2demo`: Research Survey, Verified Data Sources, Frontier Neural Architecture & API Specification

> **Model Version:** `name2demo-v1` (`v0.1.0`)  
> **Target Package:** `name2demo` — Zero-PyTorch, Pure-Rust ONNX + Polars/Pandas/File/CLI Demographic Inference (Gender & US Census/OMB Race-Ethnicity) from Personal Names  
> **Hard Product Constraints:**
> 1. Single `pip install name2demo` with **zero PyTorch / TensorFlow runtime dependency** and **zero runtime network download**.
> 2. **Embedded 7.05 MB ONNX model** (**7.05 MB `fp16_weights` ONNX**, 3.63M parameters + ~88 KB `tokenizer.json`, constant-folded to native FP32 SIMD once at load time) bundled directly inside the wheel.
> 3. **Multithreaded Rust inference** computing millions of rows in seconds via deduplication, length bucketing, SIMD microkernels, and Rayon parallelism.
> 4. **First-class Polars (`pyo3-polars`) AND Pandas support**, plus **one-line direct file I/O** (CSV/TSV/Parquet/Excel/Stata `.dta`) and a **zero-code CLI** built for social-science researchers.

---

## 1. Landscape Survey of Existing Name-to-Demographic Packages

Existing open-source and commercial name-to-demographic tools fall into three generations: static lookup dictionaries (`gender-guesser`, `predictrace`, `wru`, `nomquamgender`), sequential recurrent neural networks (`ethnicolr`, `ethnicolr2`, `rethnicity`, `chicksexer`), and heavy pretrained Transformers (`raceBERT`). None simultaneously delivers modern calibrated neural accuracy, zero deep-learning runtime bloat, Polars/Pandas dual ergonomics, and multi-million-row CPU throughput.

### 1.1 Comparative Package Matrix

| Package | Lang | Tasks | Architecture | Primary Training Data | US Race Taxonomy | Runtime Deps & Footprint | Throughput & Calibration Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`ethnicolr` v2.1.0** (canonical, Dec 2026) | Python (`>=3.13`) | Race / Origin | Lookup tables + PyTorch **Char-LSTM** (`models/*/lstm/`) | US Census (2000/2010/2020 tables), FL & NC voter files, Wikipedia | 4-class (Census/FL) or 5-class (NC/FL), varies by fn | **`torch>=2.5`**, `pandas`, `pyarrow`, `huggingface_hub` (**>1.5 GB** install + runtime HF weight download) | Heavy PyTorch dependency, requires Python `>=3.13` (locks out 3.11/3.12), sequential LSTM CPU bottleneck, Pandas-only, no gender head. |
| **`ethnicolr2`** (maintenance mode) | Python | Race | 3 PyTorch **Char-LSTM** models | US Census 2010 surnames + FL voter registration | 5-class (`white`, `black`, `hispanic`, `asian`, `other`) | **`torch`**, `pandas` (**>1.5 GB**) | Legacy maintenance mode; FL voter prior skews Hispanic (~26%, Cuban-heavy); no Polars; slow CPU LSTM inference; poor OOD calibration. |
| **`rethnicity`** (CRAN / R) | R (`Rcpp`) | Race | **Bi-LSTM** exported to `Rcpp` C++ | Florida Voter Registration (class-balanced subsample) | 4-class (`asian`, `black`, `hispanic`, `white`) | R + `Rcpp` / Eigen (~5–15 MB) | Drops AIAN/Multiracial (`other`); class-balanced FL training distorts posterior probabilities (poor calibration/ECE without prior re-adjustment); R-only; no gender. |
| **`raceBERT`** | Python | Race & 13-class Ethnicity | Fine-tuned **RoBERTa** (~125M params) | Florida Voter Registration (race) + Wikipedia/prism (ethnicity) | 5-class (`nh_white`, `nh_black`, `hispanic`, `api`, `aian`) | **`torch` + `transformers`** (**>2 GB** + ~500 MB HF weights) | Massive GPU-bound model (125M params for a 15-char string!); painfully slow on CPU (~200–500 names/sec); unmaintained since 2022; FL prior bias; no gender. |
| **`wru`** (Imai & Khanna 2016; Imai et al. 2022) | R | Race (BISG / fBISG) | **Exact Bayesian Lookup** ($P(r \mid \text{name}, \text{geo})$) | Census 2010/2020 surnames + Rosenman et al. 2023 voter names + Census geo | 5-class (`white`, `black`, `hispanic`, `api`, `other`) | R + lookup tables | Gold-standard statistical framework when geolocation is available, but **exact lookup fails completely on OOV/misspelled/hyphenated/transliterated names** (falls back to uniform/geo prior); R-only; no gender. |
| **`predictrace`** | R | Race + Gender | Exact frequency lookup | Census 2010 surnames + Tzioumis 2018 (4,250 first names) + SSA baby names | 6-class (Census OMB) | R + bundled CSVs | Lookup-only; tiny first-name race coverage (4,250 names); ignores surname context for gender; unweighted historical SSA counts misclassify names that shifted gender (e.g., *Ashley*, *Madison*); R-only. |
| **`gender-guesser`** | Python | Gender | Static dictionary (`nam_dict.txt`, ~45k entries) | Jörg Michael's curated European/US dictionary (2007) | N/A | Pure Python (~2 MB) | No calibrated probabilities (only 6 discrete buckets: `male`, `mostly_male`, `female`, `mostly_female`, `andy`, `unknown`); frozen in 2007; misses modern US & non-European names; fails on typos/hyphens. |
| **`chicksexer`** | Python | Gender | Character **Multi-Layer LSTM** (TensorFlow/Keras) | US SSA + DBpedia + curated lists | N/A | **`tensorflow`** (**>1 GB**; broken on modern Python 3.11+) | Unmaintained legacy TF dependency; slow sequential LSTM; no race model; no Polars/Pandas vectorized backend. |
| **`nomquamgender` (`nqg`)** | Python | Gender | **Cultural Consensus Theory (CCT)** dictionary lookup | 36 global sources across 150+ countries (~22 MB JSON) | N/A | Pure Python | Excellent conceptual framing ($p(\text{gf})$) & international lookup quality, but lookup-only (returns `NaN` for OOV/variants/typos); raw keys contain HTML entities; Python loop overhead; no race. |
| **`NamSor`** | SaaS API | Gender, Race, Origin, Diaspora | Proprietary ML / Onomastics | Proprietary global records | US Census 6-class / granular diaspora | Paid cloud API (network + per-name fees) | **Privacy / IRB blocker** (cannot upload PII / medical / administrative records to third-party servers); expensive at million-row scale; network latency; non-reproducible black box. |

### 1.2 Architectural & Ecosystem Gaps Addressed by `name2demo`

1. **Zero Deep-Learning Bloat & Strict Privacy/Offline Reproducibility:** Social-science, economics, and healthcare pipelines cannot ship 1.5–2 GB PyTorch/TensorFlow stacks or send PII to external SaaS APIs (`NamSor`). `name2demo` bundles a single **7.05 MB ONNX model** executed by **100% pure-Rust `tract-onnx`** with zero runtime downloads and bit-identical offline reproducibility.
2. **2020 US Census First + Last Name Coverage:** Prior neural packages (`ethnicolr2`, `rethnicity`, `raceBERT`) rely on 2010 Census surnames and single-state (Florida) voter rolls. In **April–May 2026**, the US Census Bureau published **2020 Census Frequently Occurring First Names (by Sex and by Race/Hispanic)** and **2020 Census Last Names (by Race/Hispanic)** — the first comprehensive Census first-name release since 1990. `name2demo` trains jointly on 2020 Census national marginals + 2010 Census + 6-state Rosenman et al. (2023) + live 2026 North Carolina joint voter records + SSA (1880–2024) + WIPO WGND 2.0.
3. **Prior-Shift Correction & Probability Calibration:** State voter files distort national race priors (e.g., NC is ~22% Black / ~7% Hispanic / ~3% API vs. US 2020 national ~12.4% Black / ~18.7% Hispanic / ~6.3% API). `name2demo` aligns joint training to **exact 2020 US national demographic priors** via Iterative Proportional Fitting (IPF), trains on soft probability distributions via KL divergence, and applies **post-hoc damped-Newton temperature scaling** on strict name-disjoint holdouts to minimize Expected Calibration Error (ECE) and Brier score.
4. **Clean, Mainstream Modern Transformer Architecture:** Replaces sequential LSTMs and legacy CNNs with **`NameTransformer` (`name2demo-v1`)** — a standard **Unigram Subword Tokenizer** (SentencePiece family, `VOCAB_SIZE = 4096`, 0% OOV, `MAX_SEQ_LEN = 24`) paired with a **6-layer ModernBERT / Qwen3 / Gemma-3-style Transformer Encoder** (`d_model=192`, `n_heads=6`, `head_dim=32`, `d_ff=512`, ~3.63M params; Pre-RMSNorm + Half-Rotation RoPE + QK-RMSNorm Multi-Head Self-Attention + SwiGLU FFN + LayerScale + Learned Task-Query Attention Pooling) that captures subword morphology and global `(first, last)` interactions in a single ultra-short forward pass.
5. **Dual Power-User & Social-Scientist Ergonomics:** Native `pyo3-polars` expressions (`LazyFrame`/streaming) for data engineering, zero-loop Pandas accessors (`df.name2demo.*`), one-line direct file I/O (`predict_file()` supporting `.csv`, `.tsv`, `.parquet`, `.xlsx`, and Stata `.dta`), smart Rust `split_full_name()`, and a zero-code `name2demo` CLI.

---

## 2. Verified Open US Datasets for Colab Training & Benchmarking

Every URL below was **live-tested on 2026-12-14** via HTTP `HEAD`/`GET` (and in-memory schema inspection) with zero authentication.

### 2.1 Master Table of Verified Live URLs

| # | Dataset | Role | Live Verified Direct Download URL | HTTP Status | Size | Verified Row Count | License / Source |
| :-: | :--- | :--- | :--- | :-: | --: | --: | :--- |
| **1** | **US Census 2020 Last Names (Race/Hispanic)** | **Race (Primary National Last)** | `https://www2.census.gov/topics/genealogy/2020surnames/Names2020_LastNames_RaceHispanic.xlsx` | `200 OK` | 11.36 MB | **156,622** surnames | US Gov Public Domain (May 14, 2026) |
| **2** | **US Census 2020 First Names (Race/Hispanic)** | **Race (Primary National First)** | `https://www2.census.gov/topics/genealogy/2020surnames/Names2020_FirstNames_RaceHispanic.xlsx` | `200 OK` | 4.10 MB | **53,616** first names | US Gov Public Domain (Apr 14, 2026) |
| **3** | **US Census 2020 First Names (Sex)** | **Gender (Primary Living US)** | `https://www2.census.gov/topics/genealogy/2020surnames/Names2020_FirstNames_Sex.xlsx` | `200 OK` | 3.02 MB | **53,616** first names | US Gov Public Domain (Apr 14, 2026) |
| **4** | **US Census 2010 Surnames** | **Race (Complementary Last)** | `https://www2.census.gov/topics/genealogy/2010surnames/names.zip` (inner: `Names_2010Census.csv`) | `200 OK` | 12.87 MB | **162,253** surnames | US Gov Public Domain (Dec 2016) |
| **5** | **US Census 2000 Surnames** | **Race (Optional Rare-Tail)** | `https://www2.census.gov/topics/genealogy/2000surnames/names.zip` | `200 OK` | 12.25 MB | **151,671** surnames | US Gov Public Domain |
| **6a** | **Rosenman, Olivella & Imai (2023) — First $P(r\mid n)$** | **Race (6-State First)** | `https://dataverse.harvard.edu/api/access/datafile/7060179` (`first_nameRaceProbs.tab`) | `200/206` | 7.64 MB | **135,777** first names | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| **6b** | **Rosenman et al. (2023) — First $P(n\mid r)$** | **Freq Weights for 6a** | `https://dataverse.harvard.edu/api/access/datafile/7060181` (`first_raceNameProbs.tab`) | `200/206` | 9.26 MB | **135,777** first names | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| **6c** | **Rosenman et al. (2023) — Last $P(r\mid n)$** | **Race (6-State Last)** | `https://dataverse.harvard.edu/api/access/datafile/7060183` (`last_nameRaceProbs.tab`) | `200/206` | 15.32 MB | **338,169** surnames | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| **6d** | **Rosenman et al. (2023) — Last $P(n\mid r)$** | **Freq Weights for 6c** | `https://dataverse.harvard.edu/api/access/datafile/7060185` (`last_raceNameProbs.tab`) | `200/206` | 19.84 MB | **338,169** surnames | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| **6e** | **Rosenman et al. (2023) — Middle $P(r\mid n)$** | **Race (Aux First-like)** | `https://dataverse.harvard.edu/api/access/datafile/7060187` (`middle_nameRaceProbs.tab`) | `200/206` | 6.57 MB | **125,256** middle names | CC0 (`doi:10.7910/DVN/SGKW0K`, v9.0) |
| **7** | **NCSBE Statewide Voter Registration** | **Joint `(First, Last)` Race + Gender** | `https://s3.amazonaws.com/dl.ncsbe.gov/data/ncvoter_Statewide.zip` (layout: `.../layout_ncvoter.txt`) | `200 OK` | 513.38 MB | **~7.5M–8.5M** voters | NC Public Record (weekly; verified Dec 14, 2026) |
| **8** | **Tzioumis (2018) HMDA First Names** | **Independent OOD Race Benchmark** | `https://dataverse.harvard.edu/api/access/datafile/3078263?format=original` (sheet: `Data`) | `200/206` | 0.26 MB | **4,250** first names | CC0 (`doi:10.7910/DVN/TYJKEZ`, v1.3) |
| **9a** | **US SSA Baby Names (1880–2024) — Primary Mirror** | **Gender (Long-Tail US Births)** | `https://github.com/dxdc/babynames/archive/refs/heads/main.zip` (`raw/yob1880.txt`–`yob2024.txt`; also `https://raw.githubusercontent.com/dxdc/babynames/main/data/all-names.csv`, 7.03 MB) | `200 OK` | ~10 MB | **145 yrs** (~104k unique names) | MIT mirror of US SSA Public Domain (updated Nov 2026) |
| **9b** | **US SSA Baby Names (1880–2020) — Backup Mirror** | **Gender (Fallback Mirror)** | `https://raw.githubusercontent.com/hackerb9/ssa-baby-names/main/alldata.txt` | `200/206` | 34.15 MB | **~2.02M** year-name rows | LGPL-2.1 repo / SSA Public Domain data |
| **10a** | **WIPO WGND 2.0 (With Country Codes)** | **Gender (Immigrant / Global Names)** | `https://dataverse.harvard.edu/api/access/datafile/4750348` (`wgnd_2_0_name-gender-code.tab`) | `200/206` | 116.08 MB | **~3.4M** name-country pairs | CC-BY 4.0 (`doi:10.7910/DVN/MSEGSJ`, v1.1) |
| **10b** | **WIPO WGND 2.0 (Country-Agnostic)** | **Gender (Global Compact)** | `https://dataverse.harvard.edu/api/access/datafile/4750351` (`wgnd_2_0_name-gender_nocode.tab`) | `200/206` | 56.96 MB | **~1.9M** unique names | CC-BY 4.0 (`doi:10.7910/DVN/MSEGSJ`, v1.1) |
| **11** | **`nomquamgender` Cultural Consensus** | **Independent OOD Gender Benchmark** | `https://raw.githubusercontent.com/ianvanbuskirk/nomquamgender/main/src/nomquamgender/name_data.json` | `200/206` | 22.43 MB | **~145k+** names | MIT (`ianvanbuskirk/nomquamgender`) |

### 2.2 Critical Live-Verification Findings & Parsing Notes (Read Before Implementing `training/data.py`)

1. **`www.ssa.gov` Blocks Programmatic Clients (`HTTP 403 Forbidden`):**
   Direct requests to `https://www.ssa.gov/oact/babynames/names.zip` return **`403 Forbidden`** (Akamai WAF) from standard Python/curl/Colab clients. Therefore `training/data.py` **MUST** fetch SSA 1880–2024 from the verified MIT GitHub mirror `dxdc/babynames` (`raw/yob1880.txt`..`yob2024.txt` inside `main.zip`), falling back to `hackerb9/ssa-baby-names/main/alldata.txt` if needed.
2. **Tzioumis (2018) Requires `?format=original` + `GET`:**
   Harvard Dataverse returns `403` on `HEAD` and serves a broken 452-byte `.tab` stub without `?format=original`. Always use `GET https://dataverse.harvard.edu/api/access/datafile/3078263?format=original` and parse Excel sheet **`Data`** (columns: `firstname`, `obs`, `pcthispanic`, `pctwhite`, `pctblack`, `pctapi`, `pctaian`, `pct2prace`; percentages on a `0–100` scale). **Reserve Tzioumis (2018) strictly as an external OOD evaluation benchmark** (mortgage applicants!) rather than mixing into training.
3. **Census 2020 `.xlsx` Format & Differential Privacy Notes:**
   - All three `Names2020_*.xlsx` files have **2 title/blank rows**, with the column header on **row 3** (`skiprows=2` in pandas/openpyxl) and data starting on **row 4**.
   - **Verified exact columns (First/Last RaceHispanic):** `FIRST NAME` (or `LAST NAME`), `RANK`, `FREQUENCY (COUNT)`, `PROPORTION PER 100,000 POPULATION`, `CUMULATIVE PROPORTION`, `NON-HISPANIC OR LATINO WHITE ALONE`, `NON-HISPANIC OR LATINO BLACK OR AFRICAN AMERICAN ALONE`, `NON-HISPANIC OR LATINO AMERICAN INDIAN AND ALASKA NATIVE ALONE`, `NON-HISPANIC OR LATINO ASIAN AND NATIVE HAWAIIAN AND OTHER PACIFIC ISLANDER ALONE`, `NON-HISPANIC OR LATINO TWO OR MORE RACES`, `HISPANIC OR LATINO ORIGIN`.
   - **Verified exact columns (FirstNames Sex):** `FIRST NAME`, `RANK`, `FREQUENCY (COUNT)`, `PROPORTION PER 100,000 POPULATION`, `CUMULATIVE PROPORTION`, `MALE`, `FEMALE`.
   - Values are **non-negative integer counts** (not percentages!) produced under the 2020 Census TopDown Disclosure Avoidance System (negative noisy cells clipped to `0` in the standard files; raw `*_WithNegatives.xlsx` exist for unbiased macro totals). Normalize each row's 5-class counts by their row sum (after adding tiny Dirichlet smoothing $\epsilon = 0.5$ only when row sum $< 50$, else direct ratio) to obtain clean probability targets.
4. **Census 2010 `(S)` Suppressed Cells:**
   `Names_2010Census.csv` has columns `name,rank,count,prop100k,cum_prop100k,pctwhite,pctblack,pctapi,pctaian,pct2prace,pcthispanic` where cells with $<5$ individuals are masked as `"(S)"`. Reconstruct suppressed mass cleanly: compute residual $r = \max(0, 100 - \sum_{\text{obs}} \text{pct}_k)$ and distribute $r$ across the suppressed classes proportional to US 2010 national priors (or uniformly if tiny), then renormalize to sum to `1.0`.
5. **Rosenman, Olivella & Imai (2023) Naming Convention & Exact Frequency Recovery:**
   - Built from voter files across **6 US states** (`AL`, `FL`, `GA`, `LA`, `NC`, `SC`).
   - **Do NOT confuse the two table types:**
     - `*_nameRaceProbs.tab` (`id=7060179`, `7060183`, `7060187`) stores **$P(\text{race} \mid \text{name})$** (rows sum to 1.0; columns `name, whi, bla, his, asi, oth`).
     - `*_raceNameProbs.tab` (`id=7060181`, `7060185`, `7060189`) stores **$P(\text{name} \mid \text{race})$** (columns sum to 1.0).
   - **Recovering exact relative frequency weights $w(n)$:** Using the 6-state empirical marginal race shares $\pi^{\text{6st}} \approx [0.64, 0.21, 0.11, 0.02, 0.02]$ (or exact US 2020 national priors $\pi^{\text{US}}$ for prior-corrected reweighting!), compute:
     $$P(n) = \sum_{r=1}^{5} \pi_r \, P(n \mid r)$$
     and apply **Bayes prior-shift correction** from 6-state southern voter priors to **2020 US National Census priors** ($\pi^{\text{US}} = [0.5784, 0.1205, 0.1873, 0.0613, 0.0525]$ for `[white, black, hispanic, api, other]`):
     $$P_{\text{US}}(r \mid n) = \frac{\pi^{\text{US}}_r \, P(n \mid r)}{\sum_{r'=1}^{5} \pi^{\text{US}}_{r'} \, P(n \mid r')}$$
     This mathematically eliminates the Southern-state Black/White skew and under-representation of API/Hispanic voters in Rosenman et al. (2023) BEFORE a single gradient step is taken!
6. **NCSBE 2026 Voter File Parsing & Anti-Bias Filtering:**
   - Tab-delimited (`\t`), Latin-1/UTF-8 safe reading; filter out masked county-review rows containing `#` in name fields and confidential records (`confidential_ind == 'Y'`).
   - Exact verified fields from `layout_ncvoter.txt` (updated Feb 2, 2026): `first_name`, `middle_name`, `last_name`, `name_suffix_lbl`, `race_code`, `ethnic_code`, `gender_code`, `birth_year`.
   - **Drop ambiguous labels for training:** Keep rows with valid non-empty `(first_name, last_name)`. For race, require `ethnic_code == 'HL'` (Hispanic) OR (`ethnic_code == 'NL'` AND `race_code in {'W','B','A','P','I','M','O'}`). Drop `race_code == 'U'` or `ethnic_code == 'UN'` (unless `ethnic_code == 'HL'`). For gender, keep `gender_code in {'F', 'M'}` and mask out `'U'` in the gender loss (multi-task loss masking!).
   - **Importance Reweighting for Geographic Prior Shift:** Compute empirical class priors $\hat{\pi}^{\text{NC}}$ in the cleaned NCSBE training split and apply importance weights $w_r = \pi^{\text{US}}_r / \hat{\pi}^{\text{NC}}_r$ (clipped to $[0.3, 4.0]$ for variance stability) OR combine with **Census 2020 Bayes-Composed Joint Pairs** (§4.4) so the model's marginal prediction distribution matches the **2020 US national population**, NOT North Carolina!
7. **Living-Population Cohort Weighting for SSA Gender:**
   Historical SSA counts (1880–1940) give outdated male priors to names that shifted female (*Ashley*, *Leslie*, *Madison*, *Courtney*, *Lauren*, *Aubrey*, *Kelly*, *Shannon*). Weight each SSA birth year $y \in [1880, 2024]$ by an actuarial US living-population survival weight (e.g., $w(y) = 1.0$ for $y \ge 1955$, exponential decay $\exp(-0.08(1955 - y))$ for $y < 1955$) and fuse with **2020 Census First Names by Sex** (which already reflects the exact 2020 living US population across 53,616 names!).
8. **`nomquamgender` Cleaning Note:**
   Keys in `name_data.json` contain occasional HTML entities (e.g., `&#26519;`, `&amp;me`). Filter to normalized alphabetic strings matching `src/normalize.rs` before using as an external gender OOD benchmark.

---

## 3. Exact Target Taxonomies & Cross-Dataset Mapping

### 3.1 US Race/Ethnicity Taxonomy: 4-Class vs. 5-Class vs. 6-Class Comparison

| Granularity | Classes | Coverage Across Datasets | Pros | Cons | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **4-class** | `white`, `black`, `hispanic`, `api` | All datasets (drops AIAN + 2+ races) | Simplest; matches legacy `rethnicity` / `ethnicolr` Census 4-class | **Erases ~5.25% of the US population** (AIAN + Multiracial — fastest-growing US demographic in 2020 Census); breaks probability calibration on national datasets and `wru`/Rosenman benchmarks. | **Reject** |
| **5-class (OMB / BISG Standard)** | **`white`, `black`, `hispanic`, `api`, `other`** | **100% lossless exact alignment** across Census 2020, Census 2010, Rosenman (2023), NCSBE, and Tzioumis (2018) | **Exact academic & policy gold standard** (`wru`, Rosenman et al. 2023 *Scientific Data*, `ethnicolr2` 5-class); cleanly absorbs `aian + 2prace + other` without dropping anyone; probabilities strictly sum to 1.0 over the full US population. | Combines AIAN (~0.7% US) and Two-or-More-Races (~4.5% US) into `other`. | **RECOMMENDED CANONICAL STANDARD** |
| **6-class (Full Census Surname)** | `white`, `black`, `hispanic`, `api`, `aian`, `2prace` | Census 2020, Census 2010, Tzioumis, NCSBE — **INCOMPATIBLE with Rosenman (2023)** | Matches raw Census surname columns verbatim. | (1) Incompatible with Rosenman et al.'s 5-class 6-state voter dataset (338k surnames + 136k first names); (2) `2prace` is nearly uniform across surnames (driven by intermarriage, not onomastics), causing severe Macro-F1 collapse and uncalibrated noisy argmax predictions without geography. | **Reject** (optional future geo-BISG extension) |

#### Canonical 5-Class US Race/Ethnicity Index Order (Immutable Contract)

| Index | Canonical Label | OMB / US Census Definition | 2020 US National Prior ($\pi^{\text{US}}$) |
| :-: | :--- | :--- | --: |
| `0` | `white` | Non-Hispanic White alone | `0.5784` |
| `1` | `black` | Non-Hispanic Black or African American alone | `0.1205` |
| `2` | `hispanic` | Hispanic or Latino (of any race) | `0.1873` |
| `3` | `api` | Non-Hispanic Asian alone + Native Hawaiian and Other Pacific Islander alone | `0.0613` |
| `4` | `other` | Non-Hispanic American Indian/Alaska Native alone + Two or More Races + Some Other Race alone | `0.0525` |

#### Exact Deterministic Dataset-to-Taxonomy Mapping

| Source Dataset | `0: white` | `1: black` | `2: hispanic` | `3: api` | `4: other` | Dropped / Masked |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Census 2020 (First & Last)** | `NON-HISPANIC ... WHITE ALONE` | `NON-HISPANIC ... BLACK ... ALONE` | `HISPANIC OR LATINO ORIGIN` | `NON-HISPANIC ... ASIAN AND NHPI ALONE` | `AIAN ALONE` + `TWO OR MORE RACES` | None |
| **Census 2010 Surnames** | `pctwhite` | `pctblack` | `pcthispanic` | `pctapi` | `pctaian` + `pct2prace` | `(S)` imputed via residual |
| **Rosenman et al. (2023)** | `whi` | `bla` | `his` | `asi` | `oth` | Prior-adjusted to $\pi^{\text{US}}$ |
| **NCSBE Voter File (2026)** | `ethnic='NL' & race='W'` | `ethnic='NL' & race='B'` | `ethnic='HL'` (any `race`) | `ethnic='NL' & race in {'A','P'}` | `ethnic='NL' & race in {'I','M','O'}` | `race='U'` or (`ethnic='UN'` & `ethnic!='HL'`) |
| **Tzioumis (2018) [OOD Eval]** | `pctwhite` | `pctblack` | `pcthispanic` | `pctapi` | `pctaian` + `pct2prace` | None |

### 3.2 Gender Taxonomy & Uncertainty Handling

Following best practices in computational social science (Van Buskirk, Clauset & Larremore 2023, *nomquamgender*), `name2demo` models **name-associated structural/administrative gender probability** $p_f = P(\text{female} \mid \text{name}) \in [0, 1]$ and $p_m = 1 - p_f$, **not** self-identified gender identity.

| Index | Canonical Label | Probability Field | Hard Label Rule (with configurable `threshold`, default `0.5`) |
| :-: | :--- | :--- | :--- |
| `0` | `female` | `prob_female` | `"female"` if `prob_female >= threshold` (and `prob_female >= prob_male`) |
| `1` | `male` | `prob_male` | `"male"` if `prob_male >= threshold` (and `prob_male > prob_female`) |
| — | `unknown` | `confidence = max(prob_female, prob_male)` | `"unknown"` if `confidence < threshold` (only active when caller sets `threshold > 0.5`, e.g., `threshold=0.7` or `0.8` for unisex abstention); `null` if input is null/empty. |

> **Recommended Social-Science Guidance (surfaced in docstrings & CLI help):**
> - For **regressions, group shares, and disparity audits**, use the **calibrated continuous probabilities** (`prob_female`, `prob_white`, ..., `prob_other`) directly — under proper calibration, probability-weighted averages are statistically unbiased, whereas hard argmax thresholding introduces attenuation and majority-class amplification bias.
> - When discrete labels are required, pass `threshold=0.7` (gender) or inspect `confidence` to flag genuinely unisex names (*Taylor, Jordan, Casey, Riley, Avery, Morgan, Alex*) as `"unknown"`.

---

## 4. Modern Neural Architecture (`NameTransformer` / `name2demo-v1`) & Rust ONNX Specification

### 4.1 Unified Multi-Task Model vs. Two Separate Models

**Decision: ONE unified multi-task `NameTransformer` ONNX model (`name2demo-v1`, shipped as `name2demo.onnx`)**, NOT two separate models.

Why unified multi-task decisively wins:
1. **Cross-Cultural Gender Disambiguation via Surname Context:** Providing `(first, last)` allows the gender head to leverage surname cultural priors for cross-cultural ambiguous first names (e.g., *Andrea Rossi* → Italian male vs. *Andrea Smith* → US female; *Nikita Petrov* → Slavic male vs. *Nikita Patel* → South Asian female; *Jean Moreau* → French male vs. *Jean Johnson* → US female; *Simone Bianchi* vs. *Simone Williams*).
2. **Shared Subword & Etymological Representations:** Subword morphemes (prefixes, suffixes, stems, and transliteration conventions across Spanish, Chinese Pinyin, Korean, Vietnamese, South Asian, Slavic, Arabic, and Anglo-Celtic names) transfer strongly between US race/ethnicity and cultural gender priors.
3. **2× Throughput for Joint Inference & Half the Wheel Size:** Running `predict(first, last)` executes a **single ONNX forward pass** returning both `gender_probs` and `race_probs` simultaneously, packing **3.63M parameters** into a single **7.05 MB `fp16_weights` ONNX** artifact (instead of splitting capacity across two smaller models).
4. **Zero Degradation on Single-Field Inputs via Structured `[MASK]` Field Dropout:** Every inference mode — `(first, last)`, `(last only)`, and `(first only)` — is explicitly trained with matching `[MASK]` tokens and dedicated learned task queries (`q_gender`, `q_race`) in the attention pooling layer.

---

### 4.2 Unigram Subword Tokenizer & Input Tensor Contract (Bit-for-Bit Rust ↔ Python Parity)

All inputs pass through the exact normalization pipeline implemented in `src/normalize.rs` (NFKD Unicode diacritic & ligature folding, lowercase ASCII, honorific/suffix stripping, whitespace collapse), yielding normalized strings over `[a-z '\-]`.

Instead of character-level tokenization (which produces long `L <= 48` sequences and requires Conv1d stems to assemble morphemes), **`NameTransformer`** uses a standard **Unigram Subword Tokenizer** (SentencePiece family, used in Gemma, DeBERTa-v3, and T5; **`VOCAB_SIZE = 4096`**) trained on our normalized US name corpus (Census 2020 + Rosenman + SSA + WGND):

1. **Exact Special & Base Alphabet Guarantees (0% OOV):**
   - `0 = [PAD]`, `1 = [CLS]`, `2 = [SEP]`, `3 = [EOS]`, `4 = [MASK]`, `5 = [UNK]`
   - All single normalized ASCII characters (`a–z`, `' '`, `'-'`, `'\''`) are permanently locked into the vocabulary so **any unseen typo, rare foreign transliteration, or invented name decomposes losslessly with 0% OOV**.
   - Remaining ~4,061 slots are learned high-utility name subwords (`-ez`, `-son`, `-ski`, `-ova`, `-chen`, `-patel`, `mc`, `al-`, `de `, `mar`, `ia`, `andr`, `rodrig`, `uez`, etc.).
2. **Deterministic Exact Viterbi DP Decoder (`tokenizer.json`, ~88 KB embedded in Rust):**
   - Given a vocabulary mapping `piece -> (id, log_prob)` serialized as a compact JSON artifact (`tokenizer.json`), exact Viterbi DP finds the maximum-likelihood segmentation $\arg\max_{t_1\dots t_k} \sum_j \log P(t_j)$ with deterministic tie-breaking (prefer longer piece, then lower token ID).
   - Because personal names are $\le 32$ chars, exact Viterbi DP is **~40 lines of zero-dependency pure Rust** executing in **`< 300 ns/name`** with **100% bit-for-bit parity** against Python (`training/tokenizer_golden.json`).
3. **3×–9× Faster Sequence Lengths (`MAX_SEQ_LEN = 24`):**
   - Typical US names like `"maria garcia"` tokenize into **6–8 tokens** (`[CLS] mar ia [SEP] gar cia [EOS]`), fitting comfortably in Rust length bucket **`L = 10`** (vs. `L = 16–48` for character encoders), yielding **~3×–9× lower quadratic attention cost**.

#### Exact Segment IDs (`NUM_SEGMENTS = 4`) & Sequence Formatting (`MAX_SEQ_LEN = 24`)

- `segment_id = 0`: Special tokens (`[CLS]`, `[SEP]`, `[EOS]`)
- `segment_id = 1`: First-name subword tokens (or `[MASK]` when first name is omitted)
- `segment_id = 2`: Last-name subword tokens (or `[MASK]` when last name is omitted)
- `segment_id = 3`: Padding positions (`[PAD]`)

Truncation limits: **`MAX_FIRST_TOKENS = 10`**, **`MAX_LAST_TOKENS = 11`** → worst-case unpadded length `1 ([CLS]) + 10 + 1 ([SEP]) + 11 + 1 ([EOS]) = 24 = MAX_SEQ_LEN`.

| Input Mode | Token Sequence (`input_ids`) | `segment_ids` | `attention_mask` (`f32`) |
| :--- | :--- | :--- | :--- |
| **Joint `(first, last)`** | `[CLS] f_1..f_m [SEP] l_1..l_n [EOS] [PAD]*` | `0 1..1 0 2..2 0 3*` | `1.0 ... 1.0 0.0*` |
| **First Only `(first, None)`** | `[CLS] f_1..f_m [SEP] [MASK] [EOS] [PAD]*` | `0 1..1 0 2 0 3*` | `1.0 ... 1.0 0.0*` |
| **Last Only `(None, last)`** | `[CLS] [MASK] [SEP] l_1..l_n [EOS] [PAD]*` | `0 1 0 2..2 0 3*` | `1.0 ... 1.0 0.0*` |
| **Both Empty / Null** | *Bypassed in Rust before ONNX* → returns `null` | — | — |

---

### 4.3 `NameTransformer` (`name2demo-v1`) Architecture Blueprint (Mainstream Modern Transformer Encoder)

Follows the exact battle-tested modern Transformer encoder recipe used across **ModernBERT, Qwen3, Gemma-3, and OLMo-2** — zero convolutions, zero RNNs/LSTMs, zero experimental attention hacks:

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

#### Key Modern Transformer Design Choices

1. **Standard Pre-RMSNorm (`eps = 1e-6`) + LayerScale (`init = 0.1`):**
   Mainstream pre-normalization before both Attention and SwiGLU FFN, plus an Embedding RMSNorm and Final RMSNorm. Decomposes cleanly into 5 elementary opset-17 ONNX ops (`Mul`, `ReduceMean`, `Add`, `Sqrt`, `Div`) with zero custom ops.
2. **Multi-Head Self-Attention with QK-RMSNorm + Half-Rotation RoPE (`theta = 1000.0`):**
   - **6 heads × `head_dim = 32`** (`192` total, even head dim so RoPE half-dim is cleanly `16`).
   - **QK-RMSNorm** (per-head RMSNorm on `Q` and `K` prior to RoPE — standard in Qwen3, Gemma-3, and OLMo-2) keeps attention logits well-conditioned across 2-token vs. 24-token names and stabilizes FP16 weight storage.
   - **Precomputed Half-Rotation RoPE** (`rope_cos` / `rope_sin` constant buffers `(1, 1, 24, 16)` sliced dynamically to `L`, `ROPE_THETA = 1000.0` tuned to `MAX_SEQ_LEN = 24`) — 100% pure opset 17 (`Slice`, `Mul`, `Sub`, `Add`, `Concat`).
   - **Explicit additive attention mask** $M = (1.0 - \text{attention\_mask}) \times (-10^4)$ avoids `-inf` NaNs and PyTorch SDPA custom ops during ONNX export.
3. **SwiGLU FFN (`d_ff = 512`, bias-free):**
   Standard three-matrix gated FFN (`W_down(SiLU(W_gate(u)) * W_up(u))`, multiple of 32 for AVX2/NEON/TensorCore efficiency).
4. **Task-Query Attention Pooling + Baked Post-Hoc Temperature Scaling:**
   Two learned task queries $Q_{\text{task}} = [q_{\text{gender}}; q_{\text{race}}] \in \mathbb{R}^{2 \times 192}$ perform 6-head masked cross-attention over the contextualized token sequence $h$, concatenated with `h[:, 0, :]` (`[CLS]`, 384-dim) → `Linear(384→96) → SiLU → Linear(96→C)` → multiplied by baked post-hoc inverse temperature scalar `inv_temp` → `Softmax`.

#### Exact Layer-by-Layer Parameter, FLOP & ONNX Size Budget

| Stage | Tensor / Layer Specification | Parameters | Share |
| :--- | :--- | --: | --: |
| Token Embedding | `Embedding(4096, 192)` (Unigram Subword) | `786,432` | 21.7% |
| Segment Embedding | `Embedding(4, 192)` (`special, first, last, pad`) | `768` | 0.0% |
| Embed RMSNorm | `RMSNorm(192)` | `192` | 0.0% |
| **6× Block: Multi-Head Self-Attention** | `6 × [Pre-RMSNorm(192) + Q/K/V/O(192×192) + QK-RMSNorm(2×32) + LayerScale(192)]` | `887,424` | 24.4% |
| **6× Block: SwiGLU FFN (`d_ff=512`)** | `6 × [Pre-RMSNorm(192) + 3×(192×512) + LayerScale(192)]` | `1,771,776` | 48.8% |
| Final Norm + Task Attention Pooling | `RMSNorm(192) + 2×Queries(192) + K/V/O(192×192)` | `111,168` | 3.1% |
| Gender Head | `Linear(384->96)+b + Linear(96->2)+b` | `37,154` | 1.0% |
| US Race Head | `Linear(384->96)+b + Linear(96->5)+b` | `37,445` | 1.0% |
| **TOTAL TRAINABLE PARAMETERS** | **`NameTransformer` (`name2demo-v1`)** | **`3,632,359`** | **100.0%** |
| Non-trainable Buffers | `rope_cos`, `rope_sin` `(1, 1, 24, 16)` + `inv_temp_{gender,race}` FP32 | `770` (3.0 KB) | — |

| Export Precision | ONNX File Size | Compute Cost (`L=10` typical / `L=16` long) | Verified Parity vs. PyTorch | Recommendation |
| :--- | --: | --: | --: | :--- |
| **`fp16_weights` (Default Shipped)** | **7.05 MB** (+ ~88 KB `tokenizer.json`) | **55.3 / 88.8 MFLOPs/name** | **`max_abs_diff <= 2.2e-4`** (`100%` argmax agreement, `tract_friendly=True`, `ort_compatible=True`) | **PRIMARY SHIPPED ARTIFACT** — packs **3.63M params** into 7.05 MB on disk; `tract-onnx` constant-folds `Constant(FP16) -> Cast(FP32)` **once at startup** for 100% native FP32 AVX2/NEON runtime speed! |
| FP32 Lossless (Reference) | 13.97 MB | 55.3 / 88.8 MFLOPs/name | `< 3e-7` | Used during training & parity verification (`fp16_weights` vs `fp32`). |
| `int8_weights` (Per-Channel Dequant) | ~3.6 MB | 55.3 / 88.8 MFLOPs/name | `< 1e-3` | Optional smaller fallback (`tract_friendly=True`) if ultra-compact footprint is desired. |

---

### 4.4 Frontier Training, Anti-Leakage Split & Calibration Recipe (Colab A100)

#### 1. Multi-Source Harmonized Training Mixture & US National Prior Alignment

Combine **five complementary supervision streams** in a balanced multi-task data loader (sampling batches with exact task masks `has_gender`, `has_race` and scalar `sample_weight`):

| Stream | Mode | Tasks Supervised | Target Type | Weighting / Prior Alignment |
| :--- | :--- | :--- | :--- | :--- |
| **A. Real Joint Records (NCSBE 2026)** | `(first, last)` + 25% random field dropout | Gender + Race | Hard label (label smoothing $\epsilon=0.02$) | Per-class importance weight $w_r = \text{clip}(\pi^{\text{US}}_r / \hat{\pi}^{\text{NC}}_r, 0.3, 4.0)$ so NC geographic skew does NOT bias national US priors; sub-linear unique-pair deduplication ($w \propto c^{0.5}$) to prevent memorizing the top 100 common names. |
| **B. Census 2020 Bayes-Composed Joint Pairs** | `(first, last)` | Gender + Race | Exact Bayes soft posterior $P_{\text{US}}(r \mid f, l) \propto \pi^{\text{US}}_r P_{2020}(f\mid r) P_{2020}(l\mid r)$ + Census 2020 Sex soft $P(\text{sex}\mid f)$ | Dynamically sampled online on GPU/CPU workers! Injects millions of nationally representative US Hispanic, API (Chinese/Indian/Korean/Vietnamese/Filipino), White, Black, and Other `(first, last)` combinations strictly matching 2020 US national priors. |
| **C. Marginal Race Distributions** (Census 2020 First + Last, Census 2010 Last, Rosenman 2023 First + Last prior-adjusted to $\pi^{\text{US}}$) | `(first, [MASK])` and `([MASK], last)` | Race only (`has_gender=0`) | Soft distribution (KL Divergence) | Sub-linear population weight $w(n) \propto \log(1 + \text{count}(n))$ or $\text{count}(n)^{0.35}$ so both frequent US names (calibration) and long-tail surnames (generalization) contribute strongly. |
| **D. US Living-Population Gender Marginals** (Census 2020 First Sex + Living-Weighted SSA 1880–2024) | `(first, [MASK])` | Gender only (`has_race=0`) | Soft distribution (Binary KL Divergence) | Census 2020 Sex (53.6k living US residents) + survival-weighted SSA (104k names, emphasizing 1955–2024 births). |
| **E. International Immigrant Gender Marginals** (WIPO WGND 2.0) | `(first, [MASK])` | Gender only (`has_race=0`) | Soft/hard distribution (filtered to high-agreement names `wgt` / normalized ASCII) | Moderate mixing weight (~10% of gender batches) so rare East Asian, South Asian, Middle Eastern, African, and Eastern European first names generalize cleanly without overriding US naming conventions (e.g., *Andrea*, *Robin*, *Shannon*). |

#### 2. Strict Name-Disjoint Anti-Leakage Evaluation Split

A common flaw in prior work is random row-level splitting, where `"garcia"` or `"smith"` appears in both train and test. `name2demo` enforces a **deterministic hash-based name-disjoint split** across ALL datasets simultaneously:
- Compute `h_first = blake2b(norm_first) % 100` and `h_last = blake2b(norm_last) % 100`.
- **Train:** `h_first < 85` AND `h_last < 85` (for joint pairs); `< 85` for single-field marginals.
- **Validation & Calibration:** `85 <= h < 92` (strictly unseen names used for early stopping and post-hoc temperature scaling).
- **In-Distribution Unseen-Name Test:** `h >= 92` (strictly unseen surnames & unseen first names across Census 2020, Rosenman, NCSBE, SSA).
- **In-Distribution Seen-Name Real-World Test:** Additional held-out 100k random NCSBE voters (stratified to US 2020 national priors) measuring real-world deployment accuracy on both common + rare names.
- **External Zero-Shot OOD Benchmarks (never touched during training):**
  1. **Tzioumis (2018)** — 4,250 HMDA mortgage applicant first names (Race KL, Brier, ECE, Macro-F1).
  2. **`nomquamgender`** — cleaned cultural-consensus gender probabilities (Gender Brier, ECE, AUROC, F1).

#### 3. Loss Function, Augmentation, Optimization & Post-Hoc Calibration

- **Multi-Task Loss:**
  $$\mathcal{L} = \lambda_{\text{race}} \cdot \mathbb{1}_{\text{has\_race}} \cdot D_{\text{KL}}(q_{\text{race}} \,\|\, p_{\text{race}}) + \lambda_{\text{gender}} \cdot \mathbb{1}_{\text{has\_gender}} \cdot D_{\text{KL}}(q_{\text{gender}} \,\|\, p_{\text{gender}})$$
  with $\lambda_{\text{race}} = 1.0$, $\lambda_{\text{gender}} = 0.8$ (for hard labels, $q$ is the label-smoothed one-hot distribution, making KL divergence mathematically identical up to a constant to cross-entropy!).
- **On-the-Fly Realistic Data Augmentation (Train Only):**
  - **Structured Field Dropout:** On joint `(first, last)` records, drop `first -> [MASK]` with prob `0.20` and drop `last -> [MASK]` with prob `0.20` (for gender-only inputs, drop `last` `0.50` of the time).
  - **Messy Social-Science Noise (prob `0.08`):** Random single-char typo/transposition, truncated first initial (`"j"` + surname), random hyphenated compound surname concatenation (`"smith-jones"`), or middle-name-like space-separated compound first name (`"mary ann"`).
- **Optimizer & Schedule (Colab A100 BF16):**
  - **`MuonAdamW`** — Newton-Schulz orthogonalized **Muon** updates on 2D hidden Transformer matrices paired with **AdamW** (`betas = (0.9, 0.95)`, decoupled weight decay with zero decay on embeddings, RMSNorm, LayerScale, and biases) on embeddings, norms, and heads; gradient clipping `1.0`, **BF16 AMP**, large-batch training (`batch_size = 4096`), linear warmup + cosine decay, **US-2020 IPF (Iterative Proportional Fitting) prior alignment**, and **EMA weight averaging (`decay = 0.999`)**.
- **Post-Hoc Damped-Newton Temperature Scaling Calibration:**
  Freeze EMA weights; optimize scalar $T_{\text{gender}} > 0$ and $T_{\text{race}} > 0$ via damped Newton-Raphson minimizing NLL on the stratified **US-prior-weighted validation set** (shipped `name2demo-v1` values: `T_gender = 1.0265`, `T_race = 1.0373`, verified across `(first, last)`, `(last only)`, and `(first only)` modes). Bake `1.0 / T_gender` and `1.0 / T_race` as scalar ONNX `Mul` constants right before `Softmax`.

#### 4. Target Quality Metrics (Must Beat Bi-LSTM Baseline on Every Axis)

- **US Race (5-class, US-prior-weighted joint test):** Macro-F1 `> 0.72` (overall weighted F1 `> 0.84`), Brier score `< 0.22`, **ECE `< 0.015`** (15-bin).
- **US Race (last-only Census 2020 held-out surnames):** Weighted KL divergence `< 0.25`, ECE `< 0.02`.
- **Gender (Census 2020 + SSA held-out + NCSBE):** AUROC `> 0.985`, Macro-F1 `> 0.945`, Brier score `< 0.045`, **ECE `< 0.010`**.

---

### 4.5 Rust ONNX Runtime Evaluation: `tract-onnx` vs. `ort`

| Criterion | **`tract-onnx` `0.23.11` (100% Pure Rust)** | **`ort` `2.0.0-rc.15` (C++ ONNX Runtime Bindings)** |
| :--- | :--- | :--- |
| **Zero-Hassle `pip install`** | **10/10:** Single self-contained Rust `.so`/`.pyd` wheel (~10–12 MB total including 7.05 MB ONNX). Passes `auditwheel` (`manylinux`), `delocate` (macOS arm64/x86_64), Windows MSVC, `musllinux`, and WASM cleanly. | **5/10:** Requires bundling 25–45 MB platform-specific `libonnxruntime` C++ shared libraries (`auditwheel`/`delocate` hacks + `load-dynamic` + `ORT_DYLIB_PATH`), OR pulling a separate ~30 MB `onnxruntime` Python dependency. Pre-release `2.0.0-rc.15` API churn. |
| **Offline / Embedded Model** | Native `include_bytes!()` → zero filesystem or network I/O. | Native `commit_from_memory()`, but still needs `libonnxruntime` shared library on disk. |
| **Opset 17 Support** | **100% support** for our strict 15-op pure-Transformer opset 17 allowlist (note: avoid opset 18 `ReduceMean` input-axes change!). | Full opset 17–21 support. |
| **CPU Throughput & SIMD** | **Fast for 3.63M-param short-sequence micro-models (`L=10`):** `tract-linalg` includes hand-written x86_64 AVX2/FMA and ARM64 NEON assembly GEMM microkernels. Combined with **deduplication + length-bucketed plans (`L=10, 16, 24`) + lock-free Rayon worker threads**, processes **1M real-world rows in ~0.5–1.3 seconds** on CPU! | ~1.5–2.5× faster on raw dense GEMMs (MLAS/AVX-512), plus optional CUDA/CoreML EPs — valuable mainly for >10M-param server models. |
| **Compile & Maintenance Risk** | Pure Cargo build; deterministic cross-compilation. | C++ binary download / ABI version mismatch risks across OSes. |

**VERDICT:** **Ship `tract-onnx` (`0.23.11`, or unified `tract` `0.23.11`) as the default built-in Rust runtime** for `pip install name2demo` — delivering a compact ~10–12 MB self-contained wheel with zero C++ runtime headaches and multi-million-row throughput. Expose an optional non-default Cargo feature (`ort-backend`) only if future server users explicitly need GPU/AVX-512 C++ ONNX Runtime.

#### Exact ONNX Export & Rust Execution Contract (Zero-Ambiguity Interface)

- **ONNX Opset:** **Opset `17`** (exported with `dynamo=False` in PyTorch 2.x; explicitly NOT 18+, avoiding the opset-18 `ReduceMean` axes-as-input schema change!).
- **Allowed ONNX Operators (Strict Pure-Transformer Opset-17 Allowlist — Zero `Conv`, Zero `LSTM`, 100% verified `tract_ok=True` & `ort_ok=True`):**
  `Gather`, `MatMul`, `Add`, `Sub`, `Mul`, `Div`, `Sqrt`, `Sigmoid`, `ReduceMean` (opset-17 static attribute `axes`), `Softmax`, `Transpose`, `Reshape`, `Slice`, `Concat`, `Cast` (FP16 constant → FP32, folded once at load time). *(Explicitly NO `Conv`, `LSTM`, `GRU`, `LayerNormalization`, `Gelu`, `Where`, `Expand`, `ScatterND`, `NonZero`, `Loop`, `DynamicQuantizeLinear`, or custom SDPA ops!)*
- **ONNX Graph Inputs:**
  1. `input_ids`: `int64`, shape `[batch, seq_len]` (`batch >= 1`, `1 <= seq_len <= 24`)
  2. `segment_ids`: `int64`, shape `[batch, seq_len]`
  3. `attention_mask`: `float32`, shape `[batch, seq_len]` (`1.0` for active tokens, `0.0` for `[PAD]`)
- **ONNX Graph Outputs:**
  1. `gender_probs`: `float32`, shape `[batch, 2]` — calibrated `[prob_female, prob_male]`, rows sum to `1.0`
  2. `race_probs`: `float32`, shape `[batch, 5]` — calibrated `[prob_white, prob_black, prob_hispanic, prob_api, prob_other]`, rows sum to `1.0`
- **Rust Fast-Execution Pipeline (in `src/tokenizer.rs` & `src/model.rs`):**
  1. **Load once via `OnceLock`** from embedded `include_bytes!("../assets/tokenizer.json")` (~88 KB) and `include_bytes!("../assets/name2demo.onnx")` (7.05 MB `fp16_weights`).
  2. **Compile 3 concretized length-bucketed `tract` optimized plans** from the ONE ONNX file at startup (~230 ms total; `Constant(FP16)->Cast(FP32)` and RoPE `Slice` constants fold statically once!):
     - Bucket S: `seq_len = 10` (covers ~80–85% of US names, e.g. `[CLS] mar ia [SEP] gar cia [EOS]` = 7 subwords!)
     - Bucket M: `seq_len = 16` (covers ~14–18% longer / compound names)
     - Bucket L: `seq_len = 24` (covers remaining ~1–3% very long hyphenated names)
  3. **Deduplicate** normalized inputs using `ahash` (`src/dedup.rs`) so repeated names run inference **only once**.
  4. **Tokenize via exact Viterbi DP (`src/tokenizer.rs`, `< 300 ns/name`)**, bucket unique names into `L = 10 / 16 / 24`, chunk into micro-batches of `128`, execute across **Rayon worker threads** (`par_chunks`), and scatter `[f32; 2]` / `[f32; 5]` predictions back into contiguous Arrow/Polars buffers (or NumPy/Python arrays for Pandas).
- **Numerical Parity Gate:** CI/export script MUST verify PyTorch FP32 vs. ONNX Runtime AND Rust `tract-onnx` outputs across diverse test names (joint, first-only, last-only, Unicode, hyphens, max-length) with **`max_abs_diff < 5e-4`** (`fp16_weights`, verified `<= 2.2e-4`) and **`< 1e-5`** (`fp32`, verified `< 3e-7`).

---

## 5. Clean Python, Polars, Pandas, Direct File I/O & CLI API (`name2demo`)

`name2demo` serves **two audiences effortlessly** with the exact same multithreaded Rust ONNX engine underneath:
1. **Data Engineers & High-Scale Pipelines:** Native zero-copy **Polars expressions** (`pyo3-polars`, `LazyFrame` & streaming) and vectorized **Pandas** `Series`/`DataFrame` accessors.
2. **Social Scientists (Economics, Sociology, Political Science, Public Health):** Zero-boilerplate **one-line file I/O** (`predict_file` for CSV/TSV/Parquet/Excel/Stata `.dta`), smart column auto-detection, messy `full_name` splitting (`"Smith, John A."`, `"Dr. María De La Cruz Jr."`), flat human-readable output columns, and a **zero-code CLI**.

### 5.1 Output Schema Contract

#### A. Polars Expression Outputs (`pl.Struct`, zero-copy columnar)

- **`predict_gender(...)`** returns `pl.Struct`:
  ```python
  {
      "gender": pl.String,        # "female" | "male" | "unknown" (if threshold > 0.5) | null
      "prob_female": pl.Float32,  # calibrated P(female | name)
      "prob_male": pl.Float32,    # calibrated P(male | name) = 1 - prob_female
      "confidence": pl.Float32,   # max(prob_female, prob_male)
  }
  ```
- **`predict_race(...)`** returns `pl.Struct`:
  ```python
  {
      "race": pl.String,          # "white" | "black" | "hispanic" | "api" | "other" | "unknown" | null
      "prob_white": pl.Float32,
      "prob_black": pl.Float32,
      "prob_hispanic": pl.Float32,
      "prob_api": pl.Float32,
      "prob_other": pl.Float32,
      "confidence": pl.Float32,   # max(prob_white, ..., prob_other)
  }
  ```
- **`predict(...)`** (joint single forward pass!) returns `pl.Struct` combining both sets of flat fields:
  `gender, prob_female, prob_male, gender_confidence, race, prob_white, prob_black, prob_hispanic, prob_api, prob_other, race_confidence`.

*(Power users call `.struct.unnest()` in Polars; flat DataFrame/Pandas/File helpers automatically unpack into flat top-level columns!)*

### 5.2 Polars Native API (`pyo3-polars`)

```python
import polars as pl
import name2demo

df = pl.DataFrame({
    "first": ["María", "Wei", "DeAndre", "Andrea"],
    "last":  ["De La Cruz", "Chen", "Washington", "Rossi"],
})

# 1. Functional Polars expressions (works identically in DataFrame & LazyFrame!)
out = df.with_columns(
    name2demo.predict_gender(pl.col("first"), pl.col("last")).alias("g"),
    name2demo.predict_race(pl.col("first"), pl.col("last")).alias("r"),
).unnest("g", "r")

# 2. Single-pass joint prediction (2x faster when needing both gender & race!)
out = df.with_columns(
    name2demo.predict(pl.col("first"), pl.col("last")).alias("demo")
).unnest("demo")

# 3. Polars Expr namespace accessor (.name2demo.*)
out = df.lazy().with_columns(
    pl.col("first").name2demo.predict_gender(threshold=0.7).alias("g"),
    pl.col("last").name2demo.predict_race().alias("r"),             # last-only mode
    pl.col("first").name2demo.predict_race(last=pl.col("last")).alias("r_full"),
).collect()

# 4. Messy single full-name column (auto-split in Rust!)
authors = pl.DataFrame({"author": ["Smith, John A.", "Dr. Elena García-López Jr."]})
authors.with_columns(
    pl.col("author").name2demo.predict_from_full_name().alias("demo")
).unnest("demo")
```

### 5.3 First-Class Pandas API (Optional Integration, Zero PyTorch, Zero Python Row Loops)

Automatically registered safely whenever `pandas` is installed (`try: import pandas` guard — `pandas` is an optional extra `pip install name2demo[pandas]`, never hard-required):

```python
import pandas as pd
import name2demo

df = pd.DataFrame({
    "first_name": ["Ada", "José", "Aaliyah"],
    "last_name":  ["Lovelace", "Nuñez", "Brooks"],
})

# 1. Functional API accepting pd.Series -> returns pd.DataFrame aligned to input index!
g_df = name2demo.predict_gender(df["first_name"])
r_df = name2demo.predict_race(df["first_name"], df["last_name"])

# 2. Pandas Series & DataFrame custom accessors (.name2demo.*)
g_df = df["first_name"].name2demo.predict_gender(threshold=0.7)
full = df.name2demo.predict(first="first_name", last="last_name")  # appends flat columns!
full = df.name2demo.predict_race("first_name", "last_name")
full = df.name2demo.predict(full_name="author_col")                # smart full-name split!
```

*Implementation note:* Pandas `Series` passes directly to the Rust PyO3 batch engine (`_rust_predict_batch`) without forcing a full DataFrame copy, returning aligned `float32`/string columns at Rust speed.

### 5.4 Scalar / Sequence Convenience API (Quick Interactive Checks)

```python
# Single string -> clean Python dict
name2demo.predict_gender("María")
# {'gender': 'female', 'prob_female': 0.996, 'prob_male': 0.004, 'confidence': 0.996}

name2demo.predict_race("José", "Nuñez")
# {'race': 'hispanic', 'prob_white': 0.021, 'prob_black': 0.004, 'prob_hispanic': 0.968, ...}

name2demo.predict("Dr. Ada Lovelace")  # full_name auto-split in Rust!

# list[str] / tuple[str] / numpy.ndarray -> list[dict] (or Polars/Pandas DF via return_type="df")
name2demo.predict_gender(["Alice", "Bob", "Taylor"])
```

### 5.5 Social-Scientist One-Line File API (`predict_file`) & Zero-Code CLI

Designed so economists, sociologists, and political scientists can annotate Excel spreadsheets, CSVs, Parquet files, or **Stata `.dta`** datasets in **one line** or **zero Python code**:

```python
import name2demo

# Auto-detects file format (.csv, .tsv, .parquet, .ndjson, .xlsx/.xls, .dta)
# Auto-detects name columns if omitted (first_name/fname/given_name, last_name/lname/surname, full_name/name)
name2demo.predict_file("survey_respondents.dta", output="survey_with_demo.dta")
name2demo.predict_file("authors.xlsx", full_name="author_name", output="authors_scored.xlsx")
df = name2demo.predict_file("voters.csv", first="fname", last="lname", tasks=("gender", "race"))
```

#### Smart Column Auto-Detection Order (when `first`, `last`, `full_name` are all `None`)

1. Case-insensitive normalized column match (`strip().lower()`, ignoring underscores/spaces):
   - **First name candidates:** `first_name`, `firstname`, `fname`, `first`, `given_name`, `givenname`, `forename`.
   - **Last name candidates:** `last_name`, `lastname`, `lname`, `last`, `surname`, `family_name`, `familyname`.
   - **Full name candidates (used only if neither first nor last matched):** `full_name`, `fullname`, `name`, `author`, `author_name`, `person_name`, `respondent_name`.
2. If ambiguous or no match is found, raise a friendly `ValueError` listing the file's actual columns and an exact copy-pasteable example command.
3. For optional formats (`.xlsx` needing `openpyxl`, `.dta` needing `pandas`), raise an actionable `ImportError`: e.g., `Reading Stata (.dta) files requires pandas. Install with: pip install "name2demo[stata]"`.

#### Zero-Code CLI (`name2demo` console script)

```bash
# Quick single-name check (zero Python!)
name2demo "Ada Lovelace"
name2demo --first "Andrea" --last "Rossi"

# Batch file scoring (CSV, TSV, Parquet, Excel, Stata .dta)
name2demo input.csv -o output.csv                           # auto-detects columns!
name2demo authors.xlsx --full-name author_name -o out.csv
name2demo panel.dta --first fname --last lname --tasks race -o panel_race.dta
name2demo voters.parquet --gender-threshold 0.7 -o voters_scored.parquet
```

#### Rust Full-Name Splitter Contract (`split_full_name` in `src/normalize.rs`)

Handles real-world messy bibliographic & administrative formats before normalization:
- **Comma-inverted (`"Last, First [Middle]"`):** `"Smith, John A."` → `("john", "smith")`; `"De La Cruz, Dr. María Elena Jr."` → `("maria", "de la cruz")`.
- **Standard order (`"[Prefix] First [Middle] Last [Suffix]"`):** Strips leading honorifics (`dr`, `mr`, `mrs`, `ms`, `prof`, `rev`, `hon`, ...) and trailing suffixes (`jr`, `sr`, `ii`, `iii`, `iv`, `phd`, `md`, `esq`, ...), recognizes multi-word **compound surname particles** (`de`, `del`, `de la`, `de los`, `de las`, `van`, `van der`, `van den`, `von`, `la`, `le`, `da`, `dos`, `das`, `di`, `du`, `st`, `saint`, `san`, `santa`, `ben`, `bin`, `ibn`, `al`, `el`, `mac`, `mc`, `o'`), and drops middle initials (`"J. Robert Oppenheimer"` → `("robert", "oppenheimer")` when first token is a 1-letter initial followed by a full given name, else `"John A. Smith"` → `("john", "smith")`).

---

## 6. Ethical Scope & Responsible Research Notice

`name2demo` is engineered exclusively for **aggregate population-level statistical analysis, equity audits, scientometrics, and social-science research** (e.g., studying representation trends or disparity gaps where self-reported demographics are unavailable). Because name-based estimates are inherently probabilistic proxies tied to US Census / administrative reference populations:
- Predictions must **never** be treated as verified individual identity, ancestry, or self-reported race/gender.
- Do **not** use `name2demo` for individual profiling or high-stakes decisions affecting individuals (hiring, credit, housing, policing, healthcare eligibility, or access to services).
- Always prefer **calibrated probabilities** (`prob_female`, `prob_white`, ..., `prob_other`) over hard labels in downstream statistical estimators, and report uncertainty/sensitivity checks.

## 7. Embedded 2020 Census Geography, Neural-BIFSG Fusion, and Fair-Lending Audit Helpers

### 7.1 Embedded 2020 Census DHC Table P11 (`assets/geo_census2020.bin`)

`training/build_geo_table.py` streams `usgeo2020.dhc` and `us000062020.dhc` via HTTP Range requests from the US Census Bureau 2020 DHC National archive without a Census API key and compiles `assets/geo_census2020.bin` (`N2DGEO01`, `590,240` bytes; `assets/geo_metadata.json`). Table P11 reports voting-age (18+) race and ethnicity counts matching PL 94-171 Table P4:

- Coverage (`geocomp == "00"`): `52` states/DC/PR (`SUMLEV 040`), `3,221` counties (`050`), and `33,615` inhabited 5-digit ZCTAs (`860`, excluding 159 uninhabited ZCTAs), for `36,888` 16-byte records (`<II4H`).
- Quantization: the first four class proportions (`white`, `black`, `hispanic`, `api`) are quantized to `u16` out of `65535` via largest-remainder rounding, with `other` implied by the residual (`max_u16_quantization_abs_error = 1.1715e-05`).
- Priors: 50-state + DC 18+ national marginal (`258,343,281` adults) `PI_US_18PLUS = [0.60817751, 0.11715451, 0.16769467, 0.06257293, 0.04440038]`; `name2demo-v1` training prior `PI_MODEL = [0.5784, 0.1205, 0.1873, 0.0613, 0.0525]`.
- Lookup (`src/geo.rs`): resolves `zip -> county -> state` using O(1) arrays for states and ZCTAs plus binary search for counties. Accepts unpadded integer codes (`2138`), float-encoded strings (`"2138.0"`), ZIP+4 (`"02138-1234"`, `"021381234"`), 5-digit county FIPS, Census GEOIDs (`"0500000US06037"`), 3-digit intra-state county FIPS paired with state (`"063"` + `"NC"`), USPS codes, and full state names.

### 7.2 Exact Bayesian Fusion (`src/bifsg.rs`)

For each class $r \in \{\text{white}, \text{black}, \text{hispanic}, \text{api}, \text{other}\}$, `fuse_race` combines the `name2demo-v1` name posterior with empirical-Bayes smoothed geographic priors:

$$P_{\text{geo}}(r \mid g, \alpha) = \frac{\text{pop}_{18}(g) \cdot P_{\text{raw}}(r \mid g) + \alpha \cdot \pi^{\text{US}, 18+}_r}{\text{pop}_{18}(g) + \alpha}$$

$$\text{unnorm}_r = \pi_r \cdot \frac{P_{\text{model}}(r \mid \text{name})}{\pi^{\text{model}}_r} \cdot \frac{P_{\text{geo}}(r \mid g, \alpha)}{\pi^{\text{US}, 18+}_r}$$

By default, $\alpha = 0.5$ (`DEFAULT_SMOOTHING_ALPHA`), which keeps populous ZCTAs/counties within `1e-4` of raw Census shares while avoiding zero cells (`9,341` ZCTAs and `116` counties have at least one zero-count cell). When geography matches and no custom `prior` is passed, $\pi = \pi^{\text{US}, 18+}$ so $\pi_r / \pi^{\text{US}, 18+}_r$ cancels to $P_{\text{geo}}(r \mid g, \alpha)$. When geography does not match (`GeoLevel::None`) and no custom `prior` is passed, $\pi = \pi^{\text{model}}$, giving exact parity with `name2demo-v1`. If `smoothing=0.0` creates a `0/0` zero-sum posterior, `fuse_race` falls back to $P_{\text{model}}(r \mid \text{name})$ (or $P_{\text{geo}}$ for geo-only rows).

### 7.3 Geography, BIFSG, and Audit APIs

- `geo_info()` and `lookup_geo(zip=None, county=None, state=None)` expose the embedded Census P11 table across scalars, lists, Polars `Expr`/`Series`/`DataFrame`/`LazyFrame`, and pandas `Series`/`DataFrame`.
- `predict_race`, `predict`, `predict_file`, and the `name2demo` CLI accept `zip`, `county`, `state`, `prior` (`"us_18plus"`, `"us_all"`, 5-element sequence, or dict), `smoothing`, and `include_geo_level`. DataFrame/LazyFrame accessors, `predict_file`, and CLI also accept `auto_geo` (`--auto-geo`) to match common `zip_code`/`county_fips`/`state_abbr` column names.
- `python/name2demo/audit.py` (re-exported from `name2demo`) provides four Polars-backed estimators with pandas `DataFrame` interop: `estimate_group_shares` (CFPB probability-weighted share, analytic SE, Wald CI, `argmax_share`, and confidence-thresholded comparison), `estimate_disparity` (CFPB weighted outcome mean `mu_r`, joint influence-function sandwich SEs accounting for covariance with `reference`, Wald gap test, and Adverse Impact Ratio `air` with log-ratio CI and `below_four_fifths` for `air < 0.80`), `proxy_diagnostics`, and `calibration_summary`.
