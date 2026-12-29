//! Exact Bayesian fusion (BIFSG / BISG / Geo-only / Custom-prior)
//! combining `name2demo` calibrated name posteriors with 2020 US Census geography
//! (Blocks, Block Groups, Tracts, ZCTAs, Counties, States), Census Table P12 (`age`, `sex`),
//! and party registration (`party`) likelihoods.
//!
//! ## Exact Bayesian Formula
//!
//! For race/ethnicity class `r in {white, black, hispanic, api, other}`:
//!
//! ```text
//! unnorm[r] = pi[r]
//!           * (P_model(r | name) / PI_MODEL[r])
//!           * (P_geo(r | geo, alpha) / PI_US_18PLUS[r])
//!           * L_demo(age, sex | r, p12_geo)
//!           * L_party(party | r)
//! ```
//!
//! - When `geo` matches and no custom `prior` is supplied, `pi = PI_US_18PLUS`,
//!   so `pi[r] / PI_US_18PLUS[r]` cancels analytically to `P_geo(r | geo, alpha)`, where
//!   `P_geo` is hierarchically Empirical-Bayes smoothed toward its immediate parent geography
//!   (`block -> block_group -> tract -> county -> state -> US`).
//! - When fusing with an 18+ base prior (`geo` matched, or covariates-only with `PI_US_18PLUS`),
//!   `L_demo(age, sex | r, p12_geo)` uses 18+-conditioned P12 (`P_P12(age, sex | r) / P_P12(age >= 18 | r)`)
//!   so adult queries never double-count `P(age >= 18 | r)` and minor queries recover exact minor counts.
//! - When `geo` does not match (`GeoLevel::None`) and `name` is present without custom `prior`,
//!   `pi = PI_MODEL` (all-ages), preserving exact name-only posteriors when `age`/`sex`/`party`
//!   are absent, and multiplying `P_model(r | name) * L_demo_all_ages * L_party` when covariates are given.
//! - When `name` is missing and `geo` or covariates match, omits the name factor.
//! - When `name`, `geo`, and all valid covariates are missing, returns `None`.
//! - When `alpha == 0.0` or zero-likelihood cells produce a zero/non-finite denominator,
//!   falls back cleanly without NaNs.

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::dedup::{DedupPair, DedupSingle, INVALID_KEY};
use crate::geo::{
    DEFAULT_SMOOTHING_ALPHA, GeoLevel, GeoMatch, GeoTable, PI_MODEL, PI_US_18PLUS, Sex,
    global_geo, global_p12, strip_float_zero_suffix, trim_quotes_and_ws,
};
use crate::model::{
    GenderPrediction, RacePrediction, predict_both_one, predict_both_pair_batch, predict_race_one,
    predict_race_pair_batch, predict_race_single_batch,
};

const PAR_THRESHOLD: usize = 4096;

/// Built-in Pew/US empirical registered-voter `P(party | race)` likelihoods
/// in `[white, black, hispanic, api, other]` order.
pub const PARTY_LIKELIHOOD_DEM: [f64; 5] = [0.32, 0.75, 0.45, 0.43, 0.44];
pub const PARTY_LIKELIHOOD_REP: [f64; 5] = [0.41, 0.05, 0.21, 0.20, 0.22];
pub const PARTY_LIKELIHOOD_IND: [f64; 5] = [0.27, 0.20, 0.34, 0.37, 0.34];

/// Parse integer age in `0..=125` from messy string representations (`"29"`, `"29.0"`).
#[inline]
pub fn parse_age(raw: &str) -> Option<i32> {
    let mut s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }
    s = strip_float_zero_suffix(s);
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val = s.parse::<i32>().ok()?;
    (0..=125).contains(&val).then_some(val)
}

/// Parse binary Census sex from string/numeric codes (`"f"`/`"female"`/`"1"` -> `Female`,
/// `"m"`/`"male"`/`"0"` -> `Male`, `"u"`/`""` -> `None`).
#[inline]
pub fn parse_sex(raw: &str) -> Option<Sex> {
    let mut s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }
    s = strip_float_zero_suffix(s);
    if s.eq_ignore_ascii_case("f") || s.eq_ignore_ascii_case("female") || s == "1" {
        Some(Sex::Female)
    } else if s.eq_ignore_ascii_case("m") || s.eq_ignore_ascii_case("male") || s == "0" {
        Some(Sex::Male)
    } else {
        None
    }
}

/// Canonicalize common US party registration codes to `"dem"`, `"rep"`, or `"ind"`.
#[inline]
pub fn canonical_party(token_lower: &str) -> Option<&'static str> {
    match token_lower {
        "dem" | "d" | "democrat" | "democratic" => Some("dem"),
        "rep" | "r" | "republican" | "gop" => Some("rep"),
        "ind" | "i" | "independent" | "una" | "unaffiliated" | "npa" | "lib" | "libertarian"
        | "grn" | "green" | "other" | "oth" => Some("ind"),
        _ => None,
    }
}

#[inline]
fn default_party_likelihood(canon: &str) -> Option<[f64; 5]> {
    match canon {
        "dem" => Some(PARTY_LIKELIHOOD_DEM),
        "rep" => Some(PARTY_LIKELIHOOD_REP),
        "ind" => Some(PARTY_LIKELIHOOD_IND),
        _ => None,
    }
}

/// Validated configuration for Bayesian demographic fusion.
#[derive(Debug, Clone)]
pub struct BifsgConfig {
    /// Optional custom normalized population prior `[white, black, hispanic, api, other]`.
    pub prior: Option<[f64; 5]>,
    /// Dirichlet shrinkage strength `alpha >= 0.0` toward `PI_US_18PLUS`.
    pub smoothing: f64,
    /// Optional custom `P(party | race)` likelihoods keyed by lowercase party token.
    pub party_priors: Option<BTreeMap<String, [f64; 5]>>,
}

impl Default for BifsgConfig {
    #[inline]
    fn default() -> Self {
        Self {
            prior: None,
            smoothing: DEFAULT_SMOOTHING_ALPHA,
            party_priors: None,
        }
    }
}

impl BifsgConfig {
    /// Validate and construct a `BifsgConfig` from optional `prior`, `smoothing`, and `party_priors`.
    pub fn new(
        prior: Option<[f64; 5]>,
        smoothing: Option<f64>,
        party_priors: Option<BTreeMap<String, [f64; 5]>>,
    ) -> Result<Self, String> {
        let alpha = smoothing.unwrap_or(DEFAULT_SMOOTHING_ALPHA);
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(format!(
                "smoothing must be finite and >= 0.0, got {alpha}"
            ));
        }

        let norm_prior = match prior {
            Some(p) => {
                for (i, &val) in p.iter().enumerate() {
                    if !val.is_finite() || val < 0.0 {
                        return Err(format!(
                            "prior[{i}] must be finite and >= 0.0, got {val}"
                        ));
                    }
                }
                let sum: f64 = p.iter().sum();
                if !sum.is_finite() || sum <= 0.0 {
                    return Err("prior must have a positive finite sum".to_string());
                }
                let inv = 1.0 / sum;
                Some([
                    p[0] * inv,
                    p[1] * inv,
                    p[2] * inv,
                    p[3] * inv,
                    p[4] * inv,
                ])
            }
            None => None,
        };

        let validated_party = match party_priors {
            Some(map) => {
                if map.is_empty() {
                    return Err("party_priors must not be empty".to_string());
                }
                let mut out = BTreeMap::new();
                for (raw_k, arr) in map {
                    let k = raw_k.trim().to_ascii_lowercase();
                    if k.is_empty() {
                        return Err("party_priors keys must be non-empty".to_string());
                    }
                    if out.contains_key(&k) {
                        return Err(format!(
                            "duplicate party_priors key after normalization: {k:?}"
                        ));
                    }
                    for (i, &val) in arr.iter().enumerate() {
                        if !val.is_finite() || val <= 0.0 {
                            return Err(format!(
                                "party_priors[{k:?}][{i}] must be finite and > 0.0, got {val}"
                            ));
                        }
                    }
                    out.insert(k, arr);
                }
                Some(out)
            }
            None => None,
        };

        Ok(Self {
            prior: norm_prior,
            smoothing: alpha,
            party_priors: validated_party,
        })
    }

    /// Resolve `P(party | race)` likelihood for a raw party string using custom overrides or the
    /// built-in empirical registered-voter matrix.
    #[inline]
    pub fn party_likelihood(&self, raw: &str) -> Option<[f64; 5]> {
        let s = trim_quotes_and_ws(raw);
        if s.is_empty() {
            return None;
        }
        let mut stack = [0u8; 64];
        let lower_owned: String;
        let lower: &str = if s.is_ascii() && s.len() <= stack.len() {
            for (dst, src) in stack.iter_mut().zip(s.bytes()) {
                *dst = src.to_ascii_lowercase();
            }
            // SAFETY: lowercasing ASCII preserves valid UTF-8.
            unsafe { std::str::from_utf8_unchecked(&stack[..s.len()]) }
        } else {
            lower_owned = s.to_ascii_lowercase();
            &lower_owned
        };

        if let Some(ref custom) = self.party_priors {
            if let Some(&arr) = custom.get(lower) {
                return Some(arr);
            }
            if let Some(canon) = canonical_party(lower) {
                if let Some(&arr) = custom.get(canon) {
                    return Some(arr);
                }
            }
        }

        canonical_party(lower).and_then(default_party_likelihood)
    }
}

/// Fused race/ethnicity prediction along with the matched geography level.
#[derive(Debug, Clone, Copy)]
pub struct BifsgPrediction {
    pub race: RacePrediction,
    pub geo_level: GeoLevel,
}

#[inline]
fn probs_f64_to_race_pred(p: &[f64; 5]) -> RacePrediction {
    RacePrediction {
        probs: [
            p[0] as f32,
            p[1] as f32,
            p[2] as f32,
            p[3] as f32,
            p[4] as f32,
        ],
    }
}

#[inline]
fn normalize_or_fallback(
    unnorm: &[f64; 5],
    sum: f64,
    fallback: RacePrediction,
) -> RacePrediction {
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        let probs = [
            (unnorm[0] * inv) as f32,
            (unnorm[1] * inv) as f32,
            (unnorm[2] * inv) as f32,
            (unnorm[3] * inv) as f32,
            (unnorm[4] * inv) as f32,
        ];
        if probs.iter().all(|x| x.is_finite()) {
            return RacePrediction { probs };
        }
    }
    fallback
}

/// Combine optional name probabilities, optional geography match, and optional demographic/party
/// covariates (`age`, `sex`, `party`) via exact Bayes' rule.
#[inline]
pub fn fuse_race(
    name_pred: Option<RacePrediction>,
    geo_match: Option<GeoMatch>,
    age: Option<i32>,
    sex: Option<Sex>,
    party: Option<&str>,
    cfg: &BifsgConfig,
) -> Option<BifsgPrediction> {
    let valid_age = age.filter(|&a| (0..=125).contains(&a));
    let l_party = party.and_then(|p| cfg.party_likelihood(p));
    let base_is_18plus = geo_match.is_some() || (name_pred.is_none() && cfg.prior.is_none());
    let l_demo = if valid_age.is_some() || sex.is_some() {
        let (sfips, cfips) = match geo_match {
            Some(gm) => (gm.state_fips, gm.county_fips),
            None => (None, None),
        };
        if base_is_18plus {
            global_p12().likelihood_18plus(sfips, cfips, valid_age, sex)
        } else {
            global_p12().likelihood(sfips, cfips, valid_age, sex)
        }
    } else {
        None
    };

    if name_pred.is_none() && geo_match.is_none() && l_demo.is_none() && l_party.is_none() {
        return None;
    }

    // Preserve exact name-only output when no geo, covariates, or custom prior exist.
    if let (Some(np), None, None, None, None) =
        (name_pred, geo_match, l_demo, l_party, cfg.prior)
    {
        return Some(BifsgPrediction {
            race: np,
            geo_level: GeoLevel::None,
        });
    }

    let mut unnorm = [0.0f64; 5];
    let mut sum = 0.0f64;

    match geo_match {
        Some(gm) => {
            let p_geo = global_geo().smoothed_probs_for_match(&gm, cfg.smoothing);
            let fallback = name_pred.unwrap_or_else(|| probs_f64_to_race_pred(&p_geo));
            for r in 0..5 {
                let mut v = match cfg.prior {
                    None => p_geo[r],
                    Some(pi) => pi[r] * (p_geo[r] / PI_US_18PLUS[r]),
                };
                if let Some(np) = name_pred {
                    v *= (np.probs[r] as f64) / PI_MODEL[r];
                }
                if let Some(ld) = l_demo {
                    v *= ld[r];
                }
                if let Some(lp) = l_party {
                    v *= lp[r];
                }
                unnorm[r] = v;
                sum += v;
            }
            Some(BifsgPrediction {
                race: normalize_or_fallback(&unnorm, sum, fallback),
                geo_level: gm.level,
            })
        }
        None => {
            let fallback =
                name_pred.unwrap_or_else(|| probs_f64_to_race_pred(&cfg.prior.unwrap_or(PI_US_18PLUS)));
            for r in 0..5 {
                let mut v = match (name_pred, cfg.prior) {
                    (Some(np), None) => np.probs[r] as f64,
                    (Some(np), Some(pi)) => pi[r] * ((np.probs[r] as f64) / PI_MODEL[r]),
                    (None, Some(pi)) => pi[r],
                    (None, None) => PI_US_18PLUS[r],
                };
                if let Some(ld) = l_demo {
                    v *= ld[r];
                }
                if let Some(lp) = l_party {
                    v *= lp[r];
                }
                unnorm[r] = v;
                sum += v;
            }
            Some(BifsgPrediction {
                race: normalize_or_fallback(&unnorm, sum, fallback),
                geo_level: GeoLevel::None,
            })
        }
    }
}

/// Scalar BIFSG race prediction for normalized `(first_norm, last_norm)`, optional geography,
/// and optional `(age, sex, party)` covariates.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn predict_race_geo_one(
    first_norm: &str,
    last_norm: &str,
    zip: Option<&str>,
    county: Option<&str>,
    state: Option<&str>,
    tract: Option<&str>,
    block_group: Option<&str>,
    block: Option<&str>,
    age: Option<&str>,
    sex: Option<&str>,
    party: Option<&str>,
    cfg: &BifsgConfig,
) -> Option<BifsgPrediction> {
    let has_name = !first_norm.is_empty() || !last_norm.is_empty();
    let name_pred = if has_name {
        Some(predict_race_one(first_norm, last_norm))
    } else {
        None
    };
    let geo_match = global_geo().lookup(zip, county, state, tract, block_group, block);
    let parsed_age = age.and_then(parse_age);
    let parsed_sex = sex.and_then(parse_sex);
    fuse_race(name_pred, geo_match, parsed_age, parsed_sex, party, cfg)
}

/// Scalar single-pass gender + BIFSG race prediction for normalized `(first_norm, last_norm)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn predict_both_geo_one(
    first_norm: &str,
    last_norm: &str,
    zip: Option<&str>,
    county: Option<&str>,
    state: Option<&str>,
    tract: Option<&str>,
    block_group: Option<&str>,
    block: Option<&str>,
    age: Option<&str>,
    sex: Option<&str>,
    party: Option<&str>,
    cfg: &BifsgConfig,
) -> (Option<GenderPrediction>, Option<BifsgPrediction>) {
    let has_name = !first_norm.is_empty() || !last_norm.is_empty();
    let (gender_pred, name_race) = if has_name {
        let (g, r) = predict_both_one(first_norm, last_norm);
        (Some(g), Some(r))
    } else {
        (None, None)
    };
    let geo_match = global_geo().lookup(zip, county, state, tract, block_group, block);
    let parsed_age = age.and_then(parse_age);
    let parsed_sex = sex.and_then(parse_sex);
    let race_pred = fuse_race(name_race, geo_match, parsed_age, parsed_sex, party, cfg);
    (gender_pred, race_pred)
}

/// Abstract read-only column of optional geographic/covariate strings supporting scalar broadcast (`len == 1`).
pub trait GeoColumn: Sync {
    /// `None` if column is omitted; `Some(len)` otherwise (`1` broadcasts to any target length).
    fn geo_len(&self) -> Option<usize>;

    /// Return the value at `row` (for `geo_len() == Some(1)`, returns element `0`).
    fn geo_get(&self, row: usize) -> Option<&str>;
}

/// Omitted geography/covariate column.
pub struct EmptyGeo;

impl GeoColumn for EmptyGeo {
    #[inline]
    fn geo_len(&self) -> Option<usize> {
        None
    }

    #[inline]
    fn geo_get(&self, _row: usize) -> Option<&str> {
        None
    }
}

/// Scalar broadcast geography/covariate column.
pub struct ScalarGeo<'a>(pub Option<&'a str>);

impl GeoColumn for ScalarGeo<'_> {
    #[inline]
    fn geo_len(&self) -> Option<usize> {
        Some(1)
    }

    #[inline]
    fn geo_get(&self, _row: usize) -> Option<&str> {
        self.0
    }
}

/// Owned slice of optional geography/covariate strings (broadcasting automatically when `len() == 1`).
pub struct SliceGeo<'a>(pub &'a [Option<String>]);

impl GeoColumn for SliceGeo<'_> {
    #[inline]
    fn geo_len(&self) -> Option<usize> {
        Some(self.0.len())
    }

    #[inline]
    fn geo_get(&self, row: usize) -> Option<&str> {
        if self.0.len() == 1 {
            self.0[0].as_deref()
        } else {
            self.0.get(row).and_then(|o| o.as_deref())
        }
    }
}

static EMPTY_COL: EmptyGeo = EmptyGeo;

/// Bundled references to the 6 hierarchical geography columns.
#[derive(Clone, Copy)]
pub struct GeoInputs<'a> {
    pub zip: &'a dyn GeoColumn,
    pub county: &'a dyn GeoColumn,
    pub state: &'a dyn GeoColumn,
    pub tract: &'a dyn GeoColumn,
    pub block_group: &'a dyn GeoColumn,
    pub block: &'a dyn GeoColumn,
}

impl<'a> GeoInputs<'a> {
    pub const fn empty() -> Self {
        Self {
            zip: &EMPTY_COL,
            county: &EMPTY_COL,
            state: &EMPTY_COL,
            tract: &EMPTY_COL,
            block_group: &EMPTY_COL,
            block: &EMPTY_COL,
        }
    }

    #[inline]
    pub fn all_broadcast(&self) -> bool {
        is_geo_broadcast(self.zip)
            && is_geo_broadcast(self.county)
            && is_geo_broadcast(self.state)
            && is_geo_broadcast(self.tract)
            && is_geo_broadcast(self.block_group)
            && is_geo_broadcast(self.block)
    }

    #[inline]
    pub fn lookup_row(&self, geo: &GeoTable, row: usize) -> Option<GeoMatch> {
        geo.lookup(
            self.zip.geo_get(row),
            self.county.geo_get(row),
            self.state.geo_get(row),
            self.tract.geo_get(row),
            self.block_group.geo_get(row),
            self.block.geo_get(row),
        )
    }
}

/// Bundled references to the 3 auxiliary demographic/party covariate columns (`age`, `sex`, `party`).
#[derive(Clone, Copy)]
pub struct CovariateInputs<'a> {
    pub age: &'a dyn GeoColumn,
    pub sex: &'a dyn GeoColumn,
    pub party: &'a dyn GeoColumn,
}

impl<'a> CovariateInputs<'a> {
    pub const fn empty() -> Self {
        Self {
            age: &EMPTY_COL,
            sex: &EMPTY_COL,
            party: &EMPTY_COL,
        }
    }

    #[inline]
    pub fn all_broadcast(&self) -> bool {
        is_geo_broadcast(self.age)
            && is_geo_broadcast(self.sex)
            && is_geo_broadcast(self.party)
    }

    #[inline]
    pub fn get_row(&self, row: usize) -> (Option<i32>, Option<Sex>, Option<&str>) {
        let age = self.age.geo_get(row).and_then(parse_age);
        let sex = self.sex.geo_get(row).and_then(parse_sex);
        let party = self.party.geo_get(row);
        (age, sex, party)
    }
}

/// Resolve the output row count across participating columns, allowing length-1 broadcast
/// and preserving 0-row outputs when any non-broadcast column has length `0`.
pub fn resolve_broadcast_len(lens: &[usize]) -> Result<usize, String> {
    let mut target: Option<usize> = None;
    for &len in lens {
        if len == 1 {
            continue;
        }
        match target {
            None => target = Some(len),
            Some(t) if t == len => {}
            Some(t) => {
                return Err(format!(
                    "incompatible column lengths for broadcast: {t} vs {len}"
                ));
            }
        }
    }
    Ok(target.unwrap_or(if lens.is_empty() { 0 } else { 1 }))
}

#[inline]
fn is_geo_broadcast(col: &dyn GeoColumn) -> bool {
    matches!(col.geo_len(), None | Some(1))
}

/// Resolve batch geography lookups across `(zip, county, state, tract, block_group, block)` for `n` rows.
pub fn lookup_geo_batch(n: usize, geo_inputs: GeoInputs<'_>) -> Vec<Option<GeoMatch>> {
    if n == 0 {
        return Vec::new();
    }
    let geo = global_geo();
    if geo_inputs.all_broadcast() {
        let gm = geo_inputs.lookup_row(geo, 0);
        return vec![gm; n];
    }
    if n >= PAR_THRESHOLD {
        (0..n)
            .into_par_iter()
            .map(|i| geo_inputs.lookup_row(geo, i))
            .collect()
    } else {
        (0..n).map(|i| geo_inputs.lookup_row(geo, i)).collect()
    }
}

/// Combine deduplicated name predictions with per-row geography and covariates in parallel.
///
/// `name_row_indices` may have length `1` (scalar broadcast) or `n` (per-row), with `INVALID_KEY`
/// representing missing/empty names.
pub fn fuse_race_batch(
    n: usize,
    name_row_indices: &[u32],
    name_preds: &[RacePrediction],
    geo_inputs: GeoInputs<'_>,
    covs: CovariateInputs<'_>,
    cfg: &BifsgConfig,
) -> Vec<Option<BifsgPrediction>> {
    if n == 0 {
        return Vec::new();
    }
    let geo = global_geo();
    let scalar_name = name_row_indices.len() == 1;
    let all_const = geo_inputs.all_broadcast() && covs.all_broadcast();

    if all_const {
        let const_geo = geo_inputs.lookup_row(geo, 0);
        let (age0, sex0, party0) = covs.get_row(0);
        if scalar_name {
            let idx = name_row_indices[0];
            let np = (idx != INVALID_KEY).then(|| name_preds[idx as usize]);
            return vec![fuse_race(np, const_geo, age0, sex0, party0, cfg); n];
        }
        // Pre-fuse each unique name once when geography & covariates are constant across the batch.
        let fused_unique: Vec<Option<BifsgPrediction>> = name_preds
            .iter()
            .map(|&np| fuse_race(Some(np), const_geo, age0, sex0, party0, cfg))
            .collect();
        let fused_null = fuse_race(None, const_geo, age0, sex0, party0, cfg);
        let map_idx = |&idx: &u32| {
            if idx == INVALID_KEY {
                fused_null
            } else {
                fused_unique[idx as usize]
            }
        };
        return if n >= PAR_THRESHOLD {
            name_row_indices.par_iter().map(map_idx).collect()
        } else {
            name_row_indices.iter().map(map_idx).collect()
        };
    }

    let compute_row = |i: usize| {
        let idx = if scalar_name {
            name_row_indices[0]
        } else {
            name_row_indices[i]
        };
        let np = (idx != INVALID_KEY).then(|| name_preds[idx as usize]);
        let gm = geo_inputs.lookup_row(geo, i);
        let (age_i, sex_i, party_i) = covs.get_row(i);
        fuse_race(np, gm, age_i, sex_i, party_i, cfg)
    };

    if n >= PAR_THRESHOLD {
        (0..n).into_par_iter().map(compute_row).collect()
    } else {
        (0..n).map(compute_row).collect()
    }
}

/// Deduplicated BIFSG / BISG batch race prediction over `(first, last)` pairs.
pub fn predict_race_pair_bifsg_batch(
    dedup: &DedupPair,
    n: usize,
    geo_inputs: GeoInputs<'_>,
    covs: CovariateInputs<'_>,
    cfg: &BifsgConfig,
) -> Vec<Option<BifsgPrediction>> {
    if n == 0 {
        return Vec::new();
    }
    let name_preds = if dedup.unique.is_empty() {
        Vec::new()
    } else {
        predict_race_pair_batch(&dedup.unique)
    };
    fuse_race_batch(n, &dedup.row_indices, &name_preds, geo_inputs, covs, cfg)
}

/// Deduplicated BISG batch race prediction over a single surname column.
pub fn predict_race_single_bifsg_batch(
    dedup: &DedupSingle,
    n: usize,
    geo_inputs: GeoInputs<'_>,
    covs: CovariateInputs<'_>,
    cfg: &BifsgConfig,
) -> Vec<Option<BifsgPrediction>> {
    if n == 0 {
        return Vec::new();
    }
    let name_preds = if dedup.unique.is_empty() {
        Vec::new()
    } else {
        predict_race_single_batch(&dedup.unique)
    };
    fuse_race_batch(n, &dedup.row_indices, &name_preds, geo_inputs, covs, cfg)
}

/// Geo/covariate-only batch race prediction (zero name-model inference calls).
pub fn predict_race_geoonly_batch(
    n: usize,
    geo_inputs: GeoInputs<'_>,
    covs: CovariateInputs<'_>,
    cfg: &BifsgConfig,
) -> Vec<Option<BifsgPrediction>> {
    if n == 0 {
        return Vec::new();
    }
    let null_idx = [INVALID_KEY];
    fuse_race_batch(n, &null_idx, &[], geo_inputs, covs, cfg)
}

/// Deduplicated single-pass gender + BIFSG race prediction over `(first, last)` pairs.
pub fn predict_both_pair_bifsg_batch(
    dedup: &DedupPair,
    n: usize,
    geo_inputs: GeoInputs<'_>,
    covs: CovariateInputs<'_>,
    cfg: &BifsgConfig,
) -> (Vec<GenderPrediction>, Vec<Option<BifsgPrediction>>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let (gender_preds, race_name_preds) = if dedup.unique.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        predict_both_pair_batch(&dedup.unique)
    };
    let race_fused = fuse_race_batch(
        n,
        &dedup.row_indices,
        &race_name_preds,
        geo_inputs,
        covs,
        cfg,
    );
    (gender_preds, race_fused)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bifsg_config_validation() {
        assert!(BifsgConfig::new(None, None, None).is_ok());
        assert!(BifsgConfig::new(None, Some(0.0), None).is_ok());
        assert!(BifsgConfig::new(None, Some(-0.1), None).is_err());
        assert!(BifsgConfig::new(None, Some(f64::NAN), None).is_err());
        assert!(BifsgConfig::new(None, Some(f64::INFINITY), None).is_err());

        assert!(BifsgConfig::new(Some([0.0, 0.0, 0.0, 0.0, 0.0]), None, None).is_err());
        assert!(BifsgConfig::new(Some([-0.1, 0.5, 0.2, 0.2, 0.2]), None, None).is_err());
        assert!(BifsgConfig::new(Some([f64::NAN, 0.5, 0.2, 0.2, 0.1]), None, None).is_err());

        let cfg = BifsgConfig::new(Some([2.0, 2.0, 2.0, 2.0, 2.0]), Some(1.0), None).unwrap();
        let p = cfg.prior.unwrap();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((p[0] - 0.2).abs() < 1e-12);

        let mut bad_party = BTreeMap::new();
        bad_party.insert("dem".to_string(), [0.0; 5]);
        assert!(BifsgConfig::new(None, None, Some(bad_party)).is_err());

        let mut ok_party = BTreeMap::new();
        ok_party.insert("  DEM ".to_string(), [0.1, 0.8, 0.05, 0.03, 0.02]);
        let cfg_p = BifsgConfig::new(None, None, Some(ok_party)).unwrap();
        assert_eq!(
            cfg_p.party_likelihood("Democratic"),
            Some([0.1, 0.8, 0.05, 0.03, 0.02])
        );
    }

    #[test]
    fn test_age_sex_party_parsing() {
        assert_eq!(parse_age("29"), Some(29));
        assert_eq!(parse_age("29.0"), Some(29));
        assert_eq!(parse_age("0"), Some(0));
        assert_eq!(parse_age("125"), Some(125));
        assert_eq!(parse_age("126"), None);
        assert_eq!(parse_age("-1"), None);
        assert_eq!(parse_age("29.5"), None);
        assert_eq!(parse_age("NaN"), None);

        assert_eq!(parse_sex("F"), Some(Sex::Female));
        assert_eq!(parse_sex("female"), Some(Sex::Female));
        assert_eq!(parse_sex("1"), Some(Sex::Female));
        assert_eq!(parse_sex("1.0"), Some(Sex::Female));
        assert_eq!(parse_sex("M"), Some(Sex::Male));
        assert_eq!(parse_sex("male"), Some(Sex::Male));
        assert_eq!(parse_sex("0"), Some(Sex::Male));
        assert_eq!(parse_sex("0.0"), Some(Sex::Male));
        assert_eq!(parse_sex("U"), None);
        assert_eq!(parse_sex(""), None);

        let cfg = BifsgConfig::default();
        assert_eq!(cfg.party_likelihood("DEM"), Some(PARTY_LIKELIHOOD_DEM));
        assert_eq!(cfg.party_likelihood("Democratic"), Some(PARTY_LIKELIHOOD_DEM));
        assert_eq!(cfg.party_likelihood("gop"), Some(PARTY_LIKELIHOOD_REP));
        assert_eq!(cfg.party_likelihood("UNA"), Some(PARTY_LIKELIHOOD_IND));
        assert_eq!(cfg.party_likelihood("Libertarian"), Some(PARTY_LIKELIHOOD_IND));
        assert_eq!(cfg.party_likelihood("unknown"), None);
    }

    #[test]
    fn test_name_only_parity_without_geo() {
        let cfg = BifsgConfig::default();
        let base = predict_race_one("maria", "garcia");
        let b = predict_race_geo_one(
            "maria", "garcia", None, None, None, None, None, None, None, None, None, &cfg,
        )
        .unwrap();
        assert_eq!(b.geo_level, GeoLevel::None);
        assert_eq!(b.race.probs, base.probs);

        // Unmatched geo also preserves exact name-only output
        let b_unmatched = predict_race_geo_one(
            "maria",
            "garcia",
            Some("99999"),
            Some("bad"),
            Some("ZZ"),
            None,
            None,
            None,
            None,
            None,
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(b_unmatched.geo_level, GeoLevel::None);
        assert_eq!(b_unmatched.race.probs, base.probs);
    }

    #[test]
    fn test_geo_only_and_both_missing() {
        let cfg = BifsgConfig::default();
        assert!(
            predict_race_geo_one("", "", None, None, None, None, None, None, None, None, None, &cfg)
                .is_none()
        );
        assert!(
            predict_race_geo_one(
                "",
                "",
                Some("99999"),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                &cfg,
            )
            .is_none()
        );

        let gm = global_geo()
            .lookup(Some("02138"), None, None, None, None, None)
            .unwrap();
        let expected = gm.record.smoothed_probs(DEFAULT_SMOOTHING_ALPHA);
        let geo_only = predict_race_geo_one(
            "",
            "",
            Some("02138"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(geo_only.geo_level, GeoLevel::Zip);
        for r in 0..5 {
            assert!((geo_only.race.probs[r] as f64 - expected[r]).abs() < 1e-6);
        }

        let (g, r) = predict_both_geo_one(
            "",
            "",
            Some("02138"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            &cfg,
        );
        assert!(g.is_none());
        assert_eq!(r.unwrap().geo_level, GeoLevel::Zip);
    }

    #[test]
    fn test_exact_bayesian_fusion_math_and_covariate_shifts() {
        let name_pred = RacePrediction {
            probs: [0.50, 0.20, 0.15, 0.10, 0.05],
        };
        let gm = global_geo()
            .lookup(Some("10027"), None, None, None, None, None)
            .unwrap();
        let cfg = BifsgConfig::default();
        let fused = fuse_race(Some(name_pred), Some(gm), None, None, None, &cfg).unwrap();
        assert_eq!(fused.geo_level, GeoLevel::Zip);

        let p_geo = gm.record.smoothed_probs(DEFAULT_SMOOTHING_ALPHA);
        let mut unnorm = [0.0f64; 5];
        for r in 0..5 {
            unnorm[r] = PI_US_18PLUS[r]
                * ((name_pred.probs[r] as f64) / PI_MODEL[r])
                * (p_geo[r] / PI_US_18PLUS[r]);
        }
        let s: f64 = unnorm.iter().sum();
        for r in 0..5 {
            assert!((fused.race.probs[r] as f64 - unnorm[r] / s).abs() < 1e-6);
        }

        // Custom uniform prior
        let cfg_unif =
            BifsgConfig::new(Some([0.2, 0.2, 0.2, 0.2, 0.2]), Some(0.5), None).unwrap();
        let fused_u = fuse_race(Some(name_pred), Some(gm), None, None, None, &cfg_unif).unwrap();
        let mut unnorm_u = [0.0f64; 5];
        for r in 0..5 {
            unnorm_u[r] = 0.2
                * ((name_pred.probs[r] as f64) / PI_MODEL[r])
                * (p_geo[r] / PI_US_18PLUS[r]);
        }
        let su: f64 = unnorm_u.iter().sum();
        for r in 0..5 {
            assert!((fused_u.race.probs[r] as f64 - unnorm_u[r] / su).abs() < 1e-6);
        }

        // Age & Party shifts (works with and without geo!)
        let dem = predict_race_geo_one(
            "john",
            "smith",
            None,
            Some("37063"),
            Some("NC"),
            None,
            None,
            None,
            Some("22"),
            Some("F"),
            Some("DEM"),
            &cfg,
        )
        .unwrap();
        let rep = predict_race_geo_one(
            "john",
            "smith",
            None,
            Some("37063"),
            Some("NC"),
            None,
            None,
            None,
            Some("78"),
            Some("M"),
            Some("REP"),
            &cfg,
        )
        .unwrap();
        assert!(dem.race.probs[1] > rep.race.probs[1]);
        assert!(rep.race.probs[0] > dem.race.probs[0]);

        // Age + party without geo
        let no_geo_cov = predict_race_geo_one(
            "john",
            "smith",
            None,
            None,
            None,
            None,
            None,
            None,
            Some("22"),
            None,
            Some("DEM"),
            &cfg,
        )
        .unwrap();
        assert_eq!(no_geo_cov.geo_level, GeoLevel::None);
        assert_ne!(no_geo_cov.race.probs, predict_race_one("john", "smith").probs);
    }

    #[test]
    fn test_zero_smoothing_zero_sum_fallback_no_nan() {
        let zero_rec = crate::geo::GeoRecord {
            key: 99998,
            pop18: 10,
            q: [65535, 0, 0, 0, 0],
        };
        let gm = GeoMatch {
            level: GeoLevel::Zip,
            record: zero_rec,
            state_fips: None,
            county_fips: None,
        };
        let np = RacePrediction {
            probs: [0.0, 0.8, 0.1, 0.05, 0.05],
        };
        let cfg_zero = BifsgConfig::new(None, Some(0.0), None).unwrap();
        let out = fuse_race(Some(np), Some(gm), None, None, None, &cfg_zero).unwrap();
        assert!(out.race.probs.iter().all(|p| p.is_finite()));
        assert_eq!(out.race.probs, np.probs);

        // Geo-only with custom prior that zeroes out white
        let cfg_zero_prior =
            BifsgConfig::new(Some([0.0, 0.5, 0.2, 0.2, 0.1]), Some(0.0), None).unwrap();
        let out_geo = fuse_race(None, Some(gm), None, None, None, &cfg_zero_prior).unwrap();
        assert!(out_geo.race.probs.iter().all(|p| p.is_finite()));
        assert_eq!(out_geo.race.probs, [1.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_batch_dedup_broadcast_and_zero_rows() {
        let cfg = BifsgConfig::default();
        let dedup = DedupPair::from_opt_pair_iter(
            [(Some("Maria"), Some("Garcia")), (None, None)].into_iter(),
            2,
        );
        let zips = vec![Some("90210".to_string()), Some("10027".to_string())];
        let zip_slice = SliceGeo(&zips);
        let mut geo_inputs = GeoInputs::empty();
        geo_inputs.zip = &zip_slice;
        let res = predict_race_pair_bifsg_batch(
            &dedup,
            2,
            geo_inputs,
            CovariateInputs::empty(),
            &cfg,
        );
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].unwrap().geo_level, GeoLevel::Zip);
        assert_eq!(res[1].unwrap().geo_level, GeoLevel::Zip);

        // Broadcast scalar name + 2 zips
        let dedup_one = DedupPair::from_opt_pair_iter([(Some("John"), Some("Smith"))], 1);
        let res_bcast = predict_race_pair_bifsg_batch(
            &dedup_one,
            2,
            geo_inputs,
            CovariateInputs::empty(),
            &cfg,
        );
        assert_eq!(res_bcast.len(), 2);
        assert_ne!(
            res_bcast[0].unwrap().race.probs,
            res_bcast[1].unwrap().race.probs
        );

        // 0-row DataFrame with scalar geo
        let dedup_empty = DedupPair::from_opt_pair_iter(std::iter::empty(), 0);
        let zip_scalar = ScalarGeo(Some("02138"));
        let mut geo_scalar = GeoInputs::empty();
        geo_scalar.zip = &zip_scalar;
        let res_empty = predict_race_pair_bifsg_batch(
            &dedup_empty,
            0,
            geo_scalar,
            CovariateInputs::empty(),
            &cfg,
        );
        assert!(res_empty.is_empty());
    }

    #[test]
    fn test_bifsg_p12_18plus_marginalization_and_minor_and_no_geo_parity() {
        let cfg = BifsgConfig::default();
        let g = global_geo();
        let p12 = global_p12();

        // 1. State (California): marginalizing adult (age, sex) posteriors recovers exact 18+ geo prior
        let ca = g.lookup(None, None, Some("CA"), None, None, None).unwrap();
        let p_ca = g.smoothed_probs_for_match(&ca, cfg.smoothing);
        let adult_ages_23 = [
            18, 20, 21, 22, 25, 30, 35, 40, 45, 50, 55, 60, 62, 65, 67, 70, 75, 80, 85,
        ];
        let mut marg_ca = [0.0f64; 5];
        for &age in &adult_ages_23 {
            for sex in [Sex::Male, Sex::Female] {
                let l = p12
                    .likelihood_18plus(ca.state_fips, ca.county_fips, Some(age), Some(sex))
                    .unwrap();
                // Marginal probability P(age, sex | CA, 18+) = sum_r P_geo(r) * L_18+(age, sex | r)
                let p_cell: f64 = (0..5).map(|r| p_ca[r] * l[r]).sum();
                let post = fuse_race(None, Some(ca), Some(age), Some(sex), None, &cfg).unwrap();
                for r in 0..5 {
                    marg_ca[r] += p_cell * (post.race.probs[r] as f64);
                }
            }
        }
        for r in 0..5 {
            assert!(
                (marg_ca[r] - p_ca[r]).abs() < 2e-4,
                "CA race={r} marg={} expected={}",
                marg_ca[r],
                p_ca[r]
            );
        }

        // 2. County (Durham NC 37063): marginalizing adult (age, sex) and sex-only recovers 18+ county prior
        let durham = g.lookup(None, Some("37063"), Some("NC"), None, None, None).unwrap();
        let p_dur = g.smoothed_probs_for_match(&durham, cfg.smoothing);
        let adult_ages_10 = [20, 25, 30, 35, 45, 55, 65, 75, 85];
        let mut marg_dur = [0.0f64; 5];
        for &age in &adult_ages_10 {
            for sex in [Sex::Male, Sex::Female] {
                let l = p12
                    .likelihood_18plus(durham.state_fips, durham.county_fips, Some(age), Some(sex))
                    .unwrap();
                let p_cell: f64 = (0..5).map(|r| p_dur[r] * l[r]).sum();
                let post = fuse_race(None, Some(durham), Some(age), Some(sex), None, &cfg).unwrap();
                for r in 0..5 {
                    marg_dur[r] += p_cell * (post.race.probs[r] as f64);
                }
            }
        }
        for r in 0..5 {
            assert!(
                (marg_dur[r] - p_dur[r]).abs() < 2e-4,
                "Durham race={r} marg={} expected={}",
                marg_dur[r],
                p_dur[r]
            );
        }

        let mut marg_sex = [0.0f64; 5];
        for sex in [Sex::Male, Sex::Female] {
            let l = p12
                .likelihood_18plus(durham.state_fips, durham.county_fips, None, Some(sex))
                .unwrap();
            let p_sex: f64 = (0..5).map(|r| p_dur[r] * l[r]).sum();
            let post = fuse_race(None, Some(durham), None, Some(sex), None, &cfg).unwrap();
            for r in 0..5 {
                marg_sex[r] += p_sex * (post.race.probs[r] as f64);
            }
        }
        for r in 0..5 {
            assert!((marg_sex[r] - p_dur[r]).abs() < 1e-5);
        }

        // 3. Minor age (<18) fused with 18+ geo recovers exact minor race shift (higher Hispanic share than elderly)
        let ca_child = fuse_race(None, Some(ca), Some(10), Some(Sex::Female), None, &cfg).unwrap();
        let ca_elder = fuse_race(None, Some(ca), Some(75), Some(Sex::Female), None, &cfg).unwrap();
        assert!(ca_child.race.probs.iter().all(|p| p.is_finite() && *p > 0.0));
        assert!(ca_child.race.probs[2] > ca_elder.race.probs[2]);
        assert!(ca_elder.race.probs[0] > ca_child.race.probs[0]);

        // 4. Name-only + age (no geo, no custom prior) uses all-ages P12 against all-ages PI_MODEL
        let np = RacePrediction {
            probs: [0.40, 0.20, 0.20, 0.10, 0.10],
        };
        let fused_no_geo = fuse_race(Some(np), None, Some(30), Some(Sex::Female), None, &cfg).unwrap();
        let l_all = p12.likelihood(None, None, Some(30), Some(Sex::Female)).unwrap();
        let mut exp_unnorm = [0.0f64; 5];
        for r in 0..5 {
            exp_unnorm[r] = (np.probs[r] as f64) * l_all[r];
        }
        let s: f64 = exp_unnorm.iter().sum();
        for r in 0..5 {
            assert!((fused_no_geo.race.probs[r] as f64 - exp_unnorm[r] / s).abs() < 1e-6);
        }
    }

    #[test]
    fn test_bifsg_hierarchical_smoothing_in_fusion() {
        let cfg = BifsgConfig::default();
        // Tiny Puerto Rico tract (72033980001, pop18=2, 100% Hispanic) in 98.9%-Hispanic county 72033
        let pr_geo = predict_race_geo_one(
            "",
            "",
            None,
            None,
            None,
            Some("72033980001"),
            None,
            None,
            None,
            None,
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(pr_geo.geo_level, GeoLevel::Tract);
        assert!(pr_geo.race.probs[2] > 0.99);
        assert!(pr_geo.race.probs[0] < 0.01);

        // Tiny Tunica County, MS tract (28143980000, pop18=2, 0 W, 0 B) in 73.4%-Black county 28143
        let ms_geo = predict_race_geo_one(
            "",
            "",
            None,
            None,
            None,
            Some("28143980000"),
            None,
            None,
            None,
            None,
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(ms_geo.geo_level, GeoLevel::Tract);
        assert!(ms_geo.race.probs[1] > ms_geo.race.probs[0]);
    }
}
