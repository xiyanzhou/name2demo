//! Exact Bayesian fusion (Neural-BIFSG / Neural-BISG / Geo-only / Custom-prior)
//! combining `name2demo-v1` calibrated name posteriors with 2020 US Census DHC P11
//! geographic priors.
//!
//! ## Exact Bayesian Formula
//!
//! For race/ethnicity class `r in {white, black, hispanic, api, other}`:
//!
//! ```text
//! unnorm[r] = pi[r] * (P_model(r | name) / PI_MODEL[r]) * (P_geo(r | geo, alpha) / PI_US_18PLUS[r])
//! ```
//!
//! - When `geo` matches (`Zip`, `County`, or `State`) and no custom `prior` is supplied,
//!   `pi = PI_US_18PLUS`, so `pi[r] / PI_US_18PLUS[r]` cancels analytically to `P_geo(r | geo, alpha)`.
//! - When `geo` does not match (`GeoLevel::None`) and no custom `prior` is supplied,
//!   `pi = PI_MODEL`, giving exact backward parity with `name2demo-v1`.
//! - When `name` is missing and `geo` matches, `P_model(r | name) / PI_MODEL[r]` is omitted (`1.0`).
//! - When both `name` and `geo` are missing, returns `None`.
//! - When `alpha == 0.0` produces a zero-sum or non-finite denominator (e.g. a zero Census cell),
//!   falls back to `P_model(r | name)` (or `P_geo(r | geo, alpha)` when no name is present).

use rayon::prelude::*;

use crate::dedup::{DedupPair, DedupSingle, INVALID_KEY};
use crate::geo::{
    DEFAULT_SMOOTHING_ALPHA, GeoLevel, GeoMatch, PI_MODEL, PI_US_18PLUS, global_geo,
};
use crate::model::{
    GenderPrediction, RacePrediction, predict_both_one, predict_both_pair_batch, predict_race_one,
    predict_race_pair_batch, predict_race_single_batch,
};

const PAR_THRESHOLD: usize = 4096;

/// Validated configuration for Bayesian demographic fusion.
#[derive(Debug, Clone, Copy)]
pub struct BifsgConfig {
    /// Optional custom normalized population prior `[white, black, hispanic, api, other]`.
    pub prior: Option<[f64; 5]>,
    /// Dirichlet shrinkage strength `alpha >= 0.0` toward `PI_US_18PLUS`.
    pub smoothing: f64,
}

impl Default for BifsgConfig {
    #[inline]
    fn default() -> Self {
        Self {
            prior: None,
            smoothing: DEFAULT_SMOOTHING_ALPHA,
        }
    }
}

impl BifsgConfig {
    /// Validate and construct a `BifsgConfig` from optional `prior` and `smoothing`.
    pub fn new(prior: Option<[f64; 5]>, smoothing: Option<f64>) -> Result<Self, String> {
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

        Ok(Self {
            prior: norm_prior,
            smoothing: alpha,
        })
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

/// Combine optional name race probabilities and optional geographic match via exact Bayes' rule.
#[inline]
pub fn fuse_race(
    name_pred: Option<RacePrediction>,
    geo_match: Option<GeoMatch>,
    cfg: &BifsgConfig,
) -> Option<BifsgPrediction> {
    match (name_pred, geo_match) {
        (None, None) => None,
        (Some(np), None) => {
            let race = match cfg.prior {
                None => np,
                Some(pi) => {
                    let mut unnorm = [0.0f64; 5];
                    let mut sum = 0.0f64;
                    for r in 0..5 {
                        let v = pi[r] * ((np.probs[r] as f64) / PI_MODEL[r]);
                        unnorm[r] = v;
                        sum += v;
                    }
                    normalize_or_fallback(&unnorm, sum, np)
                }
            };
            Some(BifsgPrediction {
                race,
                geo_level: GeoLevel::None,
            })
        }
        (None, Some(gm)) => {
            let p_geo = gm.record.smoothed_probs(cfg.smoothing);
            let fallback = probs_f64_to_race_pred(&p_geo);
            let race = match cfg.prior {
                None => fallback,
                Some(pi) => {
                    let mut unnorm = [0.0f64; 5];
                    let mut sum = 0.0f64;
                    for r in 0..5 {
                        let v = pi[r] * (p_geo[r] / PI_US_18PLUS[r]);
                        unnorm[r] = v;
                        sum += v;
                    }
                    normalize_or_fallback(&unnorm, sum, fallback)
                }
            };
            Some(BifsgPrediction {
                race,
                geo_level: gm.level,
            })
        }
        (Some(np), Some(gm)) => {
            let p_geo = gm.record.smoothed_probs(cfg.smoothing);
            let mut unnorm = [0.0f64; 5];
            let mut sum = 0.0f64;
            match cfg.prior {
                None => {
                    for r in 0..5 {
                        let v = ((np.probs[r] as f64) / PI_MODEL[r]) * p_geo[r];
                        unnorm[r] = v;
                        sum += v;
                    }
                }
                Some(pi) => {
                    for r in 0..5 {
                        let v = pi[r]
                            * ((np.probs[r] as f64) / PI_MODEL[r])
                            * (p_geo[r] / PI_US_18PLUS[r]);
                        unnorm[r] = v;
                        sum += v;
                    }
                }
            }
            let race = normalize_or_fallback(&unnorm, sum, np);
            Some(BifsgPrediction {
                race,
                geo_level: gm.level,
            })
        }
    }
}

/// Scalar BIFSG race prediction for normalized `(first_norm, last_norm)` and optional geography.
#[inline]
pub fn predict_race_geo_one(
    first_norm: &str,
    last_norm: &str,
    zip: Option<&str>,
    county: Option<&str>,
    state: Option<&str>,
    cfg: &BifsgConfig,
) -> Option<BifsgPrediction> {
    let has_name = !first_norm.is_empty() || !last_norm.is_empty();
    let name_pred = if has_name {
        Some(predict_race_one(first_norm, last_norm))
    } else {
        None
    };
    let geo_match = global_geo().lookup(zip, county, state);
    fuse_race(name_pred, geo_match, cfg)
}

/// Scalar single-pass gender + BIFSG race prediction for normalized `(first_norm, last_norm)`.
#[inline]
pub fn predict_both_geo_one(
    first_norm: &str,
    last_norm: &str,
    zip: Option<&str>,
    county: Option<&str>,
    state: Option<&str>,
    cfg: &BifsgConfig,
) -> (Option<GenderPrediction>, Option<BifsgPrediction>) {
    let has_name = !first_norm.is_empty() || !last_norm.is_empty();
    let (gender_pred, name_race) = if has_name {
        let (g, r) = predict_both_one(first_norm, last_norm);
        (Some(g), Some(r))
    } else {
        (None, None)
    };
    let geo_match = global_geo().lookup(zip, county, state);
    let race_pred = fuse_race(name_race, geo_match, cfg);
    (gender_pred, race_pred)
}

/// Abstract read-only column of optional geographic strings supporting scalar broadcast (`len == 1`).
pub trait GeoColumn: Sync {
    /// `None` if column is omitted; `Some(len)` otherwise (`1` broadcasts to any target length).
    fn geo_len(&self) -> Option<usize>;

    /// Return the value at `row` (for `geo_len() == Some(1)`, returns element `0`).
    fn geo_get(&self, row: usize) -> Option<&str>;
}

/// Omitted geography column.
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

/// Scalar broadcast geography column.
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

/// Owned slice of optional geography strings (broadcasting automatically when `len() == 1`).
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

/// Resolve batch geography lookups across `(zip, county, state)` for `n` rows.
pub fn lookup_geo_batch(
    n: usize,
    zip: &dyn GeoColumn,
    county: &dyn GeoColumn,
    state: &dyn GeoColumn,
) -> Vec<Option<GeoMatch>> {
    if n == 0 {
        return Vec::new();
    }
    let geo = global_geo();
    if is_geo_broadcast(zip) && is_geo_broadcast(county) && is_geo_broadcast(state) {
        let gm = geo.lookup(zip.geo_get(0), county.geo_get(0), state.geo_get(0));
        return vec![gm; n];
    }
    if n >= PAR_THRESHOLD {
        (0..n)
            .into_par_iter()
            .map(|i| geo.lookup(zip.geo_get(i), county.geo_get(i), state.geo_get(i)))
            .collect()
    } else {
        (0..n)
            .map(|i| geo.lookup(zip.geo_get(i), county.geo_get(i), state.geo_get(i)))
            .collect()
    }
}

/// Combine deduplicated name predictions with per-row geography in parallel.
///
/// `name_row_indices` may have length `1` (scalar broadcast) or `n` (per-row), with `INVALID_KEY`
/// representing missing/empty names.
pub fn fuse_race_batch(
    n: usize,
    name_row_indices: &[u32],
    name_preds: &[RacePrediction],
    zip: &dyn GeoColumn,
    county: &dyn GeoColumn,
    state: &dyn GeoColumn,
    cfg: &BifsgConfig,
) -> Vec<Option<BifsgPrediction>> {
    if n == 0 {
        return Vec::new();
    }
    let geo = global_geo();
    let scalar_name = name_row_indices.len() == 1;
    let all_geo_const = is_geo_broadcast(zip) && is_geo_broadcast(county) && is_geo_broadcast(state);

    if all_geo_const {
        let const_geo = geo.lookup(zip.geo_get(0), county.geo_get(0), state.geo_get(0));
        if scalar_name {
            let idx = name_row_indices[0];
            let np = (idx != INVALID_KEY).then(|| name_preds[idx as usize]);
            return vec![fuse_race(np, const_geo, cfg); n];
        }
        // Pre-fuse each unique name once when geography is constant across the batch.
        let fused_unique: Vec<Option<BifsgPrediction>> = name_preds
            .iter()
            .map(|&np| fuse_race(Some(np), const_geo, cfg))
            .collect();
        let fused_null = fuse_race(None, const_geo, cfg);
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
        let gm = geo.lookup(zip.geo_get(i), county.geo_get(i), state.geo_get(i));
        fuse_race(np, gm, cfg)
    };

    if n >= PAR_THRESHOLD {
        (0..n).into_par_iter().map(compute_row).collect()
    } else {
        (0..n).map(compute_row).collect()
    }
}

/// Deduplicated Neural-BIFSG / Neural-BISG batch race prediction over `(first, last)` pairs.
pub fn predict_race_pair_bifsg_batch(
    dedup: &DedupPair,
    n: usize,
    zip: &dyn GeoColumn,
    county: &dyn GeoColumn,
    state: &dyn GeoColumn,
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
    fuse_race_batch(
        n,
        &dedup.row_indices,
        &name_preds,
        zip,
        county,
        state,
        cfg,
    )
}

/// Deduplicated Neural-BISG batch race prediction over a single surname column.
pub fn predict_race_single_bifsg_batch(
    dedup: &DedupSingle,
    n: usize,
    zip: &dyn GeoColumn,
    county: &dyn GeoColumn,
    state: &dyn GeoColumn,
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
    fuse_race_batch(
        n,
        &dedup.row_indices,
        &name_preds,
        zip,
        county,
        state,
        cfg,
    )
}

/// Geo-only batch race prediction (zero ONNX inference calls).
pub fn predict_race_geoonly_batch(
    n: usize,
    zip: &dyn GeoColumn,
    county: &dyn GeoColumn,
    state: &dyn GeoColumn,
    cfg: &BifsgConfig,
) -> Vec<Option<BifsgPrediction>> {
    if n == 0 {
        return Vec::new();
    }
    let null_idx = [INVALID_KEY];
    fuse_race_batch(n, &null_idx, &[], zip, county, state, cfg)
}

/// Deduplicated single-pass gender + Neural-BIFSG race prediction over `(first, last)` pairs.
pub fn predict_both_pair_bifsg_batch(
    dedup: &DedupPair,
    n: usize,
    zip: &dyn GeoColumn,
    county: &dyn GeoColumn,
    state: &dyn GeoColumn,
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
        zip,
        county,
        state,
        cfg,
    );
    (gender_preds, race_fused)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bifsg_config_validation() {
        assert!(BifsgConfig::new(None, None).is_ok());
        assert!(BifsgConfig::new(None, Some(0.0)).is_ok());
        assert!(BifsgConfig::new(None, Some(-0.1)).is_err());
        assert!(BifsgConfig::new(None, Some(f64::NAN)).is_err());
        assert!(BifsgConfig::new(None, Some(f64::INFINITY)).is_err());

        assert!(BifsgConfig::new(Some([0.0, 0.0, 0.0, 0.0, 0.0]), None).is_err());
        assert!(BifsgConfig::new(Some([-0.1, 0.5, 0.2, 0.2, 0.2]), None).is_err());
        assert!(BifsgConfig::new(Some([f64::NAN, 0.5, 0.2, 0.2, 0.1]), None).is_err());

        let cfg = BifsgConfig::new(Some([2.0, 2.0, 2.0, 2.0, 2.0]), Some(1.0)).unwrap();
        let p = cfg.prior.unwrap();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((p[0] - 0.2).abs() < 1e-12);
    }

    #[test]
    fn test_name_only_parity_with_v1() {
        let cfg = BifsgConfig::default();
        let v1 = predict_race_one("maria", "garcia");
        let b = predict_race_geo_one("maria", "garcia", None, None, None, &cfg).unwrap();
        assert_eq!(b.geo_level, GeoLevel::None);
        assert_eq!(b.race.probs, v1.probs);

        // Unmatched geo also preserves exact v1 parity
        let b_unmatched =
            predict_race_geo_one("maria", "garcia", Some("99999"), Some("bad"), Some("ZZ"), &cfg)
                .unwrap();
        assert_eq!(b_unmatched.geo_level, GeoLevel::None);
        assert_eq!(b_unmatched.race.probs, v1.probs);
    }

    #[test]
    fn test_geo_only_and_both_missing() {
        let cfg = BifsgConfig::default();
        assert!(predict_race_geo_one("", "", None, None, None, &cfg).is_none());
        assert!(predict_race_geo_one("", "", Some("99999"), None, None, &cfg).is_none());

        let gm = global_geo().lookup(Some("02138"), None, None).unwrap();
        let expected = gm.record.smoothed_probs(DEFAULT_SMOOTHING_ALPHA);
        let geo_only = predict_race_geo_one("", "", Some("02138"), None, None, &cfg).unwrap();
        assert_eq!(geo_only.geo_level, GeoLevel::Zip);
        for r in 0..5 {
            assert!((geo_only.race.probs[r] as f64 - expected[r]).abs() < 1e-6);
        }

        let (g, r) = predict_both_geo_one("", "", Some("02138"), None, None, &cfg);
        assert!(g.is_none());
        assert_eq!(r.unwrap().geo_level, GeoLevel::Zip);
    }

    #[test]
    fn test_exact_bayesian_fusion_math_and_custom_prior() {
        let name_pred = RacePrediction {
            probs: [0.50, 0.20, 0.15, 0.10, 0.05],
        };
        let gm = global_geo().lookup(Some("10027"), None, None).unwrap();
        let cfg = BifsgConfig::default();
        let fused = fuse_race(Some(name_pred), Some(gm), &cfg).unwrap();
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
        let cfg_unif = BifsgConfig::new(Some([0.2, 0.2, 0.2, 0.2, 0.2]), Some(0.5)).unwrap();
        let fused_u = fuse_race(Some(name_pred), Some(gm), &cfg_unif).unwrap();
        let mut unnorm_u = [0.0f64; 5];
        for r in 0..5 {
            unnorm_u[r] = 0.2 * ((name_pred.probs[r] as f64) / PI_MODEL[r]) * (p_geo[r] / PI_US_18PLUS[r]);
        }
        let su: f64 = unnorm_u.iter().sum();
        for r in 0..5 {
            assert!((fused_u.race.probs[r] as f64 - unnorm_u[r] / su).abs() < 1e-6);
        }
    }

    #[test]
    fn test_zero_smoothing_zero_sum_fallback_no_nan() {
        // Construct synthetic zero-cell record where alpha=0.0 produces 0/0 without fallback
        let zero_rec = Box::leak(Box::new(crate::geo::GeoRecord {
            key: 99998,
            pop18: 10,
            q: [65535, 0, 0, 0, 0],
        }));
        let gm = GeoMatch {
            level: GeoLevel::Zip,
            record: zero_rec,
        };
        let np = RacePrediction {
            probs: [0.0, 0.8, 0.1, 0.05, 0.05],
        };
        let cfg_zero = BifsgConfig::new(None, Some(0.0)).unwrap();
        let out = fuse_race(Some(np), Some(gm), &cfg_zero).unwrap();
        assert!(out.race.probs.iter().all(|p| p.is_finite()));
        assert_eq!(out.race.probs, np.probs);

        // Geo-only with custom prior that zeroes out white
        let cfg_zero_prior =
            BifsgConfig::new(Some([0.0, 0.5, 0.2, 0.2, 0.1]), Some(0.0)).unwrap();
        let out_geo = fuse_race(None, Some(gm), &cfg_zero_prior).unwrap();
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
        let res = predict_race_pair_bifsg_batch(
            &dedup,
            2,
            &SliceGeo(&zips),
            &EmptyGeo,
            &EmptyGeo,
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
            &SliceGeo(&zips),
            &EmptyGeo,
            &EmptyGeo,
            &cfg,
        );
        assert_eq!(res_bcast.len(), 2);
        // 90210 vs 10027 should shift probabilities differently
        assert_ne!(res_bcast[0].unwrap().race.probs, res_bcast[1].unwrap().race.probs);

        // 0-row DataFrame with scalar geo
        let dedup_empty = DedupPair::from_opt_pair_iter(std::iter::empty(), 0);
        let res_empty = predict_race_pair_bifsg_batch(
            &dedup_empty,
            0,
            &ScalarGeo(Some("02138")),
            &EmptyGeo,
            &EmptyGeo,
            &cfg,
        );
        assert!(res_empty.is_empty());
    }
}
