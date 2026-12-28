//! Embedded Rust inference engine (`eb-gbdt`).
//!
//! Loads `assets/name2demo.bin.zlib` via `include_bytes!` and decompresses once in `OnceLock`:
//! - Stage 1: Empirical Bayes blend of quantized lexicons (`O(log N)` binary search on `u64`
//!   hashes) with L2-regularized sparse+dense morphological linear models.
//! - Stage 2: Flat-array residual GBDTs on the Bayes base margin (race) and gender logit,
//!   followed by mode-specific calibration.

use std::io::Read;
use std::sync::OnceLock;

use flate2::read::ZlibDecoder;
use rayon::prelude::*;

use crate::dedup::NamePairKey;
use crate::features::{DENSE_NAME_DIM, SparseScratch, extract_dense_name_features, hash64};

const MAGIC: &[u8; 8] = b"N2DCML01";
const FORMAT_VERSION: u32 = 3;
const META_RACE_DIM: usize = 72;
const META_GENDER_DIM: usize = 32;
const PAR_THRESHOLD: usize = 512;

/// Standard US Census / OMB 5-class race & ethnicity taxonomy.
pub const RACE_LABELS: [&str; 5] = ["white", "black", "hispanic", "api", "other"];

static EMBEDDED_MODEL_ZLIB: &[u8] = include_bytes!("../assets/name2demo.bin.zlib");
static GLOBAL_ENGINE: OnceLock<InferenceEngine> = OnceLock::new();

/// Output probabilities for gender inference (`[female, male]`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenderPrediction {
    pub prob_female: f32,
    pub prob_male: f32,
}

impl GenderPrediction {
    #[inline]
    pub fn label(&self) -> &'static str {
        if self.prob_female >= self.prob_male {
            "female"
        } else {
            "male"
        }
    }

    #[inline]
    pub fn confidence(&self) -> f32 {
        self.prob_female.max(self.prob_male)
    }
}

/// Output probabilities for US race/ethnicity inference (`[white, black, hispanic, api, other]`).
#[derive(Debug, Clone, Copy, Default)]
pub struct RacePrediction {
    pub probs: [f32; 5],
}

impl RacePrediction {
    #[inline]
    pub fn label(&self) -> &'static str {
        let mut best_idx = 0usize;
        let mut best_val = self.probs[0];
        for (idx, &p) in self.probs.iter().enumerate().skip(1) {
            if p > best_val {
                best_val = p;
                best_idx = idx;
            }
        }
        RACE_LABELS[best_idx]
    }

    #[inline]
    pub fn confidence(&self) -> f32 {
        self.probs.iter().copied().fold(self.probs[0], f32::max)
    }
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "byte offset overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!("unexpected EOF at {} (need {n})", self.pos));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_vec_u64(&mut self, n: usize) -> Result<Vec<u64>, String> {
        Ok(self
            .take(n * 8)?
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn read_vec_u16(&mut self, n: usize) -> Result<Vec<u16>, String> {
        Ok(self
            .take(n * 2)?
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn read_vec_i16(&mut self, n: usize) -> Result<Vec<i16>, String> {
        Ok(self
            .take(n * 2)?
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn read_vec_i8(&mut self, n: usize) -> Result<Vec<i8>, String> {
        Ok(self.take(n)?.iter().map(|&b| b as i8).collect())
    }

    fn read_vec_f32(&mut self, n: usize) -> Result<Vec<f32>, String> {
        Ok(self
            .take(n * 4)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

struct RaceLexicon {
    keys: Vec<u64>,
    probs_q: Vec<u8>,
    log_cnt_q: Vec<u8>,
}

impl RaceLexicon {
    fn parse(r: &mut ByteReader<'_>) -> Result<Self, String> {
        let n = r.read_u32()? as usize;
        Ok(Self {
            keys: r.read_vec_u64(n)?,
            probs_q: r.take(n * 5)?.to_vec(),
            log_cnt_q: r.take(n)?.to_vec(),
        })
    }

    #[inline]
    fn lookup(&self, key: u64) -> Option<([f64; 5], f64)> {
        let idx = self.keys.binary_search(&key).ok()?;
        let off = idx * 5;
        let mut p = [0.0f64; 5];
        let mut s = 0.0f64;
        for c in 0..5 {
            let v = ((self.probs_q[off + c] as f64) / 255.0).max(1e-4);
            p[c] = v;
            s += v;
        }
        let inv = 1.0 / s;
        for v in &mut p {
            *v *= inv;
        }
        Some((p, ((self.log_cnt_q[idx] as f64) / 16.0).exp_m1()))
    }
}

struct GenderLexicon {
    keys: Vec<u64>,
    p_female_q: Vec<u16>,
    log_cnt_q: Vec<u8>,
}

impl GenderLexicon {
    fn parse(r: &mut ByteReader<'_>) -> Result<Self, String> {
        let n = r.read_u32()? as usize;
        Ok(Self {
            keys: r.read_vec_u64(n)?,
            p_female_q: r.read_vec_u16(n)?,
            log_cnt_q: r.take(n)?.to_vec(),
        })
    }

    #[inline]
    fn lookup(&self, key: u64) -> Option<(f64, f64)> {
        let idx = self.keys.binary_search(&key).ok()?;
        Some((
            (self.p_female_q[idx] as f64) / 65535.0,
            ((self.log_cnt_q[idx] as f64) / 16.0).exp_m1(),
        ))
    }
}

struct QuantizedMorphRace {
    num_buckets: usize,
    inv_temp: f64,
    w_sparse_scale: [f64; 5],
    bias: [f64; 5],
    w_dense: Vec<f32>,
    w_sparse_q: Vec<i8>,
}

impl QuantizedMorphRace {
    fn parse(r: &mut ByteReader<'_>) -> Result<Self, String> {
        let num_buckets = r.read_u32()? as usize;
        if num_buckets == 0 || !num_buckets.is_power_of_two() {
            return Err(format!("invalid num_buckets: {num_buckets}"));
        }
        let inv_temp = 1.0 / (r.read_f32()? as f64);
        let mut w_sparse_scale = [0.0f64; 5];
        for s in &mut w_sparse_scale {
            *s = r.read_f32()? as f64;
        }
        let mut bias = [0.0f64; 5];
        for b in &mut bias {
            *b = r.read_f32()? as f64;
        }
        Ok(Self {
            num_buckets,
            inv_temp,
            w_sparse_scale,
            bias,
            w_dense: r.read_vec_f32(DENSE_NAME_DIM * 5)?,
            w_sparse_q: r.read_vec_i8(num_buckets * 5)?,
        })
    }

    #[inline]
    fn predict_probs(&self, sparse: &[(usize, f64)], dense: &[f64; DENSE_NAME_DIM]) -> [f64; 5] {
        let mut logits = self.bias;
        for (d_i, &dv) in dense.iter().enumerate() {
            if dv != 0.0 {
                let row = &self.w_dense[d_i * 5..d_i * 5 + 5];
                for c in 0..5 {
                    logits[c] += dv * (row[c] as f64);
                }
            }
        }
        for &(b, sv) in sparse {
            let row = &self.w_sparse_q[b * 5..b * 5 + 5];
            for c in 0..5 {
                logits[c] += sv * ((row[c] as f64) * self.w_sparse_scale[c]);
            }
        }
        for z in &mut logits {
            *z *= self.inv_temp;
        }
        softmax5(logits)
    }
}

struct QuantizedMorphGender {
    num_buckets: usize,
    temp: f64,
    w_sparse_scale: f64,
    bias: f64,
    w_dense: Vec<f32>,
    w_sparse_q: Vec<i16>,
}

impl QuantizedMorphGender {
    fn parse(r: &mut ByteReader<'_>) -> Result<Self, String> {
        let num_buckets = r.read_u32()? as usize;
        if num_buckets == 0 || !num_buckets.is_power_of_two() {
            return Err(format!("invalid gender num_buckets: {num_buckets}"));
        }
        Ok(Self {
            num_buckets,
            temp: r.read_f32()? as f64,
            w_sparse_scale: r.read_f32()? as f64,
            bias: r.read_f32()? as f64,
            w_dense: r.read_vec_f32(DENSE_NAME_DIM)?,
            w_sparse_q: r.read_vec_i16(num_buckets)?,
        })
    }

    #[inline]
    fn predict_logit(&self, sparse: &[(usize, f64)], dense: &[f64; DENSE_NAME_DIM]) -> f64 {
        let mut z = self.bias;
        for (d_i, &dv) in dense.iter().enumerate() {
            if dv != 0.0 {
                z += dv * (self.w_dense[d_i] as f64);
            }
        }
        for &(b, sv) in sparse {
            z += sv * ((self.w_sparse_q[b] as f64) * self.w_sparse_scale);
        }
        z / self.temp
    }
}

#[derive(Clone, Copy)]
struct TreeNode {
    feature: i16,
    left: u16,
    right: u16,
    val: f32,
}

struct CompactGbdt {
    num_rounds: usize,
    nodes: Vec<TreeNode>,
    tree_starts: Vec<u32>,
}

impl CompactGbdt {
    fn parse(r: &mut ByteReader<'_>, expected_classes: usize) -> Result<Self, String> {
        let num_classes = r.read_u32()? as usize;
        let num_rounds = r.read_u32()? as usize;
        if num_classes != expected_classes {
            return Err(format!(
                "GBDT num_classes mismatch: got {num_classes}, expected {expected_classes}"
            ));
        }
        let total = num_rounds * num_classes;
        let mut tree_starts = Vec::with_capacity(total);
        let mut nodes = Vec::with_capacity(total * 32);
        for _ in 0..total {
            let m = r.read_u16()? as usize;
            tree_starts.push(nodes.len() as u32);
            let feat = r.read_vec_i16(m)?;
            let thr = r.read_vec_f32(m)?;
            let left = r.read_vec_u16(m)?;
            let right = r.read_vec_u16(m)?;
            let val = r.read_vec_f32(m)?;
            for i in 0..m {
                nodes.push(TreeNode {
                    feature: feat[i],
                    left: left[i],
                    right: right[i],
                    val: if feat[i] < 0 { val[i] } else { thr[i] },
                });
            }
        }
        Ok(Self {
            num_rounds,
            nodes,
            tree_starts,
        })
    }

    #[inline]
    fn eval_tree(&self, tree_idx: usize, x: &[f32]) -> f64 {
        let base = self.tree_starts[tree_idx] as usize;
        let mut idx = 0usize;
        loop {
            let n = self.nodes[base + idx];
            if n.feature < 0 {
                return n.val as f64;
            }
            idx = if x[n.feature as usize] <= n.val {
                n.left as usize
            } else {
                n.right as usize
            };
        }
    }

    #[inline]
    fn predict_delta_race(&self, x: &[f32; META_RACE_DIM]) -> [f64; 5] {
        let mut out = [0.0f64; 5];
        for rnd in 0..self.num_rounds {
            let off = rnd * 5;
            for c in 0..5 {
                out[c] += self.eval_tree(off + c, x);
            }
        }
        out
    }

    #[inline]
    fn predict_delta_gender(&self, x: &[f32; META_GENDER_DIM]) -> f64 {
        (0..self.num_rounds).map(|rnd| self.eval_tree(rnd, x)).sum()
    }
}

#[inline]
fn softmax5(logits: [f64; 5]) -> [f64; 5] {
    let m = max5(&logits);
    let mut exps = [0.0f64; 5];
    let mut s = 0.0f64;
    for c in 0..5 {
        let e = (logits[c] - m).exp();
        exps[c] = e;
        s += e;
    }
    let inv = 1.0 / s;
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn logit(p: f64) -> f64 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    (pc / (1.0 - pc)).ln()
}

#[inline]
fn entropy5(probs: &[f64; 5]) -> f64 {
    probs
        .iter()
        .filter(|&&p| p > 1e-12)
        .map(|&p| -p * p.ln())
        .sum()
}

#[inline]
fn js_div5(p: &[f64; 5], q: &[f64; 5]) -> f64 {
    let mut js = 0.0f64;
    for i in 0..5 {
        let (pi, qi) = (p[i], q[i]);
        let mi = 0.5 * (pi + qi);
        if mi > 1e-12 {
            if pi > 1e-12 {
                js += 0.5 * pi * (pi / mi).ln();
            }
            if qi > 1e-12 {
                js += 0.5 * qi * (qi / mi).ln();
            }
        }
    }
    js
}

#[inline]
fn max5(a: &[f64; 5]) -> f64 {
    a.iter().copied().fold(a[0], f64::max)
}

pub struct InferenceEngine {
    pi_model: [f64; 5],
    log_pi: [f64; 5],
    kappa_rf: f64,
    kappa_rl: f64,
    kappa_gf: f64,
    lex_rf: RaceLexicon,
    lex_rl: RaceLexicon,
    lex_gf: GenderLexicon,
    morph_rf: QuantizedMorphRace,
    morph_rl: QuantizedMorphRace,
    morph_gf: QuantizedMorphGender,
    gbdt_race: CompactGbdt,
    gbdt_gender: CompactGbdt,
    race_temps: [f64; 3],
    race_biases: [[f64; 5]; 3],
    gender_temps: [f64; 2],
    gender_biases: [f64; 2],
}

impl InferenceEngine {
    pub fn from_zlib_bytes(compressed: &[u8]) -> Result<Self, String> {
        let mut decoder = ZlibDecoder::new(compressed);
        let mut raw = Vec::with_capacity(compressed.len() * 2);
        decoder
            .read_to_end(&mut raw)
            .map_err(|e| format!("zlib decompress failed: {e}"))?;
        Self::from_raw_bytes(&raw)
    }

    pub fn from_raw_bytes(raw: &[u8]) -> Result<Self, String> {
        let mut r = ByteReader::new(raw);
        if r.take(8)? != MAGIC {
            return Err("invalid N2DCML01 magic".to_string());
        }
        let version = r.read_u32()?;
        let dense_dim = r.read_u32()? as usize;
        let meta_race_dim = r.read_u32()? as usize;
        let meta_gender_dim = r.read_u32()? as usize;
        let _flags = r.read_u32()?;
        if version != FORMAT_VERSION
            || dense_dim != DENSE_NAME_DIM
            || meta_race_dim != META_RACE_DIM
            || meta_gender_dim != META_GENDER_DIM
        {
            return Err(format!(
                "incompatible N2DCML01 header: ver={version}, dims=({dense_dim}, {meta_race_dim}, {meta_gender_dim})"
            ));
        }

        let mut pi_model = [0.0f64; 5];
        let mut log_pi = [0.0f64; 5];
        for i in 0..5 {
            pi_model[i] = r.read_f32()? as f64;
            log_pi[i] = pi_model[i].ln();
        }
        let kappa_rf = r.read_f32()? as f64;
        let kappa_rl = r.read_f32()? as f64;
        let kappa_gf = r.read_f32()? as f64;
        let _reserved = r.read_u32()?;
        debug_assert_eq!(r.pos, 64);

        let lex_rf = RaceLexicon::parse(&mut r)?;
        let lex_rl = RaceLexicon::parse(&mut r)?;
        let lex_gf = GenderLexicon::parse(&mut r)?;

        let morph_rf = QuantizedMorphRace::parse(&mut r)?;
        let morph_rl = QuantizedMorphRace::parse(&mut r)?;
        let morph_gf = QuantizedMorphGender::parse(&mut r)?;

        let gbdt_race = CompactGbdt::parse(&mut r, 5)?;
        let gbdt_gender = CompactGbdt::parse(&mut r, 1)?;

        let race_temps = [
            r.read_f32()? as f64,
            r.read_f32()? as f64,
            r.read_f32()? as f64,
        ];
        let mut race_biases = [[0.0f64; 5]; 3];
        for mode in &mut race_biases {
            for c in mode.iter_mut() {
                *c = r.read_f32()? as f64;
            }
        }
        let gender_temps = [r.read_f32()? as f64, r.read_f32()? as f64];
        let gender_biases = [r.read_f32()? as f64, r.read_f32()? as f64];

        if r.pos != raw.len() {
            return Err(format!("trailing {} bytes in N2DCML01 payload", raw.len() - r.pos));
        }

        Ok(Self {
            pi_model,
            log_pi,
            kappa_rf,
            kappa_rl,
            kappa_gf,
            lex_rf,
            lex_rl,
            lex_gf,
            morph_rf,
            morph_rl,
            morph_gf,
            gbdt_race,
            gbdt_gender,
            race_temps,
            race_biases,
            gender_temps,
            gender_biases,
        })
    }

    pub fn infer_one_with_scratch(
        &self,
        first_norm: &str,
        last_norm: &str,
        scratch: &mut SparseScratch,
        sparse_buf: &mut Vec<(usize, f64)>,
        need_gender: bool,
        need_race: bool,
    ) -> (GenderPrediction, RacePrediction) {
        let has_f = !first_norm.is_empty();
        let has_l = !last_norm.is_empty();

        if !has_f && !has_l {
            return (
                GenderPrediction {
                    prob_female: 0.5,
                    prob_male: 0.5,
                },
                RacePrediction {
                    probs: self.pi_model.map(|v| v as f32),
                },
            );
        }

        // Stage 1: First name
        let (p_f, p_morph_f, lex_hit_f, log_cnt_f, pinyin_f, logit_morph_g, logit_g_base, lex_hit_g, log_cnt_g) =
            if has_f {
                let fh = hash64(first_norm.as_bytes());
                let dense_f = extract_dense_name_features(first_norm);
                scratch.extract_into(first_norm, self.morph_rf.num_buckets, sparse_buf);

                let p_morph_f = self.morph_rf.predict_probs(sparse_buf, &dense_f);
                let (p_f, lex_hit_f, log_cnt_f) = match self.lex_rf.lookup(fh) {
                    Some((p_lex, cnt)) => {
                        let a = cnt / (cnt + self.kappa_rf);
                        let mut b = [0.0f64; 5];
                        for c in 0..5 {
                            b[c] = a * p_lex[c] + (1.0 - a) * p_morph_f[c];
                        }
                        (b, 1.0, cnt.ln_1p())
                    }
                    None => (p_morph_f, 0.0, 0.0),
                };

                let (lmg, lgb, lhg, lcg) = if need_gender {
                    if self.morph_gf.num_buckets != self.morph_rf.num_buckets {
                        scratch.extract_into(first_norm, self.morph_gf.num_buckets, sparse_buf);
                    }
                    let lmg = self.morph_gf.predict_logit(sparse_buf, &dense_f);
                    let pmg = sigmoid(lmg);
                    let (pg, lhg, lcg) = match self.lex_gf.lookup(fh) {
                        Some((pf_lex, cnt_g)) => {
                            let ag = cnt_g / (cnt_g + self.kappa_gf);
                            (ag * pf_lex + (1.0 - ag) * pmg, 1.0, cnt_g.ln_1p())
                        }
                        None => (pmg, 0.0, 0.0),
                    };
                    (lmg, logit(pg), lhg, lcg)
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };

                (p_f, p_morph_f, lex_hit_f, log_cnt_f, dense_f[65], lmg, lgb, lhg, lcg)
            } else {
                (self.pi_model, self.pi_model, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

        // Stage 1: Last name
        let (p_l, p_morph_l, lex_hit_l, log_cnt_l, pinyin_l) = if has_l {
            let lh = hash64(last_norm.as_bytes());
            let dense_l = extract_dense_name_features(last_norm);
            scratch.extract_into(last_norm, self.morph_rl.num_buckets, sparse_buf);

            let p_morph_l = self.morph_rl.predict_probs(sparse_buf, &dense_l);
            let (p_l, lex_hit_l, log_cnt_l) = match self.lex_rl.lookup(lh) {
                Some((p_lex, cnt)) => {
                    let a = cnt / (cnt + self.kappa_rl);
                    let mut b = [0.0f64; 5];
                    for c in 0..5 {
                        b[c] = a * p_lex[c] + (1.0 - a) * p_morph_l[c];
                    }
                    (b, 1.0, cnt.ln_1p())
                }
                None => (p_morph_l, 0.0, 0.0),
            };
            (p_l, p_morph_l, lex_hit_l, log_cnt_l, dense_l[65])
        } else {
            (self.pi_model, self.pi_model, 0.0, 0.0, 0.0)
        };

        // Stage 2: Race Residual GBDT + Mode Calibration
        let race_pred = if need_race {
            let lp_f = p_f.map(|v| v.max(1e-6).ln());
            let lp_l = p_l.map(|v| v.max(1e-6).ln());
            let base = if has_f && has_l {
                std::array::from_fn(|c| lp_f[c] + lp_l[c] - self.log_pi[c])
            } else if has_l {
                lp_l
            } else {
                lp_f
            };
            let nb_prob = softmax5(base);

            let mut l1 = 0.0f64;
            let mut dot = 0.0f64;
            for c in 0..5 {
                l1 += (p_f[c] - p_l[c]).abs();
                dot += p_f[c] * p_l[c];
            }

            let mut x = [0.0f32; META_RACE_DIM];
            x[0] = if has_f { 1.0 } else { 0.0 };
            x[1] = if has_l { 1.0 } else { 0.0 };
            for c in 0..5 {
                x[2 + c] = p_f[c] as f32;
                x[7 + c] = p_l[c] as f32;
                x[12 + c] = nb_prob[c] as f32;
                x[17 + c] = p_morph_f[c] as f32;
                x[22 + c] = p_morph_l[c] as f32;
            }
            x[27] = lex_hit_f as f32;
            x[28] = (log_cnt_f / 12.0) as f32;
            x[29] = lex_hit_l as f32;
            x[30] = (log_cnt_l / 12.0) as f32;
            x[31] = entropy5(&p_f) as f32;
            x[32] = entropy5(&p_l) as f32;
            x[33] = max5(&p_f) as f32;
            x[34] = max5(&p_l) as f32;
            x[35] = js_div5(&p_f, &p_l) as f32;
            x[36] = l1 as f32;
            x[37] = dot as f32;

            let mut k = 38;
            for i in 0..5 {
                for j in 0..5 {
                    x[k] = (p_f[i] * p_l[j]) as f32;
                    k += 1;
                }
            }
            x[63] = ((first_norm.len() as f64) / 12.0).min(2.0) as f32;
            x[64] = ((last_norm.len() as f64) / 12.0).min(2.0) as f32;
            x[65] = if last_norm.contains(' ') { 1.0 } else { 0.0 };
            x[66] = if last_norm.contains('-') { 1.0 } else { 0.0 };
            x[67] = if first_norm.contains('\'') { 1.0 } else { 0.0 };
            x[68] = if last_norm.contains('\'') { 1.0 } else { 0.0 };
            x[69] = max5(&nb_prob) as f32;
            x[70] = pinyin_f as f32;
            x[71] = pinyin_l as f32;

            let delta = self.gbdt_race.predict_delta_race(&x);
            let mode_r = if has_f && has_l { 0 } else if has_l { 1 } else { 2 };
            let inv_t = 1.0 / self.race_temps[mode_r];
            let b_r = self.race_biases[mode_r];
            let final_logits = std::array::from_fn(|c| (base[c] + delta[c]) * inv_t + b_r[c]);
            RacePrediction {
                probs: softmax5(final_logits).map(|v| v as f32),
            }
        } else {
            RacePrediction::default()
        };

        // Stage 2: Gender Residual GBDT + Mode Calibration
        let gender_pred = if !need_gender {
            GenderPrediction::default()
        } else if !has_f {
            GenderPrediction {
                prob_female: 0.5,
                prob_male: 0.5,
            }
        } else {
            let last_ch = first_norm.as_bytes()[first_norm.len() - 1];
            let mut x = [0.0f32; META_GENDER_DIM];
            x[0] = logit_g_base as f32;
            x[1] = logit_g_base.abs() as f32;
            x[2] = logit_morph_g as f32;
            x[3] = lex_hit_g as f32;
            x[4] = (log_cnt_g / 12.0) as f32;
            x[5] = if has_l { 1.0 } else { 0.0 };
            for c in 0..5 {
                x[6 + c] = p_l[c] as f32;
                x[11 + c] = p_f[c] as f32;
            }
            x[16] = ((first_norm.len() as f64) / 12.0).min(2.0) as f32;
            x[17] = ((last_norm.len() as f64) / 12.0).min(2.0) as f32;
            const G_ENDS: [u8; 12] = *b"aeiouynlrths";
            for (i, &ec) in G_ENDS.iter().enumerate() {
                x[18 + i] = if last_ch == ec { 1.0 } else { 0.0 };
            }
            x[30] = if first_norm.contains('-') { 1.0 } else { 0.0 };
            x[31] = if first_norm.contains('\'') { 1.0 } else { 0.0 };

            let delta_g = self.gbdt_gender.predict_delta_gender(&x);
            let mode_g = if has_l { 0 } else { 1 };
            let pf = sigmoid(
                (logit_g_base + delta_g) / self.gender_temps[mode_g] + self.gender_biases[mode_g],
            );
            GenderPrediction {
                prob_female: pf as f32,
                prob_male: (1.0 - pf) as f32,
            }
        };

        (gender_pred, race_pred)
    }

    #[inline]
    pub fn infer_one(&self, first_norm: &str, last_norm: &str) -> (GenderPrediction, RacePrediction) {
        let mut scratch = SparseScratch::new();
        let mut sparse_buf = Vec::with_capacity(256);
        self.infer_one_with_scratch(first_norm, last_norm, &mut scratch, &mut sparse_buf, true, true)
    }
}

/// Global singleton engine loaded once from embedded `assets/name2demo.bin.zlib`.
#[inline]
pub fn global_engine() -> &'static InferenceEngine {
    GLOBAL_ENGINE.get_or_init(|| {
        InferenceEngine::from_zlib_bytes(EMBEDDED_MODEL_ZLIB)
            .expect("embedded assets/name2demo.bin.zlib must decode cleanly")
    })
}

/// Returns the active inference backend identifier.
pub const fn backend_name() -> &'static str {
    "rust-eb-gbdt"
}

#[inline]
pub fn predict_both_one(first: &str, last: &str) -> (GenderPrediction, RacePrediction) {
    global_engine().infer_one(first, last)
}

#[inline]
pub fn predict_gender_one(first: &str, last: Option<&str>) -> GenderPrediction {
    let mut scratch = SparseScratch::new();
    let mut sparse_buf = Vec::with_capacity(256);
    global_engine()
        .infer_one_with_scratch(first, last.unwrap_or(""), &mut scratch, &mut sparse_buf, true, false)
        .0
}

#[inline]
pub fn predict_race_one(first: &str, last: &str) -> RacePrediction {
    let mut scratch = SparseScratch::new();
    let mut sparse_buf = Vec::with_capacity(256);
    global_engine()
        .infer_one_with_scratch(first, last, &mut scratch, &mut sparse_buf, false, true)
        .1
}

fn map_batch<T: Sync, R: Send>(
    items: &[T],
    f: impl Fn(&InferenceEngine, &T, &mut SparseScratch, &mut Vec<(usize, f64)>) -> R + Sync,
) -> Vec<R> {
    let engine = global_engine();
    if items.len() >= PAR_THRESHOLD {
        items
            .par_iter()
            .map_init(
                || (SparseScratch::new(), Vec::with_capacity(256)),
                |(sc, buf), item| f(engine, item, sc, buf),
            )
            .collect()
    } else {
        let mut sc = SparseScratch::new();
        let mut buf = Vec::with_capacity(256);
        items
            .iter()
            .map(|item| f(engine, item, &mut sc, &mut buf))
            .collect()
    }
}

pub fn predict_gender_single_batch(unique: &[String]) -> Vec<GenderPrediction> {
    map_batch(unique, |e, first, sc, buf| {
        e.infer_one_with_scratch(first, "", sc, buf, true, false).0
    })
}

pub fn predict_gender_pair_batch(unique: &[NamePairKey]) -> Vec<GenderPrediction> {
    map_batch(unique, |e, p, sc, buf| {
        e.infer_one_with_scratch(p.first(), p.last(), sc, buf, true, false)
            .0
    })
}

pub fn predict_race_single_batch(unique: &[String]) -> Vec<RacePrediction> {
    map_batch(unique, |e, last, sc, buf| {
        e.infer_one_with_scratch("", last, sc, buf, false, true).1
    })
}

pub fn predict_race_pair_batch(unique: &[NamePairKey]) -> Vec<RacePrediction> {
    map_batch(unique, |e, p, sc, buf| {
        e.infer_one_with_scratch(p.first(), p.last(), sc, buf, false, true)
            .1
    })
}

pub fn predict_both_pair_batch(
    unique: &[NamePairKey],
) -> (Vec<GenderPrediction>, Vec<RacePrediction>) {
    map_batch(unique, |e, p, sc, buf| {
        e.infer_one_with_scratch(p.first(), p.last(), sc, buf, true, true)
    })
    .into_iter()
    .unzip()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::normalize_name;
    use serde::Deserialize;
    use std::path::Path;
    use std::time::Instant;

    #[derive(Deserialize)]
    struct GoldenCase {
        tag: String,
        raw_first: Option<String>,
        raw_last: Option<String>,
        first_norm: String,
        last_norm: String,
        gender_probs: [f32; 2],
        race_probs: [f32; 5],
    }

    #[derive(Deserialize)]
    struct GoldenIo {
        cases: Vec<GoldenCase>,
    }

    #[test]
    fn test_gender_probabilities_valid_and_deterministic() {
        let p1 = predict_gender_one("maria", None);
        let p2 = predict_gender_one("maria", None);
        assert_eq!(p1.prob_female, p2.prob_female);
        assert_eq!(p1.prob_male, p2.prob_male);
        assert!((p1.prob_female + p1.prob_male - 1.0).abs() < 1e-5);
        assert!(p1.confidence() >= 0.5 && p1.confidence() <= 1.0);
        assert!(matches!(p1.label(), "female" | "male"));
    }

    #[test]
    fn test_race_probabilities_valid_and_deterministic() {
        let p1 = predict_race_one("jose", "nunez");
        let p2 = predict_race_one("jose", "nunez");
        assert_eq!(p1.probs, p2.probs);
        let sum: f32 = p1.probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(p1.confidence() >= 0.2 && p1.confidence() <= 1.0);
        assert!(RACE_LABELS.contains(&p1.label()));
    }

    #[test]
    fn test_golden_io_parity() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("training/golden_io.json");
        let golden: GoldenIo =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(!golden.cases.is_empty());

        let t0 = Instant::now();
        let engine = global_engine();
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut max_diff_g = 0.0f32;
        let mut max_diff_r = 0.0f32;
        let mut pair_keys = Vec::with_capacity(golden.cases.len());

        for c in &golden.cases {
            let f = c.raw_first.as_deref().map(normalize_name).unwrap_or_default();
            let l = c.raw_last.as_deref().map(normalize_name).unwrap_or_default();
            assert_eq!(f, c.first_norm, "first_norm mismatch on {}", c.tag);
            assert_eq!(l, c.last_norm, "last_norm mismatch on {}", c.tag);

            let (gp, rp) = engine.infer_one(&f, &l);
            let g_arr = [gp.prob_female, gp.prob_male];
            for k in 0..2 {
                let d = (g_arr[k] - c.gender_probs[k]).abs();
                assert!(
                    d < 1e-4,
                    "scalar gender diff {d} on {} (rust={}, py={})",
                    c.tag,
                    g_arr[k],
                    c.gender_probs[k]
                );
                max_diff_g = max_diff_g.max(d);
            }
            for k in 0..5 {
                let d = (rp.probs[k] - c.race_probs[k]).abs();
                assert!(
                    d < 1e-4,
                    "scalar race diff {d} on {} (rust={}, py={})",
                    c.tag,
                    rp.probs[k],
                    c.race_probs[k]
                );
                max_diff_r = max_diff_r.max(d);
            }
            pair_keys.push(NamePairKey::from_parts(&f, &l));
        }

        let (batch_g, batch_r) = predict_both_pair_batch(&pair_keys);
        for (i, c) in golden.cases.iter().enumerate() {
            let g_arr = [batch_g[i].prob_female, batch_g[i].prob_male];
            for k in 0..2 {
                assert!(
                    (g_arr[k] - c.gender_probs[k]).abs() < 1e-5,
                    "batch gender mismatch on {}",
                    c.tag
                );
            }
            for k in 0..5 {
                assert!(
                    (batch_r[i].probs[k] - c.race_probs[k]).abs() < 1e-5,
                    "batch race mismatch on {}",
                    c.tag
                );
            }
        }

        eprintln!(
            "[golden_io {} cases] load={load_ms:.1}ms | max_diff(g={max_diff_g:.2e}, r={max_diff_r:.2e})",
            golden.cases.len()
        );
        assert!(
            max_diff_g < 1e-5 && max_diff_r < 1e-5,
            "Rust vs Python parity diff too large: g={max_diff_g:.2e}, r={max_diff_r:.2e}"
        );
    }
}
