//! Embedded Rust inference engine (`eb-gbdt`).
//!
//! Loads `assets/name2demo.bin.zlib` via `include_bytes!` and decompresses once in `OnceLock`:
//! - Stage 1: Empirical Bayes blend of compositional 3-tier quantized lexicons (`sqrt(p)` u8,
//!   delta-transposed sorted `u64` keys) with a dual-view classical OOV ensemble:
//!   (a) L2-regularized sparse+dense discriminative linear models, and
//!   (b) Generative interpolated Witten-Bell variable-order character n-gram LMs (`n=1..5`).
//! - Stage 2: 5 mode-decoupled flat-array residual GBDTs (`race_fl`, `race_last`, `race_first`,
//!   `gender_fl`, `gender_first`) followed by regime-aware `(T, b)` calibration.

use std::io::Read;
use std::sync::OnceLock;

use flate2::read::ZlibDecoder;
use rayon::prelude::*;

use crate::dedup::NamePairKey;
use crate::features::{
    DENSE_NAME_DIM, LM_ALPHABET_SIZE, SparseScratch, encode_lm_symbols,
    extract_dense_name_features, hash64,
};

const MAGIC: &[u8; 8] = b"N2DCML01";
const FORMAT_VERSION: u32 = 1;
const META_RACE_DIM: usize = 112;
const META_GENDER_DIM: usize = 56;
const RACE_REGIMES: usize = 7;
const GENDER_REGIMES: usize = 4;
const LM_MAX_ORDER: usize = 5;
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

    fn read_sorted_u64_dt(&mut self, n: usize) -> Result<Vec<u64>, String> {
        let bytes = self.take(n * 8)?;
        let mut out = Vec::with_capacity(n);
        let mut acc = 0u64;
        for i in 0..n {
            let mut le = [0u8; 8];
            for b in 0..8 {
                le[b] = bytes[b * n + i];
            }
            acc = acc.wrapping_add(u64::from_le_bytes(le));
            out.push(acc);
        }
        Ok(out)
    }

    fn read_sorted_u32_dt(&mut self, n: usize) -> Result<Vec<u32>, String> {
        let bytes = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        let mut acc = 0u32;
        for i in 0..n {
            let mut le = [0u8; 4];
            for b in 0..4 {
                le[b] = bytes[b * n + i];
            }
            acc = acc.wrapping_add(u32::from_le_bytes(le));
            out.push(acc);
        }
        Ok(out)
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
            keys: r.read_sorted_u64_dt(n)?,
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
            let q = (self.probs_q[off + c] as f64) / 255.0;
            let v = (q * q).max(1e-5);
            p[c] = v;
            s += v;
        }
        let inv = 1.0 / s;
        for v in &mut p {
            *v *= inv;
        }
        Some((p, ((self.log_cnt_q[idx] as f64) / 16.0).exp_m1()))
    }

    #[inline]
    fn lookup_compositional(
        &self,
        name: &str,
        kappa: f64,
        pi_model: &[f64; 5],
        cat_buf: &mut Vec<u8>,
    ) -> Option<([f64; 5], f64, f64)> {
        if name.is_empty() {
            return None;
        }
        if let Some((p, cnt)) = self.lookup(hash64(name.as_bytes())) {
            return Some((p, cnt, 3.0));
        }

        if name.contains(' ') || name.contains('-') || name.contains('\'') {
            cat_buf.clear();
            for &b in name.as_bytes() {
                if b != b' ' && b != b'-' && b != b'\'' {
                    cat_buf.push(b);
                }
            }
            if !cat_buf.is_empty() && cat_buf.len() != name.len() {
                if let Some((p, cnt)) = self.lookup(hash64(cat_buf)) {
                    return Some((p, cnt * 0.85, 2.0));
                }
            }

            let mut part_count = 0usize;
            for tok in name.split(|c: char| c == ' ' || c == '-' || c == '\'') {
                if tok.len() >= 2 {
                    part_count += 1;
                }
            }
            if part_count >= 2 {
                let ln5 = 5.0f64.ln();
                let mut p_comb = [0.0f64; 5];
                let mut w_sum = 0.0f64;
                let mut cnt_sum = 0.0f64;
                let mut n_hits = 0usize;
                for tok in name.split(|c: char| c == ' ' || c == '-' || c == '\'') {
                    if tok.len() < 2 {
                        continue;
                    }
                    if let Some((tp, tc)) = self.lookup(hash64(tok.as_bytes())) {
                        let a = tc / (tc + kappa);
                        let mut q = [0.0f64; 5];
                        for r in 0..5 {
                            q[r] = a * tp[r] + (1.0 - a) * pi_model[r];
                        }
                        let info = (1.0 - entropy5(&q) / ln5).max(0.15) * tc.ln_1p();
                        for r in 0..5 {
                            p_comb[r] += info * q[r];
                        }
                        w_sum += info;
                        cnt_sum += tc;
                        n_hits += 1;
                    }
                }
                if n_hits > 0 && w_sum > 0.0 {
                    let inv = 1.0 / w_sum;
                    let mut s = 0.0f64;
                    for v in &mut p_comb {
                        *v *= inv;
                        s += *v;
                    }
                    let inv_s = 1.0 / s;
                    for v in &mut p_comb {
                        *v *= inv_s;
                    }
                    return Some((p_comb, (cnt_sum / (n_hits as f64)) * 0.50, 1.0));
                }
            }
        }
        None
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
            keys: r.read_sorted_u64_dt(n)?,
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

    #[inline]
    fn lookup_compositional(
        &self,
        name: &str,
        kappa: f64,
        cat_buf: &mut Vec<u8>,
    ) -> Option<(f64, f64, f64)> {
        if name.is_empty() {
            return None;
        }
        if let Some((pf, cnt)) = self.lookup(hash64(name.as_bytes())) {
            return Some((pf, cnt, 3.0));
        }

        if name.contains(' ') || name.contains('-') || name.contains('\'') {
            cat_buf.clear();
            for &b in name.as_bytes() {
                if b != b' ' && b != b'-' && b != b'\'' {
                    cat_buf.push(b);
                }
            }
            if !cat_buf.is_empty() && cat_buf.len() != name.len() {
                if let Some((pf, cnt)) = self.lookup(hash64(cat_buf)) {
                    return Some((pf, cnt * 0.85, 2.0));
                }
            }

            let mut part_count = 0usize;
            for tok in name.split(|c: char| c == ' ' || c == '-' || c == '\'') {
                if tok.len() >= 2 {
                    part_count += 1;
                }
            }
            if part_count >= 2 {
                let ln2 = std::f64::consts::LN_2;
                let mut z_sum = 0.0f64;
                let mut w_sum = 0.0f64;
                let mut cnt_sum = 0.0f64;
                let mut n_hits = 0usize;
                let mut idx_p = 0usize;
                for tok in name.split(|c: char| c == ' ' || c == '-' || c == '\'') {
                    if tok.len() < 2 {
                        continue;
                    }
                    let pos_w = if idx_p == 0 { 1.0 } else { 0.55 };
                    idx_p += 1;
                    if let Some((tpf, tc)) = self.lookup(hash64(tok.as_bytes())) {
                        let a = tc / (tc + kappa);
                        let q = a * tpf + (1.0 - a) * 0.5;
                        let info = pos_w * (1.0 - bin_entropy(q) / ln2).max(0.10) * tc.ln_1p();
                        z_sum += info * logit(q);
                        w_sum += info;
                        cnt_sum += tc;
                        n_hits += 1;
                    }
                }
                if n_hits > 0 && w_sum > 0.0 {
                    return Some((sigmoid(z_sum / w_sum), (cnt_sum / (n_hits as f64)) * 0.50, 1.0));
                }
            }
        }
        None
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

struct QuantizedCharNgramLm {
    temp: f64,
    neg_scale: f64,
    unigram_logp: Vec<f32>,
    ngram_keys: Vec<u32>,
    ngram_nlogp_q: Vec<u8>,
    ctx_keys: Vec<u32>,
    ctx_bo_q: Vec<u8>,
}

impl QuantizedCharNgramLm {
    fn parse(r: &mut ByteReader<'_>, expected_classes: usize) -> Result<Self, String> {
        let num_classes = r.read_u32()? as usize;
        if num_classes != expected_classes {
            return Err(format!(
                "CharNgramLM num_classes mismatch: got {num_classes}, expected {expected_classes}"
            ));
        }
        let temp = r.read_f32()? as f64;
        let max_neg_logp = r.read_f32()? as f64;
        let unigram_logp = r.read_vec_f32((LM_ALPHABET_SIZE as usize) * num_classes)?;
        let n_ng = r.read_u32()? as usize;
        let ngram_keys = r.read_sorted_u32_dt(n_ng)?;
        let ngram_nlogp_q = r.take(n_ng * num_classes)?.to_vec();
        let n_ctx = r.read_u32()? as usize;
        let ctx_keys = r.read_sorted_u32_dt(n_ctx)?;
        let ctx_bo_q = r.take(n_ctx * num_classes)?.to_vec();
        Ok(Self {
            temp,
            neg_scale: -max_neg_logp / 255.0,
            unigram_logp,
            ngram_keys,
            ngram_nlogp_q,
            ctx_keys,
            ctx_bo_q,
        })
    }

    #[inline]
    fn score_race(&self, syms: &[u8], log_pi: &[f64; 5]) -> ([f64; 5], f64) {
        let n_syms = syms.len();
        if n_syms <= 1 {
            return (softmax5(*log_pi), 0.0);
        }
        let mut tot = [0.0f64; 5];
        for pos in 1..n_syms {
            let ch = syms[pos] as u32;
            let max_m = (pos + 1).min(LM_MAX_ORDER);
            let mut bo = [0.0f64; 5];
            let mut hit = false;
            for m in (2..=max_m).rev() {
                let start = pos + 1 - m;
                let mut acc_ctx = 0u32;
                for &s in &syms[start..pos] {
                    acc_ctx = acc_ctx * LM_ALPHABET_SIZE + (s as u32);
                }
                let ng_key = ((m as u32) << 25) | (acc_ctx * LM_ALPHABET_SIZE + ch);
                if let Ok(idx) = self.ngram_keys.binary_search(&ng_key) {
                    let off = idx * 5;
                    for k in 0..5 {
                        tot[k] += bo[k] + (self.ngram_nlogp_q[off + k] as f64) * self.neg_scale;
                    }
                    hit = true;
                    break;
                }
                let ctx_key = (((m - 1) as u32) << 20) | acc_ctx;
                if let Ok(cidx) = self.ctx_keys.binary_search(&ctx_key) {
                    let coff = cidx * 5;
                    for k in 0..5 {
                        bo[k] += (self.ctx_bo_q[coff + k] as f64) * self.neg_scale;
                    }
                }
            }
            if !hit {
                let uoff = (ch as usize) * 5;
                for k in 0..5 {
                    tot[k] += bo[k] + (self.unigram_logp[uoff + k] as f64);
                }
            }
        }
        let best_norm = max5(&tot) / ((n_syms - 1).max(1) as f64);
        let inv_t = 1.0 / self.temp;
        let logits = std::array::from_fn(|k| tot[k] * inv_t + log_pi[k]);
        (softmax5(logits), best_norm)
    }

    #[inline]
    fn score_gender(&self, syms: &[u8]) -> (f64, f64) {
        let n_syms = syms.len();
        if n_syms <= 1 {
            return (0.0, 0.0);
        }
        let mut tot = [0.0f64; 2];
        for pos in 1..n_syms {
            let ch = syms[pos] as u32;
            let max_m = (pos + 1).min(LM_MAX_ORDER);
            let mut bo = [0.0f64; 2];
            let mut hit = false;
            for m in (2..=max_m).rev() {
                let start = pos + 1 - m;
                let mut acc_ctx = 0u32;
                for &s in &syms[start..pos] {
                    acc_ctx = acc_ctx * LM_ALPHABET_SIZE + (s as u32);
                }
                let ng_key = ((m as u32) << 25) | (acc_ctx * LM_ALPHABET_SIZE + ch);
                if let Ok(idx) = self.ngram_keys.binary_search(&ng_key) {
                    let off = idx * 2;
                    tot[0] += bo[0] + (self.ngram_nlogp_q[off] as f64) * self.neg_scale;
                    tot[1] += bo[1] + (self.ngram_nlogp_q[off + 1] as f64) * self.neg_scale;
                    hit = true;
                    break;
                }
                let ctx_key = (((m - 1) as u32) << 20) | acc_ctx;
                if let Ok(cidx) = self.ctx_keys.binary_search(&ctx_key) {
                    let coff = cidx * 2;
                    bo[0] += (self.ctx_bo_q[coff] as f64) * self.neg_scale;
                    bo[1] += (self.ctx_bo_q[coff + 1] as f64) * self.neg_scale;
                }
            }
            if !hit {
                let uoff = (ch as usize) * 2;
                tot[0] += bo[0] + (self.unigram_logp[uoff] as f64);
                tot[1] += bo[1] + (self.unigram_logp[uoff + 1] as f64);
            }
        }
        let best_norm = tot[0].max(tot[1]) / ((n_syms - 1).max(1) as f64);
        ((tot[0] - tot[1]) / self.temp, best_norm)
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
fn blend_oov_race(p_morph: &[f64; 5], p_lm: &[f64; 5], w_lm: f64) -> [f64; 5] {
    if w_lm <= 0.0 {
        return *p_morph;
    }
    if w_lm >= 1.0 {
        return *p_lm;
    }
    let w_m = 1.0 - w_lm;
    let logits = std::array::from_fn(|r| {
        w_m * p_morph[r].max(1e-7).ln() + w_lm * p_lm[r].max(1e-7).ln()
    });
    softmax5(logits)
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
fn bin_entropy(p: f64) -> f64 {
    let pc = p.clamp(1e-9, 1.0 - 1e-9);
    -(pc * pc.ln() + (1.0 - pc) * (1.0 - pc).ln())
}

#[inline]
fn top1_margin5(probs: &[f64; 5]) -> (f64, f64) {
    let mut m1 = -1.0f64;
    let mut m2 = -1.0f64;
    for &p in probs {
        if p >= m1 {
            m2 = m1;
            m1 = p;
        } else if p > m2 {
            m2 = p;
        }
    }
    (m1, (m1 - m2).max(0.0))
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

#[inline]
fn race_regime_index(has_f: bool, has_l: bool, lex_hit_f: f64, lex_hit_l: f64) -> usize {
    if has_f && has_l {
        let hf = lex_hit_f > 0.5;
        let hl = lex_hit_l > 0.5;
        if hf && hl {
            0
        } else if hf || hl {
            1
        } else {
            2
        }
    } else if has_l {
        if lex_hit_l > 0.5 { 3 } else { 4 }
    } else if lex_hit_f > 0.5 {
        5
    } else {
        6
    }
}

#[inline]
fn gender_regime_index(has_l: bool, lex_hit_g: f64) -> usize {
    let hg = lex_hit_g > 0.5;
    if has_l {
        if hg { 0 } else { 1 }
    } else if hg {
        2
    } else {
        3
    }
}

struct InferScratch {
    sparse: SparseScratch,
    sparse_buf: Vec<(usize, f64)>,
    sym_buf: Vec<u8>,
    cat_buf: Vec<u8>,
}

impl InferScratch {
    fn new() -> Self {
        Self {
            sparse: SparseScratch::new(),
            sparse_buf: Vec::with_capacity(256),
            sym_buf: Vec::with_capacity(48),
            cat_buf: Vec::with_capacity(48),
        }
    }
}

pub struct InferenceEngine {
    pi_model: [f64; 5],
    log_pi: [f64; 5],
    kappa_rf: f64,
    kappa_rl: f64,
    kappa_gf: f64,
    lm_mix: [f64; 3],
    lex_rf: RaceLexicon,
    lex_rl: RaceLexicon,
    lex_gf: GenderLexicon,
    morph_rf: QuantizedMorphRace,
    morph_rl: QuantizedMorphRace,
    morph_gf: QuantizedMorphGender,
    lm_rf: QuantizedCharNgramLm,
    lm_rl: QuantizedCharNgramLm,
    lm_gf: QuantizedCharNgramLm,
    gbdt_race_fl: CompactGbdt,
    gbdt_race_last: CompactGbdt,
    gbdt_race_first: CompactGbdt,
    gbdt_gender_fl: CompactGbdt,
    gbdt_gender_first: CompactGbdt,
    race_temps: [f64; RACE_REGIMES],
    race_biases: [[f64; 5]; RACE_REGIMES],
    gender_temps: [f64; GENDER_REGIMES],
    gender_biases: [f64; GENDER_REGIMES],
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

        let lm_mix = [
            r.read_f32()? as f64,
            r.read_f32()? as f64,
            r.read_f32()? as f64,
        ];
        let lm_rf = QuantizedCharNgramLm::parse(&mut r, 5)?;
        let lm_rl = QuantizedCharNgramLm::parse(&mut r, 5)?;
        let lm_gf = QuantizedCharNgramLm::parse(&mut r, 2)?;

        let gbdt_race_fl = CompactGbdt::parse(&mut r, 5)?;
        let gbdt_race_last = CompactGbdt::parse(&mut r, 5)?;
        let gbdt_race_first = CompactGbdt::parse(&mut r, 5)?;
        let gbdt_gender_fl = CompactGbdt::parse(&mut r, 1)?;
        let gbdt_gender_first = CompactGbdt::parse(&mut r, 1)?;

        let mut race_temps = [0.0f64; RACE_REGIMES];
        for t in &mut race_temps {
            *t = r.read_f32()? as f64;
        }
        let mut race_biases = [[0.0f64; 5]; RACE_REGIMES];
        for mode in &mut race_biases {
            for c in mode.iter_mut() {
                *c = r.read_f32()? as f64;
            }
        }
        let mut gender_temps = [0.0f64; GENDER_REGIMES];
        for t in &mut gender_temps {
            *t = r.read_f32()? as f64;
        }
        let mut gender_biases = [0.0f64; GENDER_REGIMES];
        for b in &mut gender_biases {
            *b = r.read_f32()? as f64;
        }

        if r.pos != raw.len() {
            return Err(format!("trailing {} bytes in N2DCML01 payload", raw.len() - r.pos));
        }

        Ok(Self {
            pi_model,
            log_pi,
            kappa_rf,
            kappa_rl,
            kappa_gf,
            lm_mix,
            lex_rf,
            lex_rl,
            lex_gf,
            morph_rf,
            morph_rl,
            morph_gf,
            lm_rf,
            lm_rl,
            lm_gf,
            gbdt_race_fl,
            gbdt_race_last,
            gbdt_race_first,
            gbdt_gender_fl,
            gbdt_gender_first,
            race_temps,
            race_biases,
            gender_temps,
            gender_biases,
        })
    }

    fn infer_one_with_scratch(
        &self,
        first_norm: &str,
        last_norm: &str,
        sc: &mut InferScratch,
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
        let (
            p_f,
            p_morph_f,
            p_lm_f,
            p_oov_f,
            ll_norm_f,
            lex_hit_f,
            log_cnt_f,
            mt_f,
            dense_f,
            logit_morph_g,
            logit_lm_g,
            ll_norm_g,
            logit_g_base,
            lex_hit_g,
            log_cnt_g,
            mt_g,
        ) = if has_f {
            let dense_f = extract_dense_name_features(first_norm);
            sc.sparse
                .extract_into(first_norm, self.morph_rf.num_buckets, &mut sc.sparse_buf);
            encode_lm_symbols(first_norm, &mut sc.sym_buf);

            let p_morph_f = self.morph_rf.predict_probs(&sc.sparse_buf, &dense_f);
            let (p_lm_f, ll_norm_f) = self.lm_rf.score_race(&sc.sym_buf, &self.log_pi);
            let p_oov_f = blend_oov_race(&p_morph_f, &p_lm_f, self.lm_mix[0]);

            let (p_f, lex_hit_f, log_cnt_f, mt_f) = match self.lex_rf.lookup_compositional(
                first_norm,
                self.kappa_rf,
                &self.pi_model,
                &mut sc.cat_buf,
            ) {
                Some((p_lex, cnt, mt)) => {
                    let a = cnt / (cnt + self.kappa_rf);
                    let mut b = [0.0f64; 5];
                    for c in 0..5 {
                        b[c] = a * p_lex[c] + (1.0 - a) * p_oov_f[c];
                    }
                    (b, 1.0, cnt.ln_1p(), mt)
                }
                None => (p_oov_f, 0.0, 0.0, 0.0),
            };

            let (lmg, llmg, llng, lgb, lhg, lcg, mtg) = if need_gender {
                if self.morph_gf.num_buckets != self.morph_rf.num_buckets {
                    sc.sparse
                        .extract_into(first_norm, self.morph_gf.num_buckets, &mut sc.sparse_buf);
                }
                let lmg = self.morph_gf.predict_logit(&sc.sparse_buf, &dense_f);
                let (llmg, llng) = self.lm_gf.score_gender(&sc.sym_buf);
                let loov = (1.0 - self.lm_mix[2]) * lmg + self.lm_mix[2] * llmg;
                let poov = sigmoid(loov);
                let (pg, lhg, lcg, mtg) =
                    match self
                        .lex_gf
                        .lookup_compositional(first_norm, self.kappa_gf, &mut sc.cat_buf)
                    {
                        Some((pf_lex, cnt_g, mt)) => {
                            let ag = cnt_g / (cnt_g + self.kappa_gf);
                            (ag * pf_lex + (1.0 - ag) * poov, 1.0, cnt_g.ln_1p(), mt)
                        }
                        None => (poov, 0.0, 0.0, 0.0),
                    };
                (lmg, llmg, llng, logit(pg), lhg, lcg, mtg)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

            (
                p_f, p_morph_f, p_lm_f, p_oov_f, ll_norm_f, lex_hit_f, log_cnt_f, mt_f, dense_f,
                lmg, llmg, llng, lgb, lhg, lcg, mtg,
            )
        } else {
            (
                self.pi_model,
                self.pi_model,
                self.pi_model,
                self.pi_model,
                0.0,
                0.0,
                0.0,
                0.0,
                [0.0f64; DENSE_NAME_DIM],
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )
        };

        // Stage 1: Last name
        let (p_l, p_morph_l, p_lm_l, p_oov_l, ll_norm_l, lex_hit_l, log_cnt_l, mt_l, pinyin_l, mora_l) =
            if has_l {
                let dense_l = extract_dense_name_features(last_norm);
                sc.sparse
                    .extract_into(last_norm, self.morph_rl.num_buckets, &mut sc.sparse_buf);
                encode_lm_symbols(last_norm, &mut sc.sym_buf);

                let p_morph_l = self.morph_rl.predict_probs(&sc.sparse_buf, &dense_l);
                let (p_lm_l, ll_norm_l) = self.lm_rl.score_race(&sc.sym_buf, &self.log_pi);
                let p_oov_l = blend_oov_race(&p_morph_l, &p_lm_l, self.lm_mix[1]);

                let (p_l, lex_hit_l, log_cnt_l, mt_l) = match self.lex_rl.lookup_compositional(
                    last_norm,
                    self.kappa_rl,
                    &self.pi_model,
                    &mut sc.cat_buf,
                ) {
                    Some((p_lex, cnt, mt)) => {
                        let a = cnt / (cnt + self.kappa_rl);
                        let mut b = [0.0f64; 5];
                        for c in 0..5 {
                            b[c] = a * p_lex[c] + (1.0 - a) * p_oov_l[c];
                        }
                        (b, 1.0, cnt.ln_1p(), mt)
                    }
                    None => (p_oov_l, 0.0, 0.0, 0.0),
                };
                (
                    p_l, p_morph_l, p_lm_l, p_oov_l, ll_norm_l, lex_hit_l, log_cnt_l, mt_l,
                    dense_l[65], dense_l[66],
                )
            } else {
                (
                    self.pi_model,
                    self.pi_model,
                    self.pi_model,
                    self.pi_model,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
            };

        // Stage 2: Race Mode-Decoupled Residual GBDT + Regime Calibration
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
            let (max_pf, marg_pf) = top1_margin5(&p_f);
            let (max_pl, marg_pl) = top1_margin5(&p_l);
            let (max_nb, marg_nb) = top1_margin5(&nb_prob);

            let mut l1 = 0.0f64;
            let mut dot = 0.0f64;
            for c in 0..5 {
                l1 += (p_f[c] - p_l[c]).abs();
                dot += p_f[c] * p_l[c];
            }

            let nt_f = if has_f {
                first_norm
                    .split(|c: char| c == ' ' || c == '-')
                    .filter(|t| !t.is_empty())
                    .count()
            } else {
                0
            };
            let nt_l = if has_l {
                last_norm
                    .split(|c: char| c == ' ' || c == '-')
                    .filter(|t| !t.is_empty())
                    .count()
            } else {
                0
            };

            let mut x = [0.0f32; META_RACE_DIM];
            x[0] = if has_f { 1.0 } else { 0.0 };
            x[1] = if has_l { 1.0 } else { 0.0 };
            for c in 0..5 {
                x[2 + c] = p_f[c] as f32;
                x[7 + c] = p_l[c] as f32;
                x[12 + c] = nb_prob[c] as f32;
                x[17 + c] = p_morph_f[c] as f32;
                x[22 + c] = p_morph_l[c] as f32;
                x[27 + c] = p_lm_f[c] as f32;
                x[32 + c] = p_lm_l[c] as f32;
                x[37 + c] = (lp_f[c] - self.log_pi[c]) as f32;
                x[42 + c] = (lp_l[c] - self.log_pi[c]) as f32;
            }
            x[47] = lex_hit_f as f32;
            x[48] = (log_cnt_f / 12.0) as f32;
            x[49] = (mt_f / 3.0) as f32;
            x[50] = lex_hit_l as f32;
            x[51] = (log_cnt_l / 12.0) as f32;
            x[52] = (mt_l / 3.0) as f32;
            x[53] = ll_norm_f as f32;
            x[54] = ll_norm_l as f32;
            x[55] = entropy5(&p_f) as f32;
            x[56] = entropy5(&p_l) as f32;
            x[57] = entropy5(&nb_prob) as f32;
            x[58] = entropy5(&p_morph_f) as f32;
            x[59] = entropy5(&p_morph_l) as f32;
            x[60] = entropy5(&p_lm_f) as f32;
            x[61] = entropy5(&p_lm_l) as f32;
            x[62] = max_pf as f32;
            x[63] = marg_pf as f32;
            x[64] = max_pl as f32;
            x[65] = marg_pl as f32;
            x[66] = max_nb as f32;
            x[67] = marg_nb as f32;
            x[68] = js_div5(&p_f, &p_l) as f32;
            x[69] = l1 as f32;
            x[70] = dot as f32;
            x[71] = js_div5(&p_morph_f, &p_lm_f) as f32;
            x[72] = js_div5(&p_morph_l, &p_lm_l) as f32;
            x[73] = js_div5(&p_f, &p_oov_f) as f32;
            x[74] = js_div5(&p_l, &p_oov_l) as f32;

            let mut k = 75;
            for i in 0..5 {
                for j in 0..5 {
                    x[k] = (p_f[i] * p_l[j]) as f32;
                    k += 1;
                }
            }
            x[100] = ((first_norm.len() as f64) / 12.0).min(2.0) as f32;
            x[101] = ((last_norm.len() as f64) / 12.0).min(2.0) as f32;
            x[102] = ((nt_f as f64) / 3.0).min(2.0) as f32;
            x[103] = ((nt_l as f64) / 3.0).min(2.0) as f32;
            x[104] = if last_norm.contains(' ') { 1.0 } else { 0.0 };
            x[105] = if last_norm.contains('-') { 1.0 } else { 0.0 };
            x[106] = if first_norm.contains('\'') { 1.0 } else { 0.0 };
            x[107] = if last_norm.contains('\'') { 1.0 } else { 0.0 };
            x[108] = dense_f[65] as f32;
            x[109] = pinyin_l as f32;
            x[110] = dense_f[66] as f32;
            x[111] = mora_l as f32;

            let gbdt_r = if has_f && has_l {
                &self.gbdt_race_fl
            } else if has_l {
                &self.gbdt_race_last
            } else {
                &self.gbdt_race_first
            };
            let delta = gbdt_r.predict_delta_race(&x);
            let reg_r = race_regime_index(has_f, has_l, lex_hit_f, lex_hit_l);
            let inv_t = 1.0 / self.race_temps[reg_r];
            let b_r = self.race_biases[reg_r];
            let final_logits = std::array::from_fn(|c| (base[c] + delta[c]) * inv_t + b_r[c]);
            RacePrediction {
                probs: softmax5(final_logits).map(|v| v as f32),
            }
        } else {
            RacePrediction::default()
        };

        // Stage 2: Gender Mode-Decoupled Residual GBDT + Regime Calibration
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
            x[3] = logit_lm_g as f32;
            x[4] = (logit_g_base - logit_morph_g) as f32;
            x[5] = (logit_morph_g - logit_lm_g) as f32;
            x[6] = lex_hit_g as f32;
            x[7] = (log_cnt_g / 12.0) as f32;
            x[8] = (mt_g / 3.0) as f32;
            x[9] = ll_norm_g as f32;
            x[10] = if has_l { 1.0 } else { 0.0 };
            for c in 0..5 {
                x[11 + c] = p_l[c] as f32;
                x[16 + c] = p_f[c] as f32;
                x[21 + c] = (p_l[c].max(1e-6).ln() - self.log_pi[c]) as f32;
                x[26 + c] = p_morph_l[c] as f32;
            }
            x[31] = entropy5(&p_f) as f32;
            x[32] = entropy5(&p_l) as f32;
            x[33] = js_div5(&p_f, &p_l) as f32;
            x[34] = (log_cnt_l / 12.0) as f32;
            x[35] = lex_hit_l as f32;
            x[36] = ((first_norm.len() as f64) / 12.0).min(2.0) as f32;
            x[37] = ((last_norm.len() as f64) / 12.0).min(2.0) as f32;
            x[38] = dense_f[5] as f32;
            x[39] = dense_f[67] as f32;
            x[40] = dense_f[11] as f32;
            x[41] = dense_f[65] as f32;
            x[42] = dense_f[66] as f32;
            x[43] = pinyin_l as f32;
            const G_ENDS: [u8; 10] = *b"aeiuyonlrs";
            for (i, &ec) in G_ENDS.iter().enumerate() {
                x[44 + i] = if last_ch == ec { 1.0 } else { 0.0 };
            }
            x[54] = if first_norm.contains('-') { 1.0 } else { 0.0 };
            x[55] = if first_norm.contains(' ') || first_norm.contains('\'') {
                1.0
            } else {
                0.0
            };

            let gbdt_g = if has_l {
                &self.gbdt_gender_fl
            } else {
                &self.gbdt_gender_first
            };
            let delta_g = gbdt_g.predict_delta_gender(&x);
            let reg_g = gender_regime_index(has_l, lex_hit_g);
            let pf = sigmoid(
                (logit_g_base + delta_g) / self.gender_temps[reg_g] + self.gender_biases[reg_g],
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
        let mut sc = InferScratch::new();
        self.infer_one_with_scratch(first_norm, last_norm, &mut sc, true, true)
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
    let mut sc = InferScratch::new();
    global_engine()
        .infer_one_with_scratch(first, last.unwrap_or(""), &mut sc, true, false)
        .0
}

#[inline]
pub fn predict_race_one(first: &str, last: &str) -> RacePrediction {
    let mut sc = InferScratch::new();
    global_engine()
        .infer_one_with_scratch(first, last, &mut sc, false, true)
        .1
}

fn map_batch<T: Sync, R: Send>(
    items: &[T],
    f: impl Fn(&InferenceEngine, &T, &mut InferScratch) -> R + Sync,
) -> Vec<R> {
    let engine = global_engine();
    if items.len() >= PAR_THRESHOLD {
        items
            .par_iter()
            .map_init(InferScratch::new, |sc, item| f(engine, item, sc))
            .collect()
    } else {
        let mut sc = InferScratch::new();
        items.iter().map(|item| f(engine, item, &mut sc)).collect()
    }
}

pub fn predict_gender_single_batch(unique: &[String]) -> Vec<GenderPrediction> {
    map_batch(unique, |e, first, sc| {
        e.infer_one_with_scratch(first, "", sc, true, false).0
    })
}

pub fn predict_gender_pair_batch(unique: &[NamePairKey]) -> Vec<GenderPrediction> {
    map_batch(unique, |e, p, sc| {
        e.infer_one_with_scratch(p.first(), p.last(), sc, true, false)
            .0
    })
}

pub fn predict_race_single_batch(unique: &[String]) -> Vec<RacePrediction> {
    map_batch(unique, |e, last, sc| {
        e.infer_one_with_scratch("", last, sc, false, true).1
    })
}

pub fn predict_race_pair_batch(unique: &[NamePairKey]) -> Vec<RacePrediction> {
    map_batch(unique, |e, p, sc| {
        e.infer_one_with_scratch(p.first(), p.last(), sc, false, true)
            .1
    })
}

pub fn predict_both_pair_batch(
    unique: &[NamePairKey],
) -> (Vec<GenderPrediction>, Vec<RacePrediction>) {
    map_batch(unique, |e, p, sc| {
        e.infer_one_with_scratch(p.first(), p.last(), sc, true, true)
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
