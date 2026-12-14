//! Pure-Rust `tract-onnx` inference engine for `NameTransformer` (`name2demo-v1`).
//!
//! - Embeds `assets/name2demo.onnx` (`fp16_weights` opset-17 ONNX, ~7.05 MB) directly via
//!   `include_bytes!`, so `pip install name2demo` has ZERO PyTorch/TensorFlow/C++ dylib
//!   dependencies and ZERO runtime downloads.
//! - Compiles 3 concrete length-bucketed plans (`L = 10, 16, 24`) once via `OnceLock`,
//!   constant-folding `Cast(FP16 -> FP32)` weights and RoPE `Slice` constants at load time.
//! - Executes deduplicated micro-batches (`MICRO_BATCH = 256`) in parallel across Rayon
//!   worker threads using lock-free `&self` `SimplePlan::run`.

use std::io::Cursor;
use std::sync::OnceLock;

use rayon::prelude::*;
use tract_onnx::prelude::*;

use crate::dedup::NamePairKey;
use crate::tokenizer::{EncodedFields, LENGTH_BUCKETS, UnigramTokenizer, global_tokenizer};

/// Optimal micro-batch size per Rayon worker thread for L2 cache locality.
const MICRO_BATCH: usize = 256;

/// Threshold above which tokenization fans out across Rayon threads.
const TOK_PAR_THRESHOLD: usize = 1024;

/// Standard US Census / OMB 5-class race & ethnicity taxonomy (`name2demo-v1`).
pub const RACE_LABELS: [&str; 5] = ["white", "black", "hispanic", "api", "other"];

/// Embedded `NameTransformer` ONNX model bytes.
static EMBEDDED_ONNX: &[u8] = include_bytes!("../assets/name2demo.onnx");

type RunnablePlan = std::sync::Arc<TypedRunnableModel>;

static GLOBAL_ENGINE: OnceLock<OnnxEngine> = OnceLock::new();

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
        let mut best = self.probs[0];
        for &p in &self.probs[1..] {
            if p > best {
                best = p;
            }
        }
        best
    }
}

/// Pure-Rust `tract-onnx` runtime holding 3 length-bucketed optimized plans (`L = 10, 16, 24`).
pub struct OnnxEngine {
    plans: [RunnablePlan; 3],
}

impl OnnxEngine {
    /// Compile all 3 concrete length-bucketed plans from raw ONNX bytes.
    pub fn from_onnx_bytes(onnx_bytes: &[u8]) -> TractResult<Self> {
        let p0 = compile_bucket_plan(onnx_bytes, LENGTH_BUCKETS[0])?;
        let p1 = compile_bucket_plan(onnx_bytes, LENGTH_BUCKETS[1])?;
        let p2 = compile_bucket_plan(onnx_bytes, LENGTH_BUCKETS[2])?;
        Ok(Self {
            plans: [p0, p1, p2],
        })
    }

    /// Execute a single `B = 1` forward pass for scalar lookups (zero Rayon overhead).
    pub fn infer_one(
        &self,
        tok: &UnigramTokenizer,
        first_norm: &str,
        last_norm: &str,
    ) -> (GenderPrediction, RacePrediction) {
        let mut scratch = Vec::with_capacity(12);
        let fields = tok.encode_fields_compact(first_norm, last_norm, &mut scratch);
        let b_idx = fields.bucket_idx as usize;
        let seq_len = LENGTH_BUCKETS[b_idx];

        let mut ids = [0i64; 24];
        let mut segs = [0i64; 24];
        let mut mask = [0.0f32; 24];
        UnigramTokenizer::pack_row(
            &fields,
            &mut ids[..seq_len],
            &mut segs[..seq_len],
            &mut mask[..seq_len],
        );

        let t_ids = Tensor::from_shape(&[1, seq_len], &ids[..seq_len])
            .expect("valid input_ids tensor");
        let t_segs = Tensor::from_shape(&[1, seq_len], &segs[..seq_len])
            .expect("valid segment_ids tensor");
        let t_mask = Tensor::from_shape(&[1, seq_len], &mask[..seq_len])
            .expect("valid attention_mask tensor");

        let outputs = self.plans[b_idx]
            .run(tvec!(t_ids.into(), t_segs.into(), t_mask.into()))
            .expect("tract-onnx forward pass failed");

        let g_view = outputs[0]
            .to_plain_array_view::<f32>()
            .expect("gender_probs f32 output");
        let r_view = outputs[1]
            .to_plain_array_view::<f32>()
            .expect("race_probs f32 output");
        let gs = g_view.as_slice().expect("contiguous gender_probs");
        let rs = r_view.as_slice().expect("contiguous race_probs");

        (
            GenderPrediction {
                prob_female: gs[0],
                prob_male: gs[1],
            },
            RacePrediction {
                probs: [rs[0], rs[1], rs[2], rs[3], rs[4]],
            },
        )
    }

    /// Execute a length-bucketed, Rayon-parallel batch returning both gender and race predictions.
    pub fn infer_encoded_batch(
        &self,
        encoded: &[EncodedFields],
    ) -> (Vec<GenderPrediction>, Vec<RacePrediction>) {
        let n = encoded.len();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }

        // Partition unique item indices into the 3 length buckets (`L = 10, 16, 24`).
        let mut buckets: [Vec<usize>; 3] = [
            Vec::with_capacity(n),
            Vec::with_capacity(n / 8),
            Vec::with_capacity(n / 32),
        ];
        for (i, item) in encoded.iter().enumerate() {
            buckets[item.bucket_idx as usize].push(i);
        }

        let mut gender_out = vec![GenderPrediction::default(); n];
        let mut race_out = vec![RacePrediction::default(); n];

        for (b_idx, indices) in buckets.iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let seq_len = LENGTH_BUCKETS[b_idx];
            let plan = &self.plans[b_idx];

            if indices.len() <= MICRO_BATCH {
                let chunk_res = run_micro_batch(plan, seq_len, encoded, indices);
                for (&orig_idx, (gp, rp)) in indices.iter().zip(chunk_res) {
                    gender_out[orig_idx] = gp;
                    race_out[orig_idx] = rp;
                }
            } else {
                // Parallelize across Rayon worker threads with lock-free `&plan`!
                let chunk_outputs: Vec<(&[usize], Vec<(GenderPrediction, RacePrediction)>)> =
                    indices
                        .par_chunks(MICRO_BATCH)
                        .map(|chunk_indices| {
                            let res = run_micro_batch(plan, seq_len, encoded, chunk_indices);
                            (chunk_indices, res)
                        })
                        .collect();

                for (chunk_indices, chunk_res) in chunk_outputs {
                    for (&orig_idx, (gp, rp)) in chunk_indices.iter().zip(chunk_res) {
                        gender_out[orig_idx] = gp;
                        race_out[orig_idx] = rp;
                    }
                }
            }
        }

        (gender_out, race_out)
    }
}

fn compile_bucket_plan(onnx_bytes: &[u8], seq_len: usize) -> TractResult<RunnablePlan> {
    let mut cursor = Cursor::new(onnx_bytes);
    let mut model = tract_onnx::onnx().model_for_read(&mut cursor)?;
    let b_sym = model.symbols.sym("batch");
    let shape: TVec<TDim> = tvec!(b_sym.to_dim(), (seq_len as i64).to_dim());
    model.set_input_fact(0, InferenceFact::dt_shape(i64::datum_type(), shape.clone()))?;
    model.set_input_fact(1, InferenceFact::dt_shape(i64::datum_type(), shape.clone()))?;
    model.set_input_fact(2, InferenceFact::dt_shape(f32::datum_type(), shape))?;
    model.into_optimized()?.into_runnable()
}

fn run_micro_batch(
    plan: &RunnablePlan,
    seq_len: usize,
    encoded: &[EncodedFields],
    chunk_indices: &[usize],
) -> Vec<(GenderPrediction, RacePrediction)> {
    let bs = chunk_indices.len();
    let total = bs * seq_len;
    let mut ids = vec![0i64; total];
    let mut segs = vec![0i64; total];
    let mut mask = vec![0.0f32; total];

    for (row, &orig_idx) in chunk_indices.iter().enumerate() {
        let off = row * seq_len;
        UnigramTokenizer::pack_row(
            &encoded[orig_idx],
            &mut ids[off..off + seq_len],
            &mut segs[off..off + seq_len],
            &mut mask[off..off + seq_len],
        );
    }

    let t_ids = Tensor::from_shape(&[bs, seq_len], &ids).expect("valid batch input_ids");
    let t_segs = Tensor::from_shape(&[bs, seq_len], &segs).expect("valid batch segment_ids");
    let t_mask = Tensor::from_shape(&[bs, seq_len], &mask).expect("valid batch attention_mask");

    let outputs = plan
        .run(tvec!(t_ids.into(), t_segs.into(), t_mask.into()))
        .expect("tract-onnx batch forward pass failed");

    let g_view = outputs[0]
        .to_plain_array_view::<f32>()
        .expect("gender_probs f32 output");
    let r_view = outputs[1]
        .to_plain_array_view::<f32>()
        .expect("race_probs f32 output");
    let gs = g_view.as_slice().expect("contiguous gender_probs");
    let rs = r_view.as_slice().expect("contiguous race_probs");

    let mut out = Vec::with_capacity(bs);
    for row in 0..bs {
        let go = row * 2;
        let ro = row * 5;
        out.push((
            GenderPrediction {
                prob_female: gs[go],
                prob_male: gs[go + 1],
            },
            RacePrediction {
                probs: [rs[ro], rs[ro + 1], rs[ro + 2], rs[ro + 3], rs[ro + 4]],
            },
        ));
    }
    out
}

/// Global singleton engine compiled once on first inference call.
#[inline]
pub fn global_engine() -> &'static OnnxEngine {
    GLOBAL_ENGINE.get_or_init(|| {
        OnnxEngine::from_onnx_bytes(EMBEDDED_ONNX)
            .expect("embedded assets/name2demo.onnx must compile cleanly in tract-onnx")
    })
}

/// Returns the active inference backend identifier.
pub const fn backend_name() -> &'static str {
    "tract-onnx 0.23.11 (name2demo-v1 NameTransformer, pure Rust, L=10/16/24)"
}

fn encode_single_first(unique: &[String]) -> Vec<EncodedFields> {
    let tok = global_tokenizer();
    if unique.len() >= TOK_PAR_THRESHOLD {
        unique
            .par_iter()
            .map_init(
                || Vec::with_capacity(12),
                |scratch, first| tok.encode_fields_compact(first.as_str(), "", scratch),
            )
            .collect()
    } else {
        let mut scratch = Vec::with_capacity(12);
        unique
            .iter()
            .map(|first| tok.encode_fields_compact(first.as_str(), "", &mut scratch))
            .collect()
    }
}

fn encode_single_last(unique: &[String]) -> Vec<EncodedFields> {
    let tok = global_tokenizer();
    if unique.len() >= TOK_PAR_THRESHOLD {
        unique
            .par_iter()
            .map_init(
                || Vec::with_capacity(12),
                |scratch, last| tok.encode_fields_compact("", last.as_str(), scratch),
            )
            .collect()
    } else {
        let mut scratch = Vec::with_capacity(12);
        unique
            .iter()
            .map(|last| tok.encode_fields_compact("", last.as_str(), &mut scratch))
            .collect()
    }
}

fn encode_pairs(unique: &[NamePairKey]) -> Vec<EncodedFields> {
    let tok = global_tokenizer();
    if unique.len() >= TOK_PAR_THRESHOLD {
        unique
            .par_iter()
            .map_init(
                || Vec::with_capacity(12),
                |scratch, pair| tok.encode_fields_compact(pair.first(), pair.last(), scratch),
            )
            .collect()
    } else {
        let mut scratch = Vec::with_capacity(12);
        unique
            .iter()
            .map(|pair| tok.encode_fields_compact(pair.first(), pair.last(), &mut scratch))
            .collect()
    }
}

/// Single-input joint gender + race prediction (1 forward pass).
#[inline]
pub fn predict_both_one(first: &str, last: &str) -> (GenderPrediction, RacePrediction) {
    global_engine().infer_one(global_tokenizer(), first, last)
}

/// Single-input gender prediction (`first`, optional `last`).
#[inline]
pub fn predict_gender_one(first: &str, last: Option<&str>) -> GenderPrediction {
    predict_both_one(first, last.unwrap_or("")).0
}

/// Single-input US race/ethnicity prediction (`first`, `last`).
#[inline]
pub fn predict_race_one(first: &str, last: &str) -> RacePrediction {
    predict_both_one(first, last).1
}

/// Batch gender inference over deduplicated single-column normalized first names.
pub fn predict_gender_single_batch(unique: &[String]) -> Vec<GenderPrediction> {
    let encoded = encode_single_first(unique);
    global_engine().infer_encoded_batch(&encoded).0
}

/// Batch gender inference over deduplicated `(first, last)` normalized pairs.
pub fn predict_gender_pair_batch(unique: &[NamePairKey]) -> Vec<GenderPrediction> {
    let encoded = encode_pairs(unique);
    global_engine().infer_encoded_batch(&encoded).0
}

/// Batch race inference over deduplicated single-column normalized surnames.
pub fn predict_race_single_batch(unique: &[String]) -> Vec<RacePrediction> {
    let encoded = encode_single_last(unique);
    global_engine().infer_encoded_batch(&encoded).1
}

/// Batch race inference over deduplicated `(first, last)` normalized pairs.
pub fn predict_race_pair_batch(unique: &[NamePairKey]) -> Vec<RacePrediction> {
    let encoded = encode_pairs(unique);
    global_engine().infer_encoded_batch(&encoded).1
}

/// Single-pass batch inference returning BOTH gender and US race predictions for `(first, last)` pairs.
pub fn predict_both_pair_batch(
    unique: &[NamePairKey],
) -> (Vec<GenderPrediction>, Vec<RacePrediction>) {
    let encoded = encode_pairs(unique);
    global_engine().infer_encoded_batch(&encoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::normalize_name;
    use serde::Deserialize;
    use std::path::Path;
    use std::time::Instant;

    #[derive(Deserialize)]
    struct ProbsPair {
        gender_probs: [f32; 2],
        race_probs: [f32; 5],
    }

    #[derive(Deserialize)]
    struct GoldenCase {
        tag: String,
        raw_first: Option<String>,
        raw_last: Option<String>,
        first_norm: String,
        last_norm: String,
        bucket_len: usize,
        input_ids: Vec<i64>,
        segment_ids: Vec<i64>,
        attention_mask: Vec<f32>,
        pytorch_fp32: ProbsPair,
        onnx_shipped: ProbsPair,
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
    fn test_golden_io_exact_onnx_and_pytorch_parity() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("training/golden_io.json");
        let golden: GoldenIo =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(golden.cases.len(), 17);

        let t0 = Instant::now();
        let engine = global_engine();
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok = global_tokenizer();

        let mut max_diff_onnx_g = 0.0f32;
        let mut max_diff_onnx_r = 0.0f32;
        let mut max_diff_pt_g = 0.0f32;
        let mut max_diff_pt_r = 0.0f32;

        // 1. Verify B=1 scalar path on every single case across L=10, 16, 24
        let mut pair_keys = Vec::with_capacity(golden.cases.len());
        for c in &golden.cases {
            let f = c.raw_first.as_deref().map(normalize_name).unwrap_or_default();
            let l = c.raw_last.as_deref().map(normalize_name).unwrap_or_default();
            assert_eq!(f, c.first_norm, "first_norm mismatch on {}", c.tag);
            assert_eq!(l, c.last_norm, "last_norm mismatch on {}", c.tag);

            let enc = tok.encode_pair(&f, &l, c.bucket_len);
            assert_eq!(enc.input_ids, c.input_ids, "input_ids mismatch on {}", c.tag);
            assert_eq!(enc.segment_ids, c.segment_ids, "segment_ids mismatch on {}", c.tag);
            assert_eq!(enc.attention_mask, c.attention_mask, "mask mismatch on {}", c.tag);

            let (gp, rp) = engine.infer_one(tok, &f, &l);
            let g_arr = [gp.prob_female, gp.prob_male];
            for k in 0..2 {
                max_diff_onnx_g = max_diff_onnx_g.max((g_arr[k] - c.onnx_shipped.gender_probs[k]).abs());
                max_diff_pt_g = max_diff_pt_g.max((g_arr[k] - c.pytorch_fp32.gender_probs[k]).abs());
            }
            for k in 0..5 {
                max_diff_onnx_r = max_diff_onnx_r.max((rp.probs[k] - c.onnx_shipped.race_probs[k]).abs());
                max_diff_pt_r = max_diff_pt_r.max((rp.probs[k] - c.pytorch_fp32.race_probs[k]).abs());
            }
            pair_keys.push(NamePairKey::from_parts(&f, &l));
        }

        // 2. Verify batched path produces identical outputs to B=1 scalar path
        let (batch_g, batch_r) = predict_both_pair_batch(&pair_keys);
        for (i, c) in golden.cases.iter().enumerate() {
            let g_arr = [batch_g[i].prob_female, batch_g[i].prob_male];
            for k in 0..2 {
                let d = (g_arr[k] - c.onnx_shipped.gender_probs[k]).abs();
                assert!(d < 1e-5, "batch gender diff {d} on {}", c.tag);
            }
            for k in 0..5 {
                let d = (batch_r[i].probs[k] - c.onnx_shipped.race_probs[k]).abs();
                assert!(d < 1e-5, "batch race diff {d} on {}", c.tag);
            }
        }

        eprintln!(
            "[golden_io 17/17] load={load_ms:.1}ms | vs_onnx_shipped(g={max_diff_onnx_g:.2e}, r={max_diff_onnx_r:.2e}) | vs_pytorch_fp32(g={max_diff_pt_g:.2e}, r={max_diff_pt_r:.2e})"
        );

        assert!(
            max_diff_onnx_g < 1e-5 && max_diff_onnx_r < 1e-5,
            "Rust tract-onnx vs shipped ONNX diff too large: g={max_diff_onnx_g}, r={max_diff_onnx_r}"
        );
        assert!(
            max_diff_pt_g < 5e-4 && max_diff_pt_r < 5e-4,
            "Rust tract-onnx vs PyTorch FP32 diff too large: g={max_diff_pt_g}, r={max_diff_pt_r}"
        );
    }
}
