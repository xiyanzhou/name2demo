//! Exact deterministic Unigram Subword Tokenizer (`name2demo-v1`) using float64 Viterbi DP.
//!
//! Matches `training/tokenizer.py` bit-for-bit across normalization, subword segmentation,
//! tie-breaking (`tie_break_eps = 1e-12`, smaller `token_id` wins), truncation, segment IDs,
//! and length bucketing (`L = 10, 16, 24`).

use std::sync::OnceLock;

use ahash::AHashMap;
use serde::Deserialize;

/// Special token IDs (identical to `training/tokenizer.py`).
pub const PAD_ID: i64 = 0;
pub const CLS_ID: i64 = 1;
pub const SEP_ID: i64 = 2;
pub const EOS_ID: i64 = 3;
pub const MASK_ID: i64 = 4;
pub const UNK_ID: i64 = 5;
pub const NUM_SPECIAL_TOKENS: usize = 6;

/// Segment IDs (`0=special, 1=first, 2=last, 3=pad`).
pub const SEG_SPECIAL: i64 = 0;
pub const SEG_FIRST: i64 = 1;
pub const SEG_LAST: i64 = 2;
pub const SEG_PAD: i64 = 3;

/// Sequence & truncation limits.
pub const MAX_FIRST_TOKENS: usize = 10;
pub const MAX_LAST_TOKENS: usize = 11;
pub const MAX_SEQ_LEN: usize = 24;

/// Concrete length buckets compiled as separate optimized `tract-onnx` plans.
pub const LENGTH_BUCKETS: [usize; 3] = [10, 16, 24];

/// Embedded `tokenizer.json` bundled directly into the compiled binary/wheel.
static EMBEDDED_TOKENIZER_JSON: &[u8] = include_bytes!("../assets/tokenizer.json");

static GLOBAL_TOKENIZER: OnceLock<UnigramTokenizer> = OnceLock::new();

#[derive(Debug, Deserialize)]
struct TokenizerFile {
    vocab_size: usize,
    max_piece_len: usize,
    tie_break_eps: f64,
    unk_score: f64,
    pieces: Vec<(String, f64)>,
}

/// Encoded `(input_ids, segment_ids, attention_mask)` sequence for one `(first, last)` pair.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedPair {
    pub input_ids: Vec<i64>,
    pub segment_ids: Vec<i64>,
    pub attention_mask: Vec<f32>,
}

/// Compact encoded subword token lists for one `(first, last)` pair before bucket packing.
#[derive(Debug, Clone)]
pub struct EncodedFields {
    pub first_ids: [i64; MAX_FIRST_TOKENS],
    pub first_len: u8,
    pub last_ids: [i64; MAX_LAST_TOKENS],
    pub last_len: u8,
    pub bucket_idx: u8,
}

/// Deterministic Unigram Subword LM tokenizer with zero-OOV base ASCII coverage.
pub struct UnigramTokenizer {
    lookup: AHashMap<String, (i64, f64)>,
    vocab_size: i64,
    max_piece_len: usize,
    tie_break_eps: f64,
    unk_score: f64,
}

impl UnigramTokenizer {
    /// Parse a `tokenizer.json` payload (embedded or loaded from disk in tests).
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        let raw: TokenizerFile = serde_json::from_slice(bytes)?;
        let mut lookup = AHashMap::with_capacity(raw.pieces.len());
        for (tid, (piece, score)) in raw.pieces.into_iter().enumerate().skip(NUM_SPECIAL_TOKENS) {
            lookup.insert(piece, (tid as i64, score));
        }
        Ok(Self {
            lookup,
            vocab_size: raw.vocab_size as i64,
            max_piece_len: raw.max_piece_len,
            tie_break_eps: raw.tie_break_eps,
            unk_score: raw.unk_score,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size as usize
    }

    /// Exact deterministic float64 Viterbi DP tokenization of a single normalized field.
    ///
    /// Mirrors `training/tokenizer.py::UnigramTokenizer.encode_field` bit-for-bit:
    /// update `dp[j]` when `cand > cur + eps` OR (`(cand - cur).abs() <= eps` and `tid < back_id[j]`).
    pub fn encode_field(&self, norm_field: &str) -> Vec<i64> {
        let mut out = Vec::with_capacity(12);
        self.encode_field_into(norm_field, &mut out);
        out
    }

    /// Viterbi DP writing into a reusable `Vec<i64>` (uses stack buffers for names <= 63 bytes).
    pub fn encode_field_into(&self, norm_field: &str, out: &mut Vec<i64>) {
        out.clear();
        if norm_field.is_empty() {
            return;
        }

        // Fast stack-allocated ASCII path (100% of normalized names).
        if norm_field.is_ascii() && norm_field.len() <= 63 {
            let n = norm_field.len();
            let mut dp = [f64::NEG_INFINITY; 64];
            let mut back_prev = [0usize; 64];
            let mut back_id = [self.vocab_size; 64];
            dp[0] = 0.0;

            let max_len = self.max_piece_len;
            let eps = self.tie_break_eps;
            let unk_s = self.unk_score;

            for i in 0..n {
                let base = dp[i];
                if base == f64::NEG_INFINITY {
                    continue;
                }
                let lim = max_len.min(n - i);
                for plen in 1..=lim {
                    let sub = &norm_field[i..i + plen];
                    let (tid, score) = match self.lookup.get(sub) {
                        Some(&entry) => entry,
                        None if plen == 1 => (UNK_ID, unk_s),
                        None => continue,
                    };
                    let j = i + plen;
                    let cand = base + score;
                    let cur = dp[j];
                    if cand > cur + eps || ((cand - cur).abs() <= eps && tid < back_id[j]) {
                        dp[j] = cand;
                        back_prev[j] = i;
                        back_id[j] = tid;
                    }
                }
            }

            let mut pos = n;
            while pos > 0 {
                out.push(back_id[pos]);
                pos = back_prev[pos];
            }
            out.reverse();
            return;
        }

        // General path for arbitrarily long or non-ASCII strings (char-indexed).
        let char_offsets: Vec<usize> = norm_field
            .char_indices()
            .map(|(idx, _)| idx)
            .chain(std::iter::once(norm_field.len()))
            .collect();
        let n = char_offsets.len() - 1;
        let mut dp = vec![f64::NEG_INFINITY; n + 1];
        let mut back_prev = vec![0usize; n + 1];
        let mut back_id = vec![self.vocab_size; n + 1];
        dp[0] = 0.0;

        let max_len = self.max_piece_len;
        let eps = self.tie_break_eps;
        let unk_s = self.unk_score;

        for i in 0..n {
            let base = dp[i];
            if base == f64::NEG_INFINITY {
                continue;
            }
            let lim = max_len.min(n - i);
            for plen in 1..=lim {
                let sub = &norm_field[char_offsets[i]..char_offsets[i + plen]];
                let (tid, score) = match self.lookup.get(sub) {
                    Some(&entry) => entry,
                    None if plen == 1 => (UNK_ID, unk_s),
                    None => continue,
                };
                let j = i + plen;
                let cand = base + score;
                let cur = dp[j];
                if cand > cur + eps || ((cand - cur).abs() <= eps && tid < back_id[j]) {
                    dp[j] = cand;
                    back_prev[j] = i;
                    back_id[j] = tid;
                }
            }
        }

        let mut pos = n;
        while pos > 0 {
            out.push(back_id[pos]);
            pos = back_prev[pos];
        }
        out.reverse();
    }

    /// Choose the smallest length bucket index (`0 -> L=10`, `1 -> L=16`, `2 -> L=24`).
    #[inline]
    pub fn select_bucket_idx(first_ids_len: usize, last_ids_len: usize) -> usize {
        let f_n = first_ids_len.clamp(1, MAX_FIRST_TOKENS);
        let l_n = last_ids_len.clamp(1, MAX_LAST_TOKENS);
        let needed = 3 + f_n + l_n;
        for (idx, &b) in LENGTH_BUCKETS.iter().enumerate() {
            if needed <= b {
                return idx;
            }
        }
        LENGTH_BUCKETS.len() - 1
    }

    /// Encode normalized `(first_norm, last_norm)` into a compact stack-allocated `EncodedFields`
    /// with its target length bucket index.
    #[inline]
    pub fn encode_fields_compact(
        &self,
        first_norm: &str,
        last_norm: &str,
        scratch: &mut Vec<i64>,
    ) -> EncodedFields {
        let mut first_ids = [MASK_ID; MAX_FIRST_TOKENS];
        let first_len = if first_norm.is_empty() {
            1usize
        } else {
            self.encode_field_into(first_norm, scratch);
            let k = scratch.len().min(MAX_FIRST_TOKENS);
            first_ids[..k].copy_from_slice(&scratch[..k]);
            k
        };

        let mut last_ids = [MASK_ID; MAX_LAST_TOKENS];
        let last_len = if last_norm.is_empty() {
            1usize
        } else {
            self.encode_field_into(last_norm, scratch);
            let k = scratch.len().min(MAX_LAST_TOKENS);
            last_ids[..k].copy_from_slice(&scratch[..k]);
            k
        };

        let bucket_idx = Self::select_bucket_idx(first_len, last_len) as u8;
        EncodedFields {
            first_ids,
            first_len: first_len as u8,
            last_ids,
            last_len: last_len as u8,
            bucket_idx,
        }
    }

    /// Pack an `EncodedFields` directly into preallocated row slices of length `seq_len`.
    #[inline]
    pub fn pack_row(
        fields: &EncodedFields,
        ids_row: &mut [i64],
        segs_row: &mut [i64],
        mask_row: &mut [f32],
    ) {
        let seq_len = ids_row.len();
        debug_assert_eq!(segs_row.len(), seq_len);
        debug_assert_eq!(mask_row.len(), seq_len);

        // Fill with PAD defaults first
        ids_row.fill(PAD_ID);
        segs_row.fill(SEG_PAD);
        mask_row.fill(0.0);

        let f_len = fields.first_len as usize;
        let l_len = fields.last_len as usize;

        // Build `[CLS] f_ids [SEP] l_ids [EOS]`
        let mut pos = 0usize;
        if pos < seq_len {
            ids_row[pos] = CLS_ID;
            segs_row[pos] = SEG_SPECIAL;
            mask_row[pos] = 1.0;
            pos += 1;
        }
        for &tid in &fields.first_ids[..f_len] {
            if pos >= seq_len {
                break;
            }
            ids_row[pos] = tid;
            segs_row[pos] = SEG_FIRST;
            mask_row[pos] = 1.0;
            pos += 1;
        }
        if pos < seq_len {
            ids_row[pos] = SEP_ID;
            segs_row[pos] = SEG_SPECIAL;
            mask_row[pos] = 1.0;
            pos += 1;
        }
        for &tid in &fields.last_ids[..l_len] {
            if pos >= seq_len {
                break;
            }
            ids_row[pos] = tid;
            segs_row[pos] = SEG_LAST;
            mask_row[pos] = 1.0;
            pos += 1;
        }
        if pos < seq_len {
            ids_row[pos] = EOS_ID;
            segs_row[pos] = SEG_SPECIAL;
            mask_row[pos] = 1.0;
        } else if seq_len > 0 {
            // Mirror Python truncation guard: always end with [EOS]
            ids_row[seq_len - 1] = EOS_ID;
            segs_row[seq_len - 1] = SEG_SPECIAL;
            mask_row[seq_len - 1] = 1.0;
        }
    }

    /// Convenience helper returning owned `(input_ids, segment_ids, attention_mask)` at `seq_len`.
    pub fn encode_pair(&self, first_norm: &str, last_norm: &str, seq_len: usize) -> EncodedPair {
        let mut scratch = Vec::with_capacity(12);
        let fields = self.encode_fields_compact(first_norm, last_norm, &mut scratch);
        let mut input_ids = vec![PAD_ID; seq_len];
        let mut segment_ids = vec![SEG_PAD; seq_len];
        let mut attention_mask = vec![0.0f32; seq_len];
        Self::pack_row(&fields, &mut input_ids, &mut segment_ids, &mut attention_mask);
        EncodedPair {
            input_ids,
            segment_ids,
            attention_mask,
        }
    }
}

/// Global singleton tokenizer loaded once from embedded `assets/tokenizer.json`.
#[inline]
pub fn global_tokenizer() -> &'static UnigramTokenizer {
    GLOBAL_TOKENIZER.get_or_init(|| {
        UnigramTokenizer::from_json_bytes(EMBEDDED_TOKENIZER_JSON)
            .expect("embedded assets/tokenizer.json must be valid UnigramTokenizer JSON")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::{normalize_name, split_full_name};
    use std::path::Path;

    #[derive(Deserialize)]
    struct GoldenEncoded {
        input_ids: Vec<i64>,
        segment_ids: Vec<i64>,
        attention_mask: Vec<f32>,
    }

    #[derive(Deserialize)]
    struct NormCase {
        raw: String,
        normalized: String,
    }

    #[derive(Deserialize)]
    struct FullNameCase {
        raw_full_name: String,
        first_norm: String,
        last_norm: String,
        is_empty: bool,
        bucket_len: usize,
        first_subword_ids: Option<Vec<i64>>,
        last_subword_ids: Option<Vec<i64>>,
        bucket_encoded: Option<GoldenEncoded>,
    }

    #[derive(Deserialize)]
    struct PairCase {
        tag: String,
        raw_first: Option<String>,
        raw_last: Option<String>,
        first_norm: String,
        last_norm: String,
        is_empty: bool,
        bucket_len: usize,
        first_subword_ids: Option<Vec<i64>>,
        last_subword_ids: Option<Vec<i64>>,
        bucket_encoded: Option<GoldenEncoded>,
        seq24_encoded: Option<GoldenEncoded>,
    }

    #[derive(Deserialize)]
    struct TokenizerGolden {
        normalization_cases: Vec<NormCase>,
        full_name_cases: Vec<FullNameCase>,
        pair_cases: Vec<PairCase>,
    }

    #[test]
    fn test_golden_105_bit_for_bit_parity() {
        let golden_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("training/tokenizer_golden.json");
        let text = std::fs::read_to_string(&golden_path)
            .expect("training/tokenizer_golden.json should exist");
        let golden: TokenizerGolden = serde_json::from_str(&text).unwrap();
        let tok = global_tokenizer();

        assert_eq!(
            tok.vocab_size(),
            4096,
            "expected production vocab_size == 4096, got {}",
            tok.vocab_size()
        );

        // 1. All 47 normalization cases
        for c in &golden.normalization_cases {
            assert_eq!(
                normalize_name(&c.raw),
                c.normalized,
                "normalization mismatch for raw={:?}",
                c.raw
            );
        }

        // 2. All 18 full-name splitting + bucket encoding cases
        for c in &golden.full_name_cases {
            let (f, l) = split_full_name(&c.raw_full_name);
            assert_eq!(f, c.first_norm, "split first mismatch for {:?}", c.raw_full_name);
            assert_eq!(l, c.last_norm, "split last mismatch for {:?}", c.raw_full_name);
            assert_eq!(f.is_empty() && l.is_empty(), c.is_empty);
            if c.is_empty {
                assert_eq!(c.bucket_len, 0);
                continue;
            }

            let f_ids = if f.is_empty() {
                vec![MASK_ID]
            } else {
                let mut v = tok.encode_field(&f);
                v.truncate(MAX_FIRST_TOKENS);
                v
            };
            let l_ids = if l.is_empty() {
                vec![MASK_ID]
            } else {
                let mut v = tok.encode_field(&l);
                v.truncate(MAX_LAST_TOKENS);
                v
            };
            assert_eq!(
                f_ids,
                *c.first_subword_ids.as_ref().unwrap(),
                "first subwords mismatch for {:?}",
                c.raw_full_name
            );
            assert_eq!(
                l_ids,
                *c.last_subword_ids.as_ref().unwrap(),
                "last subwords mismatch for {:?}",
                c.raw_full_name
            );

            let b_idx = UnigramTokenizer::select_bucket_idx(f_ids.len(), l_ids.len());
            assert_eq!(LENGTH_BUCKETS[b_idx], c.bucket_len, "bucket_len mismatch for {:?}", c.raw_full_name);

            let enc = tok.encode_pair(&f, &l, c.bucket_len);
            let expected_enc = c.bucket_encoded.as_ref().unwrap();
            assert_eq!(enc.input_ids, expected_enc.input_ids);
            assert_eq!(enc.segment_ids, expected_enc.segment_ids);
            assert_eq!(enc.attention_mask, expected_enc.attention_mask);
        }

        // 3. All 40 pair encoding cases (both bucket-length and seq24)
        for c in &golden.pair_cases {
            let f = c.raw_first.as_deref().map(normalize_name).unwrap_or_default();
            let l = c.raw_last.as_deref().map(normalize_name).unwrap_or_default();
            assert_eq!(f, c.first_norm, "pair first_norm mismatch on tag={}", c.tag);
            assert_eq!(l, c.last_norm, "pair last_norm mismatch on tag={}", c.tag);
            assert_eq!(f.is_empty() && l.is_empty(), c.is_empty);
            if c.is_empty {
                assert_eq!(c.bucket_len, 0);
                continue;
            }

            let f_ids = if f.is_empty() {
                vec![MASK_ID]
            } else {
                let mut v = tok.encode_field(&f);
                v.truncate(MAX_FIRST_TOKENS);
                v
            };
            let l_ids = if l.is_empty() {
                vec![MASK_ID]
            } else {
                let mut v = tok.encode_field(&l);
                v.truncate(MAX_LAST_TOKENS);
                v
            };
            assert_eq!(
                f_ids,
                *c.first_subword_ids.as_ref().unwrap(),
                "pair first_ids mismatch on tag={}",
                c.tag
            );
            assert_eq!(
                l_ids,
                *c.last_subword_ids.as_ref().unwrap(),
                "pair last_ids mismatch on tag={}",
                c.tag
            );

            let b_idx = UnigramTokenizer::select_bucket_idx(f_ids.len(), l_ids.len());
            assert_eq!(LENGTH_BUCKETS[b_idx], c.bucket_len, "pair bucket_len mismatch on tag={}", c.tag);

            let enc_b = tok.encode_pair(&f, &l, c.bucket_len);
            let exp_b = c.bucket_encoded.as_ref().unwrap();
            assert_eq!(enc_b.input_ids, exp_b.input_ids, "bucket input_ids tag={}", c.tag);
            assert_eq!(enc_b.segment_ids, exp_b.segment_ids, "bucket seg_ids tag={}", c.tag);
            assert_eq!(enc_b.attention_mask, exp_b.attention_mask, "bucket mask tag={}", c.tag);

            let enc_24 = tok.encode_pair(&f, &l, MAX_SEQ_LEN);
            let exp_24 = c.seq24_encoded.as_ref().unwrap();
            assert_eq!(enc_24.input_ids, exp_24.input_ids, "seq24 input_ids tag={}", c.tag);
            assert_eq!(enc_24.segment_ids, exp_24.segment_ids, "seq24 seg_ids tag={}", c.tag);
            assert_eq!(enc_24.attention_mask, exp_24.attention_mask, "seq24 mask tag={}", c.tag);
        }

        let total = golden.normalization_cases.len()
            + golden.full_name_cases.len()
            + golden.pair_cases.len();
        assert_eq!(total, 105);
    }
}
