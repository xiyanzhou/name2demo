//! High-throughput unique-key deduplication and Arrow/Polars scatter helpers.
//!
//! Real-world demographic tables have massive name repetition (e.g., 1M rows often
//! collapse to 5k–80k unique normalized names). Deduplicating with `ahash::AHashMap`
//! and zero-allocation scratch buffers guarantees that neural inference runs strictly
//! once per unique normalized input, then scatters results straight back into Arrow buffers.

use ahash::AHashMap;
use polars::prelude::*;

use crate::normalize::{NormalizerScratch, split_full_name_into};

/// Sentinel index indicating a null or empty-after-normalization row.
pub const INVALID_KEY: u32 = u32::MAX;

/// ASCII Unit Separator (never emitted by `normalize`) separating `first` and `last`.
const PAIR_SEP: char = '\x1f';

/// Compact single-allocation representation of a normalized `(first, last)` pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamePairKey {
    combined: String,
    sep_idx: usize,
}

impl NamePairKey {
    #[inline]
    pub fn from_parts(first: &str, last: &str) -> Self {
        let mut combined = String::with_capacity(first.len() + 1 + last.len());
        combined.push_str(first);
        let sep_idx = combined.len();
        combined.push(PAIR_SEP);
        combined.push_str(last);
        Self { combined, sep_idx }
    }

    #[inline]
    pub fn first(&self) -> &str {
        &self.combined[..self.sep_idx]
    }

    #[inline]
    pub fn last(&self) -> &str {
        &self.combined[self.sep_idx + 1..]
    }
}

/// Deduplicated single-column normalized inputs with per-row index map.
pub struct DedupSingle {
    pub unique: Vec<String>,
    pub row_indices: Vec<u32>,
    pub has_nulls: bool,
}

impl DedupSingle {
    /// Normalize and deduplicate a Polars `StringChunked` column directly over Arrow chunks.
    pub fn from_string_chunked(ca: &StringChunked) -> Self {
        let n = ca.len();
        let mut scratch = NormalizerScratch::new();
        let mut norm_buf = String::with_capacity(64);
        let est_unique = (n / 8).clamp(16, 65_536);
        let mut map: AHashMap<String, u32> = AHashMap::with_capacity(est_unique);
        let mut unique: Vec<String> = Vec::with_capacity(est_unique);
        let mut row_indices: Vec<u32> = Vec::with_capacity(n);
        let mut has_nulls = false;

        for arr in ca.downcast_iter() {
            for opt_val in arr.iter() {
                match opt_val {
                    Some(raw) => {
                        scratch.normalize_into(raw, &mut norm_buf);
                        if norm_buf.is_empty() {
                            row_indices.push(INVALID_KEY);
                            has_nulls = true;
                        } else if let Some(&idx) = map.get(norm_buf.as_str()) {
                            row_indices.push(idx);
                        } else {
                            let idx = unique.len() as u32;
                            let owned = norm_buf.clone();
                            map.insert(owned.clone(), idx);
                            unique.push(owned);
                            row_indices.push(idx);
                        }
                    }
                    None => {
                        row_indices.push(INVALID_KEY);
                        has_nulls = true;
                    }
                }
            }
        }

        Self {
            unique,
            row_indices,
            has_nulls,
        }
    }

    /// Normalize and deduplicate any iterator of `Option<&str>` (used by Pandas/Python batch API).
    pub fn from_opt_str_iter<'a, I>(iter: I, len_hint: usize) -> Self
    where
        I: IntoIterator<Item = Option<&'a str>>,
    {
        let mut scratch = NormalizerScratch::new();
        let mut norm_buf = String::with_capacity(64);
        let est_unique = (len_hint / 8).clamp(16, 65_536);
        let mut map: AHashMap<String, u32> = AHashMap::with_capacity(est_unique);
        let mut unique: Vec<String> = Vec::with_capacity(est_unique);
        let mut row_indices: Vec<u32> = Vec::with_capacity(len_hint);
        let mut has_nulls = false;

        for opt_val in iter {
            match opt_val {
                Some(raw) => {
                    scratch.normalize_into(raw, &mut norm_buf);
                    if norm_buf.is_empty() {
                        row_indices.push(INVALID_KEY);
                        has_nulls = true;
                    } else if let Some(&idx) = map.get(norm_buf.as_str()) {
                        row_indices.push(idx);
                    } else {
                        let idx = unique.len() as u32;
                        let owned = norm_buf.clone();
                        map.insert(owned.clone(), idx);
                        unique.push(owned);
                        row_indices.push(idx);
                    }
                }
                None => {
                    row_indices.push(INVALID_KEY);
                    has_nulls = true;
                }
            }
        }

        Self {
            unique,
            row_indices,
            has_nulls,
        }
    }
}

/// Deduplicated `(first, last)` normalized pairs with per-row index map.
pub struct DedupPair {
    pub unique: Vec<NamePairKey>,
    pub row_indices: Vec<u32>,
    pub has_nulls: bool,
}

impl DedupPair {
    /// Normalize and deduplicate a pair of Polars `StringChunked` columns (supporting scalar broadcast).
    pub fn from_string_chunked_pair(
        first: &StringChunked,
        last: &StringChunked,
    ) -> PolarsResult<Self> {
        let len_f = first.len();
        let len_l = last.len();
        let n = if len_f == len_l {
            len_f
        } else if len_f == 1 {
            len_l
        } else if len_l == 1 {
            len_f
        } else {
            polars_bail!(
                ShapeMismatch: "first and last columns have incompatible lengths: {} vs {}",
                len_f,
                len_l
            );
        };

        let mut scratch = NormalizerScratch::new();
        let mut first_buf = String::with_capacity(32);
        let mut last_buf = String::with_capacity(32);
        let mut key_buf = String::with_capacity(64);

        let est_unique = (n / 8).clamp(16, 65_536);
        let mut map: AHashMap<String, u32> = AHashMap::with_capacity(est_unique);
        let mut unique: Vec<NamePairKey> = Vec::with_capacity(est_unique);
        let mut row_indices: Vec<u32> = Vec::with_capacity(n);
        let mut has_nulls = false;

        if len_f == len_l {
            for (opt_f, opt_l) in first.iter().zip(last.iter()) {
                push_pair(
                    opt_f,
                    opt_l,
                    &mut scratch,
                    &mut first_buf,
                    &mut last_buf,
                    &mut key_buf,
                    &mut map,
                    &mut unique,
                    &mut row_indices,
                    &mut has_nulls,
                );
            }
        } else if len_f == 1 {
            let scalar_f = first.get(0);
            for opt_l in last.iter() {
                push_pair(
                    scalar_f,
                    opt_l,
                    &mut scratch,
                    &mut first_buf,
                    &mut last_buf,
                    &mut key_buf,
                    &mut map,
                    &mut unique,
                    &mut row_indices,
                    &mut has_nulls,
                );
            }
        } else {
            let scalar_l = last.get(0);
            for opt_f in first.iter() {
                push_pair(
                    opt_f,
                    scalar_l,
                    &mut scratch,
                    &mut first_buf,
                    &mut last_buf,
                    &mut key_buf,
                    &mut map,
                    &mut unique,
                    &mut row_indices,
                    &mut has_nulls,
                );
            }
        }

        Ok(Self {
            unique,
            row_indices,
            has_nulls,
        })
    }

    /// Split a single Polars `full_name` column into `(first, last)` and deduplicate pairs.
    pub fn from_full_name_chunked(ca: &StringChunked) -> Self {
        let n = ca.len();
        let mut scratch = NormalizerScratch::new();
        let mut first_buf = String::with_capacity(32);
        let mut last_buf = String::with_capacity(32);
        let mut key_buf = String::with_capacity(64);

        let est_unique = (n / 8).clamp(16, 65_536);
        let mut map: AHashMap<String, u32> = AHashMap::with_capacity(est_unique);
        let mut unique: Vec<NamePairKey> = Vec::with_capacity(est_unique);
        let mut row_indices: Vec<u32> = Vec::with_capacity(n);
        let mut has_nulls = false;

        for arr in ca.downcast_iter() {
            for opt_val in arr.iter() {
                match opt_val {
                    Some(raw) => {
                        split_full_name_into(&mut scratch, raw, &mut first_buf, &mut last_buf);
                        intern_pair(
                            &first_buf,
                            &last_buf,
                            &mut key_buf,
                            &mut map,
                            &mut unique,
                            &mut row_indices,
                            &mut has_nulls,
                        );
                    }
                    None => {
                        row_indices.push(INVALID_KEY);
                        has_nulls = true;
                    }
                }
            }
        }

        Self {
            unique,
            row_indices,
            has_nulls,
        }
    }

    /// Normalize and deduplicate an iterator of `(Option<&str>, Option<&str>)` pairs.
    pub fn from_opt_pair_iter<'a, I>(iter: I, len_hint: usize) -> Self
    where
        I: IntoIterator<Item = (Option<&'a str>, Option<&'a str>)>,
    {
        let mut scratch = NormalizerScratch::new();
        let mut first_buf = String::with_capacity(32);
        let mut last_buf = String::with_capacity(32);
        let mut key_buf = String::with_capacity(64);

        let est_unique = (len_hint / 8).clamp(16, 65_536);
        let mut map: AHashMap<String, u32> = AHashMap::with_capacity(est_unique);
        let mut unique: Vec<NamePairKey> = Vec::with_capacity(est_unique);
        let mut row_indices: Vec<u32> = Vec::with_capacity(len_hint);
        let mut has_nulls = false;

        for (opt_f, opt_l) in iter {
            push_pair(
                opt_f,
                opt_l,
                &mut scratch,
                &mut first_buf,
                &mut last_buf,
                &mut key_buf,
                &mut map,
                &mut unique,
                &mut row_indices,
                &mut has_nulls,
            );
        }

        Self {
            unique,
            row_indices,
            has_nulls,
        }
    }

    /// Split and deduplicate an iterator of `Option<&str>` full names.
    pub fn from_full_name_iter<'a, I>(iter: I, len_hint: usize) -> Self
    where
        I: IntoIterator<Item = Option<&'a str>>,
    {
        let mut scratch = NormalizerScratch::new();
        let mut first_buf = String::with_capacity(32);
        let mut last_buf = String::with_capacity(32);
        let mut key_buf = String::with_capacity(64);

        let est_unique = (len_hint / 8).clamp(16, 65_536);
        let mut map: AHashMap<String, u32> = AHashMap::with_capacity(est_unique);
        let mut unique: Vec<NamePairKey> = Vec::with_capacity(est_unique);
        let mut row_indices: Vec<u32> = Vec::with_capacity(len_hint);
        let mut has_nulls = false;

        for opt_val in iter {
            match opt_val {
                Some(raw) => {
                    split_full_name_into(&mut scratch, raw, &mut first_buf, &mut last_buf);
                    intern_pair(
                        &first_buf,
                        &last_buf,
                        &mut key_buf,
                        &mut map,
                        &mut unique,
                        &mut row_indices,
                        &mut has_nulls,
                    );
                }
                None => {
                    row_indices.push(INVALID_KEY);
                    has_nulls = true;
                }
            }
        }

        Self {
            unique,
            row_indices,
            has_nulls,
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn push_pair(
    opt_f: Option<&str>,
    opt_l: Option<&str>,
    scratch: &mut NormalizerScratch,
    first_buf: &mut String,
    last_buf: &mut String,
    key_buf: &mut String,
    map: &mut AHashMap<String, u32>,
    unique: &mut Vec<NamePairKey>,
    row_indices: &mut Vec<u32>,
    has_nulls: &mut bool,
) {
    scratch.normalize_pair_into(opt_f, opt_l, first_buf, last_buf);
    intern_pair(
        first_buf,
        last_buf,
        key_buf,
        map,
        unique,
        row_indices,
        has_nulls,
    );
}

#[inline]
fn intern_pair(
    first_norm: &str,
    last_norm: &str,
    key_buf: &mut String,
    map: &mut AHashMap<String, u32>,
    unique: &mut Vec<NamePairKey>,
    row_indices: &mut Vec<u32>,
    has_nulls: &mut bool,
) {
    if first_norm.is_empty() && last_norm.is_empty() {
        row_indices.push(INVALID_KEY);
        *has_nulls = true;
        return;
    }
    key_buf.clear();
    key_buf.push_str(first_norm);
    let sep_idx = key_buf.len();
    key_buf.push(PAIR_SEP);
    key_buf.push_str(last_norm);

    if let Some(&idx) = map.get(key_buf.as_str()) {
        row_indices.push(idx);
    } else {
        let idx = unique.len() as u32;
        let combined = key_buf.clone();
        map.insert(combined.clone(), idx);
        unique.push(NamePairKey { combined, sep_idx });
        row_indices.push(idx);
    }
}

/// Scatter `f32` predictions back into a Polars `Float32` `Series`, avoiding validity
/// bitmap overhead completely when `has_nulls == false`.
#[inline]
pub fn scatter_f32(
    name: PlSmallStr,
    row_indices: &[u32],
    has_nulls: bool,
    get_val: impl Fn(usize) -> f32,
) -> Series {
    if !has_nulls {
        let mut out = Vec::with_capacity(row_indices.len());
        for &idx in row_indices {
            out.push(get_val(idx as usize));
        }
        Float32Chunked::from_vec(name, out).into_series()
    } else {
        let ca: Float32Chunked = row_indices
            .iter()
            .map(|&idx| {
                if idx == INVALID_KEY {
                    None
                } else {
                    Some(get_val(idx as usize))
                }
            })
            .collect();
        ca.with_name(name).into_series()
    }
}

/// Scatter `&'static str` labels back into a Polars `String` `Series`.
/// Because all demographic labels are <= 12 bytes, Arrow `Utf8View` inlines them
/// directly without extra heap buffer allocations.
#[inline]
pub fn scatter_static_str(
    name: PlSmallStr,
    row_indices: &[u32],
    has_nulls: bool,
    get_val: impl Fn(usize) -> &'static str,
) -> Series {
    if !has_nulls {
        let mut builder = StringChunkedBuilder::new(name, row_indices.len());
        for &idx in row_indices {
            builder.append_value(get_val(idx as usize));
        }
        builder.finish().into_series()
    } else {
        let mut builder = StringChunkedBuilder::new(name, row_indices.len());
        for &idx in row_indices {
            if idx == INVALID_KEY {
                builder.append_null();
            } else {
                builder.append_value(get_val(idx as usize));
            }
        }
        builder.finish().into_series()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dedup_single_collapses_variants_and_tracks_nulls() {
        let ca = StringChunked::new(
            PlSmallStr::from_static("first"),
            &[
                Some("Dr. José"),
                Some("jose"),
                Some("JOSÉ"),
                None,
                Some("   "),
                Some("Maria"),
            ],
        );
        let d = DedupSingle::from_string_chunked(&ca);
        assert_eq!(d.unique, vec!["jose", "maria"]);
        assert_eq!(d.row_indices, vec![0, 0, 0, INVALID_KEY, INVALID_KEY, 1]);
        assert!(d.has_nulls);
    }

    #[test]
    fn test_dedup_pair_and_broadcast() {
        let first = StringChunked::new(
            PlSmallStr::from_static("first"),
            &[Some("José"), Some("Dr. Jose"), None],
        );
        let last = StringChunked::new(PlSmallStr::from_static("last"), &[Some("Nuñez")]);
        let d = DedupPair::from_string_chunked_pair(&first, &last).unwrap();
        assert_eq!(d.unique.len(), 2);
        assert_eq!(d.unique[0].first(), "jose");
        assert_eq!(d.unique[0].last(), "nunez");
        assert_eq!(d.unique[1].first(), "");
        assert_eq!(d.unique[1].last(), "nunez");
        assert_eq!(d.row_indices, vec![0, 0, 1]);
        assert!(!d.has_nulls);
    }

    #[test]
    fn test_dedup_full_name_splitting() {
        let ca = StringChunked::new(
            PlSmallStr::from_static("full"),
            &[
                Some("Smith, John A."),
                Some("Dr. John Smith Jr."),
                Some("   "),
            ],
        );
        let d = DedupPair::from_full_name_chunked(&ca);
        assert_eq!(d.unique.len(), 1);
        assert_eq!(d.unique[0].first(), "john");
        assert_eq!(d.unique[0].last(), "smith");
        assert_eq!(d.row_indices, vec![0, 0, INVALID_KEY]);
        assert!(d.has_nulls);
    }
}
