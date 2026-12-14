//! Native Polars expression plugins (`pyo3-polars`) for `name2demo`.
//!
//! All plugins operate directly on Polars Arrow `StringChunked` columns with:
//! - Zero Python GIL involvement during execution.
//! - Zero-allocation name normalization & unique-key deduplication.
//! - Multithreaded Rayon inference over unique names only.
//! - Typed `Struct` Series outputs for clean Polars `DataFrame` / `LazyFrame` pipelines.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::de::{self, Deserialize, DeserializeSeed, MapAccess, SeqAccess, Visitor};

use crate::bifsg::{
    BifsgConfig, BifsgPrediction, CovariateInputs, EmptyGeo, GeoColumn, GeoInputs,
    lookup_geo_batch, predict_both_pair_bifsg_batch, predict_race_pair_bifsg_batch,
    resolve_broadcast_len,
};
use crate::dedup::{DedupPair, DedupSingle, INVALID_KEY, scatter_f32, scatter_static_str};
use crate::geo::GeoMatch;
use crate::model::{
    GenderPrediction, RacePrediction, predict_both_pair_batch, predict_gender_pair_batch,
    predict_gender_single_batch, predict_race_pair_batch, predict_race_single_batch,
};
use crate::normalize::{NormalizerScratch, split_full_name_into};

// ---------------------------------------------------------------------------
// Output schema definitions for Polars query planner
// ---------------------------------------------------------------------------

fn split_name_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("split_name"));
    let fields = vec![
        Field::new(PlSmallStr::from_static("first"), DataType::String),
        Field::new(PlSmallStr::from_static("last"), DataType::String),
    ];
    Ok(Field::new(name, DataType::Struct(fields)))
}

fn gender_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("gender"));
    let fields = vec![
        Field::new(PlSmallStr::from_static("gender"), DataType::String),
        Field::new(PlSmallStr::from_static("prob_female"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_male"), DataType::Float32),
        Field::new(PlSmallStr::from_static("confidence"), DataType::Float32),
    ];
    Ok(Field::new(name, DataType::Struct(fields)))
}

fn race_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("race"));
    let fields = vec![
        Field::new(PlSmallStr::from_static("race"), DataType::String),
        Field::new(PlSmallStr::from_static("prob_white"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_black"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_hispanic"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_api"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_other"), DataType::Float32),
        Field::new(PlSmallStr::from_static("confidence"), DataType::Float32),
    ];
    Ok(Field::new(name, DataType::Struct(fields)))
}

fn both_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("demographics"));
    let fields = vec![
        Field::new(PlSmallStr::from_static("gender"), DataType::String),
        Field::new(PlSmallStr::from_static("prob_female"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_male"), DataType::Float32),
        Field::new(
            PlSmallStr::from_static("gender_confidence"),
            DataType::Float32,
        ),
        Field::new(PlSmallStr::from_static("race"), DataType::String),
        Field::new(PlSmallStr::from_static("prob_white"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_black"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_hispanic"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_api"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_other"), DataType::Float32),
        Field::new(
            PlSmallStr::from_static("race_confidence"),
            DataType::Float32,
        ),
    ];
    Ok(Field::new(name, DataType::Struct(fields)))
}

// ---------------------------------------------------------------------------
// Struct assembly helpers
// ---------------------------------------------------------------------------

fn build_gender_struct(
    out_name: PlSmallStr,
    row_indices: &[u32],
    has_nulls: bool,
    preds: &[GenderPrediction],
) -> PolarsResult<Series> {
    let n = row_indices.len();
    let s_label = scatter_static_str(
        PlSmallStr::from_static("gender"),
        row_indices,
        has_nulls,
        |i| preds[i].label(),
    );
    let s_f = scatter_f32(
        PlSmallStr::from_static("prob_female"),
        row_indices,
        has_nulls,
        |i| preds[i].prob_female,
    );
    let s_m = scatter_f32(
        PlSmallStr::from_static("prob_male"),
        row_indices,
        has_nulls,
        |i| preds[i].prob_male,
    );
    let s_conf = scatter_f32(
        PlSmallStr::from_static("confidence"),
        row_indices,
        has_nulls,
        |i| preds[i].confidence(),
    );
    let fields = [s_label, s_f, s_m, s_conf];
    Ok(StructChunked::from_series(out_name, n, fields.iter())?.into_series())
}

fn build_race_struct(
    out_name: PlSmallStr,
    row_indices: &[u32],
    has_nulls: bool,
    preds: &[RacePrediction],
) -> PolarsResult<Series> {
    let n = row_indices.len();
    let s_label = scatter_static_str(
        PlSmallStr::from_static("race"),
        row_indices,
        has_nulls,
        |i| preds[i].label(),
    );
    let s_w = scatter_f32(
        PlSmallStr::from_static("prob_white"),
        row_indices,
        has_nulls,
        |i| preds[i].probs[0],
    );
    let s_b = scatter_f32(
        PlSmallStr::from_static("prob_black"),
        row_indices,
        has_nulls,
        |i| preds[i].probs[1],
    );
    let s_h = scatter_f32(
        PlSmallStr::from_static("prob_hispanic"),
        row_indices,
        has_nulls,
        |i| preds[i].probs[2],
    );
    let s_a = scatter_f32(
        PlSmallStr::from_static("prob_api"),
        row_indices,
        has_nulls,
        |i| preds[i].probs[3],
    );
    let s_o = scatter_f32(
        PlSmallStr::from_static("prob_other"),
        row_indices,
        has_nulls,
        |i| preds[i].probs[4],
    );
    let s_conf = scatter_f32(
        PlSmallStr::from_static("confidence"),
        row_indices,
        has_nulls,
        |i| preds[i].confidence(),
    );
    let fields = [s_label, s_w, s_b, s_h, s_a, s_o, s_conf];
    Ok(StructChunked::from_series(out_name, n, fields.iter())?.into_series())
}

fn build_both_struct(
    out_name: PlSmallStr,
    row_indices: &[u32],
    has_nulls: bool,
    gender_preds: &[GenderPrediction],
    race_preds: &[RacePrediction],
) -> PolarsResult<Series> {
    let n = row_indices.len();
    let fields = [
        scatter_static_str(
            PlSmallStr::from_static("gender"),
            row_indices,
            has_nulls,
            |i| gender_preds[i].label(),
        ),
        scatter_f32(
            PlSmallStr::from_static("prob_female"),
            row_indices,
            has_nulls,
            |i| gender_preds[i].prob_female,
        ),
        scatter_f32(
            PlSmallStr::from_static("prob_male"),
            row_indices,
            has_nulls,
            |i| gender_preds[i].prob_male,
        ),
        scatter_f32(
            PlSmallStr::from_static("gender_confidence"),
            row_indices,
            has_nulls,
            |i| gender_preds[i].confidence(),
        ),
        scatter_static_str(
            PlSmallStr::from_static("race"),
            row_indices,
            has_nulls,
            |i| race_preds[i].label(),
        ),
        scatter_f32(
            PlSmallStr::from_static("prob_white"),
            row_indices,
            has_nulls,
            |i| race_preds[i].probs[0],
        ),
        scatter_f32(
            PlSmallStr::from_static("prob_black"),
            row_indices,
            has_nulls,
            |i| race_preds[i].probs[1],
        ),
        scatter_f32(
            PlSmallStr::from_static("prob_hispanic"),
            row_indices,
            has_nulls,
            |i| race_preds[i].probs[2],
        ),
        scatter_f32(
            PlSmallStr::from_static("prob_api"),
            row_indices,
            has_nulls,
            |i| race_preds[i].probs[3],
        ),
        scatter_f32(
            PlSmallStr::from_static("prob_other"),
            row_indices,
            has_nulls,
            |i| race_preds[i].probs[4],
        ),
        scatter_f32(
            PlSmallStr::from_static("race_confidence"),
            row_indices,
            has_nulls,
            |i| race_preds[i].confidence(),
        ),
    ];
    Ok(StructChunked::from_series(out_name, n, fields.iter())?.into_series())
}

// ---------------------------------------------------------------------------
// Exported Polars Expression Plugins
// ---------------------------------------------------------------------------

/// Normalize a Polars String column using Unicode NFKD folding and title/suffix stripping.
#[polars_expr(output_type=String)]
fn normalize_name_expr(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() != 1 {
        polars_bail!(InvalidOperation: "normalize_name expects 1 input column, got {}", inputs.len());
    }
    let ca = inputs[0].str()?;
    let mut scratch = NormalizerScratch::new();
    let mut out_buf = String::with_capacity(64);
    let mut builder = StringChunkedBuilder::new(ca.name().clone(), ca.len());

    for arr in ca.downcast_iter() {
        for opt_val in arr.iter() {
            match opt_val {
                Some(raw) => {
                    scratch.normalize_into(raw, &mut out_buf);
                    builder.append_value(&out_buf);
                }
                None => builder.append_null(),
            }
        }
    }
    Ok(builder.finish().into_series())
}

/// Split a messy full-name String column into a `Struct{first: String, last: String}` column.
#[polars_expr(output_type_func=split_name_output_dtype)]
fn split_full_name_expr(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() != 1 {
        polars_bail!(InvalidOperation: "split_full_name expects 1 input column, got {}", inputs.len());
    }
    let ca = inputs[0].str()?;
    let n = ca.len();
    let mut scratch = NormalizerScratch::new();
    let mut first_buf = String::with_capacity(32);
    let mut last_buf = String::with_capacity(32);

    let mut b_first = StringChunkedBuilder::new(PlSmallStr::from_static("first"), n);
    let mut b_last = StringChunkedBuilder::new(PlSmallStr::from_static("last"), n);

    for arr in ca.downcast_iter() {
        for opt_val in arr.iter() {
            match opt_val {
                Some(raw) => {
                    split_full_name_into(&mut scratch, raw, &mut first_buf, &mut last_buf);
                    if first_buf.is_empty() {
                        b_first.append_null();
                    } else {
                        b_first.append_value(&first_buf);
                    }
                    if last_buf.is_empty() {
                        b_last.append_null();
                    } else {
                        b_last.append_value(&last_buf);
                    }
                }
                None => {
                    b_first.append_null();
                    b_last.append_null();
                }
            }
        }
    }

    let fields = [b_first.finish().into_series(), b_last.finish().into_series()];
    Ok(StructChunked::from_series(ca.name().clone(), n, fields.iter())?.into_series())
}

/// Predict gender from 1 column (`first`) or 2 columns (`first`, `last`).
#[polars_expr(output_type_func=gender_output_dtype)]
fn predict_gender(inputs: &[Series]) -> PolarsResult<Series> {
    match inputs.len() {
        1 => {
            let ca = inputs[0].str()?;
            let dedup = DedupSingle::from_string_chunked(ca);
            let preds = predict_gender_single_batch(&dedup.unique);
            build_gender_struct(ca.name().clone(), &dedup.row_indices, dedup.has_nulls, &preds)
        }
        2 => {
            let first = inputs[0].str()?;
            let last = inputs[1].str()?;
            let dedup = DedupPair::from_string_chunked_pair(first, last)?;
            let preds = predict_gender_pair_batch(&dedup.unique);
            build_gender_struct(
                first.name().clone(),
                &dedup.row_indices,
                dedup.has_nulls,
                &preds,
            )
        }
        k => polars_bail!(InvalidOperation: "predict_gender expects 1 or 2 input columns, got {}", k),
    }
}

/// Predict gender from a single messy `full_name` column (auto-split into first + last in Rust).
#[polars_expr(output_type_func=gender_output_dtype)]
fn predict_gender_full_name(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() != 1 {
        polars_bail!(
            InvalidOperation: "predict_gender_full_name expects 1 input column, got {}",
            inputs.len()
        );
    }
    let ca = inputs[0].str()?;
    let dedup = DedupPair::from_full_name_chunked(ca);
    let preds = predict_gender_pair_batch(&dedup.unique);
    build_gender_struct(ca.name().clone(), &dedup.row_indices, dedup.has_nulls, &preds)
}

/// Predict US race/ethnicity from 1 column (`last` / single name) or 2 columns (`first`, `last`).
#[polars_expr(output_type_func=race_output_dtype)]
fn predict_race(inputs: &[Series]) -> PolarsResult<Series> {
    match inputs.len() {
        1 => {
            let ca = inputs[0].str()?;
            let dedup = DedupSingle::from_string_chunked(ca);
            let preds = predict_race_single_batch(&dedup.unique);
            build_race_struct(ca.name().clone(), &dedup.row_indices, dedup.has_nulls, &preds)
        }
        2 => {
            let first = inputs[0].str()?;
            let last = inputs[1].str()?;
            let dedup = DedupPair::from_string_chunked_pair(first, last)?;
            let preds = predict_race_pair_batch(&dedup.unique);
            build_race_struct(
                first.name().clone(),
                &dedup.row_indices,
                dedup.has_nulls,
                &preds,
            )
        }
        k => polars_bail!(InvalidOperation: "predict_race expects 1 or 2 input columns, got {}", k),
    }
}

/// Predict US race/ethnicity from a single messy `full_name` column (auto-split in Rust).
#[polars_expr(output_type_func=race_output_dtype)]
fn predict_race_full_name(inputs: &[Series]) -> PolarsResult<Series> {
    if inputs.len() != 1 {
        polars_bail!(
            InvalidOperation: "predict_race_full_name expects 1 input column, got {}",
            inputs.len()
        );
    }
    let ca = inputs[0].str()?;
    let dedup = DedupPair::from_full_name_chunked(ca);
    let preds = predict_race_pair_batch(&dedup.unique);
    build_race_struct(ca.name().clone(), &dedup.row_indices, dedup.has_nulls, &preds)
}

/// Predict both gender AND US race/ethnicity in a single deduplicated pass.
/// Accepts 1 column (`full_name`, auto-split) or 2 columns (`first`, `last`).
#[polars_expr(output_type_func=both_output_dtype)]
fn predict_both(inputs: &[Series]) -> PolarsResult<Series> {
    match inputs.len() {
        1 => {
            let ca = inputs[0].str()?;
            let dedup = DedupPair::from_full_name_chunked(ca);
            let (gender_preds, race_preds) = predict_both_pair_batch(&dedup.unique);
            build_both_struct(
                ca.name().clone(),
                &dedup.row_indices,
                dedup.has_nulls,
                &gender_preds,
                &race_preds,
            )
        }
        2 => {
            let first = inputs[0].str()?;
            let last = inputs[1].str()?;
            let dedup = DedupPair::from_string_chunked_pair(first, last)?;
            let (gender_preds, race_preds) = predict_both_pair_batch(&dedup.unique);
            build_both_struct(
                first.name().clone(),
                &dedup.row_indices,
                dedup.has_nulls,
                &gender_preds,
                &race_preds,
            )
        }
        k => polars_bail!(InvalidOperation: "predict_both expects 1 or 2 input columns, got {}", k),
    }
}

// ---------------------------------------------------------------------------
// Geographic Lookup & Neural-BIFSG / Neural-BISG Polars Expression Plugins
// ---------------------------------------------------------------------------

struct FlexF64(f64);

impl<'de> serde::Deserialize<'de> for FlexF64 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FlexVisitor;
        impl<'de> Visitor<'de> for FlexVisitor {
            type Value = FlexF64;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a float or integer")
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(FlexF64(v))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(FlexF64(v as f64))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(FlexF64(v as f64))
            }
        }
        deserializer.deserialize_any(FlexVisitor)
    }
}

fn de_opt_f64<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<f64>, D::Error> {
    struct OptVisitor;
    impl<'de> Visitor<'de> for OptVisitor {
        type Value = Option<f64>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("none, float, or integer")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: serde::Deserializer<'de>>(
            self,
            d: D2,
        ) -> Result<Self::Value, D2::Error> {
            FlexF64::deserialize(d).map(|x| Some(x.0))
        }
    }
    deserializer.deserialize_option(OptVisitor)
}

struct PriorSeed;

impl<'de> DeserializeSeed<'de> for PriorSeed {
    type Value = [f64; 5];
    fn deserialize<D2: serde::Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
        struct SeqVisitor;
        impl<'de> Visitor<'de> for SeqVisitor {
            type Value = [f64; 5];
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a 5-element sequence of numbers")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut arr = [0.0f64; 5];
                for (i, slot) in arr.iter_mut().enumerate() {
                    let val: FlexF64 = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(i, &self))?;
                    *slot = val.0;
                }
                if seq.next_element::<FlexF64>()?.is_some() {
                    return Err(de::Error::invalid_length(6, &self));
                }
                Ok(arr)
            }
        }
        d.deserialize_seq(SeqVisitor)
    }
}

fn de_opt_prior<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<[f64; 5]>, D::Error> {
    struct OptPriorVisitor;
    impl<'de> Visitor<'de> for OptPriorVisitor {
        type Value = Option<[f64; 5]>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("none or a 5-element sequence of numbers")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: serde::Deserializer<'de>>(
            self,
            d: D2,
        ) -> Result<Self::Value, D2::Error> {
            PriorSeed.deserialize(d).map(Some)
        }
    }
    deserializer.deserialize_option(OptPriorVisitor)
}

fn de_opt_party_priors<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<BTreeMap<String, [f64; 5]>>, D::Error> {
    struct MapSeed;
    impl<'de> DeserializeSeed<'de> for MapSeed {
        type Value = BTreeMap<String, [f64; 5]>;
        fn deserialize<D2: serde::Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            struct PartyMapVisitor;
            impl<'de> Visitor<'de> for PartyMapVisitor {
                type Value = BTreeMap<String, [f64; 5]>;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a mapping from party string to 5-element float sequence")
                }
                fn visit_map<M: MapAccess<'de>>(self, mut access: M) -> Result<Self::Value, M::Error> {
                    let mut map = BTreeMap::new();
                    while let Some(key) = access.next_key::<String>()? {
                        let val = access.next_value_seed(PriorSeed)?;
                        map.insert(key, val);
                    }
                    Ok(map)
                }
            }
            d.deserialize_map(PartyMapVisitor)
        }
    }

    struct OptPartyVisitor;
    impl<'de> Visitor<'de> for OptPartyVisitor {
        type Value = Option<BTreeMap<String, [f64; 5]>>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("none or a mapping from party string to 5-element float sequence")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: serde::Deserializer<'de>>(
            self,
            d: D2,
        ) -> Result<Self::Value, D2::Error> {
            MapSeed.deserialize(d).map(Some)
        }
    }
    deserializer.deserialize_option(OptPartyVisitor)
}

/// Keyword arguments passed from Python `register_plugin_function` for BIFSG plugins.
#[derive(Debug, Default, Clone, serde::Deserialize)]
#[serde(default)]
pub struct BifsgKwargs {
    #[serde(deserialize_with = "de_opt_prior")]
    pub prior: Option<[f64; 5]>,
    #[serde(deserialize_with = "de_opt_f64")]
    pub smoothing: Option<f64>,
    pub include_geo_level: Option<bool>,
    #[serde(deserialize_with = "de_opt_party_priors")]
    pub party_priors: Option<BTreeMap<String, [f64; 5]>>,
}

fn geo_lookup_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("geo"));
    let fields = vec![
        Field::new(PlSmallStr::from_static("geo_level"), DataType::String),
        Field::new(PlSmallStr::from_static("geo_code"), DataType::String),
        Field::new(PlSmallStr::from_static("pop18"), DataType::UInt32),
        Field::new(PlSmallStr::from_static("prob_white"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_black"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_hispanic"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_api"), DataType::Float32),
        Field::new(PlSmallStr::from_static("prob_other"), DataType::Float32),
    ];
    Ok(Field::new(name, DataType::Struct(fields)))
}

fn race_geo_output_dtype(input_fields: &[Field], kwargs: BifsgKwargs) -> PolarsResult<Field> {
    let mut field = race_output_dtype(input_fields)?;
    if kwargs.include_geo_level == Some(true) {
        if let DataType::Struct(ref mut fields) = field.dtype {
            fields.push(Field::new(
                PlSmallStr::from_static("geo_level"),
                DataType::String,
            ));
        }
    }
    Ok(field)
}

fn both_geo_output_dtype(input_fields: &[Field], kwargs: BifsgKwargs) -> PolarsResult<Field> {
    let mut field = both_output_dtype(input_fields)?;
    if kwargs.include_geo_level == Some(true) {
        if let DataType::Struct(ref mut fields) = field.dtype {
            fields.push(Field::new(
                PlSmallStr::from_static("geo_level"),
                DataType::String,
            ));
        }
    }
    Ok(field)
}

enum PolarsGeoCol {
    AllNull(usize),
    Str(StringChunked),
}

impl PolarsGeoCol {
    fn from_series(s: &Series) -> PolarsResult<Self> {
        if s.dtype() == &DataType::Null {
            return Ok(Self::AllNull(s.len()));
        }
        let str_series = if s.dtype() == &DataType::String {
            Cow::Borrowed(s)
        } else {
            Cow::Owned(s.cast(&DataType::String)?)
        };
        let ca = str_series.str()?.rechunk().into_owned();
        Ok(Self::Str(ca))
    }
}

impl GeoColumn for PolarsGeoCol {
    #[inline]
    fn geo_len(&self) -> Option<usize> {
        Some(match self {
            Self::AllNull(len) => *len,
            Self::Str(ca) => ca.len(),
        })
    }

    #[inline]
    fn geo_get(&self, row: usize) -> Option<&str> {
        match self {
            Self::AllNull(_) => None,
            Self::Str(ca) => {
                let idx = if ca.len() == 1 { 0 } else { row };
                ca.downcast_iter().next().and_then(|arr| arr.get(idx))
            }
        }
    }
}

#[inline]
fn series_to_name_chunked(s: &Series) -> PolarsResult<Cow<'_, StringChunked>> {
    if s.dtype() == &DataType::String {
        Ok(Cow::Borrowed(s.str()?))
    } else if s.dtype() == &DataType::Null {
        Ok(Cow::Owned(StringChunked::full_null(s.name().clone(), s.len())))
    } else {
        let casted = s.cast(&DataType::String)?;
        Ok(Cow::Owned(casted.str()?.clone()))
    }
}

#[inline]
fn format_geo_code_into(m: &GeoMatch, buf: &mut [u8; 15]) -> usize {
    let mut k = m.record.key;
    let width = match m.level {
        crate::geo::GeoLevel::State => 2,
        crate::geo::GeoLevel::Zip | crate::geo::GeoLevel::County => 5,
        crate::geo::GeoLevel::Tract => 11,
        crate::geo::GeoLevel::BlockGroup => 12,
        crate::geo::GeoLevel::Block => 15,
        crate::geo::GeoLevel::None => return 0,
    };
    for pos in (0..width).rev() {
        buf[pos] = b'0' + ((k % 10) as u8);
        k /= 10;
    }
    width
}

fn build_geo_lookup_struct(out_name: PlSmallStr, matches: &[Option<GeoMatch>]) -> PolarsResult<Series> {
    let n = matches.len();

    let mut b_level = StringChunkedBuilder::new(PlSmallStr::from_static("geo_level"), n);
    let mut b_code = StringChunkedBuilder::new(PlSmallStr::from_static("geo_code"), n);
    let mut b_pop = PrimitiveChunkedBuilder::<UInt32Type>::new(PlSmallStr::from_static("pop18"), n);
    let mut b_w = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_white"), n);
    let mut b_b = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_black"), n);
    let mut b_h = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_hispanic"), n);
    let mut b_a = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_api"), n);
    let mut b_o = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_other"), n);

    let mut code_buf = [0u8; 15];
    for opt_m in matches {
        match opt_m {
            Some(m) => {
                b_level.append_value(m.level.as_str());
                let w = format_geo_code_into(m, &mut code_buf);
                // SAFETY: `format_geo_code_into` writes only ASCII digits `'0'..='9'`.
                let code_str = unsafe { std::str::from_utf8_unchecked(&code_buf[..w]) };
                b_code.append_value(code_str);
                b_pop.append_value(m.record.pop18);
                let p = m.record.raw_probs_f32();
                b_w.append_value(p[0]);
                b_b.append_value(p[1]);
                b_h.append_value(p[2]);
                b_a.append_value(p[3]);
                b_o.append_value(p[4]);
            }
            None => {
                b_level.append_null();
                b_code.append_null();
                b_pop.append_null();
                b_w.append_null();
                b_b.append_null();
                b_h.append_null();
                b_a.append_null();
                b_o.append_null();
            }
        }
    }

    let fields = [
        b_level.finish().into_series(),
        b_code.finish().into_series(),
        b_pop.finish().into_series(),
        b_w.finish().into_series(),
        b_b.finish().into_series(),
        b_h.finish().into_series(),
        b_a.finish().into_series(),
        b_o.finish().into_series(),
    ];
    Ok(StructChunked::from_series(out_name, n, fields.iter())?.into_series())
}

fn build_race_geo_fields(
    preds: &[Option<BifsgPrediction>],
    conf_field_name: &'static str,
    include_geo_level: bool,
) -> Vec<Series> {
    let n = preds.len();
    let has_nulls = preds.iter().any(|p| p.is_none());

    let mut b_race = StringChunkedBuilder::new(PlSmallStr::from_static("race"), n);
    let mut b_geo = include_geo_level
        .then(|| StringChunkedBuilder::new(PlSmallStr::from_static("geo_level"), n));

    let s_race: Series;
    let s_w: Series;
    let s_b: Series;
    let s_h: Series;
    let s_a: Series;
    let s_o: Series;
    let s_conf: Series;

    if !has_nulls {
        let mut vw = Vec::with_capacity(n);
        let mut vb = Vec::with_capacity(n);
        let mut vh = Vec::with_capacity(n);
        let mut va = Vec::with_capacity(n);
        let mut vo = Vec::with_capacity(n);
        let mut vc = Vec::with_capacity(n);

        for opt_p in preds {
            let p = opt_p.expect("checked !has_nulls");
            b_race.append_value(p.race.label());
            vw.push(p.race.probs[0]);
            vb.push(p.race.probs[1]);
            vh.push(p.race.probs[2]);
            va.push(p.race.probs[3]);
            vo.push(p.race.probs[4]);
            vc.push(p.race.confidence());
            if let Some(ref mut bg) = b_geo {
                bg.append_value(p.geo_level.as_str());
            }
        }
        s_race = b_race.finish().into_series();
        s_w = Float32Chunked::from_vec(PlSmallStr::from_static("prob_white"), vw).into_series();
        s_b = Float32Chunked::from_vec(PlSmallStr::from_static("prob_black"), vb).into_series();
        s_h = Float32Chunked::from_vec(PlSmallStr::from_static("prob_hispanic"), vh).into_series();
        s_a = Float32Chunked::from_vec(PlSmallStr::from_static("prob_api"), va).into_series();
        s_o = Float32Chunked::from_vec(PlSmallStr::from_static("prob_other"), vo).into_series();
        s_conf = Float32Chunked::from_vec(PlSmallStr::from_static(conf_field_name), vc).into_series();
    } else {
        let mut bw = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_white"), n);
        let mut bb = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_black"), n);
        let mut bh = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_hispanic"), n);
        let mut ba = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_api"), n);
        let mut bo = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static("prob_other"), n);
        let mut bc = PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::from_static(conf_field_name), n);

        for opt_p in preds {
            match opt_p {
                Some(p) => {
                    b_race.append_value(p.race.label());
                    bw.append_value(p.race.probs[0]);
                    bb.append_value(p.race.probs[1]);
                    bh.append_value(p.race.probs[2]);
                    ba.append_value(p.race.probs[3]);
                    bo.append_value(p.race.probs[4]);
                    bc.append_value(p.race.confidence());
                    if let Some(ref mut bg) = b_geo {
                        bg.append_value(p.geo_level.as_str());
                    }
                }
                None => {
                    b_race.append_null();
                    bw.append_null();
                    bb.append_null();
                    bh.append_null();
                    ba.append_null();
                    bo.append_null();
                    bc.append_null();
                    if let Some(ref mut bg) = b_geo {
                        bg.append_null();
                    }
                }
            }
        }
        s_race = b_race.finish().into_series();
        s_w = bw.finish().into_series();
        s_b = bb.finish().into_series();
        s_h = bh.finish().into_series();
        s_a = ba.finish().into_series();
        s_o = bo.finish().into_series();
        s_conf = bc.finish().into_series();
    }

    let mut out = vec![s_race, s_w, s_b, s_h, s_a, s_o, s_conf];
    if let Some(bg) = b_geo {
        out.push(bg.finish().into_series());
    }
    out
}

fn build_gender_fields_for_both(
    n: usize,
    row_indices: &[u32],
    has_nulls: bool,
    preds: &[GenderPrediction],
) -> Vec<Series> {
    if n == 0 {
        let empty: &[u32] = &[];
        return vec![
            scatter_static_str(PlSmallStr::from_static("gender"), empty, false, |i| preds[i].label()),
            scatter_f32(PlSmallStr::from_static("prob_female"), empty, false, |i| preds[i].prob_female),
            scatter_f32(PlSmallStr::from_static("prob_male"), empty, false, |i| preds[i].prob_male),
            scatter_f32(PlSmallStr::from_static("gender_confidence"), empty, false, |i| preds[i].confidence()),
        ];
    }

    let expanded: Cow<'_, [u32]> = if row_indices.len() == 1 && n > 1 {
        Cow::Owned(vec![row_indices[0]; n])
    } else {
        Cow::Borrowed(row_indices)
    };
    let eff_nulls = if row_indices.len() == 1 {
        row_indices[0] == INVALID_KEY
    } else {
        has_nulls
    };

    vec![
        scatter_static_str(PlSmallStr::from_static("gender"), &expanded, eff_nulls, |i| preds[i].label()),
        scatter_f32(PlSmallStr::from_static("prob_female"), &expanded, eff_nulls, |i| preds[i].prob_female),
        scatter_f32(PlSmallStr::from_static("prob_male"), &expanded, eff_nulls, |i| preds[i].prob_male),
        scatter_f32(PlSmallStr::from_static("gender_confidence"), &expanded, eff_nulls, |i| preds[i].confidence()),
    ]
}

static EMPTY_POLARS_COL: EmptyGeo = EmptyGeo;

struct OwnedPolarsCols {
    zip: PolarsGeoCol,
    county: PolarsGeoCol,
    state: PolarsGeoCol,
    tract: Option<PolarsGeoCol>,
    block_group: Option<PolarsGeoCol>,
    block: Option<PolarsGeoCol>,
    age: Option<PolarsGeoCol>,
    sex: Option<PolarsGeoCol>,
    party: Option<PolarsGeoCol>,
}

impl OwnedPolarsCols {
    fn as_geo_inputs(&self) -> GeoInputs<'_> {
        GeoInputs {
            zip: &self.zip,
            county: &self.county,
            state: &self.state,
            tract: self.tract.as_ref().map_or(&EMPTY_POLARS_COL as &dyn GeoColumn, |c| c),
            block_group: self
                .block_group
                .as_ref()
                .map_or(&EMPTY_POLARS_COL as &dyn GeoColumn, |c| c),
            block: self.block.as_ref().map_or(&EMPTY_POLARS_COL as &dyn GeoColumn, |c| c),
        }
    }

    fn as_cov_inputs(&self) -> CovariateInputs<'_> {
        CovariateInputs {
            age: self.age.as_ref().map_or(&EMPTY_POLARS_COL as &dyn GeoColumn, |c| c),
            sex: self.sex.as_ref().map_or(&EMPTY_POLARS_COL as &dyn GeoColumn, |c| c),
            party: self.party.as_ref().map_or(&EMPTY_POLARS_COL as &dyn GeoColumn, |c| c),
        }
    }
}

fn parse_bifsg_config(kwargs: &BifsgKwargs) -> PolarsResult<BifsgConfig> {
    BifsgConfig::new(kwargs.prior, kwargs.smoothing, kwargs.party_priors.clone())
        .map_err(|e| polars_err!(InvalidOperation: "{}", e))
}

fn resolve_len_geo_cov(
    inputs: &[Series],
    geo_start: usize,
    has_extended: bool,
) -> PolarsResult<(usize, OwnedPolarsCols)> {
    let lens: Vec<usize> = inputs.iter().map(|s| s.len()).collect();
    let n = resolve_broadcast_len(&lens).map_err(|e| polars_err!(ShapeMismatch: "{}", e))?;
    let zip = PolarsGeoCol::from_series(&inputs[geo_start])?;
    let county = PolarsGeoCol::from_series(&inputs[geo_start + 1])?;
    let state = PolarsGeoCol::from_series(&inputs[geo_start + 2])?;
    let (tract, block_group, block) = if inputs.len() >= geo_start + 6 {
        (
            Some(PolarsGeoCol::from_series(&inputs[geo_start + 3])?),
            Some(PolarsGeoCol::from_series(&inputs[geo_start + 4])?),
            Some(PolarsGeoCol::from_series(&inputs[geo_start + 5])?),
        )
    } else {
        (None, None, None)
    };
    let (age, sex, party) = if has_extended {
        (
            Some(PolarsGeoCol::from_series(&inputs[geo_start + 6])?),
            Some(PolarsGeoCol::from_series(&inputs[geo_start + 7])?),
            Some(PolarsGeoCol::from_series(&inputs[geo_start + 8])?),
        )
    } else {
        (None, None, None)
    };
    Ok((
        n,
        OwnedPolarsCols {
            zip,
            county,
            state,
            tract,
            block_group,
            block,
            age,
            sex,
            party,
        },
    ))
}

fn run_race_geo(
    out_name: PlSmallStr,
    inputs: &[Series],
    geo_start: usize,
    has_extended: bool,
    kwargs: &BifsgKwargs,
    make_dedup: impl FnOnce() -> PolarsResult<DedupPair>,
) -> PolarsResult<Series> {
    let cfg = parse_bifsg_config(kwargs)?;
    let include_geo_level = kwargs.include_geo_level == Some(true);
    let (n, cols) = resolve_len_geo_cov(inputs, geo_start, has_extended)?;

    let preds = if n == 0 {
        Vec::new()
    } else {
        let dedup = make_dedup()?;
        predict_race_pair_bifsg_batch(
            &dedup,
            n,
            cols.as_geo_inputs(),
            cols.as_cov_inputs(),
            &cfg,
        )
    };
    let fields = build_race_geo_fields(&preds, "confidence", include_geo_level);
    Ok(StructChunked::from_series(out_name, n, fields.iter())?.into_series())
}

fn run_both_geo(
    out_name: PlSmallStr,
    inputs: &[Series],
    geo_start: usize,
    has_extended: bool,
    kwargs: &BifsgKwargs,
    make_dedup: impl FnOnce() -> PolarsResult<DedupPair>,
) -> PolarsResult<Series> {
    let cfg = parse_bifsg_config(kwargs)?;
    let include_geo_level = kwargs.include_geo_level == Some(true);
    let (n, cols) = resolve_len_geo_cov(inputs, geo_start, has_extended)?;

    let (gender_fields, race_fields) = if n == 0 {
        (
            build_gender_fields_for_both(0, &[], false, &[]),
            build_race_geo_fields(&[], "race_confidence", include_geo_level),
        )
    } else {
        let dedup = make_dedup()?;
        let (gender_preds, race_preds) = predict_both_pair_bifsg_batch(
            &dedup,
            n,
            cols.as_geo_inputs(),
            cols.as_cov_inputs(),
            &cfg,
        );
        (
            build_gender_fields_for_both(n, &dedup.row_indices, dedup.has_nulls, &gender_preds),
            build_race_geo_fields(&race_preds, "race_confidence", include_geo_level),
        )
    };

    let mut all_fields = Vec::with_capacity(gender_fields.len() + race_fields.len());
    all_fields.extend(gender_fields);
    all_fields.extend(race_fields);
    Ok(StructChunked::from_series(out_name, n, all_fields.iter())?.into_series())
}

/// Lookup 2020 US Census geographic priors hierarchically
/// (`block -> block_group -> tract -> zip -> county -> state`).
/// Expects 3 columns `[zip, county, state]` or 6 columns `[zip, county, state, tract, block_group, block]`.
#[polars_expr(output_type_func=geo_lookup_output_dtype)]
fn lookup_geo_expr(inputs: &[Series]) -> PolarsResult<Series> {
    if !matches!(inputs.len(), 3 | 6) {
        polars_bail!(
            InvalidOperation: "lookup_geo_expr expects 3 or 6 input columns, got {}",
            inputs.len()
        );
    }
    let (n, cols) = resolve_len_geo_cov(inputs, 0, false)?;
    let matches = lookup_geo_batch(n, cols.as_geo_inputs());
    build_geo_lookup_struct(inputs[0].name().clone(), &matches)
}

/// Predict US race/ethnicity via Neural-BIFSG / Neural-BISG / Geo-only from
/// 5 columns `[first, last, zip, county, state]` or 11 columns
/// `[first, last, zip, county, state, tract, block_group, block, age, sex, party]`
/// and `BifsgKwargs`.
#[polars_expr(output_type_func_with_kwargs=race_geo_output_dtype)]
fn predict_race_geo(inputs: &[Series], kwargs: BifsgKwargs) -> PolarsResult<Series> {
    let has_extended = match inputs.len() {
        5 => false,
        11 => true,
        k => polars_bail!(
            InvalidOperation: "predict_race_geo expects 5 or 11 input columns, got {}",
            k
        ),
    };
    let first = series_to_name_chunked(&inputs[0])?;
    let last = series_to_name_chunked(&inputs[1])?;
    run_race_geo(inputs[0].name().clone(), inputs, 2, has_extended, &kwargs, || {
        DedupPair::from_string_chunked_pair(&first, &last)
    })
}

/// Predict US race/ethnicity via Neural-BIFSG from 4 columns `[full_name, zip, county, state]`
/// or 10 columns `[full_name, zip, county, state, tract, block_group, block, age, sex, party]`
/// and `BifsgKwargs`.
#[polars_expr(output_type_func_with_kwargs=race_geo_output_dtype)]
fn predict_race_full_name_geo(inputs: &[Series], kwargs: BifsgKwargs) -> PolarsResult<Series> {
    let has_extended = match inputs.len() {
        4 => false,
        10 => true,
        k => polars_bail!(
            InvalidOperation: "predict_race_full_name_geo expects 4 or 10 input columns, got {}",
            k
        ),
    };
    let full = series_to_name_chunked(&inputs[0])?;
    run_race_geo(inputs[0].name().clone(), inputs, 1, has_extended, &kwargs, || {
        Ok(DedupPair::from_full_name_chunked(&full))
    })
}

/// Predict BOTH gender and Neural-BIFSG race/ethnicity in a single deduplicated pass from
/// 5 columns `[first, last, zip, county, state]` or 11 columns
/// `[first, last, zip, county, state, tract, block_group, block, age, sex, party]`
/// and `BifsgKwargs`.
#[polars_expr(output_type_func_with_kwargs=both_geo_output_dtype)]
fn predict_both_geo(inputs: &[Series], kwargs: BifsgKwargs) -> PolarsResult<Series> {
    let has_extended = match inputs.len() {
        5 => false,
        11 => true,
        k => polars_bail!(
            InvalidOperation: "predict_both_geo expects 5 or 11 input columns, got {}",
            k
        ),
    };
    let first = series_to_name_chunked(&inputs[0])?;
    let last = series_to_name_chunked(&inputs[1])?;
    run_both_geo(inputs[0].name().clone(), inputs, 2, has_extended, &kwargs, || {
        DedupPair::from_string_chunked_pair(&first, &last)
    })
}

/// Predict BOTH gender and Neural-BIFSG race/ethnicity in a single deduplicated pass from
/// 4 columns `[full_name, zip, county, state]` or 10 columns
/// `[full_name, zip, county, state, tract, block_group, block, age, sex, party]`
/// and `BifsgKwargs`.
#[polars_expr(output_type_func_with_kwargs=both_geo_output_dtype)]
fn predict_both_full_name_geo(inputs: &[Series], kwargs: BifsgKwargs) -> PolarsResult<Series> {
    let has_extended = match inputs.len() {
        4 => false,
        10 => true,
        k => polars_bail!(
            InvalidOperation: "predict_both_full_name_geo expects 4 or 10 input columns, got {}",
            k
        ),
    };
    let full = series_to_name_chunked(&inputs[0])?;
    run_both_geo(inputs[0].name().clone(), inputs, 1, has_extended, &kwargs, || {
        Ok(DedupPair::from_full_name_chunked(&full))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_output_dtypes_include_geo_level_flag() {
        let fields = vec![Field::new(PlSmallStr::from_static("first"), DataType::String)];
        let geo_f = geo_lookup_output_dtype(&fields).unwrap();
        if let DataType::Struct(fs) = &geo_f.dtype {
            let names: Vec<&str> = fs.iter().map(|f| f.name().as_str()).collect();
            assert_eq!(
                names,
                vec![
                    "geo_level",
                    "geo_code",
                    "pop18",
                    "prob_white",
                    "prob_black",
                    "prob_hispanic",
                    "prob_api",
                    "prob_other"
                ]
            );
            assert_eq!(fs[2].dtype(), &DataType::UInt32);
        } else {
            panic!("expected struct");
        }

        let r_no = race_geo_output_dtype(&fields, BifsgKwargs::default()).unwrap();
        let r_yes = race_geo_output_dtype(
            &fields,
            BifsgKwargs {
                include_geo_level: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
        if let (DataType::Struct(a), DataType::Struct(b)) = (&r_no.dtype, &r_yes.dtype) {
            assert_eq!(a.len(), 7);
            assert_eq!(b.len(), 8);
            assert_eq!(b.last().unwrap().name().as_str(), "geo_level");
        } else {
            panic!("expected struct");
        }

        let b_no = both_geo_output_dtype(&fields, BifsgKwargs::default()).unwrap();
        let b_yes = both_geo_output_dtype(
            &fields,
            BifsgKwargs {
                include_geo_level: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
        if let (DataType::Struct(a), DataType::Struct(b)) = (&b_no.dtype, &b_yes.dtype) {
            assert_eq!(a.len(), 11);
            assert_eq!(b.len(), 12);
            assert_eq!(b.last().unwrap().name().as_str(), "geo_level");
        } else {
            panic!("expected struct");
        }
    }

    #[test]
    fn test_polars_geo_lookup_and_bifsg_execution_and_zero_rows() {
        // Numeric zip & float county & null state
        let s_zip = Series::new(PlSmallStr::from_static("zip"), &[Some(2138i64), None, Some(99999)]);
        let s_cty = Series::new(PlSmallStr::from_static("county"), &[None, Some(37063.0f64), Some(f64::NAN)]);
        let s_st = Series::full_null(PlSmallStr::from_static("state"), 1, &DataType::Null);

        let inputs_geo = [s_zip.clone(), s_cty.clone(), s_st.clone()];
        let (n, cols_geo) = resolve_len_geo_cov(&inputs_geo, 0, false).unwrap();
        assert_eq!(n, 3);
        let matches = lookup_geo_batch(n, cols_geo.as_geo_inputs());
        let geo_struct = build_geo_lookup_struct(PlSmallStr::from_static("geo"), &matches).unwrap();
        assert_eq!(geo_struct.len(), 3);
        let st_ca = geo_struct.struct_().unwrap();
        let fields = st_ca.fields_as_series();
        assert_eq!(fields[0].str().unwrap().get(0), Some("zip"));
        assert_eq!(fields[1].str().unwrap().get(0), Some("02138"));
        assert_eq!(fields[0].str().unwrap().get(1), Some("county"));
        assert_eq!(fields[1].str().unwrap().get(1), Some("37063"));
        assert_eq!(fields[0].str().unwrap().get(2), None);

        // 11-column race geo with broadcast first/last + tract + age + sex + party + party_priors
        let s_first = Series::new(PlSmallStr::from_static("first"), &[Some("Maria")]);
        let s_last = Series::new(PlSmallStr::from_static("last"), &[Some("Garcia")]);
        let s_trk = Series::new(
            PlSmallStr::from_static("tract"),
            &[None::<&str>, Some("37063000101"), None],
        );
        let s_bg = Series::full_null(PlSmallStr::from_static("bg"), 1, &DataType::Null);
        let s_blk = Series::full_null(PlSmallStr::from_static("blk"), 1, &DataType::Null);
        let s_age = Series::new(PlSmallStr::from_static("age"), &[Some(22i64), Some(75), None]);
        let s_sex = Series::new(PlSmallStr::from_static("sex"), &[Some("F"), Some("M"), None]);
        let s_pty = Series::new(PlSmallStr::from_static("party"), &[Some("DEM"), Some("REP"), None]);
        let inputs_rg = [
            s_first,
            s_last,
            s_zip.clone(),
            s_cty.clone(),
            s_st.clone(),
            s_trk,
            s_bg,
            s_blk,
            s_age,
            s_sex,
            s_pty,
        ];
        let mut custom_party = BTreeMap::new();
        custom_party.insert("dem".to_string(), [0.3, 0.7, 0.5, 0.4, 0.4]);
        let kwargs = BifsgKwargs {
            prior: None,
            smoothing: Some(0.5),
            include_geo_level: Some(true),
            party_priors: Some(custom_party),
        };
        let first_ca = series_to_name_chunked(&inputs_rg[0]).unwrap();
        let last_ca = series_to_name_chunked(&inputs_rg[1]).unwrap();
        let out_rg = run_race_geo(
            PlSmallStr::from_static("race"),
            &inputs_rg,
            2,
            true,
            &kwargs,
            || DedupPair::from_string_chunked_pair(&first_ca, &last_ca),
        )
        .unwrap();
        assert_eq!(out_rg.len(), 3);
        let rg_fields = out_rg.struct_().unwrap().fields_as_series();
        assert_eq!(rg_fields.len(), 8);
        assert_eq!(rg_fields[7].str().unwrap().get(0), Some("zip"));
        assert_eq!(rg_fields[7].str().unwrap().get(1), Some("tract"));
        assert_eq!(rg_fields[7].str().unwrap().get(2), Some("none"));

        // Geo-only + both-missing in run_both_geo (4-col backward-compat path)
        let s_fn = Series::new(PlSmallStr::from_static("full"), &[None::<&str>, Some("Ada Lovelace"), None]);
        let inputs_bg = [s_fn, s_zip, s_cty, s_st];
        let full_ca = series_to_name_chunked(&inputs_bg[0]).unwrap();
        let out_bg = run_both_geo(
            PlSmallStr::from_static("both"),
            &inputs_bg,
            1,
            false,
            &kwargs,
            || Ok(DedupPair::from_full_name_chunked(&full_ca)),
        )
        .unwrap();
        let bg_fields = out_bg.struct_().unwrap().fields_as_series();
        assert_eq!(bg_fields.len(), 12);
        // Row 0: geo-only -> gender null, race zip
        assert_eq!(bg_fields[0].str().unwrap().get(0), None);
        assert!(bg_fields[4].str().unwrap().get(0).is_some());
        assert_eq!(bg_fields[11].str().unwrap().get(0), Some("zip"));
        // Row 1: Ada Lovelace + county -> gender female, race county
        assert_eq!(bg_fields[0].str().unwrap().get(1), Some("female"));
        assert_eq!(bg_fields[11].str().unwrap().get(1), Some("county"));
        // Row 2: both missing -> both null
        assert_eq!(bg_fields[0].str().unwrap().get(2), None);
        assert_eq!(bg_fields[4].str().unwrap().get(2), None);
        assert_eq!(bg_fields[11].str().unwrap().get(2), None);

        // 0-row DataFrame with scalar literal zip
        let empty_first = Series::new_empty(PlSmallStr::from_static("first"), &DataType::String);
        let empty_last = Series::new_empty(PlSmallStr::from_static("last"), &DataType::String);
        let lit_zip = Series::new(PlSmallStr::from_static("zip"), &[Some("02138")]);
        let null_col = Series::full_null(PlSmallStr::from_static("c"), 1, &DataType::Null);
        let inputs_zero = [empty_first, empty_last, lit_zip, null_col.clone(), null_col];
        let ef_ca = series_to_name_chunked(&inputs_zero[0]).unwrap();
        let el_ca = series_to_name_chunked(&inputs_zero[1]).unwrap();
        let out_zero = run_both_geo(
            PlSmallStr::from_static("both"),
            &inputs_zero,
            2,
            false,
            &kwargs,
            || DedupPair::from_string_chunked_pair(&ef_ca, &el_ca),
        )
        .unwrap();
        assert_eq!(out_zero.len(), 0);
        assert_eq!(out_zero.struct_().unwrap().fields_as_series().len(), 12);
    }
}
