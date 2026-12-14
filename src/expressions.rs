//! Native Polars expression plugins (`pyo3-polars`) for `name2demo`.
//!
//! All plugins operate directly on Polars Arrow `StringChunked` columns with:
//! - Zero Python GIL involvement during execution.
//! - Zero-allocation name normalization & unique-key deduplication.
//! - Multithreaded Rayon inference over unique names only.
//! - Typed `Struct` Series outputs for clean Polars `DataFrame` / `LazyFrame` pipelines.

use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

use crate::dedup::{DedupPair, DedupSingle, scatter_f32, scatter_static_str};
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
