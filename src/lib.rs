//! `name2demo` — Rust core & Polars/Python bindings for blazing-fast demographic
//! (gender & US race/ethnicity) inference from personal names.

pub mod dedup;
pub mod expressions;
pub mod model;
pub mod normalize;
pub mod tokenizer;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyList, PyString};

#[cfg(not(test))]
use pyo3_polars::PolarsAllocator;

use crate::dedup::{DedupPair, DedupSingle, INVALID_KEY};
use crate::model::{
    GenderPrediction, RacePrediction, backend_name, predict_both_one, predict_both_pair_batch,
    predict_gender_one, predict_gender_pair_batch, predict_gender_single_batch, predict_race_one,
    predict_race_pair_batch, predict_race_single_batch,
};
use crate::normalize::{NormalizerScratch, normalize_name, split_full_name, split_full_name_into};

#[cfg(not(test))]
#[global_allocator]
static ALLOC: PolarsAllocator = PolarsAllocator::new();

// ---------------------------------------------------------------------------
// Python helpers for zero-copy sequence extraction & columnar dict scattering
// ---------------------------------------------------------------------------

/// Extract an optional UTF-8 string from a Python object, gracefully handling
/// `None`, `float('nan')` / `np.nan`, and `pandas.NA` / `pandas.NaT` as `None`.
#[inline]
fn extract_opt_str<'a, 'py>(item: &'a Bound<'py, PyAny>) -> PyResult<Option<std::borrow::Cow<'a, str>>> {
    if item.is_none() {
        return Ok(None);
    }
    if let Ok(py_str) = item.cast::<PyString>() {
        return Ok(Some(py_str.to_cow()?));
    }
    if let Ok(py_float) = item.cast::<PyFloat>() {
        if py_float.value().is_nan() {
            return Ok(None);
        }
    }
    // Gracefully treat pandas.NA / pandas.NaT / numpy.nan scalars as missing.
    let type_name = item.get_type().name()?;
    let tn = type_name.to_str()?;
    if matches!(tn, "NAType" | "NaTType") {
        return Ok(None);
    }
    if tn.starts_with("float") {
        if let Ok(v) = item.extract::<f64>() {
            if v.is_nan() {
                return Ok(None);
            }
        }
    }
    // Support numpy.str_ subclasses or custom string-like objects.
    if let Ok(s) = item.extract::<String>() {
        return Ok(Some(std::borrow::Cow::Owned(s)));
    }
    Err(PyTypeError::new_err(format!(
        "expected str or None/NaN/pd.NA, got {tn}"
    )))
}

fn dedup_single_py(items: &Bound<'_, PyAny>) -> PyResult<DedupSingle> {
    let len_hint = items.len().unwrap_or(0);
    let mut scratch = NormalizerScratch::new();
    let mut norm_buf = String::with_capacity(64);
    let est_unique = (len_hint / 8).clamp(16, 65_536);
    let mut map: ahash::AHashMap<String, u32> = ahash::AHashMap::with_capacity(est_unique);
    let mut unique: Vec<String> = Vec::with_capacity(est_unique);
    let mut row_indices: Vec<u32> = Vec::with_capacity(len_hint);
    let mut has_nulls = false;

    for item in items.try_iter()? {
        let item = item?;
        match extract_opt_str(&item)? {
            Some(raw) => {
                scratch.normalize_into(raw.as_ref(), &mut norm_buf);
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

    Ok(DedupSingle {
        unique,
        row_indices,
        has_nulls,
    })
}

fn dedup_pair_py(first: &Bound<'_, PyAny>, last: &Bound<'_, PyAny>) -> PyResult<DedupPair> {
    let first_items: Vec<Option<String>> = {
        let mut v = Vec::with_capacity(first.len().unwrap_or(0));
        for item in first.try_iter()? {
            v.push(extract_opt_str(&item?)?.map(|c| c.into_owned()));
        }
        v
    };
    let last_items: Vec<Option<String>> = {
        let mut v = Vec::with_capacity(last.len().unwrap_or(0));
        for item in last.try_iter()? {
            v.push(extract_opt_str(&item?)?.map(|c| c.into_owned()));
        }
        v
    };
    if first_items.len() != last_items.len() {
        return Err(PyValueError::new_err(format!(
            "first and last sequences must have the same length, got {} vs {}",
            first_items.len(),
            last_items.len()
        )));
    }
    let iter = first_items
        .iter()
        .zip(last_items.iter())
        .map(|(f, l)| (f.as_deref(), l.as_deref()));
    Ok(DedupPair::from_opt_pair_iter(iter, first_items.len()))
}

fn dedup_full_name_py(items: &Bound<'_, PyAny>) -> PyResult<DedupPair> {
    let raw_items: Vec<Option<String>> = {
        let mut v = Vec::with_capacity(items.len().unwrap_or(0));
        for item in items.try_iter()? {
            v.push(extract_opt_str(&item?)?.map(|c| c.into_owned()));
        }
        v
    };
    Ok(DedupPair::from_full_name_iter(
        raw_items.iter().map(|o| o.as_deref()),
        raw_items.len(),
    ))
}

fn gender_pred_to_pydict<'py>(
    py: Python<'py>,
    pred: Option<GenderPrediction>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match pred {
        Some(p) => {
            d.set_item("gender", p.label())?;
            d.set_item("prob_female", p.prob_female)?;
            d.set_item("prob_male", p.prob_male)?;
            d.set_item("confidence", p.confidence())?;
        }
        None => {
            d.set_item("gender", py.None())?;
            d.set_item("prob_female", py.None())?;
            d.set_item("prob_male", py.None())?;
            d.set_item("confidence", py.None())?;
        }
    }
    Ok(d)
}

fn race_pred_to_pydict<'py>(
    py: Python<'py>,
    pred: Option<RacePrediction>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match pred {
        Some(p) => {
            d.set_item("race", p.label())?;
            d.set_item("prob_white", p.probs[0])?;
            d.set_item("prob_black", p.probs[1])?;
            d.set_item("prob_hispanic", p.probs[2])?;
            d.set_item("prob_api", p.probs[3])?;
            d.set_item("prob_other", p.probs[4])?;
            d.set_item("confidence", p.confidence())?;
        }
        None => {
            d.set_item("race", py.None())?;
            d.set_item("prob_white", py.None())?;
            d.set_item("prob_black", py.None())?;
            d.set_item("prob_hispanic", py.None())?;
            d.set_item("prob_api", py.None())?;
            d.set_item("prob_other", py.None())?;
            d.set_item("confidence", py.None())?;
        }
    }
    Ok(d)
}

fn scatter_opt_f32_pylist<'py>(
    py: Python<'py>,
    row_indices: &[u32],
    get_val: impl Fn(usize) -> f32,
) -> PyResult<Bound<'py, PyList>> {
    let vals: Vec<Option<f32>> = row_indices
        .iter()
        .map(|&idx| (idx != INVALID_KEY).then(|| get_val(idx as usize)))
        .collect();
    PyList::new(py, vals)
}

fn scatter_opt_str_pylist<'py>(
    py: Python<'py>,
    row_indices: &[u32],
    get_val: impl Fn(usize) -> &'static str,
) -> PyResult<Bound<'py, PyList>> {
    let vals: Vec<Option<&'static str>> = row_indices
        .iter()
        .map(|&idx| (idx != INVALID_KEY).then(|| get_val(idx as usize)))
        .collect();
    PyList::new(py, vals)
}

fn gender_batch_to_pydict<'py>(
    py: Python<'py>,
    row_indices: &[u32],
    preds: &[GenderPrediction],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "gender",
        scatter_opt_str_pylist(py, row_indices, |i| preds[i].label())?,
    )?;
    d.set_item(
        "prob_female",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].prob_female)?,
    )?;
    d.set_item(
        "prob_male",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].prob_male)?,
    )?;
    d.set_item(
        "confidence",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].confidence())?,
    )?;
    Ok(d)
}

fn race_batch_to_pydict<'py>(
    py: Python<'py>,
    row_indices: &[u32],
    preds: &[RacePrediction],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "race",
        scatter_opt_str_pylist(py, row_indices, |i| preds[i].label())?,
    )?;
    d.set_item(
        "prob_white",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].probs[0])?,
    )?;
    d.set_item(
        "prob_black",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].probs[1])?,
    )?;
    d.set_item(
        "prob_hispanic",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].probs[2])?,
    )?;
    d.set_item(
        "prob_api",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].probs[3])?,
    )?;
    d.set_item(
        "prob_other",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].probs[4])?,
    )?;
    d.set_item(
        "confidence",
        scatter_opt_f32_pylist(py, row_indices, |i| preds[i].confidence())?,
    )?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// Exported PyO3 functions (scalar + fast GIL-free batch for Pandas/Python)
// ---------------------------------------------------------------------------

#[pyfunction]
fn normalize_name_py(name: &str) -> String {
    normalize_name(name)
}

#[pyfunction]
fn split_full_name_py(full_name: &str) -> (String, String) {
    split_full_name(full_name)
}

#[pyfunction]
fn split_full_name_batch_py<'py>(
    py: Python<'py>,
    names: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
    let n = names.len().unwrap_or(0);
    let mut scratch = NormalizerScratch::new();
    let mut f_buf = String::with_capacity(32);
    let mut l_buf = String::with_capacity(32);
    let mut firsts: Vec<Option<String>> = Vec::with_capacity(n);
    let mut lasts: Vec<Option<String>> = Vec::with_capacity(n);

    for item in names.try_iter()? {
        match extract_opt_str(&item?)? {
            Some(raw) => {
                split_full_name_into(&mut scratch, raw.as_ref(), &mut f_buf, &mut l_buf);
                firsts.push((!f_buf.is_empty()).then(|| f_buf.clone()));
                lasts.push((!l_buf.is_empty()).then(|| l_buf.clone()));
            }
            None => {
                firsts.push(None);
                lasts.push(None);
            }
        }
    }

    Ok((PyList::new(py, firsts)?, PyList::new(py, lasts)?))
}

#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None))]
fn predict_gender_scalar<'py>(
    py: Python<'py>,
    first: Option<&str>,
    last: Option<&str>,
    full_name: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nf, nl) = if let Some(full) = full_name {
        split_full_name(full)
    } else {
        let f = first.map(normalize_name).unwrap_or_default();
        let l = last.map(normalize_name).unwrap_or_default();
        (f, l)
    };
    let pred = if nf.is_empty() && nl.is_empty() {
        None
    } else {
        Some(predict_gender_one(
            &nf,
            (!nl.is_empty()).then_some(nl.as_str()),
        ))
    };
    gender_pred_to_pydict(py, pred)
}

#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None))]
fn predict_race_scalar<'py>(
    py: Python<'py>,
    first: Option<&str>,
    last: Option<&str>,
    full_name: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nf, nl) = if let Some(full) = full_name {
        split_full_name(full)
    } else {
        let f = first.map(normalize_name).unwrap_or_default();
        let l = last.map(normalize_name).unwrap_or_default();
        (f, l)
    };
    let pred = if nf.is_empty() && nl.is_empty() {
        None
    } else {
        Some(predict_race_one(&nf, &nl))
    };
    race_pred_to_pydict(py, pred)
}

#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None))]
fn predict_both_scalar<'py>(
    py: Python<'py>,
    first: Option<&str>,
    last: Option<&str>,
    full_name: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nf, nl) = if let Some(full) = full_name {
        split_full_name(full)
    } else {
        let f = first.map(normalize_name).unwrap_or_default();
        let l = last.map(normalize_name).unwrap_or_default();
        (f, l)
    };
    let d = PyDict::new(py);
    if nf.is_empty() && nl.is_empty() {
        for key in [
            "gender",
            "gender_confidence",
            "prob_female",
            "prob_male",
            "race",
            "race_confidence",
            "prob_white",
            "prob_black",
            "prob_hispanic",
            "prob_api",
            "prob_other",
        ] {
            d.set_item(key, py.None())?;
        }
    } else {
        let (g, r) = predict_both_one(&nf, &nl);
        d.set_item("gender", g.label())?;
        d.set_item("prob_female", g.prob_female)?;
        d.set_item("prob_male", g.prob_male)?;
        d.set_item("gender_confidence", g.confidence())?;
        d.set_item("race", r.label())?;
        d.set_item("prob_white", r.probs[0])?;
        d.set_item("prob_black", r.probs[1])?;
        d.set_item("prob_hispanic", r.probs[2])?;
        d.set_item("prob_api", r.probs[3])?;
        d.set_item("prob_other", r.probs[4])?;
        d.set_item("race_confidence", r.confidence())?;
    }
    Ok(d)
}

/// Fast Rust batch gender inference for Python sequences / Pandas Series / NumPy arrays.
/// Returns a dict of columnar lists ready for zero-copy `pd.DataFrame(...)` construction.
#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None))]
fn predict_gender_batch_py<'py>(
    py: Python<'py>,
    first: Option<&Bound<'py, PyAny>>,
    last: Option<&Bound<'py, PyAny>>,
    full_name: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(full) = full_name {
        let dedup = dedup_full_name_py(full)?;
        let preds = py.detach(|| predict_gender_pair_batch(&dedup.unique));
        gender_batch_to_pydict(py, &dedup.row_indices, &preds)
    } else if let (Some(f), Some(l)) = (first, last) {
        let dedup = dedup_pair_py(f, l)?;
        let preds = py.detach(|| predict_gender_pair_batch(&dedup.unique));
        gender_batch_to_pydict(py, &dedup.row_indices, &preds)
    } else if let Some(f) = first {
        let dedup = dedup_single_py(f)?;
        let preds = py.detach(|| predict_gender_single_batch(&dedup.unique));
        gender_batch_to_pydict(py, &dedup.row_indices, &preds)
    } else {
        Err(PyValueError::new_err(
            "provide `first` (with optional `last`) or `full_name`",
        ))
    }
}

/// Fast Rust batch US race/ethnicity inference for Python sequences / Pandas Series / NumPy arrays.
#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None))]
fn predict_race_batch_py<'py>(
    py: Python<'py>,
    first: Option<&Bound<'py, PyAny>>,
    last: Option<&Bound<'py, PyAny>>,
    full_name: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(full) = full_name {
        let dedup = dedup_full_name_py(full)?;
        let preds = py.detach(|| predict_race_pair_batch(&dedup.unique));
        race_batch_to_pydict(py, &dedup.row_indices, &preds)
    } else if let (Some(f), Some(l)) = (first, last) {
        let dedup = dedup_pair_py(f, l)?;
        let preds = py.detach(|| predict_race_pair_batch(&dedup.unique));
        race_batch_to_pydict(py, &dedup.row_indices, &preds)
    } else if let Some(single) = last.or(first) {
        let dedup = dedup_single_py(single)?;
        let preds = py.detach(|| predict_race_single_batch(&dedup.unique));
        race_batch_to_pydict(py, &dedup.row_indices, &preds)
    } else {
        Err(PyValueError::new_err(
            "provide `last`, `(first, last)`, or `full_name`",
        ))
    }
}

/// Fast Rust combined gender + US race/ethnicity batch inference in a single deduplicated pass.
#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None))]
fn predict_both_batch_py<'py>(
    py: Python<'py>,
    first: Option<&Bound<'py, PyAny>>,
    last: Option<&Bound<'py, PyAny>>,
    full_name: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let dedup = if let Some(full) = full_name {
        dedup_full_name_py(full)?
    } else if let (Some(f), Some(l)) = (first, last) {
        dedup_pair_py(f, l)?
    } else if let Some(f) = first {
        // First-name only paired with empty last name
        let raw: Vec<Option<String>> = {
            let mut v = Vec::with_capacity(f.len().unwrap_or(0));
            for item in f.try_iter()? {
                v.push(extract_opt_str(&item?)?.map(|c| c.into_owned()));
            }
            v
        };
        DedupPair::from_opt_pair_iter(raw.iter().map(|o| (o.as_deref(), None)), raw.len())
    } else if let Some(l) = last {
        let raw: Vec<Option<String>> = {
            let mut v = Vec::with_capacity(l.len().unwrap_or(0));
            for item in l.try_iter()? {
                v.push(extract_opt_str(&item?)?.map(|c| c.into_owned()));
            }
            v
        };
        DedupPair::from_opt_pair_iter(raw.iter().map(|o| (None, o.as_deref())), raw.len())
    } else {
        return Err(PyValueError::new_err(
            "provide `first`, `last`, `(first, last)`, or `full_name`",
        ));
    };

    let (gender_preds, race_preds) = py.detach(|| predict_both_pair_batch(&dedup.unique));

    let d = PyDict::new(py);
    let idx = &dedup.row_indices;
    d.set_item("gender", scatter_opt_str_pylist(py, idx, |i| gender_preds[i].label())?)?;
    d.set_item(
        "prob_female",
        scatter_opt_f32_pylist(py, idx, |i| gender_preds[i].prob_female)?,
    )?;
    d.set_item(
        "prob_male",
        scatter_opt_f32_pylist(py, idx, |i| gender_preds[i].prob_male)?,
    )?;
    d.set_item(
        "gender_confidence",
        scatter_opt_f32_pylist(py, idx, |i| gender_preds[i].confidence())?,
    )?;
    d.set_item("race", scatter_opt_str_pylist(py, idx, |i| race_preds[i].label())?)?;
    d.set_item(
        "prob_white",
        scatter_opt_f32_pylist(py, idx, |i| race_preds[i].probs[0])?,
    )?;
    d.set_item(
        "prob_black",
        scatter_opt_f32_pylist(py, idx, |i| race_preds[i].probs[1])?,
    )?;
    d.set_item(
        "prob_hispanic",
        scatter_opt_f32_pylist(py, idx, |i| race_preds[i].probs[2])?,
    )?;
    d.set_item(
        "prob_api",
        scatter_opt_f32_pylist(py, idx, |i| race_preds[i].probs[3])?,
    )?;
    d.set_item(
        "prob_other",
        scatter_opt_f32_pylist(py, idx, |i| race_preds[i].probs[4])?,
    )?;
    d.set_item(
        "race_confidence",
        scatter_opt_f32_pylist(py, idx, |i| race_preds[i].confidence())?,
    )?;
    Ok(d)
}

#[pyfunction]
fn engine_info() -> &'static str {
    backend_name()
}

#[pymodule]
fn _name2demo(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(normalize_name_py, m)?)?;
    m.add_function(wrap_pyfunction!(split_full_name_py, m)?)?;
    m.add_function(wrap_pyfunction!(split_full_name_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(predict_gender_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(predict_race_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(predict_both_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(predict_gender_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(predict_race_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(predict_both_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    Ok(())
}
