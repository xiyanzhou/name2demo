//! `name2demo`: Rust core and Polars/Python bindings for demographic
//! (gender & US race/ethnicity) inference from personal names.

pub mod bifsg;
pub mod dedup;
pub mod expressions;
pub mod geo;
pub mod model;
pub mod normalize;
pub mod tokenizer;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};

#[cfg(not(test))]
use pyo3_polars::PolarsAllocator;

use crate::bifsg::{
    BifsgConfig, BifsgPrediction, CovariateInputs, GeoColumn, GeoInputs, lookup_geo_batch,
    predict_both_geo_one, predict_both_pair_bifsg_batch, predict_race_geo_one,
    predict_race_geoonly_batch, predict_race_pair_bifsg_batch, predict_race_single_bifsg_batch,
    resolve_broadcast_len,
};
use crate::dedup::{DedupPair, DedupSingle, INVALID_KEY};
use crate::geo::{
    GeoMatch, clear_geo_cache, global_geo, global_tracts, set_geo_cache_dir,
};
use crate::model::{
    GenderPrediction, RacePrediction, backend_name, predict_both_pair_batch, predict_gender_one,
    predict_gender_pair_batch, predict_gender_single_batch, predict_race_pair_batch,
    predict_race_single_batch,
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

fn float_to_geo_cow(v: f64) -> PyResult<Option<Cow<'static, str>>> {
    if !v.is_finite() {
        return Ok(None);
    }
    if v == 0.0 {
        return Ok(Some(Cow::Borrowed("0")));
    }
    if v.fract() == 0.0 && v >= 0.0 && v < 1e15 {
        return Ok(Some(Cow::Owned((v as u64).to_string())));
    }
    Ok(Some(Cow::Owned(v.to_string())))
}

/// Extract an optional geographic code string from Python `str`, `int`, `float`,
/// `None`, `NaN`, or `pandas.NA` / `pandas.NaT`.
#[inline]
fn extract_opt_geo_str<'a, 'py>(item: &'a Bound<'py, PyAny>) -> PyResult<Option<Cow<'a, str>>> {
    if item.is_none() {
        return Ok(None);
    }
    if item.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "expected str, int, float, or None/NaN/pd.NA, got bool",
        ));
    }
    if let Ok(py_str) = item.cast::<PyString>() {
        return Ok(Some(py_str.to_cow()?));
    }
    if let Ok(py_int) = item.cast::<PyInt>() {
        let v: i128 = py_int.extract()?;
        return Ok(Some(Cow::Owned(v.to_string())));
    }
    if let Ok(py_float) = item.cast::<PyFloat>() {
        return float_to_geo_cow(py_float.value());
    }
    let type_name = item.get_type().name()?;
    let tn = type_name.to_str()?;
    if matches!(tn, "NAType" | "NaTType") {
        return Ok(None);
    }
    if tn.starts_with("float") {
        if let Ok(v) = item.extract::<f64>() {
            return float_to_geo_cow(v);
        }
    }
    if tn.starts_with("int") || tn.starts_with("uint") {
        if let Ok(v) = item.extract::<i128>() {
            return Ok(Some(Cow::Owned(v.to_string())));
        }
    }
    if let Ok(s) = item.extract::<String>() {
        return Ok(Some(Cow::Owned(s)));
    }
    Err(PyTypeError::new_err(format!(
        "expected str, int, float, or None/NaN/pd.NA, got {tn}"
    )))
}

enum PyGeoCol {
    Empty,
    Scalar(Option<String>),
    Vec(Vec<Option<String>>),
}

impl PyGeoCol {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    fn from_py_arg(arg: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(obj) = arg else {
            return Ok(Self::Empty);
        };
        if obj.is_none() {
            return Ok(Self::Empty);
        }
        if obj.is_instance_of::<PyDict>() {
            return Err(PyTypeError::new_err(
                "expected str, int, float, None, or sequence for geographic argument, got dict",
            ));
        }
        if obj.is_instance_of::<PyString>()
            || obj.is_instance_of::<pyo3::types::PyBytes>()
            || !obj.hasattr("__iter__")?
        {
            let s = extract_opt_geo_str(obj)?.map(|c| c.into_owned());
            return Ok(Self::Scalar(s));
        }
        if let Ok(ndim_attr) = obj.getattr("ndim") {
            if let Ok(0) = ndim_attr.extract::<usize>() {
                let scalar_item = obj.call_method0("item")?;
                let s = extract_opt_geo_str(&scalar_item)?.map(|c| c.into_owned());
                return Ok(Self::Scalar(s));
            }
        }
        let mut items = Vec::with_capacity(obj.len().unwrap_or(0));
        for item in obj.try_iter()? {
            items.push(extract_opt_geo_str(&item?)?.map(|c| c.into_owned()));
        }
        Ok(Self::Vec(items))
    }
}

impl GeoColumn for PyGeoCol {
    #[inline]
    fn geo_len(&self) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::Scalar(_) => Some(1),
            Self::Vec(v) => Some(v.len()),
        }
    }

    #[inline]
    fn geo_get(&self, row: usize) -> Option<&str> {
        match self {
            Self::Empty => None,
            Self::Scalar(o) => o.as_deref(),
            Self::Vec(v) => {
                if v.len() == 1 {
                    v[0].as_deref()
                } else {
                    v.get(row).and_then(|o| o.as_deref())
                }
            }
        }
    }
}

struct PyGeoCovCols {
    zip: PyGeoCol,
    county: PyGeoCol,
    state: PyGeoCol,
    tract: PyGeoCol,
    block_group: PyGeoCol,
    block: PyGeoCol,
    age: PyGeoCol,
    sex: PyGeoCol,
    party: PyGeoCol,
}

impl PyGeoCovCols {
    #[allow(clippy::too_many_arguments)]
    fn from_py_args(
        zip: Option<&Bound<'_, PyAny>>,
        county: Option<&Bound<'_, PyAny>>,
        state: Option<&Bound<'_, PyAny>>,
        tract: Option<&Bound<'_, PyAny>>,
        block_group: Option<&Bound<'_, PyAny>>,
        block: Option<&Bound<'_, PyAny>>,
        age: Option<&Bound<'_, PyAny>>,
        sex: Option<&Bound<'_, PyAny>>,
        party: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            zip: PyGeoCol::from_py_arg(zip)?,
            county: PyGeoCol::from_py_arg(county)?,
            state: PyGeoCol::from_py_arg(state)?,
            tract: PyGeoCol::from_py_arg(tract)?,
            block_group: PyGeoCol::from_py_arg(block_group)?,
            block: PyGeoCol::from_py_arg(block)?,
            age: PyGeoCol::from_py_arg(age)?,
            sex: PyGeoCol::from_py_arg(sex)?,
            party: PyGeoCol::from_py_arg(party)?,
        })
    }

    #[inline]
    fn all_geo_empty(&self) -> bool {
        self.zip.is_empty()
            && self.county.is_empty()
            && self.state.is_empty()
            && self.tract.is_empty()
            && self.block_group.is_empty()
            && self.block.is_empty()
    }

    #[inline]
    fn all_geo_cov_empty(&self) -> bool {
        self.all_geo_empty()
            && self.age.is_empty()
            && self.sex.is_empty()
            && self.party.is_empty()
    }

    #[inline]
    fn as_geo_inputs(&self) -> GeoInputs<'_> {
        GeoInputs {
            zip: &self.zip,
            county: &self.county,
            state: &self.state,
            tract: &self.tract,
            block_group: &self.block_group,
            block: &self.block,
        }
    }

    #[inline]
    fn as_cov_inputs(&self) -> CovariateInputs<'_> {
        CovariateInputs {
            age: &self.age,
            sex: &self.sex,
            party: &self.party,
        }
    }

    fn resolve_len(&self, base_len: Option<usize>) -> PyResult<usize> {
        let mut lens = Vec::with_capacity(10);
        if let Some(n) = base_len {
            lens.push(n);
        }
        for col in [
            &self.zip,
            &self.county,
            &self.state,
            &self.tract,
            &self.block_group,
            &self.block,
            &self.age,
            &self.sex,
            &self.party,
        ] {
            if let Some(l) = col.geo_len() {
                lens.push(l);
            }
        }
        resolve_broadcast_len(&lens).map_err(PyValueError::new_err)
    }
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
    let len_f = first_items.len();
    let len_l = last_items.len();
    let n = resolve_broadcast_len(&[len_f, len_l]).map_err(|_| {
        PyValueError::new_err(format!(
            "first and last sequences must have the same length, got {} vs {}",
            len_f, len_l
        ))
    })?;
    if n == 0 {
        return Ok(DedupPair {
            unique: Vec::new(),
            row_indices: Vec::new(),
            has_nulls: false,
        });
    }
    if len_f == len_l {
        let iter = first_items
            .iter()
            .zip(last_items.iter())
            .map(|(f, l)| (f.as_deref(), l.as_deref()));
        Ok(DedupPair::from_opt_pair_iter(iter, n))
    } else if len_f == 1 {
        let sf = first_items[0].as_deref();
        Ok(DedupPair::from_opt_pair_iter(
            last_items.iter().map(|l| (sf, l.as_deref())),
            n,
        ))
    } else {
        let sl = last_items[0].as_deref();
        Ok(DedupPair::from_opt_pair_iter(
            first_items.iter().map(|f| (f.as_deref(), sl)),
            n,
        ))
    }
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
    pred: Option<BifsgPrediction>,
    include_geo_level: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match pred {
        Some(bp) => {
            let p = bp.race;
            d.set_item("race", p.label())?;
            d.set_item("prob_white", p.probs[0])?;
            d.set_item("prob_black", p.probs[1])?;
            d.set_item("prob_hispanic", p.probs[2])?;
            d.set_item("prob_api", p.probs[3])?;
            d.set_item("prob_other", p.probs[4])?;
            d.set_item("confidence", p.confidence())?;
            if include_geo_level {
                d.set_item("geo_level", bp.geo_level.as_str())?;
            }
        }
        None => {
            d.set_item("race", py.None())?;
            d.set_item("prob_white", py.None())?;
            d.set_item("prob_black", py.None())?;
            d.set_item("prob_hispanic", py.None())?;
            d.set_item("prob_api", py.None())?;
            d.set_item("prob_other", py.None())?;
            d.set_item("confidence", py.None())?;
            if include_geo_level {
                d.set_item("geo_level", py.None())?;
            }
        }
    }
    Ok(d)
}

fn geo_match_to_pydict<'py>(
    py: Python<'py>,
    gm: Option<GeoMatch>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match gm {
        Some(m) => {
            let p = m.record.raw_probs_f32();
            d.set_item("geo_level", m.level.as_str())?;
            d.set_item("geo_code", m.formatted_code())?;
            d.set_item("pop18", m.record.pop18)?;
            d.set_item("prob_white", p[0])?;
            d.set_item("prob_black", p[1])?;
            d.set_item("prob_hispanic", p[2])?;
            d.set_item("prob_api", p[3])?;
            d.set_item("prob_other", p[4])?;
        }
        None => {
            for key in [
                "geo_level",
                "geo_code",
                "pop18",
                "prob_white",
                "prob_black",
                "prob_hispanic",
                "prob_api",
                "prob_other",
            ] {
                d.set_item(key, py.None())?;
            }
        }
    }
    Ok(d)
}

fn geo_batch_to_pydict<'py>(
    py: Python<'py>,
    matches: &[Option<GeoMatch>],
) -> PyResult<Bound<'py, PyDict>> {
    let n = matches.len();
    let mut levels: Vec<Option<&'static str>> = Vec::with_capacity(n);
    let mut codes: Vec<Option<String>> = Vec::with_capacity(n);
    let mut pops: Vec<Option<u32>> = Vec::with_capacity(n);
    let mut pw: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut pb: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut ph: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut pa: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut po: Vec<Option<f32>> = Vec::with_capacity(n);

    for opt_m in matches {
        match opt_m {
            Some(m) => {
                let p = m.record.raw_probs_f32();
                levels.push(Some(m.level.as_str()));
                codes.push(Some(m.formatted_code()));
                pops.push(Some(m.record.pop18));
                pw.push(Some(p[0]));
                pb.push(Some(p[1]));
                ph.push(Some(p[2]));
                pa.push(Some(p[3]));
                po.push(Some(p[4]));
            }
            None => {
                levels.push(None);
                codes.push(None);
                pops.push(None);
                pw.push(None);
                pb.push(None);
                ph.push(None);
                pa.push(None);
                po.push(None);
            }
        }
    }

    let d = PyDict::new(py);
    d.set_item("geo_level", PyList::new(py, levels)?)?;
    d.set_item("geo_code", PyList::new(py, codes)?)?;
    d.set_item("pop18", PyList::new(py, pops)?)?;
    d.set_item("prob_white", PyList::new(py, pw)?)?;
    d.set_item("prob_black", PyList::new(py, pb)?)?;
    d.set_item("prob_hispanic", PyList::new(py, ph)?)?;
    d.set_item("prob_api", PyList::new(py, pa)?)?;
    d.set_item("prob_other", PyList::new(py, po)?)?;
    Ok(d)
}

fn append_bifsg_race_to_pydict<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    preds: &[Option<BifsgPrediction>],
    conf_key: &str,
    include_geo_level: bool,
) -> PyResult<()> {
    let n = preds.len();
    let mut labels: Vec<Option<&'static str>> = Vec::with_capacity(n);
    let mut pw: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut pb: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut ph: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut pa: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut po: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut pc: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut gl: Vec<Option<&'static str>> = if include_geo_level {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };

    for opt_p in preds {
        match opt_p {
            Some(bp) => {
                labels.push(Some(bp.race.label()));
                pw.push(Some(bp.race.probs[0]));
                pb.push(Some(bp.race.probs[1]));
                ph.push(Some(bp.race.probs[2]));
                pa.push(Some(bp.race.probs[3]));
                po.push(Some(bp.race.probs[4]));
                pc.push(Some(bp.race.confidence()));
                if include_geo_level {
                    gl.push(Some(bp.geo_level.as_str()));
                }
            }
            None => {
                labels.push(None);
                pw.push(None);
                pb.push(None);
                ph.push(None);
                pa.push(None);
                po.push(None);
                pc.push(None);
                if include_geo_level {
                    gl.push(None);
                }
            }
        }
    }

    d.set_item("race", PyList::new(py, labels)?)?;
    d.set_item("prob_white", PyList::new(py, pw)?)?;
    d.set_item("prob_black", PyList::new(py, pb)?)?;
    d.set_item("prob_hispanic", PyList::new(py, ph)?)?;
    d.set_item("prob_api", PyList::new(py, pa)?)?;
    d.set_item("prob_other", PyList::new(py, po)?)?;
    d.set_item(conf_key, PyList::new(py, pc)?)?;
    if include_geo_level {
        d.set_item("geo_level", PyList::new(py, gl)?)?;
    }
    Ok(())
}

fn append_gender_to_pydict<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    n: usize,
    row_indices: &[u32],
    preds: &[GenderPrediction],
    conf_key: &str,
) -> PyResult<()> {
    if n == 0 {
        let empty_str: Vec<Option<&'static str>> = Vec::new();
        let empty_f32: Vec<Option<f32>> = Vec::new();
        d.set_item("gender", PyList::new(py, &empty_str)?)?;
        d.set_item("prob_female", PyList::new(py, &empty_f32)?)?;
        d.set_item("prob_male", PyList::new(py, &empty_f32)?)?;
        d.set_item(conf_key, PyList::new(py, &empty_f32)?)?;
        return Ok(());
    }
    let expanded: Cow<'_, [u32]> = if row_indices.len() == 1 && n > 1 {
        Cow::Owned(vec![row_indices[0]; n])
    } else {
        Cow::Borrowed(row_indices)
    };
    d.set_item(
        "gender",
        scatter_opt_str_pylist(py, &expanded, |i| preds[i].label())?,
    )?;
    d.set_item(
        "prob_female",
        scatter_opt_f32_pylist(py, &expanded, |i| preds[i].prob_female)?,
    )?;
    d.set_item(
        "prob_male",
        scatter_opt_f32_pylist(py, &expanded, |i| preds[i].prob_male)?,
    )?;
    d.set_item(
        conf_key,
        scatter_opt_f32_pylist(py, &expanded, |i| preds[i].confidence())?,
    )?;
    Ok(())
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
fn geo_info_py() -> (usize, usize, usize, usize) {
    let g = global_geo();
    let t = global_tracts();
    (
        g.state_count(),
        g.county_count(),
        g.zcta_count(),
        t.tract_count(),
    )
}

#[pyfunction]
#[pyo3(signature = (path=None))]
fn set_geo_cache_dir_py(path: Option<PathBuf>) {
    set_geo_cache_dir(path);
}

#[pyfunction]
fn clear_geo_cache_py() {
    clear_geo_cache();
}

#[pyfunction]
#[pyo3(signature = (zip=None, county=None, state=None, tract=None, block_group=None, block=None))]
fn lookup_geo_scalar<'py>(
    py: Python<'py>,
    zip: Option<&Bound<'py, PyAny>>,
    county: Option<&Bound<'py, PyAny>>,
    state: Option<&Bound<'py, PyAny>>,
    tract: Option<&Bound<'py, PyAny>>,
    block_group: Option<&Bound<'py, PyAny>>,
    block: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let z = zip.map(extract_opt_geo_str).transpose()?.flatten();
    let c = county.map(extract_opt_geo_str).transpose()?.flatten();
    let s = state.map(extract_opt_geo_str).transpose()?.flatten();
    let t = tract.map(extract_opt_geo_str).transpose()?.flatten();
    let bg = block_group.map(extract_opt_geo_str).transpose()?.flatten();
    let blk = block.map(extract_opt_geo_str).transpose()?.flatten();
    let gm = global_geo().lookup(
        z.as_deref(),
        c.as_deref(),
        s.as_deref(),
        t.as_deref(),
        bg.as_deref(),
        blk.as_deref(),
    );
    geo_match_to_pydict(py, gm)
}

#[pyfunction]
#[pyo3(signature = (zip=None, county=None, state=None, tract=None, block_group=None, block=None))]
fn lookup_geo_batch_py<'py>(
    py: Python<'py>,
    zip: Option<&Bound<'py, PyAny>>,
    county: Option<&Bound<'py, PyAny>>,
    state: Option<&Bound<'py, PyAny>>,
    tract: Option<&Bound<'py, PyAny>>,
    block_group: Option<&Bound<'py, PyAny>>,
    block: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cols = PyGeoCovCols::from_py_args(
        zip,
        county,
        state,
        tract,
        block_group,
        block,
        None,
        None,
        None,
    )?;
    if cols.all_geo_empty() {
        return Err(PyValueError::new_err(
            "provide at least one of `zip`, `county`, `state`, `tract`, `block_group`, or `block`",
        ));
    }
    let n = cols.resolve_len(None)?;
    let matches = py.detach(|| lookup_geo_batch(n, cols.as_geo_inputs()));
    geo_batch_to_pydict(py, &matches)
}

#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None, zip=None, county=None, state=None, tract=None, block_group=None, block=None, age=None, sex=None, party=None, prior=None, smoothing=None, include_geo_level=false, party_priors=None))]
#[allow(clippy::too_many_arguments)]
fn predict_race_scalar<'py>(
    py: Python<'py>,
    first: Option<&str>,
    last: Option<&str>,
    full_name: Option<&str>,
    zip: Option<&Bound<'py, PyAny>>,
    county: Option<&Bound<'py, PyAny>>,
    state: Option<&Bound<'py, PyAny>>,
    tract: Option<&Bound<'py, PyAny>>,
    block_group: Option<&Bound<'py, PyAny>>,
    block: Option<&Bound<'py, PyAny>>,
    age: Option<&Bound<'py, PyAny>>,
    sex: Option<&Bound<'py, PyAny>>,
    party: Option<&Bound<'py, PyAny>>,
    prior: Option<[f64; 5]>,
    smoothing: Option<f64>,
    include_geo_level: bool,
    party_priors: Option<BTreeMap<String, [f64; 5]>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = BifsgConfig::new(prior, smoothing, party_priors).map_err(PyValueError::new_err)?;
    let z = zip.map(extract_opt_geo_str).transpose()?.flatten();
    let c = county.map(extract_opt_geo_str).transpose()?.flatten();
    let s = state.map(extract_opt_geo_str).transpose()?.flatten();
    let t = tract.map(extract_opt_geo_str).transpose()?.flatten();
    let bg = block_group.map(extract_opt_geo_str).transpose()?.flatten();
    let blk = block.map(extract_opt_geo_str).transpose()?.flatten();
    let a = age.map(extract_opt_geo_str).transpose()?.flatten();
    let sx = sex.map(extract_opt_geo_str).transpose()?.flatten();
    let pt = party.map(extract_opt_geo_str).transpose()?.flatten();

    let (nf, nl) = if let Some(full) = full_name {
        split_full_name(full)
    } else {
        let f = first.map(normalize_name).unwrap_or_default();
        let l = last.map(normalize_name).unwrap_or_default();
        (f, l)
    };
    let pred = predict_race_geo_one(
        &nf,
        &nl,
        z.as_deref(),
        c.as_deref(),
        s.as_deref(),
        t.as_deref(),
        bg.as_deref(),
        blk.as_deref(),
        a.as_deref(),
        sx.as_deref(),
        pt.as_deref(),
        &cfg,
    );
    race_pred_to_pydict(py, pred, include_geo_level)
}

#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None, zip=None, county=None, state=None, tract=None, block_group=None, block=None, age=None, sex=None, party=None, prior=None, smoothing=None, include_geo_level=false, party_priors=None))]
#[allow(clippy::too_many_arguments)]
fn predict_both_scalar<'py>(
    py: Python<'py>,
    first: Option<&str>,
    last: Option<&str>,
    full_name: Option<&str>,
    zip: Option<&Bound<'py, PyAny>>,
    county: Option<&Bound<'py, PyAny>>,
    state: Option<&Bound<'py, PyAny>>,
    tract: Option<&Bound<'py, PyAny>>,
    block_group: Option<&Bound<'py, PyAny>>,
    block: Option<&Bound<'py, PyAny>>,
    age: Option<&Bound<'py, PyAny>>,
    sex: Option<&Bound<'py, PyAny>>,
    party: Option<&Bound<'py, PyAny>>,
    prior: Option<[f64; 5]>,
    smoothing: Option<f64>,
    include_geo_level: bool,
    party_priors: Option<BTreeMap<String, [f64; 5]>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = BifsgConfig::new(prior, smoothing, party_priors).map_err(PyValueError::new_err)?;
    let z = zip.map(extract_opt_geo_str).transpose()?.flatten();
    let c = county.map(extract_opt_geo_str).transpose()?.flatten();
    let s = state.map(extract_opt_geo_str).transpose()?.flatten();
    let t = tract.map(extract_opt_geo_str).transpose()?.flatten();
    let bg = block_group.map(extract_opt_geo_str).transpose()?.flatten();
    let blk = block.map(extract_opt_geo_str).transpose()?.flatten();
    let a = age.map(extract_opt_geo_str).transpose()?.flatten();
    let sx = sex.map(extract_opt_geo_str).transpose()?.flatten();
    let pt = party.map(extract_opt_geo_str).transpose()?.flatten();

    let (nf, nl) = if let Some(full) = full_name {
        split_full_name(full)
    } else {
        let f = first.map(normalize_name).unwrap_or_default();
        let l = last.map(normalize_name).unwrap_or_default();
        (f, l)
    };
    let (gender_opt, race_opt) = predict_both_geo_one(
        &nf,
        &nl,
        z.as_deref(),
        c.as_deref(),
        s.as_deref(),
        t.as_deref(),
        bg.as_deref(),
        blk.as_deref(),
        a.as_deref(),
        sx.as_deref(),
        pt.as_deref(),
        &cfg,
    );

    let d = PyDict::new(py);
    match gender_opt {
        Some(g) => {
            d.set_item("gender", g.label())?;
            d.set_item("prob_female", g.prob_female)?;
            d.set_item("prob_male", g.prob_male)?;
            d.set_item("gender_confidence", g.confidence())?;
        }
        None => {
            d.set_item("gender", py.None())?;
            d.set_item("prob_female", py.None())?;
            d.set_item("prob_male", py.None())?;
            d.set_item("gender_confidence", py.None())?;
        }
    }
    match race_opt {
        Some(bp) => {
            let r = bp.race;
            d.set_item("race", r.label())?;
            d.set_item("prob_white", r.probs[0])?;
            d.set_item("prob_black", r.probs[1])?;
            d.set_item("prob_hispanic", r.probs[2])?;
            d.set_item("prob_api", r.probs[3])?;
            d.set_item("prob_other", r.probs[4])?;
            d.set_item("race_confidence", r.confidence())?;
            if include_geo_level {
                d.set_item("geo_level", bp.geo_level.as_str())?;
            }
        }
        None => {
            d.set_item("race", py.None())?;
            d.set_item("prob_white", py.None())?;
            d.set_item("prob_black", py.None())?;
            d.set_item("prob_hispanic", py.None())?;
            d.set_item("prob_api", py.None())?;
            d.set_item("prob_other", py.None())?;
            d.set_item("race_confidence", py.None())?;
            if include_geo_level {
                d.set_item("geo_level", py.None())?;
            }
        }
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

/// Fast Rust batch US race/ethnicity inference (with optional BIFSG/BISG/geo-only Bayesian fusion)
/// for Python sequences / Pandas Series / NumPy arrays.
#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None, zip=None, county=None, state=None, tract=None, block_group=None, block=None, age=None, sex=None, party=None, prior=None, smoothing=None, include_geo_level=false, party_priors=None))]
#[allow(clippy::too_many_arguments)]
fn predict_race_batch_py<'py>(
    py: Python<'py>,
    first: Option<&Bound<'py, PyAny>>,
    last: Option<&Bound<'py, PyAny>>,
    full_name: Option<&Bound<'py, PyAny>>,
    zip: Option<&Bound<'py, PyAny>>,
    county: Option<&Bound<'py, PyAny>>,
    state: Option<&Bound<'py, PyAny>>,
    tract: Option<&Bound<'py, PyAny>>,
    block_group: Option<&Bound<'py, PyAny>>,
    block: Option<&Bound<'py, PyAny>>,
    age: Option<&Bound<'py, PyAny>>,
    sex: Option<&Bound<'py, PyAny>>,
    party: Option<&Bound<'py, PyAny>>,
    prior: Option<[f64; 5]>,
    smoothing: Option<f64>,
    include_geo_level: bool,
    party_priors: Option<BTreeMap<String, [f64; 5]>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = BifsgConfig::new(prior, smoothing, party_priors).map_err(PyValueError::new_err)?;
    let cols =
        PyGeoCovCols::from_py_args(zip, county, state, tract, block_group, block, age, sex, party)?;

    let fast_no_geo = cols.all_geo_cov_empty() && cfg.prior.is_none() && !include_geo_level;

    if fast_no_geo {
        if let Some(full) = full_name {
            let dedup = dedup_full_name_py(full)?;
            let preds = py.detach(|| predict_race_pair_batch(&dedup.unique));
            return race_batch_to_pydict(py, &dedup.row_indices, &preds);
        } else if let (Some(f), Some(l)) = (first, last) {
            let dedup = dedup_pair_py(f, l)?;
            let preds = py.detach(|| predict_race_pair_batch(&dedup.unique));
            return race_batch_to_pydict(py, &dedup.row_indices, &preds);
        } else if let Some(single) = last.or(first) {
            let dedup = dedup_single_py(single)?;
            let preds = py.detach(|| predict_race_single_batch(&dedup.unique));
            return race_batch_to_pydict(py, &dedup.row_indices, &preds);
        } else {
            return Err(PyValueError::new_err(
                "provide `last`, `(first, last)`, `full_name`, or geographic/covariate column(s)",
            ));
        }
    }

    let preds = if let Some(full) = full_name {
        let dedup = dedup_full_name_py(full)?;
        let n = cols.resolve_len(Some(dedup.row_indices.len()))?;
        py.detach(|| {
            predict_race_pair_bifsg_batch(
                &dedup,
                n,
                cols.as_geo_inputs(),
                cols.as_cov_inputs(),
                &cfg,
            )
        })
    } else if let (Some(f), Some(l)) = (first, last) {
        let dedup = dedup_pair_py(f, l)?;
        let n = cols.resolve_len(Some(dedup.row_indices.len()))?;
        py.detach(|| {
            predict_race_pair_bifsg_batch(
                &dedup,
                n,
                cols.as_geo_inputs(),
                cols.as_cov_inputs(),
                &cfg,
            )
        })
    } else if let Some(single) = last.or(first) {
        let dedup = dedup_single_py(single)?;
        let n = cols.resolve_len(Some(dedup.row_indices.len()))?;
        py.detach(|| {
            predict_race_single_bifsg_batch(
                &dedup,
                n,
                cols.as_geo_inputs(),
                cols.as_cov_inputs(),
                &cfg,
            )
        })
    } else if !cols.all_geo_cov_empty() {
        let n = cols.resolve_len(None)?;
        py.detach(|| {
            predict_race_geoonly_batch(n, cols.as_geo_inputs(), cols.as_cov_inputs(), &cfg)
        })
    } else {
        return Err(PyValueError::new_err(
            "provide `last`, `(first, last)`, `full_name`, or geographic/covariate column(s)",
        ));
    };

    let d = PyDict::new(py);
    append_bifsg_race_to_pydict(py, &d, &preds, "confidence", include_geo_level)?;
    Ok(d)
}

/// Fast Rust combined gender + US race/ethnicity batch inference (with optional BIFSG fusion)
/// in a single deduplicated pass.
#[pyfunction]
#[pyo3(signature = (first=None, last=None, full_name=None, zip=None, county=None, state=None, tract=None, block_group=None, block=None, age=None, sex=None, party=None, prior=None, smoothing=None, include_geo_level=false, party_priors=None))]
#[allow(clippy::too_many_arguments)]
fn predict_both_batch_py<'py>(
    py: Python<'py>,
    first: Option<&Bound<'py, PyAny>>,
    last: Option<&Bound<'py, PyAny>>,
    full_name: Option<&Bound<'py, PyAny>>,
    zip: Option<&Bound<'py, PyAny>>,
    county: Option<&Bound<'py, PyAny>>,
    state: Option<&Bound<'py, PyAny>>,
    tract: Option<&Bound<'py, PyAny>>,
    block_group: Option<&Bound<'py, PyAny>>,
    block: Option<&Bound<'py, PyAny>>,
    age: Option<&Bound<'py, PyAny>>,
    sex: Option<&Bound<'py, PyAny>>,
    party: Option<&Bound<'py, PyAny>>,
    prior: Option<[f64; 5]>,
    smoothing: Option<f64>,
    include_geo_level: bool,
    party_priors: Option<BTreeMap<String, [f64; 5]>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = BifsgConfig::new(prior, smoothing, party_priors).map_err(PyValueError::new_err)?;
    let cols =
        PyGeoCovCols::from_py_args(zip, county, state, tract, block_group, block, age, sex, party)?;

    let has_name = full_name.is_some() || first.is_some() || last.is_some();
    if !has_name {
        if cols.all_geo_cov_empty() {
            return Err(PyValueError::new_err(
                "provide `first`, `last`, `(first, last)`, `full_name`, or geographic/covariate column(s)",
            ));
        }
        let n = cols.resolve_len(None)?;
        let race_preds = py.detach(|| {
            predict_race_geoonly_batch(n, cols.as_geo_inputs(), cols.as_cov_inputs(), &cfg)
        });
        let d = PyDict::new(py);
        let null_idx = vec![INVALID_KEY; n];
        append_gender_to_pydict(py, &d, n, &null_idx, &[], "gender_confidence")?;
        append_bifsg_race_to_pydict(py, &d, &race_preds, "race_confidence", include_geo_level)?;
        return Ok(d);
    }

    let dedup = if let Some(full) = full_name {
        dedup_full_name_py(full)?
    } else if let (Some(f), Some(l)) = (first, last) {
        dedup_pair_py(f, l)?
    } else if let Some(f) = first {
        let raw: Vec<Option<String>> = {
            let mut v = Vec::with_capacity(f.len().unwrap_or(0));
            for item in f.try_iter()? {
                v.push(extract_opt_str(&item?)?.map(|c| c.into_owned()));
            }
            v
        };
        DedupPair::from_opt_pair_iter(raw.iter().map(|o| (o.as_deref(), None)), raw.len())
    } else {
        let l = last.expect("checked has_name");
        let raw: Vec<Option<String>> = {
            let mut v = Vec::with_capacity(l.len().unwrap_or(0));
            for item in l.try_iter()? {
                v.push(extract_opt_str(&item?)?.map(|c| c.into_owned()));
            }
            v
        };
        DedupPair::from_opt_pair_iter(raw.iter().map(|o| (None, o.as_deref())), raw.len())
    };

    let fast_no_geo = cols.all_geo_cov_empty() && cfg.prior.is_none() && !include_geo_level;

    let d = PyDict::new(py);
    if fast_no_geo {
        let (gender_preds, race_preds) = py.detach(|| predict_both_pair_batch(&dedup.unique));
        let idx = &dedup.row_indices;
        append_gender_to_pydict(py, &d, idx.len(), idx, &gender_preds, "gender_confidence")?;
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
    } else {
        let n = cols.resolve_len(Some(dedup.row_indices.len()))?;
        let (gender_preds, race_preds) = py.detach(|| {
            predict_both_pair_bifsg_batch(
                &dedup,
                n,
                cols.as_geo_inputs(),
                cols.as_cov_inputs(),
                &cfg,
            )
        });
        append_gender_to_pydict(
            py,
            &d,
            n,
            &dedup.row_indices,
            &gender_preds,
            "gender_confidence",
        )?;
        append_bifsg_race_to_pydict(py, &d, &race_preds, "race_confidence", include_geo_level)?;
    }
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
    m.add_function(wrap_pyfunction!(geo_info_py, m)?)?;
    m.add_function(wrap_pyfunction!(set_geo_cache_dir_py, m)?)?;
    m.add_function(wrap_pyfunction!(clear_geo_cache_py, m)?)?;
    m.add_function(wrap_pyfunction!(lookup_geo_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(lookup_geo_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    Ok(())
}
