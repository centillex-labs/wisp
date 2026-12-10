//! Weight-dump and weight-study forensics: streaming GGUF/SafeTensors inspection,
//! sharded HF checkpoint support, model diffing, layer pathway scanning, row slicing,
//! weight health statistics, and JSON/JSONL/NPY export.

use crate::builtins::{arr, num, opts, string};
use crate::gguf::{f32_to_f16_exact, type_name, Gguf};
use crate::interp::{err, Interp, R};
use crate::net::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use crate::tensor::{Tag, Tensor};
use crate::value::Value;
use indexmap::IndexMap;
use rayon::prelude::*;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde_json::{Map as JMap, Number as JNum, Value as JVal};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use wisp_syntax::Span;

pub const NAMES: &[&str] = &[
    // GGUF fast forensics
    "gguf_read_rows",
    "gguf_summary",
    "gguf_diff",
    "gguf_pathway_scan",
    // SafeTensors full suite (single file + sharded HF directory)
    "safetensors_names",
    "safetensors_info",
    "safetensors_read_rows",
    "safetensors_write",
    "safetensors_diff",
    // Weight-space linear algebra & health stats
    "row_norm",
    "col_norm",
    "cos_sim",
    "weight_stats",
    // Structured dump / export
    "json_write",
    "jsonl_write",
    "npy_read",
    "npy_write",
];

// ============================================================================
// 1. SafeTensors Sharded Index Resolution & Decoding Helpers
// ============================================================================

/// Resolves a `.safetensors` file, `model.safetensors.index.json`, or HF model directory
/// into a map of `tensor_name -> shard_file_path` (preserving deterministic order).
pub(crate) fn resolve_safetensors_map(path_str: &str) -> Result<BTreeMap<String, PathBuf>, String> {
    let p = Path::new(path_str);
    if !p.exists() {
        return Err(format!("{path_str}: path does not exist"));
    }
    if p.is_dir() {
        let idx = p.join("model.safetensors.index.json");
        if idx.is_file() {
            return parse_safetensors_index(&idx);
        }
        let single = p.join("model.safetensors");
        if single.is_file() {
            return names_in_single_safetensors(&single);
        }
        // Scan directory for *.safetensors files
        let mut out = BTreeMap::new();
        let mut shards: Vec<PathBuf> = fs::read_dir(p)
            .map_err(|e| format!("{path_str}: {e}"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        shards.sort();
        if shards.is_empty() {
            return Err(format!("{path_str}: no .safetensors files found in directory"));
        }
        for shard in shards {
            for (k, v) in names_in_single_safetensors(&shard)? {
                out.insert(k, v);
            }
        }
        return Ok(out);
    }
    if p.file_name().and_then(|s| s.to_str()) == Some("model.safetensors.index.json")
        || p.extension().and_then(|s| s.to_str()) == Some("json")
    {
        return parse_safetensors_index(p);
    }
    names_in_single_safetensors(p)
}

fn parse_safetensors_index(idx_path: &Path) -> Result<BTreeMap<String, PathBuf>, String> {
    let dir = idx_path.parent().unwrap_or_else(|| Path::new("."));
    let text = fs::read_to_string(idx_path)
        .map_err(|e| format!("{}: {e}", idx_path.display()))?;
    let j: JVal = serde_json::from_str(&text)
        .map_err(|e| format!("{}: invalid index JSON: {e}", idx_path.display()))?;
    let wm = j
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| format!("{}: missing 'weight_map' object", idx_path.display()))?;
    let mut out = BTreeMap::new();
    for (k, v) in wm {
        let shard_name = v
            .as_str()
            .ok_or_else(|| format!("{}: non-string shard path for '{k}'", idx_path.display()))?;
        out.insert(k.clone(), dir.join(shard_name));
    }
    Ok(out)
}

fn names_in_single_safetensors(path: &Path) -> Result<BTreeMap<String, PathBuf>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = BTreeMap::new();
    for name in st.names() {
        out.insert(name.to_string(), path.to_path_buf());
    }
    Ok(out)
}

/// Resolves which shard file holds `tensor_name` given a file, index JSON, or directory.
pub(crate) fn resolve_safetensors_shard(path_str: &str, tensor_name: &str) -> Result<PathBuf, String> {
    let p = Path::new(path_str);
    if p.is_file()
        && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
    {
        return Ok(p.to_path_buf());
    }
    let map = resolve_safetensors_map(path_str)?;
    map.get(tensor_name)
        .cloned()
        .ok_or_else(|| format!("{path_str}: tensor '{tensor_name}' not found"))
}

fn st_elem_bytes(dt: StDtype) -> Option<usize> {
    Some(match dt {
        StDtype::U8 | StDtype::I8 | StDtype::BOOL => 1,
        StDtype::F16 | StDtype::BF16 | StDtype::I16 | StDtype::U16 => 2,
        StDtype::F32 | StDtype::I32 | StDtype::U32 => 4,
        StDtype::F64 | StDtype::I64 | StDtype::U64 => 8,
        _ => return None,
    })
}

pub(crate) fn decode_st_slice(dt: StDtype, raw: &[u8]) -> Result<Vec<f64>, String> {
    Ok(match dt {
        StDtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        StDtype::F64 => raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        StDtype::F16 => raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64)
            .collect(),
        StDtype::BF16 => raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64)
            .collect(),
        StDtype::I32 => raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        StDtype::I64 => raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        StDtype::U8 => raw.iter().map(|&b| b as f64).collect(),
        StDtype::I8 => raw.iter().map(|&b| b as i8 as f64).collect(),
        other => return Err(format!("unsupported safetensors dtype {other:?}")),
    })
}

pub(crate) fn read_st_tensor(path_str: &str, tname: &str) -> Result<Tensor, String> {
    let shard = resolve_safetensors_shard(path_str, tname)?;
    let bytes = fs::read(&shard).map_err(|e| format!("{}: {e}", shard.display()))?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| format!("{}: {e}", shard.display()))?;
    let view = st
        .tensor(tname)
        .map_err(|e| format!("{}: tensor '{tname}': {e}", shard.display()))?;
    let data = decode_st_slice(view.dtype(), view.data())
        .map_err(|e| format!("{}: {e}", shard.display()))?;
    let mut shape = view.shape().to_vec();
    if shape.len() == 1 {
        shape.push(1);
    }
    if shape.is_empty() {
        shape = vec![1, 1];
    }
    Ok(Tensor::new(shape, data, Tag::W))
}

fn parse_row_indices(it: &Interp, v: &Value, span: Span) -> R<Vec<usize>> {
    let t = arr(it, v, span)?;
    let mut ids = Vec::with_capacity(t.data.len());
    for &x in &t.data {
        if !x.is_finite() || x < 0.0 || x.fract() != 0.0 {
            return Err(err(
                "E-INDEX",
                format!("row index must be a non-negative integer, got {x}"),
                span,
            ));
        }
        ids.push(x as usize);
    }
    Ok(ids)
}

// ============================================================================
// 2. Streaming Tensor Diff & Weight Stats Helpers
// ============================================================================

struct DiffMetrics {
    frob_a: f64,
    frob_b: f64,
    diff_frob: f64,
    rel_diff: f64,
    max_abs: f64,
    cos: f64,
}

fn compute_diff_metrics(a: &[f64], b: &[f64]) -> DiffMetrics {
    let (sa, sb, sd, dot, max_abs) = a
        .par_iter()
        .zip(b.par_iter())
        .fold(
            || (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64),
            |(sa, sb, sd, dot, ma), (&x, &y)| {
                let d = y - x;
                let ad = d.abs();
                (sa + x * x, sb + y * y, sd + d * d, dot + x * y, ma.max(ad))
            },
        )
        .reduce(
            || (0.0, 0.0, 0.0, 0.0, 0.0),
            |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2, x.3 + y.3, x.4.max(y.4)),
        );
    let frob_a = sa.sqrt();
    let frob_b = sb.sqrt();
    let diff_frob = sd.sqrt();
    let rel_diff = diff_frob / frob_a.max(1e-12);
    let cos = dot / (frob_a * frob_b).max(1e-12);
    DiffMetrics {
        frob_a,
        frob_b,
        diff_frob,
        rel_diff,
        max_abs,
        cos,
    }
}

fn sorted_percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (p / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

// ============================================================================
// 3. Value -> JSON Conversion & Pure-Rust NPY Codec
// ============================================================================

fn value_to_json(v: &Value, span: Span) -> R<JVal> {
    match v {
        Value::Str(s) => Ok(JVal::String(s.to_string())),
        Value::Arr(t) => {
            if t.is_scalar() {
                let x = t.data[0];
                if t.logical {
                    return Ok(JVal::Bool(x != 0.0));
                }
                if let Some(n) = JNum::from_f64(x) {
                    Ok(JVal::Number(n))
                } else {
                    Ok(JVal::Null)
                }
            } else if t.shape.len() == 2 && t.shape[0] > 1 && t.shape[1] > 1 {
                let (r, c) = (t.shape[0], t.shape[1]);
                let mut rows = Vec::with_capacity(r);
                for i in 0..r {
                    let mut row = Vec::with_capacity(c);
                    for j in 0..c {
                        let x = t.data[i * c + j];
                        row.push(JNum::from_f64(x).map(JVal::Number).unwrap_or(JVal::Null));
                    }
                    rows.push(JVal::Array(row));
                }
                Ok(JVal::Array(rows))
            } else {
                let arr: Vec<JVal> = t
                    .data
                    .iter()
                    .map(|&x| JNum::from_f64(x).map(JVal::Number).unwrap_or(JVal::Null))
                    .collect();
                Ok(JVal::Array(arr))
            }
        }
        Value::Cell(c) => {
            let mut out = Vec::with_capacity(c.len());
            for item in c.iter() {
                out.push(value_to_json(item, span)?);
            }
            Ok(JVal::Array(out))
        }
        Value::Struct(m) => {
            let mut obj = JMap::with_capacity(m.len());
            for (k, val) in m.iter() {
                obj.insert(k.clone(), value_to_json(val, span)?);
            }
            Ok(JVal::Object(obj))
        }
        other => Err(err(
            "E-TYPE",
            format!("cannot serialize {} to JSON", other.kind()),
            span,
        )),
    }
}

fn read_npy_file(path: &str) -> Result<Tensor, String> {
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(format!("{path}: not a valid .npy file"));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(format!("{path}: truncated .npy v{major} header"));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => return Err(format!("{path}: unsupported .npy version {other}")),
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        return Err(format!("{path}: truncated .npy header"));
    }
    let hdr = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|_| format!("{path}: non-UTF-8 .npy header"))?;

    // Parse 'descr'
    let descr = extract_py_str(hdr, "'descr'")
        .or_else(|| extract_py_str(hdr, "\"descr\""))
        .ok_or_else(|| format!("{path}: missing 'descr' in .npy header"))?;
    let fortran = hdr.contains("'fortran_order': True") || hdr.contains("\"fortran_order\": True");
    let shape_raw = extract_py_tuple(hdr, "'shape'")
        .or_else(|| extract_py_tuple(hdr, "\"shape\""))
        .ok_or_else(|| format!("{path}: missing 'shape' in .npy header"))?;

    let payload = &bytes[data_start..];
    let data: Vec<f64> = match descr.as_str() {
        "<f4" | "f4" => payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        "<f8" | "f8" => payload
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        "<f2" | "f2" => payload
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64)
            .collect(),
        "<i4" | "i4" => payload
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        "<i8" | "i8" => payload
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        "<u4" | "u4" => payload
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        "<u8" | "u8" => payload
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        "|u1" | "u1" => payload.iter().map(|&b| b as f64).collect(),
        "|i1" | "i1" => payload.iter().map(|&b| b as i8 as f64).collect(),
        other => return Err(format!("{path}: unsupported .npy dtype '{other}'")),
    };

    let expected: usize = shape_raw.iter().copied().product::<usize>().max(if shape_raw.is_empty() { 1 } else { 0 });
    if data.len() != expected {
        return Err(format!(
            "{path}: .npy payload has {} elements, expected {expected}",
            data.len()
        ));
    }

    let mut shape = shape_raw;
    if shape.is_empty() {
        shape = vec![1, 1];
    } else if shape.len() == 1 {
        shape.push(1);
    }
    if fortran && shape.len() == 2 {
        let (r, c) = (shape[0], shape[1]);
        let mut row_major = vec![0.0; r * c];
        for i in 0..r {
            for j in 0..c {
                row_major[i * c + j] = data[j * r + i];
            }
        }
        return Ok(Tensor::new(shape, row_major, Tag::W));
    }
    Ok(Tensor::new(shape, data, Tag::W))
}

fn extract_py_str(hdr: &str, key: &str) -> Option<String> {
    let idx = hdr.find(key)?;
    let rest = &hdr[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &after[1..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_string())
}

fn extract_py_tuple(hdr: &str, key: &str) -> Option<Vec<usize>> {
    let idx = hdr.find(key)?;
    let rest = &hdr[idx + key.len()..];
    let open = rest.find('(')?;
    let close = rest[open + 1..].find(')')?;
    let inner = rest[open + 1..open + 1 + close].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        dims.push(p.parse::<usize>().ok()?);
    }
    Some(dims)
}

fn write_npy_file(path: &str, t: &Tensor, dtype: &str) -> Result<(usize, String), String> {
    let descr = match dtype {
        "F32" | "f32" | "single" => "<f4",
        "F64" | "f64" | "double" => "<f8",
        other => return Err(format!("npy_write: unsupported type '{other}' (use F32 or F64)")),
    };
    let shape_str = match t.shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", t.shape[0]),
        _ => {
            let parts: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
            format!("({})", parts.join(", "))
        }
    };
    let mut hdr = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    );
    // Pad header so (10 + hdr.len() + 1) is divisible by 64
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(' ');
    }
    hdr.push('\n');

    let mut out = Vec::with_capacity(10 + hdr.len() + t.data.len() * if descr == "<f4" { 4 } else { 8 });
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    if descr == "<f4" {
        for &v in &t.data {
            out.extend_from_slice(&(v as f32).to_le_bytes());
        }
    } else {
        for &v in &t.data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    let sha: String = Sha256::digest(&out)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{path}: {e}"))?;
        }
    }
    fs::write(path, &out).map_err(|e| format!("{path}: {e}"))?;
    Ok((out.len(), sha))
}

// ============================================================================
// 4. Builtin Dispatcher
// ============================================================================

pub(crate) fn call(
    it: &mut Interp,
    name: &str,
    a: &[Value],
    span: Span,
    _nargout: usize,
) -> R<Vec<Value>> {
    let one = |v: Value| Ok(vec![v]);
    match name {
        "gguf_read_rows" => {
            if a.len() != 3 {
                return Err(err(
                    "E-ARGS",
                    "gguf_read_rows(path, tensor_name, row_indices) needs 3 arguments",
                    span,
                ));
            }
            let path = string(&a[0], span, "GGUF path")?;
            let tname = string(&a[1], span, "tensor name")?;
            let row_ids = parse_row_indices(it, &a[2], span)?;
            let g = Gguf::open(&path).map_err(|m| err("E-IO", m, span))?;
            let t = g
                .read_rows(&tname, &row_ids)
                .map_err(|m| err("E-IO", m, span))?;
            one(Value::Arr(t))
        }
        "gguf_summary" => {
            if a.is_empty() || a.len() > 2 {
                return Err(err(
                    "E-ARGS",
                    "gguf_summary(path, [pattern]) needs 1 or 2 arguments",
                    span,
                ));
            }
            let path = string(&a[0], span, "GGUF path")?;
            let pat = if a.len() == 2 {
                Some(string(&a[1], span, "pattern")?)
            } else {
                None
            };
            let g = Gguf::open(&path).map_err(|m| err("E-IO", m, span))?;
            let mut items = Vec::new();
            for t in &g.tensors {
                if let Some(ref p) = pat {
                    if !t.name.contains(p.as_str()) {
                        continue;
                    }
                }
                let mut m = IndexMap::new();
                m.insert("name".to_string(), Value::str(&t.name));
                m.insert("type".to_string(), Value::str(type_name(t.ty)));
                let sh: Vec<f64> = t.shape().into_iter().map(|d| d as f64).collect();
                m.insert("shape".to_string(), Value::Arr(Tensor::row(sh)));
                m.insert("numel".to_string(), Value::num(t.count() as f64));
                m.insert("bytes".to_string(), Value::num(t.nbytes as f64));
                items.push(Value::strukt(m));
            }
            one(Value::cell(items))
        }
        "gguf_diff" => {
            if a.len() < 2 {
                return Err(err(
                    "E-ARGS",
                    "gguf_diff(path_a, path_b, [pattern], ['top_k', N]) needs at least 2 arguments",
                    span,
                ));
            }
            let pa = string(&a[0], span, "GGUF path A")?;
            let pb = string(&a[1], span, "GGUF path B")?;
            let (pat, opt_start) = if a.len() >= 3
                && (a.len() - 2) % 2 == 1
            {
                (Some(string(&a[2], span, "pattern")?), 3)
            } else {
                (None, 2)
            };
            let o = opts(a, opt_start, span)?;
            let top_k = if let Some(v) = o.get("top_k") {
                Some(num(it, v, span, "top_k")?.max(1.0) as usize)
            } else {
                None
            };

            let ga = Gguf::open(&pa).map_err(|m| err("E-IO", m, span))?;
            let gb = Gguf::open(&pb).map_err(|m| err("E-IO", m, span))?;
            let b_names: HashSet<&str> = gb.tensors.iter().map(|t| t.name.as_str()).collect();

            let mut rows = Vec::new();
            for ta in &ga.tensors {
                if !b_names.contains(ta.name.as_str()) {
                    continue;
                }
                if let Some(ref p) = pat {
                    if !ta.name.contains(p.as_str()) {
                        continue;
                    }
                }
                let tb = gb.tensor(&ta.name).map_err(|m| err("E-IO", m, span))?;
                if ta.shape() != tb.shape() {
                    continue;
                }
                let xa = ga.read(&ta.name).map_err(|m| err("E-IO", m, span))?;
                let xb = gb.read(&ta.name).map_err(|m| err("E-IO", m, span))?;
                let dm = compute_diff_metrics(&xa.data, &xb.data);
                rows.push((ta.name.clone(), ta.shape(), type_name(ta.ty), type_name(tb.ty), dm));
            }
            rows.sort_by(|x, y| {
                y.4.rel_diff
                    .partial_cmp(&x.4.rel_diff)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if let Some(k) = top_k {
                rows.truncate(k);
            }
            let out: Vec<Value> = rows
                .into_iter()
                .map(|(name, shape, ta, tb, dm)| {
                    let mut m = IndexMap::new();
                    m.insert("name".to_string(), Value::str(name));
                    m.insert(
                        "shape".to_string(),
                        Value::Arr(Tensor::row(shape.into_iter().map(|d| d as f64).collect())),
                    );
                    m.insert("type_a".to_string(), Value::str(ta));
                    m.insert("type_b".to_string(), Value::str(tb));
                    m.insert("frob_a".to_string(), Value::num(dm.frob_a));
                    m.insert("frob_b".to_string(), Value::num(dm.frob_b));
                    m.insert("diff_frob".to_string(), Value::num(dm.diff_frob));
                    m.insert("rel_diff".to_string(), Value::num(dm.rel_diff));
                    m.insert("max_abs".to_string(), Value::num(dm.max_abs));
                    m.insert("cos".to_string(), Value::num(dm.cos));
                    Value::strukt(m)
                })
                .collect();
            one(Value::cell(out))
        }
        "gguf_pathway_scan" => {
            if a.len() != 3 {
                return Err(err(
                    "E-ARGS",
                    "gguf_pathway_scan(path, pattern, u_dir) needs 3 arguments",
                    span,
                ));
            }
            let path = string(&a[0], span, "GGUF path")?;
            let pat = string(&a[1], span, "tensor pattern")?;
            let u_t = arr(it, &a[2], span)?;
            let d = u_t.data.len();
            let u_norm = u_t.data.iter().map(|x| x * x).sum::<f64>().sqrt();
            if u_norm == 0.0 {
                return Err(err("E-MATH", "gguf_pathway_scan: u_dir has zero norm", span));
            }
            let u: Vec<f64> = u_t.data.iter().map(|x| x / u_norm).collect();
            let g = Gguf::open(&path).map_err(|m| err("E-IO", m, span))?;

            let mut names = Vec::new();
            let mut frobs = Vec::new();
            let mut isos = Vec::new();
            let mut pnorms = Vec::new();
            let mut ratios = Vec::new();
            let mut max_ns = Vec::new();
            let mut max_idxs = Vec::new();
            let mut max_zs = Vec::new();

            for ti in &g.tensors {
                if !ti.name.contains(pat.as_str()) {
                    continue;
                }
                let sh = ti.shape();
                if sh.len() != 2 || (sh[0] != d && sh[1] != d) {
                    continue;
                }
                let w = g.read(&ti.name).map_err(|m| err("E-IO", m, span))?;
                let (r, c) = (sh[0], sh[1]);
                let frob = w.data.par_iter().map(|x| x * x).sum::<f64>().sqrt();
                let iso = frob / (d as f64).sqrt();

                // Project along the axis matching d:
                // If r == d: p[j] = sum_i W[i, j] * u[i]  (j in 0..c)
                // Else (c == d): p[i] = sum_j W[i, j] * u[j]  (i in 0..r)
                let proj: Vec<f64> = if r == d {
                    (0..c)
                        .into_par_iter()
                        .map(|j| {
                            let mut s = 0.0;
                            for i in 0..d {
                                s += w.data[i * c + j] * u[i];
                            }
                            s
                        })
                        .collect()
                } else {
                    (0..r)
                        .into_par_iter()
                        .map(|i| {
                            let row = &w.data[i * d..(i + 1) * d];
                            let mut s = 0.0;
                            for j in 0..d {
                                s += row[j] * u[j];
                            }
                            s
                        })
                        .collect()
                };

                let pn = proj.iter().map(|x| x * x).sum::<f64>().sqrt();
                let ratio = pn / iso.max(1e-12);
                let mean_p = proj.iter().sum::<f64>() / proj.len().max(1) as f64;
                let std_p = (proj.iter().map(|x| (x - mean_p).powi(2)).sum::<f64>()
                    / proj.len().max(1) as f64)
                    .sqrt();
                let (best_i, best_v) = proj
                    .iter()
                    .enumerate()
                    .max_by(|(_, x), (_, y)| {
                        x.abs()
                            .partial_cmp(&y.abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(i, &v)| (i, v))
                    .unwrap_or((0, 0.0));
                let z = (best_v - mean_p).abs() / std_p.max(1e-12);

                names.push(Value::str(&ti.name));
                frobs.push(frob);
                isos.push(iso);
                pnorms.push(pn);
                ratios.push(ratio);
                max_ns.push(best_v);
                max_idxs.push(best_i as f64);
                max_zs.push(z);
            }

            let mut out = IndexMap::new();
            out.insert("names".to_string(), Value::cell(names));
            out.insert("frob".to_string(), Value::Arr(Tensor::col(frobs)));
            out.insert("iso".to_string(), Value::Arr(Tensor::col(isos)));
            out.insert("proj_norm".to_string(), Value::Arr(Tensor::col(pnorms)));
            out.insert("align_ratio".to_string(), Value::Arr(Tensor::col(ratios)));
            out.insert("max_neuron".to_string(), Value::Arr(Tensor::col(max_ns)));
            out.insert("max_neuron_idx".to_string(), Value::Arr(Tensor::col(max_idxs)));
            out.insert("max_zscore".to_string(), Value::Arr(Tensor::col(max_zs)));
            one(Value::strukt(out))
        }
        "safetensors_names" => {
            if a.len() != 1 {
                return Err(err(
                    "E-ARGS",
                    "safetensors_names(path_or_dir) needs 1 argument",
                    span,
                ));
            }
            let path = string(&a[0], span, "safetensors path or directory")?;
            let map = resolve_safetensors_map(&path).map_err(|m| err("E-IO", m, span))?;
            let names: Vec<Value> = map.keys().map(Value::str).collect();
            one(Value::cell(names))
        }
        "safetensors_info" => {
            if a.len() != 2 {
                return Err(err(
                    "E-ARGS",
                    "safetensors_info(path_or_dir, tensor_name) needs 2 arguments",
                    span,
                ));
            }
            let path = string(&a[0], span, "safetensors path or directory")?;
            let tname = string(&a[1], span, "tensor name")?;
            let shard = resolve_safetensors_shard(&path, &tname).map_err(|m| err("E-IO", m, span))?;
            let bytes = fs::read(&shard).map_err(|e| err("E-IO", format!("{}: {e}", shard.display()), span))?;
            let st = SafeTensors::deserialize(&bytes)
                .map_err(|e| err("E-IO", format!("{}: {e}", shard.display()), span))?;
            let view = st
                .tensor(&tname)
                .map_err(|e| err("E-IO", format!("{}: tensor '{tname}': {e}", shard.display()), span))?;
            let shape: Vec<f64> = view.shape().iter().map(|&d| d as f64).collect();
            let numel: usize = view.shape().iter().product();
            let mut out = IndexMap::new();
            out.insert("dtype".to_string(), Value::str(format!("{:?}", view.dtype())));
            out.insert("shape".to_string(), Value::Arr(Tensor::row(shape)));
            out.insert("numel".to_string(), Value::num(numel as f64));
            out.insert("shard".to_string(), Value::str(shard.to_string_lossy()));
            one(Value::strukt(out))
        }
        "safetensors_read_rows" => {
            if a.len() != 3 {
                return Err(err(
                    "E-ARGS",
                    "safetensors_read_rows(path_or_dir, tensor_name, row_indices) needs 3 arguments",
                    span,
                ));
            }
            let path = string(&a[0], span, "safetensors path or directory")?;
            let tname = string(&a[1], span, "tensor name")?;
            let row_ids = parse_row_indices(it, &a[2], span)?;
            let shard = resolve_safetensors_shard(&path, &tname).map_err(|m| err("E-IO", m, span))?;
            let bytes = fs::read(&shard).map_err(|e| err("E-IO", format!("{}: {e}", shard.display()), span))?;
            let st = SafeTensors::deserialize(&bytes)
                .map_err(|e| err("E-IO", format!("{}: {e}", shard.display()), span))?;
            let view = st
                .tensor(&tname)
                .map_err(|e| err("E-IO", format!("{}: tensor '{tname}': {e}", shard.display()), span))?;
            let sh = view.shape();
            if sh.len() != 2 {
                return Err(err(
                    "E-SHAPE",
                    format!("safetensors_read_rows requires a 2D tensor, got rank {}", sh.len()),
                    span,
                ));
            }
            let (rows, cols) = (sh[0], sh[1]);
            for &r in &row_ids {
                if r >= rows {
                    return Err(err(
                        "E-INDEX",
                        format!("row index {r} out of bounds for '{tname}' with {rows} rows"),
                        span,
                    ));
                }
            }
            let eb = st_elem_bytes(view.dtype()).ok_or_else(|| {
                err(
                    "E-IO",
                    format!("unsupported safetensors dtype {:?}", view.dtype()),
                    span,
                )
            })?;
            let row_bytes = cols * eb;
            let raw = view.data();
            let mut out = Vec::with_capacity(row_ids.len() * cols);
            for &r in &row_ids {
                let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                let dec = decode_st_slice(view.dtype(), slice)
                    .map_err(|m| err("E-IO", m, span))?;
                out.extend_from_slice(&dec);
            }
            one(Value::Arr(Tensor::new(vec![row_ids.len(), cols], out, Tag::W)))
        }
        "safetensors_write" => {
            if a.len() < 2 {
                return Err(err(
                    "E-ARGS",
                    "safetensors_write(path, tensors_struct, ['type', 'F32'|'F16'|'BF16'|'F64']) needs at least 2 arguments",
                    span,
                ));
            }
            let path = string(&a[0], span, "output path")?;
            let map = match &a[1] {
                Value::Struct(m) => m,
                _ => {
                    return Err(err(
                        "E-TYPE",
                        "safetensors_write: second argument must be a struct of tensors",
                        span,
                    ))
                }
            };
            let o = opts(a, 2, span)?;
            let ty_str = if let Some(v) = o.get("type") {
                string(v, span, "type")?
            } else {
                "F32".to_string()
            };
            let dt = match ty_str.as_str() {
                "F32" | "f32" => StDtype::F32,
                "F64" | "f64" => StDtype::F64,
                "F16" | "f16" => StDtype::F16,
                "BF16" | "bf16" => StDtype::BF16,
                other => {
                    return Err(err(
                        "E-ARGS",
                        format!("safetensors_write: unsupported type '{other}' (use F32, F16, BF16, F64)"),
                        span,
                    ))
                }
            };
            let mut raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(map.len());
            for (k, v) in map.iter() {
                let t = arr(it, v, span)?;
                let mut bytes = Vec::with_capacity(t.data.len() * st_elem_bytes(dt).unwrap());
                match dt {
                    StDtype::F32 => {
                        for &x in &t.data {
                            bytes.extend_from_slice(&(x as f32).to_le_bytes());
                        }
                    }
                    StDtype::F64 => {
                        for &x in &t.data {
                            bytes.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    StDtype::F16 => {
                        for &x in &t.data {
                            bytes.extend_from_slice(&f32_to_f16_exact(x as f32).to_le_bytes());
                        }
                    }
                    StDtype::BF16 => {
                        for &x in &t.data {
                            bytes.extend_from_slice(&f32_to_bf16(x as f32).to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
                raw_bufs.push((k.clone(), t.shape.clone(), bytes));
            }
            let mut views: HashMap<String, TensorView<'_>> = HashMap::with_capacity(raw_bufs.len());
            for (k, sh, buf) in &raw_bufs {
                let tv = TensorView::new(dt, sh.clone(), buf)
                    .map_err(|e| err("E-IO", format!("safetensors_write '{k}': {e}"), span))?;
                views.insert(k.clone(), tv);
            }
            let serialized = safetensors::serialize(&views, &None)
                .map_err(|e| err("E-IO", format!("safetensors_write: {e}"), span))?;
            if let Some(parent) = Path::new(&path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
                }
            }
            fs::write(&path, &serialized).map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            let sha: String = Sha256::digest(&serialized)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let mut report = IndexMap::new();
            report.insert("written".to_string(), Value::num(raw_bufs.len() as f64));
            report.insert("bytes".to_string(), Value::num(serialized.len() as f64));
            report.insert("sha256".to_string(), Value::str(sha));
            one(Value::strukt(report))
        }
        "safetensors_diff" => {
            if a.len() < 2 {
                return Err(err(
                    "E-ARGS",
                    "safetensors_diff(path_a, path_b, [pattern], ['top_k', N]) needs at least 2 arguments",
                    span,
                ));
            }
            let pa = string(&a[0], span, "safetensors path A")?;
            let pb = string(&a[1], span, "safetensors path B")?;
            let (pat, opt_start) = if a.len() >= 3 && (a.len() - 2) % 2 == 1 {
                (Some(string(&a[2], span, "pattern")?), 3)
            } else {
                (None, 2)
            };
            let o = opts(a, opt_start, span)?;
            let top_k = if let Some(v) = o.get("top_k") {
                Some(num(it, v, span, "top_k")?.max(1.0) as usize)
            } else {
                None
            };
            let ma = resolve_safetensors_map(&pa).map_err(|m| err("E-IO", m, span))?;
            let mb = resolve_safetensors_map(&pb).map_err(|m| err("E-IO", m, span))?;

            let mut rows = Vec::new();
            for name in ma.keys() {
                if !mb.contains_key(name) {
                    continue;
                }
                if let Some(ref p) = pat {
                    if !name.contains(p.as_str()) {
                        continue;
                    }
                }
                let xa = read_st_tensor(&pa, name).map_err(|m| err("E-IO", m, span))?;
                let xb = read_st_tensor(&pb, name).map_err(|m| err("E-IO", m, span))?;
                if xa.shape != xb.shape {
                    continue;
                }
                let dm = compute_diff_metrics(&xa.data, &xb.data);
                rows.push((name.clone(), xa.shape, dm));
            }
            rows.sort_by(|x, y| {
                y.2.rel_diff
                    .partial_cmp(&x.2.rel_diff)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if let Some(k) = top_k {
                rows.truncate(k);
            }
            let out: Vec<Value> = rows
                .into_iter()
                .map(|(name, shape, dm)| {
                    let mut m = IndexMap::new();
                    m.insert("name".to_string(), Value::str(name));
                    m.insert(
                        "shape".to_string(),
                        Value::Arr(Tensor::row(shape.into_iter().map(|d| d as f64).collect())),
                    );
                    m.insert("frob_a".to_string(), Value::num(dm.frob_a));
                    m.insert("frob_b".to_string(), Value::num(dm.frob_b));
                    m.insert("diff_frob".to_string(), Value::num(dm.diff_frob));
                    m.insert("rel_diff".to_string(), Value::num(dm.rel_diff));
                    m.insert("max_abs".to_string(), Value::num(dm.max_abs));
                    m.insert("cos".to_string(), Value::num(dm.cos));
                    Value::strukt(m)
                })
                .collect();
            one(Value::cell(out))
        }
        "row_norm" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "row_norm(X) needs 1 argument", span));
            }
            let t = arr(it, &a[0], span)?;
            if t.shape.len() != 2 {
                return Err(err("E-SHAPE", "row_norm requires a 2D array", span));
            }
            let (r, c) = (t.shape[0], t.shape[1]);
            let norms: Vec<f64> = (0..r)
                .into_par_iter()
                .map(|i| {
                    let row = &t.data[i * c..(i + 1) * c];
                    row.iter().map(|x| x * x).sum::<f64>().sqrt()
                })
                .collect();
            one(Value::Arr(Tensor::col(norms)))
        }
        "col_norm" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "col_norm(X) needs 1 argument", span));
            }
            let t = arr(it, &a[0], span)?;
            if t.shape.len() != 2 {
                return Err(err("E-SHAPE", "col_norm requires a 2D array", span));
            }
            let (r, c) = (t.shape[0], t.shape[1]);
            let norms: Vec<f64> = (0..c)
                .into_par_iter()
                .map(|j| {
                    let mut s = 0.0;
                    for i in 0..r {
                        let v = t.data[i * c + j];
                        s += v * v;
                    }
                    s.sqrt()
                })
                .collect();
            one(Value::Arr(Tensor::row(norms)))
        }
        "cos_sim" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "cos_sim(A, B) needs 2 arguments", span));
            }
            let ta = arr(it, &a[0], span)?;
            let tb = arr(it, &a[1], span)?;
            // Case 1: vector vs vector -> scalar
            if ta.data.len() == tb.data.len()
                && (ta.shape.len() < 2 || ta.shape[0] == 1 || ta.shape[1] == 1)
                && (tb.shape.len() < 2 || tb.shape[0] == 1 || tb.shape[1] == 1)
            {
                let mut dot = 0.0;
                let mut na = 0.0;
                let mut nb = 0.0;
                for (&x, &y) in ta.data.iter().zip(tb.data.iter()) {
                    dot += x * y;
                    na += x * x;
                    nb += y * y;
                }
                return one(Value::num(dot / (na.sqrt() * nb.sqrt()).max(1e-12)));
            }
            // Case 2: matrix [N, D] vs vector [D] -> [N, 1]
            if ta.shape.len() == 2 && ta.shape[1] == tb.data.len() {
                let (n, d) = (ta.shape[0], ta.shape[1]);
                let nb = tb.data.iter().map(|x| x * x).sum::<f64>().sqrt();
                let u = &tb.data;
                let sims: Vec<f64> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let row = &ta.data[i * d..(i + 1) * d];
                        let mut dot = 0.0;
                        let mut na = 0.0;
                        for j in 0..d {
                            dot += row[j] * u[j];
                            na += row[j] * row[j];
                        }
                        dot / (na.sqrt() * nb).max(1e-12)
                    })
                    .collect();
                return one(Value::Arr(Tensor::col(sims)));
            }
            Err(err(
                "E-SHAPE",
                format!(
                    "cos_sim: incompatible shapes {:?} and {:?}",
                    ta.shape, tb.shape
                ),
                span,
            ))
        }
        "weight_stats" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "weight_stats(X) needs 1 argument", span));
            }
            let t = arr(it, &a[0], span)?;
            let n = t.data.len();
            let mut sum = 0.0;
            let mut sum_sq = 0.0;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut abs_max = 0.0f64;
            let mut zeros = 0usize;
            let mut nans = 0usize;
            let mut infs = 0usize;
            let mut finite = Vec::with_capacity(n);
            for &x in &t.data {
                if x.is_nan() {
                    nans += 1;
                    continue;
                }
                if x.is_infinite() {
                    infs += 1;
                    continue;
                }
                if x == 0.0 {
                    zeros += 1;
                }
                sum += x;
                sum_sq += x * x;
                if x < min_v {
                    min_v = x;
                }
                if x > max_v {
                    max_v = x;
                }
                abs_max = abs_max.max(x.abs());
                finite.push(x);
            }
            let nf = finite.len();
            let mean = if nf > 0 { sum / nf as f64 } else { f64::NAN };
            let var = if nf > 0 {
                (sum_sq / nf as f64 - mean * mean).max(0.0)
            } else {
                f64::NAN
            };
            finite.sort_by(|x, y| x.total_cmp(y));
            let mut out = IndexMap::new();
            out.insert("rows".to_string(), Value::num(t.shape.first().copied().unwrap_or(0) as f64));
            out.insert("cols".to_string(), Value::num(t.shape.get(1).copied().unwrap_or(1) as f64));
            out.insert("numel".to_string(), Value::num(n as f64));
            out.insert("frob".to_string(), Value::num(sum_sq.sqrt()));
            out.insert("mean".to_string(), Value::num(mean));
            out.insert("std".to_string(), Value::num(var.sqrt()));
            out.insert("min".to_string(), Value::num(if nf > 0 { min_v } else { f64::NAN }));
            out.insert("max".to_string(), Value::num(if nf > 0 { max_v } else { f64::NAN }));
            out.insert("p01".to_string(), Value::num(sorted_percentile(&finite, 1.0)));
            out.insert("p50".to_string(), Value::num(sorted_percentile(&finite, 50.0)));
            out.insert("p99".to_string(), Value::num(sorted_percentile(&finite, 99.0)));
            out.insert("abs_max".to_string(), Value::num(abs_max));
            out.insert(
                "zero_frac".to_string(),
                Value::num(if n > 0 { zeros as f64 / n as f64 } else { 0.0 }),
            );
            out.insert("nan_count".to_string(), Value::num(nans as f64));
            out.insert("inf_count".to_string(), Value::num(infs as f64));
            one(Value::strukt(out))
        }
        "json_write" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "json_write(path, value) needs 2 arguments", span));
            }
            let path = string(&a[0], span, "JSON path")?;
            let j = value_to_json(&a[1], span)?;
            let text = serde_json::to_string_pretty(&j)
                .map_err(|e| err("E-IO", format!("json_write: {e}"), span))?;
            if let Some(parent) = Path::new(&path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
                }
            }
            fs::write(&path, format!("{text}\n"))
                .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            one(Value::num((text.len() + 1) as f64))
        }
        "jsonl_write" => {
            if a.len() != 2 {
                return Err(err(
                    "E-ARGS",
                    "jsonl_write(path, cell_of_values) needs 2 arguments",
                    span,
                ));
            }
            let path = string(&a[0], span, "JSONL path")?;
            let items = match &a[1] {
                Value::Cell(c) => c,
                _ => {
                    return Err(err(
                        "E-TYPE",
                        "jsonl_write: second argument must be a cell array",
                        span,
                    ))
                }
            };
            if let Some(parent) = Path::new(&path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
                }
            }
            let mut f = fs::File::create(&path)
                .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            let mut written = 0usize;
            for item in items.iter() {
                let j = value_to_json(item, span)?;
                let line = serde_json::to_string(&j)
                    .map_err(|e| err("E-IO", format!("jsonl_write: {e}"), span))?;
                writeln!(f, "{line}")
                    .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
                written += 1;
            }
            one(Value::num(written as f64))
        }
        "npy_read" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "npy_read(path) needs 1 argument", span));
            }
            let path = string(&a[0], span, "NPY path")?;
            let t = read_npy_file(&path).map_err(|m| err("E-IO", m, span))?;
            one(Value::Arr(t))
        }
        "npy_write" => {
            if a.len() < 2 {
                return Err(err(
                    "E-ARGS",
                    "npy_write(path, X, ['type', 'F32'|'F64']) needs at least 2 arguments",
                    span,
                ));
            }
            let path = string(&a[0], span, "NPY path")?;
            let t = arr(it, &a[1], span)?;
            let o = opts(a, 2, span)?;
            let dt = if let Some(v) = o.get("type") {
                string(v, span, "type")?
            } else {
                "F32".to_string()
            };
            let (bytes, sha) = write_npy_file(&path, &t, &dt).map_err(|m| err("E-IO", m, span))?;
            let mut report = IndexMap::new();
            report.insert("bytes".to_string(), Value::num(bytes as f64));
            report.insert("sha256".to_string(), Value::str(sha));
            one(Value::strukt(report))
        }
        _ => unreachable!(),
    }
}
