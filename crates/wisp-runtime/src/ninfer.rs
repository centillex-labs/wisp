//! Native NInfer v3 (`.ninfer`) container reader, quantizer/dequantizer, and in-place rewriter.
//!
//! Supports the NInfer v3 binary specification (`NINFER\0\x03` entry header + JSON directory +
//! 4096-byte aligned payload, plus multi-part `NINPRT\0\x03` continuation files).
//!
//! Exposed Wisp builtins:
//! - `ninfer_info(path)`                  — artifact summary struct (version, bindings, objects, bytes)
//! - `ninfer_names(path)`                 — cell array of logical binding names
//! - `ninfer_read(path, target)`          — read & dequantize tensor by binding name or object id
//! - `ninfer_resource(path, target)`      — read embedded UTF-8 resource (e.g. `tokenizer.json`)
//! - `ninfer_tokens(path)`                — parse embedded `tokenizer.json` into `{tokens, token_type}`
//! - `ninfer_rewrite(src, dst, targets, @fn)` — in-place exact-size rewrite of selected tensors

use crate::interp::{err, Interp, R};
use crate::tensor::{Tag, Tensor};
use crate::value::Value;
use indexmap::IndexMap;
use rayon::prelude::*;
use serde_json::Value as JVal;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use wisp_syntax::Span;

pub const MAGIC: &[u8; 8] = b"NINFER\0\x03";
pub const PART_MAGIC: &[u8; 8] = b"NINPRT\0\x03";
pub const HEADER_SIZE: usize = 32;
pub const PAYLOAD_ALIGNMENT: u64 = 4096;
pub const PLANE_ALIGNMENT: u64 = 256;
pub const K_ALIGNMENT: usize = 128;

pub const NAMES: &[&str] = &[
    "ninfer_info",
    "ninfer_names",
    "ninfer_read",
    "ninfer_resource",
    "ninfer_tokens",
    "ninfer_rewrite",
];

#[inline]
pub fn align_up(v: u64, align: u64) -> u64 {
    ((v + align - 1) / align) * align
}

#[derive(Clone, Debug)]
pub struct NinferFilePart {
    pub path: String,
    pub payload_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct NinferObject {
    pub id: String,
    pub kind: String, // "tensor" | "resource"
    pub offset: u64,
    pub bytes: u64,
    pub shape: Vec<usize>,
    pub format: String,
    pub layout: String,
    pub encoding: String,
}

#[derive(Clone, Debug)]
pub struct NinferArtifact {
    pub path: PathBuf,
    pub artifact_id: [u8; 16],
    pub name: String,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub file_bytes: u64,
    pub files: Vec<NinferFilePart>,
    pub prefixes: Vec<u64>,
    pub objects: Vec<NinferObject>,
    pub by_id: HashMap<String, usize>,
    /// Logical binding name (e.g. `text/output_head`) -> physical object id (`weight/000429`).
    pub bindings: IndexMap<String, String>,
    /// Resource short name (e.g. `tokenizer.json`) -> physical object id (`resource/text/tokenizer.json`).
    pub resources: IndexMap<String, String>,
}

impl NinferArtifact {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let entry_bytes = f
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();

        let mut hdr = [0u8; HEADER_SIZE];
        f.read_exact(&mut hdr)
            .map_err(|e| format!("{}: truncated v3 entry header: {e}", path.display()))?;
        if &hdr[0..8] != MAGIC {
            return Err(format!("{}: expected NInfer v3 magic", path.display()));
        }
        let json_bytes = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let mut artifact_id = [0u8; 16];
        artifact_id.copy_from_slice(&hdr[16..32]);

        if json_bytes == 0 || json_bytes > entry_bytes.saturating_sub(HEADER_SIZE as u64) {
            return Err(format!(
                "{}: directory JSON size {json_bytes} out of bounds",
                path.display()
            ));
        }
        let mut raw_json = vec![0u8; json_bytes as usize];
        f.read_exact(&mut raw_json)
            .map_err(|e| format!("{}: truncated directory JSON: {e}", path.display()))?;

        let dir: JVal = serde_json::from_slice(&raw_json)
            .map_err(|e| format!("{}: invalid directory JSON: {e}", path.display()))?;

        let name = dir
            .get("metadata")
            .and_then(|m| m.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let mut files = Vec::new();
        if let Some(arr) = dir.get("files").and_then(|v| v.as_array()) {
            for item in arr {
                let fp = item
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let pb = item
                    .get("payload_bytes")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("{}: file entry missing payload_bytes", path.display()))?;
                files.push(NinferFilePart {
                    path: fp,
                    payload_bytes: pb,
                });
            }
        }
        if files.is_empty() {
            return Err(format!("{}: directory has no files", path.display()));
        }

        let payload_offset = align_up(HEADER_SIZE as u64 + json_bytes, PAYLOAD_ALIGNMENT);
        let expected_entry = payload_offset + files[0].payload_bytes;
        if entry_bytes != expected_entry {
            return Err(format!(
                "{}: entry length {entry_bytes} != expected {expected_entry}",
                path.display()
            ));
        }

        let mut prefixes = Vec::with_capacity(files.len() + 1);
        prefixes.push(0u64);
        for part in &files {
            prefixes.push(prefixes.last().unwrap() + part.payload_bytes);
        }
        let payload_bytes = *prefixes.last().unwrap();
        let file_bytes =
            payload_bytes + payload_offset + (files.len().saturating_sub(1) as u64) * PAYLOAD_ALIGNMENT;

        let mut objects = Vec::new();
        let mut by_id = HashMap::new();
        if let Some(arr) = dir.get("objects").and_then(|v| v.as_array()) {
            for item in arr {
                let id = item
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "object missing id".to_string())?
                    .to_string();
                let kind = item
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tensor")
                    .to_string();
                let offset = item
                    .get("offset")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("object {id}: missing offset"))?;
                let bytes = item
                    .get("bytes")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("object {id}: missing bytes"))?;
                let shape = item
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                let format = item
                    .get("format")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let layout = item
                    .get("layout")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let encoding = item
                    .get("encoding")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                by_id.insert(id.clone(), objects.len());
                objects.push(NinferObject {
                    id,
                    kind,
                    offset,
                    bytes,
                    shape,
                    format,
                    layout,
                    encoding,
                });
            }
        }

        let mut bindings = IndexMap::new();
        if let Some(map) = dir.get("bindings").and_then(|v| v.as_object()) {
            for (k, v) in map {
                if let Some(obj_id) = v.get("object").and_then(|o| o.as_str()) {
                    bindings.insert(k.clone(), obj_id.to_string());
                } else if let Some(obj_id) = v.as_str() {
                    bindings.insert(k.clone(), obj_id.to_string());
                }
            }
        }

        let mut resources = IndexMap::new();
        if let Some(comps) = dir.get("components").and_then(|v| v.as_object()) {
            for (_cname, cval) in comps {
                if let Some(rmap) = cval.get("resources").and_then(|v| v.as_object()) {
                    for (rk, rv) in rmap {
                        if let Some(rid) = rv.as_str() {
                            resources.insert(rk.clone(), rid.to_string());
                        }
                    }
                }
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            artifact_id,
            name,
            payload_offset,
            payload_bytes,
            file_bytes,
            files,
            prefixes,
            objects,
            by_id,
            bindings,
            resources,
        })
    }

    pub fn artifact_id_hex(&self) -> String {
        self.artifact_id.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Resolves a logical binding name, resource short name, or direct physical object id.
    pub fn resolve(&self, target: &str) -> Result<&NinferObject, String> {
        if let Some(&idx) = self.by_id.get(target) {
            return Ok(&self.objects[idx]);
        }
        if let Some(obj_id) = self.bindings.get(target) {
            if let Some(&idx) = self.by_id.get(obj_id) {
                return Ok(&self.objects[idx]);
            }
        }
        if let Some(res_id) = self.resources.get(target) {
            if let Some(&idx) = self.by_id.get(res_id) {
                return Ok(&self.objects[idx]);
            }
        }
        Err(format!(
            "{}: unknown ninfer binding/object '{target}'",
            self.path.display()
        ))
    }

    /// Returns the physical file path and byte offset for a single-part range `[offset, offset+len)`.
    /// Also supports multi-part files via `read_range`.
    pub fn part_path(&self, index: usize) -> PathBuf {
        if index == 0 {
            self.path.clone()
        } else {
            self.path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(&self.files[index].path)
        }
    }

    pub fn read_range(&self, mut offset: u64, length: u64) -> Result<Vec<u8>, String> {
        let end = offset
            .checked_add(length)
            .ok_or_else(|| "ninfer range overflow".to_string())?;
        if end > self.payload_bytes {
            return Err(format!(
                "{}: range [{offset},{end}) exceeds payload {}",
                self.path.display(),
                self.payload_bytes
            ));
        }
        let mut out = vec![0u8; length as usize];
        let mut dst = 0usize;
        while offset < end {
            let idx = self
                .prefixes
                .partition_point(|&p| p <= offset)
                .saturating_sub(1);
            let avail = self.prefixes[idx + 1] - offset;
            let count = (end - offset).min(avail) as usize;
            let file_off = if idx == 0 {
                self.payload_offset
            } else {
                PAYLOAD_ALIGNMENT
            } + (offset - self.prefixes[idx]);
            let p = self.part_path(idx);
            let mut f = File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            f.seek(SeekFrom::Start(file_off))
                .map_err(|e| format!("{}: seek {file_off}: {e}", p.display()))?;
            f.read_exact(&mut out[dst..dst + count])
                .map_err(|e| format!("{}: read {count} bytes: {e}", p.display()))?;
            dst += count;
            offset += count as u64;
        }
        Ok(out)
    }

    pub fn read_object(&self, target: &str) -> Result<(&NinferObject, Vec<u8>), String> {
        let obj = self.resolve(target)?;
        let raw = self.read_range(obj.offset, obj.bytes)?;
        Ok((obj, raw))
    }

    /// Reads and dequantizes a tensor object into a Wisp `Tensor`.
    pub fn read_tensor(&self, target: &str) -> Result<Tensor, String> {
        let (obj, raw) = self.read_object(target)?;
        if obj.kind != "tensor" {
            return Err(format!("ninfer object '{}' is not a tensor", obj.id));
        }
        decode_tensor(obj, &raw)
    }
}

// ===========================================================================
// Low-level IEEE float / FP8 E4M3FN / FP16 / BF16 codecs (pure Rust)
// ===========================================================================

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040; // NaN
    }
    let upper = bits >> 16;
    let rounded = (bits as u64) + 0x7FFF + ((upper & 1) as u64);
    (rounded >> 16) as u16
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // clamp to max finite fp16 (65504.0)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let q = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | (q as u16);
    }
    let rounded = mant + 0x0FFF + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Exact E4M3FN lookup table for positive codes `0x00..=0x7E` (0x7F is NaN).
fn e4m3fn_pos_table() -> [f32; 127] {
    let mut lut = [0.0f32; 127];
    for code in 0u8..=0x7E {
        let exp = (code >> 3) & 0x0F;
        let mant = code & 0x07;
        lut[code as usize] = if exp == 0 {
            (mant as f32) * 2.0f32.powi(-9)
        } else {
            (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
        };
    }
    lut
}

#[inline]
fn e4m3fn_to_f32(word: u8, pos_lut: &[f32; 127]) -> f32 {
    let mag = word & 0x7F;
    if mag == 0x7F {
        return f32::NAN;
    }
    let val = pos_lut[mag as usize];
    if (word & 0x80) != 0 {
        -val
    } else {
        val
    }
}

/// Exact round-to-nearest-even from bounded finite f32 (`|v| <= 448.0`) to E4M3FN byte.
#[inline]
fn f32_to_e4m3fn_rne(v: f32, pos_lut: &[f32; 127]) -> u8 {
    let neg = v.is_sign_negative();
    let mag = v.abs().min(448.0);
    let idx = pos_lut.partition_point(|&x| x < mag);
    let upper = idx.min(0x7E);
    let lower = upper.saturating_sub(1);
    let dl = mag - pos_lut[lower];
    let du = pos_lut[upper] - mag;
    let code = if du < dl || (du == dl && (upper & 1) == 0) {
        upper as u8
    } else {
        lower as u8
    };
    if neg {
        code | 0x80
    } else {
        code
    }
}

// ===========================================================================
// Tensor decoding & encoding
// ===========================================================================

fn decode_tensor(obj: &NinferObject, raw: &[u8]) -> Result<Tensor, String> {
    let shape = if obj.shape.is_empty() {
        vec![1, 1]
    } else if obj.shape.len() == 1 {
        vec![obj.shape[0], 1]
    } else {
        obj.shape.clone()
    };

    match obj.format.as_str() {
        "fp32" => {
            let n: usize = shape.iter().product();
            if raw.len() < n * 4 {
                return Err(format!("{}: truncated fp32 tensor", obj.id));
            }
            let data: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let b = [raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]];
                    f32::from_le_bytes(b) as f64
                })
                .collect();
            Ok(Tensor::new(shape, data, Tag::W))
        }
        "bf16" => {
            let n: usize = shape.iter().product();
            if raw.len() < n * 2 {
                return Err(format!("{}: truncated bf16 tensor", obj.id));
            }
            let data: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|i| bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])) as f64)
                .collect();
            Ok(Tensor::new(shape, data, Tag::W))
        }
        "fp16" => {
            let n: usize = shape.iter().product();
            if raw.len() < n * 2 {
                return Err(format!("{}: truncated fp16 tensor", obj.id));
            }
            let data: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|i| f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])) as f64)
                .collect();
            Ok(Tensor::new(shape, data, Tag::W))
        }
        "fp8_e4m3fn_row_bf16" => {
            if obj.shape.len() != 2 {
                return Err(format!("{}: fp8_e4m3fn_row_bf16 requires rank 2", obj.id));
            }
            let (n, k) = (obj.shape[0], obj.shape[1]);
            let code_bytes = n * k;
            let scale_off = align_up(code_bytes as u64, PLANE_ALIGNMENT) as usize;
            if raw.len() < scale_off + n * 2 {
                return Err(format!("{}: truncated fp8_e4m3fn_row_bf16 tensor", obj.id));
            }
            let pos_lut = e4m3fn_pos_table();
            let mut data = vec![0.0f64; n * k];
            data.par_chunks_mut(k).enumerate().for_each(|(r, dst)| {
                let s = bf16_to_f32(u16::from_le_bytes([
                    raw[scale_off + 2 * r],
                    raw[scale_off + 2 * r + 1],
                ]));
                let row_codes = &raw[r * k..(r + 1) * k];
                for c in 0..k {
                    dst[c] = (e4m3fn_to_f32(row_codes[c], &pos_lut) * s) as f64;
                }
            });
            Ok(Tensor::new(vec![n, k], data, Tag::W))
        }
        "q4_g64_fp16" | "q8_g32_fp16" => {
            if obj.shape.len() != 2 {
                return Err(format!("{}: {} requires rank 2", obj.id, obj.format));
            }
            let (n, k) = (obj.shape[0], obj.shape[1]);
            let is_q4 = obj.format == "q4_g64_fp16";
            let group_size = if is_q4 { 64usize } else { 32usize };
            let k_pad = align_up(k as u64, K_ALIGNMENT as u64) as usize;
            let groups_per_row = k_pad / group_size;
            let base_bytes_per_group = if is_q4 { group_size / 2 } else { group_size };
            let base_row_bytes = groups_per_row * base_bytes_per_group;
            let base_bytes = n * base_row_bytes;
            let scale_off = align_up(base_bytes as u64, PLANE_ALIGNMENT) as usize;
            let scale_row_bytes = groups_per_row * 2;
            if raw.len() < scale_off + n * scale_row_bytes {
                return Err(format!("{}: truncated {} tensor", obj.id, obj.format));
            }
            let mut data = vec![0.0f64; n * k];
            data.par_chunks_mut(k).enumerate().for_each(|(r, dst)| {
                let base_row = &raw[r * base_row_bytes..(r + 1) * base_row_bytes];
                let scale_row = &raw[scale_off + r * scale_row_bytes
                    ..scale_off + (r + 1) * scale_row_bytes];
                for g in 0..groups_per_row {
                    let s = f16_to_f32(u16::from_le_bytes([
                        scale_row[2 * g],
                        scale_row[2 * g + 1],
                    ]));
                    let col0 = g * group_size;
                    if is_q4 {
                        let gbytes = &base_row[g * 32..(g + 1) * 32];
                        for j in 0..32 {
                            let byte = gbytes[j];
                            let c0 = col0 + 2 * j;
                            let c1 = c0 + 1;
                            let lo = (byte & 0x0F) as i8;
                            let hi = ((byte >> 4) & 0x0F) as i8;
                            let q0 = if (lo & 8) != 0 { lo - 16 } else { lo };
                            let q1 = if (hi & 8) != 0 { hi - 16 } else { hi };
                            if c0 < k {
                                dst[c0] = (q0 as f32 * s) as f64;
                            }
                            if c1 < k {
                                dst[c1] = (q1 as f32 * s) as f64;
                            }
                        }
                    } else {
                        let gbytes = &base_row[g * 32..(g + 1) * 32];
                        for j in 0..32 {
                            let c = col0 + j;
                            if c < k {
                                dst[c] = ((gbytes[j] as i8) as f32 * s) as f64;
                            }
                        }
                    }
                }
            });
            Ok(Tensor::new(vec![n, k], data, Tag::W))
        }
        other => Err(format!(
            "{}: format '{}' is supported for raw-byte copy/audit but not decoding in Wisp",
            obj.id, other
        )),
    }
}

pub fn encode_tensor(obj: &NinferObject, t: &Tensor) -> Result<Vec<u8>, String> {
    let expected_elems: usize = obj.shape.iter().product();
    if t.data.len() != expected_elems {
        return Err(format!(
            "{}: element count mismatch (got {}, expected {} for shape {:?})",
            obj.id,
            t.data.len(),
            expected_elems,
            obj.shape
        ));
    }
    if t.data.par_iter().any(|x| !x.is_finite()) {
        return Err(format!("{}: cannot encode NaN/Inf weights", obj.id));
    }

    match obj.format.as_str() {
        "fp32" => {
            let mut out = vec![0u8; obj.bytes as usize];
            for (i, &v) in t.data.iter().enumerate() {
                out[4 * i..4 * i + 4].copy_from_slice(&(v as f32).to_le_bytes());
            }
            Ok(out)
        }
        "bf16" => {
            let mut out = vec![0u8; obj.bytes as usize];
            for (i, &v) in t.data.iter().enumerate() {
                out[2 * i..2 * i + 2].copy_from_slice(&f32_to_bf16_rne(v as f32).to_le_bytes());
            }
            Ok(out)
        }
        "fp16" => {
            let mut out = vec![0u8; obj.bytes as usize];
            for (i, &v) in t.data.iter().enumerate() {
                out[2 * i..2 * i + 2].copy_from_slice(&f32_to_f16_rne(v as f32).to_le_bytes());
            }
            Ok(out)
        }
        "fp8_e4m3fn_row_bf16" => {
            let (n, k) = (obj.shape[0], obj.shape[1]);
            let code_bytes = n * k;
            let scale_off = align_up(code_bytes as u64, PLANE_ALIGNMENT) as usize;
            let total = scale_off + n * 2;
            if total as u64 != obj.bytes {
                return Err(format!(
                    "{}: computed fp8_e4m3fn_row_bf16 bytes {total} != object bytes {}",
                    obj.id, obj.bytes
                ));
            }
            let pos_lut = e4m3fn_pos_table();
            let mut codes = vec![0u8; code_bytes];
            let mut scales = vec![0u16; n];
            codes
                .par_chunks_mut(k)
                .zip(scales.par_iter_mut())
                .enumerate()
                .for_each(|(r, (dst_codes, dst_scale))| {
                    let row = &t.data[r * k..(r + 1) * k];
                    let mut max_abs = 0.0f32;
                    for &v in row {
                        let a = (v as f32).abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    if max_abs == 0.0 {
                        *dst_scale = 0u16;
                        for b in dst_codes.iter_mut() {
                            *b = 0;
                        }
                        return;
                    }
                    let raw_scale = ((max_abs as f64) / 448.0) as f32;
                    let mut sw = f32_to_bf16_rne(raw_scale);
                    if sw == 0 {
                        sw = 0x0001; // BF16 min subnormal
                    }
                    let s32 = bf16_to_f32(sw);
                    let inv = 1.0f32 / s32;
                    *dst_scale = sw;
                    for c in 0..k {
                        let q = (row[c] as f32) * inv;
                        dst_codes[c] = f32_to_e4m3fn_rne(q, &pos_lut);
                    }
                });
            let mut out = vec![0u8; total];
            out[0..code_bytes].copy_from_slice(&codes);
            for (r, &sw) in scales.iter().enumerate() {
                out[scale_off + 2 * r..scale_off + 2 * r + 2].copy_from_slice(&sw.to_le_bytes());
            }
            Ok(out)
        }
        "q4_g64_fp16" | "q8_g32_fp16" => {
            let (n, k) = (obj.shape[0], obj.shape[1]);
            let is_q4 = obj.format == "q4_g64_fp16";
            let group_size = if is_q4 { 64usize } else { 32usize };
            let k_pad = align_up(k as u64, K_ALIGNMENT as u64) as usize;
            let groups_per_row = k_pad / group_size;
            let base_bytes_per_group = if is_q4 { group_size / 2 } else { group_size };
            let base_row_bytes = groups_per_row * base_bytes_per_group;
            let base_bytes = n * base_row_bytes;
            let scale_off = align_up(base_bytes as u64, PLANE_ALIGNMENT) as usize;
            let scale_row_bytes = groups_per_row * 2;
            let total = scale_off + n * scale_row_bytes;
            if total as u64 != obj.bytes {
                return Err(format!(
                    "{}: computed {} bytes {total} != object bytes {}",
                    obj.id, obj.format, obj.bytes
                ));
            }
            let mut base = vec![0u8; base_bytes];
            let mut scales = vec![0u8; n * scale_row_bytes];
            base.par_chunks_mut(base_row_bytes)
                .zip(scales.par_chunks_mut(scale_row_bytes))
                .enumerate()
                .for_each(|(r, (dst_base, dst_scale))| {
                    let row = &t.data[r * k..(r + 1) * k];
                    for g in 0..groups_per_row {
                        let col0 = g * group_size;
                        let mut max_abs = 0.0f32;
                        for j in 0..group_size {
                            let c = col0 + j;
                            if c < k {
                                let a = (row[c] as f32).abs();
                                if a > max_abs {
                                    max_abs = a;
                                }
                            }
                        }
                        if max_abs == 0.0 {
                            dst_scale[2 * g] = 0;
                            dst_scale[2 * g + 1] = 0;
                            continue;
                        }
                        let qmax = if is_q4 { 7.0f32 } else { 127.0f32 };
                        let mut sh = f32_to_f16_rne(max_abs / qmax);
                        if sh == 0 {
                            sh = 0x0001;
                        }
                        let s = f16_to_f32(sh);
                        let inv = 1.0f32 / s;
                        dst_scale[2 * g..2 * g + 2].copy_from_slice(&sh.to_le_bytes());
                        if is_q4 {
                            let gb = &mut dst_base[g * 32..(g + 1) * 32];
                            for j in 0..32 {
                                let c0 = col0 + 2 * j;
                                let c1 = c0 + 1;
                                let v0 = if c0 < k { row[c0] as f32 } else { 0.0 };
                                let v1 = if c1 < k { row[c1] as f32 } else { 0.0 };
                                let q0 = (v0 * inv).round().clamp(-8.0, 7.0) as i8;
                                let q1 = (v1 * inv).round().clamp(-8.0, 7.0) as i8;
                                gb[j] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                            }
                        } else {
                            let gb = &mut dst_base[g * 32..(g + 1) * 32];
                            for j in 0..32 {
                                let c = col0 + j;
                                let v = if c < k { row[c] as f32 } else { 0.0 };
                                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                                gb[j] = q as u8;
                            }
                        }
                    }
                });
            let mut out = vec![0u8; total];
            out[0..base_bytes].copy_from_slice(&base);
            out[scale_off..scale_off + scales.len()].copy_from_slice(&scales);
            Ok(out)
        }
        other => Err(format!(
            "{}: format '{}' cannot be re-encoded by Wisp ninfer_rewrite",
            obj.id, other
        )),
    }
}

// ===========================================================================
// Wisp Builtin Dispatcher
// ===========================================================================

fn expect_str(v: &Value, what: &str, span: Span) -> R<String> {
    v.as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| err("E-TYPE", format!("{what} must be a string"), span))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read error: {e}"))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub fn call(it: &mut Interp, name: &str, a: &[Value], span: Span) -> R<Vec<Value>> {
    match name {
        "ninfer_info" => {
            if a.len() != 1 {
                return Err(err("E-ARITY", "ninfer_info(path) takes 1 argument", span));
            }
            let p = expect_str(&a[0], "path", span)?;
            let art = NinferArtifact::open(Path::new(&p)).map_err(|m| err("E-IO", m, span))?;
            let mut bmap = IndexMap::new();
            for (k, v) in &art.bindings {
                bmap.insert(k.clone(), Value::str(v));
            }
            let n_tensors = art.objects.iter().filter(|o| o.kind == "tensor").count();
            let mut m = IndexMap::new();
            m.insert("version".into(), Value::num(3.0));
            m.insert("artifact_id".into(), Value::str(art.artifact_id_hex()));
            m.insert("name".into(), Value::str(&art.name));
            m.insert("file_bytes".into(), Value::num(art.file_bytes as f64));
            m.insert("payload_bytes".into(), Value::num(art.payload_bytes as f64));
            m.insert("payload_offset".into(), Value::num(art.payload_offset as f64));
            m.insert("n_objects".into(), Value::num(art.objects.len() as f64));
            m.insert("n_tensors".into(), Value::num(n_tensors as f64));
            m.insert("n_bindings".into(), Value::num(art.bindings.len() as f64));
            m.insert("bindings".into(), Value::strukt(bmap));
            Ok(vec![Value::strukt(m)])
        }
        "ninfer_names" => {
            if a.len() != 1 {
                return Err(err("E-ARITY", "ninfer_names(path) takes 1 argument", span));
            }
            let p = expect_str(&a[0], "path", span)?;
            let art = NinferArtifact::open(Path::new(&p)).map_err(|m| err("E-IO", m, span))?;
            let names: Vec<Value> = art.bindings.keys().map(|k| Value::str(k)).collect();
            Ok(vec![Value::cell(names)])
        }
        "ninfer_read" => {
            if a.len() != 2 {
                return Err(err(
                    "E-ARITY",
                    "ninfer_read(path, target) takes 2 arguments",
                    span,
                ));
            }
            let p = expect_str(&a[0], "path", span)?;
            let target = expect_str(&a[1], "target", span)?;
            let art = NinferArtifact::open(Path::new(&p)).map_err(|m| err("E-IO", m, span))?;
            let t = art.read_tensor(&target).map_err(|m| err("E-IO", m, span))?;
            Ok(vec![Value::Arr(t)])
        }
        "ninfer_resource" => {
            if a.len() != 2 {
                return Err(err(
                    "E-ARITY",
                    "ninfer_resource(path, target) takes 2 arguments",
                    span,
                ));
            }
            let p = expect_str(&a[0], "path", span)?;
            let target = expect_str(&a[1], "target", span)?;
            let art = NinferArtifact::open(Path::new(&p)).map_err(|m| err("E-IO", m, span))?;
            let (_obj, raw) = art.read_object(&target).map_err(|m| err("E-IO", m, span))?;
            let s = String::from_utf8(raw)
                .map_err(|e| err("E-IO", format!("resource '{target}' is not valid UTF-8: {e}"), span))?;
            Ok(vec![Value::str(s)])
        }
        "ninfer_tokens" => {
            if a.len() != 1 {
                return Err(err("E-ARITY", "ninfer_tokens(path) takes 1 argument", span));
            }
            let p = expect_str(&a[0], "path", span)?;
            let art = NinferArtifact::open(Path::new(&p)).map_err(|m| err("E-IO", m, span))?;
            let (_obj, raw) = art
                .read_object("tokenizer.json")
                .or_else(|_| art.read_object("resource/text/tokenizer.json"))
                .map_err(|m| err("E-IO", m, span))?;
            let j: JVal = serde_json::from_slice(&raw)
                .map_err(|e| err("E-IO", format!("invalid tokenizer.json: {e}"), span))?;
            // Determine vocab size from text/output_head or max id in tokenizer.json
            let mut max_id = 0usize;
            if let Ok(head) = art.resolve("text/output_head") {
                if let Some(&v) = head.shape.first() {
                    max_id = v;
                }
            }
            let vocab_map = j
                .get("model")
                .and_then(|m| m.get("vocab"))
                .and_then(|v| v.as_object())
                .ok_or_else(|| err("E-IO", "tokenizer.json missing model.vocab", span))?;
            for (_, v) in vocab_map {
                if let Some(id) = v.as_u64() {
                    if (id as usize) + 1 > max_id {
                        max_id = (id as usize) + 1;
                    }
                }
            }
            if let Some(added) = j.get("added_tokens").and_then(|v| v.as_array()) {
                for a_tok in added {
                    if let Some(id) = a_tok.get("id").and_then(|v| v.as_u64()) {
                        if (id as usize) + 1 > max_id {
                            max_id = (id as usize) + 1;
                        }
                    }
                }
            }
            let mut tokens = vec![String::new(); max_id];
            let mut tok_types = vec![1.0f64; max_id];
            for (tok_str, v) in vocab_map {
                if let Some(id) = v.as_u64() {
                    let i = id as usize;
                    if i < max_id {
                        tokens[i] = tok_str.clone();
                    }
                }
            }
            if let Some(added) = j.get("added_tokens").and_then(|v| v.as_array()) {
                for a_tok in added {
                    if let (Some(id), Some(content)) = (
                        a_tok.get("id").and_then(|v| v.as_u64()),
                        a_tok.get("content").and_then(|v| v.as_str()),
                    ) {
                        let i = id as usize;
                        if i < max_id {
                            tokens[i] = content.to_string();
                            if a_tok.get("special").and_then(|v| v.as_bool()).unwrap_or(false) {
                                tok_types[i] = 3.0;
                            }
                        }
                    }
                }
            }
            let mut m = IndexMap::new();
            m.insert(
                "tokens".into(),
                Value::cell(tokens.into_iter().map(Value::str).collect()),
            );
            m.insert(
                "token_type".into(),
                Value::Arr(Tensor::new(vec![1, max_id], tok_types, Tag::Lit)),
            );
            Ok(vec![Value::strukt(m)])
        }
        "ninfer_rewrite" => {
            if a.len() != 4 {
                return Err(err(
                    "E-ARITY",
                    "ninfer_rewrite(src, dst, targets, @fn) takes 4 arguments",
                    span,
                ));
            }
            let src = expect_str(&a[0], "src", span)?;
            let dst = expect_str(&a[1], "dst", span)?;
            let targets: Vec<String> = match &a[2] {
                Value::Str(s) => vec![s.to_string()],
                Value::Cell(items) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items.iter() {
                        out.push(expect_str(item, "target", span)?);
                    }
                    out
                }
                _ => {
                    return Err(err(
                        "E-TYPE",
                        "ninfer_rewrite targets must be a string or cell array of strings",
                        span,
                    ))
                }
            };
            let func = match &a[3] {
                Value::Func(f) => f.clone(),
                _ => {
                    return Err(err(
                        "E-TYPE",
                        "the fourth argument of ninfer_rewrite must be a function @(name)",
                        span,
                    ))
                }
            };

            let art = NinferArtifact::open(Path::new(&src)).map_err(|m| err("E-IO", m, span))?;
            if art.files.len() != 1 {
                return Err(err(
                    "E-IO",
                    "ninfer_rewrite currently supports single-file .ninfer v3 artifacts",
                    span,
                ));
            }

            // Deduplicate physical objects while preserving target order
            let mut seen_ids = HashSet::new();
            let mut encoded_writes: Vec<(u64, Vec<u8>)> = Vec::new();
            for tname in &targets {
                let obj = art
                    .resolve(tname)
                    .map_err(|m| err("E-IO", m, span))?
                    .clone();
                if !seen_ids.insert(obj.id.clone()) {
                    continue;
                }
                let res = it.call_value(&func, vec![Value::str(tname)], 1, span)?;
                let val = res
                    .into_iter()
                    .next()
                    .ok_or_else(|| err("E-TYPE", "ninfer_rewrite callback returned nothing", span))?;
                let tensor = match val {
                    Value::Arr(t) => t,
                    _ => {
                        return Err(err(
                            "E-TYPE",
                            format!("ninfer_rewrite callback for '{tname}' must return a matrix/tensor"),
                            span,
                        ))
                    }
                };
                let block = encode_tensor(&obj, &tensor).map_err(|m| err("E-IO", m, span))?;
                encoded_writes.push((art.payload_offset + obj.offset, block));
            }

            if Path::new(&src) != Path::new(&dst) {
                fs::copy(&src, &dst)
                    .map_err(|e| err("E-IO", format!("copy {src} -> {dst}: {e}"), span))?;
            }
            {
                let mut f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&dst)
                    .map_err(|e| err("E-IO", format!("open {dst}: {e}"), span))?;
                for (phys_off, block) in &encoded_writes {
                    f.seek(SeekFrom::Start(*phys_off))
                        .map_err(|e| err("E-IO", format!("seek {phys_off}: {e}"), span))?;
                    f.write_all(block)
                        .map_err(|e| err("E-IO", format!("write {dst}: {e}"), span))?;
                }
                f.sync_all()
                    .map_err(|e| err("E-IO", format!("sync {dst}: {e}"), span))?;
            }

            let out_bytes = fs::metadata(&dst)
                .map_err(|e| err("E-IO", format!("{dst}: {e}"), span))?
                .len();
            if out_bytes != art.file_bytes {
                return Err(err(
                    "E-IO",
                    format!(
                        "ninfer_rewrite: output size {out_bytes} != source size {}",
                        art.file_bytes
                    ),
                    span,
                ));
            }
            let sha = sha256_file(Path::new(&dst)).map_err(|m| err("E-IO", m, span))?;
            let edited = encoded_writes.len();
            let copied = art.objects.len().saturating_sub(edited);
            it.out.push_str(&format!(
                "ninfer_rewrite: {dst}: {edited} edited, {copied} copied byte for byte; {out_bytes} bytes\n"
            ));

            let mut m = IndexMap::new();
            m.insert("edited".into(), Value::num(edited as f64));
            m.insert("copied".into(), Value::num(copied as f64));
            m.insert("bytes".into(), Value::num(out_bytes as f64));
            m.insert("sha256".into(), Value::str(sha));
            Ok(vec![Value::strukt(m)])
        }
        _ => Err(err("E-UNDEF", format!("unknown ninfer builtin '{name}'"), span)),
    }
}
