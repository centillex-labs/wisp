//! Weight-space forensics, vocab/Unicode masking, closed-form solvers, and I/O helpers.

use crate::builtins::{arr, cell_strings, num, opts, string};
use crate::gguf::Gguf;
use crate::interp::{err, Interp, R};
use crate::tensor::{Tag, Tensor};
use crate::value::Value;
use indexmap::IndexMap;
use rayon::prelude::*;
use serde_json::Value as JVal;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use wisp_syntax::Span;

pub const NAMES: &[&str] = &[
    // vocab, Unicode & strings
    "tok_decode_vocab",
    "utf8_codepoints",
    "vocab_mask",
    "strcmp",
    "contains",
    // stats & indexing
    "std",
    "percentile",
    "argsort",
    "col_sum",
    // forensics & closed-form solvers
    "gram_svd",
    "neuron_scan",
    "ridge_dual",
    "alphaedit_solve",
    "logit_margin",
    "cv_separability",
    // I/O & packaging
    "safetensors_read",
    "json_read",
    "jsonl_read",
    "file_sha256",
];

// ============================================================================
// 1. Vocab, Unicode & String Helpers
// ============================================================================

fn gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend('!' as u32..='~' as u32);
    bs.extend('¡' as u32..='¬' as u32);
    bs.extend('®' as u32..='ÿ' as u32);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter()
        .zip(cs)
        .filter_map(|(b, c)| char::from_u32(c).map(|ch| (ch, b as u8)))
        .collect()
}

pub fn decode_gpt2_token(s: &str, u2b: &HashMap<char, u8>) -> String {
    let mut bytes = Vec::with_capacity(s.len());
    for ch in s.chars() {
        if let Some(&b) = u2b.get(&ch) {
            bytes.push(b);
        } else {
            let mut tmp = [0u8; 4];
            bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn is_han(cp: u32) -> bool {
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2FA1F).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2E80..=0x2FFF).contains(&cp)
}

fn is_cjk_punct(cp: u32) -> bool {
    (0x3000..=0x303F).contains(&cp) || (0xFF01..=0xFF5E).contains(&cp)
}

fn is_kana(cp: u32) -> bool {
    (0x3040..=0x30FF).contains(&cp)
}

fn is_hangul(cp: u32) -> bool {
    (0xAC00..=0xD7AF).contains(&cp)
}

fn is_thai(cp: u32) -> bool {
    (0x0E00..=0x0E7F).contains(&cp)
}

fn match_vocab_kind(s: &str, kind: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    match kind {
        "han" | "han_only" => {
            let mut has_han = false;
            for ch in s.chars() {
                let cp = ch as u32;
                if is_han(cp) || is_cjk_punct(cp) {
                    has_han = true;
                } else if is_kana(cp) || is_hangul(cp) {
                    return false;
                }
            }
            has_han
        }
        "kana" => s.chars().any(|c| is_kana(c as u32)),
        "hangul" => s.chars().any(|c| is_hangul(c as u32)),
        "thai" => s.chars().any(|c| is_thai(c as u32)),
        "cjk_punct" => s.chars().any(|c| is_cjk_punct(c as u32)),
        "en_cap_bare" => {
            let b = s.as_bytes();
            b.len() >= 2 && b[0].is_ascii_uppercase() && b[1..].iter().all(|c| c.is_ascii_lowercase())
        }
        "en_lower_bare" => {
            let b = s.as_bytes();
            b.len() >= 2 && b.iter().all(|c| c.is_ascii_lowercase())
        }
        "en_cap_sp" => {
            let b = s.as_bytes();
            b.len() >= 3
                && b[0] == b' '
                && b[1].is_ascii_uppercase()
                && b[2..].iter().all(|c| c.is_ascii_lowercase())
        }
        "en_lower_sp" => {
            let b = s.as_bytes();
            b.len() >= 3 && b[0] == b' ' && b[1..].iter().all(|c| c.is_ascii_lowercase())
        }
        "en_allcaps" => {
            let b = s.as_bytes();
            let rest = b.strip_prefix(b" ").unwrap_or(b);
            rest.len() >= 2 && rest.iter().all(|c| c.is_ascii_uppercase())
        }
        _ => false,
    }
}

// ============================================================================
// 2. Linear Algebra Helpers (Gram-SVD, Linear Solve, Stats)
// ============================================================================

/// Symmetric Jacobi eigendecomposition for an n x n symmetric matrix (descending eigenvalues).
fn sym_eig_desc(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .partial_cmp(&a[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let evals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let mut evecs = vec![0.0; n * n];
    for (col_new, &col_old) in order.iter().enumerate() {
        for r in 0..n {
            evecs[r * n + col_new] = v[r * n + col_old];
        }
    }
    (evals, evecs)
}

/// Fast randomized / power-iteration top-k SVD via Gram matrix G = X^T X (D x D) when D is large,
/// or exact Jacobi when D <= 128.
fn gram_top_svd(x: &Tensor, k_req: usize) -> Result<(Tensor, Tensor), String> {
    let m = x.rows();
    let d = x.cols();
    if m == 0 || d == 0 {
        return Err("gram_svd requires a non-empty 2D matrix".into());
    }
    let k = k_req.min(d).min(m);
    // Compute G = X^T X (d x d) in parallel over rows of G
    let g: Vec<f64> = (0..d)
        .into_par_iter()
        .flat_map(|i| {
            let mut row = vec![0.0; d];
            for r in 0..m {
                let xri = x.data[r * d + i];
                if xri != 0.0 {
                    let base = r * d;
                    for j in 0..d {
                        row[j] += xri * x.data[base + j];
                    }
                }
            }
            row
        })
        .collect();

    if d <= 128 {
        let (evals, evecs) = sym_eig_desc(&g, d);
        let s: Vec<f64> = evals[..k].iter().map(|&e| e.max(0.0).sqrt()).collect();
        let mut vt = vec![0.0; k * d];
        for j in 0..k {
            for r in 0..d {
                vt[j * d + r] = evecs[r * d + j];
            }
        }
        return Ok((
            Tensor::row(s),
            Tensor::new(vec![k, d], vt, Tag::derived(x.tag)),
        ));
    }

    // Subspace iteration (deflated power iteration) for large D (e.g. D=2048): exact top-k in ms!
    let mut s_vals = Vec::with_capacity(k);
    let mut vecs: Vec<Vec<f64>> = Vec::with_capacity(k);
    for comp in 0..k {
        let mut v = vec![0.0; d];
        for i in 0..d {
            v[i] = ((i * 2654435761 + comp * 1013904223 + 17) % 997) as f64 / 997.0 - 0.5;
        }
        // Orthogonalize against previously found eigenvectors
        for prev in &vecs {
            let dot: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
            for i in 0..d {
                v[i] -= dot * prev[i];
            }
        }
        let nrm = v.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-15);
        for a in &mut v {
            *a /= nrm;
        }
        let mut lambda = 0.0;
        for _ in 0..40 {
            let mut w: Vec<f64> = (0..d)
                .into_par_iter()
                .map(|i| {
                    let base = i * d;
                    let mut acc = 0.0;
                    for j in 0..d {
                        acc += g[base + j] * v[j];
                    }
                    acc
                })
                .collect();
            for prev in &vecs {
                let dot: f64 = w.iter().zip(prev).map(|(a, b)| a * b).sum();
                for i in 0..d {
                    w[i] -= dot * prev[i];
                }
            }
            let new_lambda = w.iter().map(|a| a * a).sum::<f64>().sqrt();
            if new_lambda < 1e-15 {
                lambda = 0.0;
                break;
            }
            let mut diff = 0.0;
            for i in 0..d {
                let nv = w[i] / new_lambda;
                diff += (nv - v[i]).abs();
                v[i] = nv;
            }
            lambda = new_lambda;
            if diff < 1e-9 {
                break;
            }
        }
        s_vals.push(lambda.max(0.0).sqrt());
        vecs.push(v);
    }
    let mut vt = Vec::with_capacity(k * d);
    for v in vecs {
        vt.extend_from_slice(&v);
    }
    Ok((
        Tensor::row(s_vals),
        Tensor::new(vec![k, d], vt, Tag::derived(x.tag)),
    ))
}

fn solve_linear_system(a_in: &[f64], b_in: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for i in 0..n {
        let mut piv = i;
        let mut best = a[i * n + i].abs();
        for r in (i + 1)..n {
            let v = a[r * n + i].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-15 {
            return Err("singular matrix in linear solve".into());
        }
        if piv != i {
            for c in i..n {
                a.swap(i * n + c, piv * n + c);
            }
            b.swap(i, piv);
        }
        let diag = a[i * n + i];
        for r in (i + 1)..n {
            let f = a[r * n + i] / diag;
            if f != 0.0 {
                for c in (i + 1)..n {
                    a[r * n + c] -= f * a[i * n + c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i * n + c] * x[c];
        }
        x[i] = s / a[i * n + i];
    }
    Ok(x)
}

fn ridge_dual_core(
    h_pos: &[f64],
    np: usize,
    h_neg: &[f64],
    nn: usize,
    d: usize,
    w_neg: f64,
    lam: f64,
    balance: bool,
) -> Result<Vec<f64>, String> {
    let n = np + nn;
    let sw = if balance && nn > 0 {
        (w_neg * (np as f64 / nn as f64)).sqrt()
    } else {
        w_neg.sqrt()
    };
    let mut hw = vec![0.0; n * d];
    hw[..np * d].copy_from_slice(&h_pos[..np * d]);
    for i in 0..(nn * d) {
        hw[np * d + i] = sw * h_neg[i];
    }
    let mut k_mat = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let mut dot = 0.0;
            let bi = i * d;
            let bj = j * d;
            for c in 0..d {
                dot += hw[bi + c] * hw[bj + c];
            }
            if i == j {
                dot += lam;
            }
            k_mat[i * n + j] = dot;
            k_mat[j * n + i] = dot;
        }
    }
    let mut yw = vec![0.0; n];
    for i in 0..np {
        yw[i] = 1.0;
    }
    let alpha = solve_linear_system(&k_mat, &yw, n)?;
    let mut a_row = vec![0.0; d];
    for i in 0..n {
        let ai = alpha[i];
        let base = i * d;
        for c in 0..d {
            a_row[c] += ai * hw[base + c];
        }
    }
    Ok(a_row)
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 100.0) / 100.0;
    let pos = clamped * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn json_to_value(j: &JVal) -> Value {
    match j {
        JVal::Null => Value::Arr(Tensor::empty()),
        JVal::Bool(b) => Value::boolean(*b),
        JVal::Number(n) => Value::num(n.as_f64().unwrap_or(f64::NAN)),
        JVal::String(s) => Value::str(s),
        JVal::Array(items) => {
            if !items.is_empty() && items.iter().all(|v| v.is_number()) {
                let nums: Vec<f64> = items
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(f64::NAN))
                    .collect();
                Value::Arr(Tensor::row(nums))
            } else {
                Value::cell(items.iter().map(json_to_value).collect())
            }
        }
        JVal::Object(map) => {
            let mut out = IndexMap::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), json_to_value(v));
            }
            Value::strukt(out)
        }
    }
}

// ============================================================================
// 3. Builtin Dispatcher
// ============================================================================

pub(crate) fn call(
    it: &mut Interp,
    name: &str,
    a: &[Value],
    span: Span,
    nargout: usize,
) -> R<Vec<Value>> {
    let one = |v: Value| Ok(vec![v]);
    match name {
        "strcmp" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "strcmp needs 2 arguments", span));
            }
            let s1 = string(&a[0], span, "first string")?;
            let s2 = string(&a[1], span, "second string")?;
            one(Value::boolean(s1 == s2))
        }
        "contains" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "contains needs 2 arguments", span));
            }
            let s = string(&a[0], span, "string")?;
            let sub = string(&a[1], span, "substring")?;
            one(Value::boolean(s.contains(&sub)))
        }
        "utf8_codepoints" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "utf8_codepoints needs 1 argument", span));
            }
            let s = string(&a[0], span, "string")?;
            let cps: Vec<f64> = s.chars().map(|c| c as u32 as f64).collect();
            one(Value::Arr(Tensor::row(cps)))
        }
        "tok_decode_vocab" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "tok_decode_vocab needs 1 argument (GGUF path)", span));
            }
            let path = string(&a[0], span, "GGUF path")?;
            let g = Gguf::open(&path).map_err(|m| err("E-IO", m, span))?;
            let kv = g
                .kv("tokenizer.ggml.tokens")
                .ok_or_else(|| err("E-IO", format!("{path}: missing tokenizer.ggml.tokens"), span))?;
            let raw = g.meta_value(kv).map_err(|m| err("E-IO", m, span))?;
            let raw_toks = cell_strings(&raw, span, "tokenizer.ggml.tokens")?;
            let u2b = gpt2_unicode_to_byte();
            let decoded_strs: Vec<String> = raw_toks
                .par_iter()
                .map(|s| decode_gpt2_token(s, &u2b))
                .collect();
            let decoded: Vec<Value> = decoded_strs.into_iter().map(Value::str).collect();
            one(Value::cell(decoded))
        }
        "vocab_mask" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "vocab_mask(tokens, kind) needs 2 arguments", span));
            }
            let toks = cell_strings(&a[0], span, "tokens cell")?;
            let kind = string(&a[1], span, "mask kind")?;
            let valid = [
                "han",
                "han_only",
                "kana",
                "hangul",
                "thai",
                "cjk_punct",
                "en_cap_bare",
                "en_lower_bare",
                "en_cap_sp",
                "en_lower_sp",
                "en_allcaps",
            ];
            if !valid.contains(&kind.as_str()) {
                return Err(err(
                    "E-ARGS",
                    format!("unknown vocab_mask kind '{kind}'; expected one of: {}", valid.join(", ")),
                    span,
                ));
            }
            let mask: Vec<f64> = toks
                .par_iter()
                .map(|s| if match_vocab_kind(s, &kind) { 1.0 } else { 0.0 })
                .collect();
            one(Value::Arr(Tensor::col(mask)))
        }
        "std" => {
            if a.is_empty() || a.len() > 2 {
                return Err(err("E-ARGS", "std(x, [dim]) takes 1 or 2 arguments", span));
            }
            let t = arr(it, &a[0], span)?;
            if a.len() == 1 {
                let n = t.data.len() as f64;
                if n == 0.0 {
                    return one(Value::num(f64::NAN));
                }
                let mean = t.data.iter().sum::<f64>() / n;
                let var = t.data.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
                return one(Value::num(var.sqrt()));
            }
            let dim = num(it, &a[1], span, "dim")? as usize;
            let (r, c) = (t.rows(), t.cols());
            match dim {
                1 => {
                    let mut out = vec![0.0; c];
                    for j in 0..c {
                        let mean = (0..r).map(|i| t.data[i * c + j]).sum::<f64>() / r as f64;
                        let var = (0..r)
                            .map(|i| (t.data[i * c + j] - mean).powi(2))
                            .sum::<f64>()
                            / r as f64;
                        out[j] = var.sqrt();
                    }
                    one(Value::Arr(Tensor::new(vec![1, c], out, Tag::derived(t.tag))))
                }
                2 => {
                    let mut out = vec![0.0; r];
                    for i in 0..r {
                        let row = &t.data[i * c..(i + 1) * c];
                        let mean = row.iter().sum::<f64>() / c as f64;
                        let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / c as f64;
                        out[i] = var.sqrt();
                    }
                    one(Value::Arr(Tensor::new(vec![r, 1], out, Tag::derived(t.tag))))
                }
                _ => Err(err("E-ARGS", "std dim must be 1 or 2", span)),
            }
        }
        "percentile" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "percentile(x, p) needs 2 arguments", span));
            }
            let t = arr(it, &a[0], span)?;
            let p = num(it, &a[1], span, "p")?;
            let mut s: Vec<f64> = t.data.iter().copied().filter(|v| !v.is_nan()).collect();
            s.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            one(Value::num(percentile_sorted(&s, p)))
        }
        "argsort" => {
            if a.is_empty() || a.len() > 2 {
                return Err(err("E-ARGS", "argsort(x, ['descend']) takes 1 or 2 arguments", span));
            }
            let t = arr(it, &a[0], span)?;
            let desc = if a.len() == 2 {
                string(&a[1], span, "direction")? == "descend"
            } else {
                false
            };
            let mut idx: Vec<usize> = (0..t.data.len()).collect();
            idx.sort_by(|&i, &j| {
                let ord = t.data[i]
                    .partial_cmp(&t.data[j])
                    .unwrap_or(std::cmp::Ordering::Equal);
                if desc { ord.reverse() } else { ord }
            });
            one(Value::Arr(Tensor::row(
                idx.into_iter().map(|i| i as f64).collect(),
            )))
        }
        "col_sum" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "col_sum(X) needs 1 argument", span));
            }
            let t = arr(it, &a[0], span)?;
            let (r, c) = (t.rows(), t.cols());
            let mut out = vec![0.0; c];
            for i in 0..r {
                let base = i * c;
                for j in 0..c {
                    out[j] += t.data[base + j];
                }
            }
            one(Value::Arr(Tensor::new(vec![c, 1], out, Tag::derived(t.tag))))
        }
        "gram_svd" => {
            if a.is_empty() || a.len() > 2 {
                return Err(err("E-ARGS", "gram_svd(X, [k]) takes 1 or 2 arguments", span));
            }
            let x = arr(it, &a[0], span)?;
            let k = if a.len() == 2 {
                num(it, &a[1], span, "k")? as usize
            } else {
                5.min(x.cols()).min(x.rows())
            };
            let (s, vt) = gram_top_svd(&x, k).map_err(|m| err("E-MATH", m, span))?;
            if nargout >= 2 {
                Ok(vec![Value::Arr(s), Value::Arr(vt)])
            } else {
                one(Value::Arr(s))
            }
        }
        "neuron_scan" => {
            if a.len() < 2 || a.len() > 3 {
                return Err(err("E-ARGS", "neuron_scan(W, u_dir, [top_k]) takes 2 or 3 arguments", span));
            }
            let w = arr(it, &a[0], span)?;
            let u = arr(it, &a[1], span)?;
            let (d, n_neurons) = (w.rows(), w.cols());
            if u.numel() != d {
                return Err(err(
                    "E-SHAPE",
                    format!("neuron_scan: u_dir length {} must match W rows {}", u.numel(), d),
                    span,
                ));
            }
            let top_k = if a.len() == 3 {
                (num(it, &a[2], span, "top_k")? as usize).min(n_neurons)
            } else {
                10.min(n_neurons)
            };
            let u_norm = u.data.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-15);
            let u_unit: Vec<f64> = u.data.iter().map(|x| x / u_norm).collect();
            let stats: Vec<(usize, f64, f64)> = (0..n_neurons)
                .into_par_iter()
                .map(|j| {
                    let mut dot = 0.0;
                    let mut nsq = 0.0;
                    for i in 0..d {
                        let v = w.data[i * n_neurons + j];
                        dot += u_unit[i] * v;
                        nsq += v * v;
                    }
                    let cn = nsq.sqrt();
                    let cos = if cn > 1e-15 { dot / cn } else { 0.0 };
                    (j, cos, cn)
                })
                .collect();
            let mut order = stats;
            order.sort_by(|x, y| {
                y.1.abs()
                    .partial_cmp(&x.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            order.truncate(top_k);
            let sigma_base = (d as f64).sqrt();
            let idx: Vec<f64> = order.iter().map(|x| x.0 as f64).collect();
            let cos: Vec<f64> = order.iter().map(|x| x.1).collect();
            let zscore: Vec<f64> = order.iter().map(|x| x.1 * sigma_base).collect();
            let norms: Vec<f64> = order.iter().map(|x| x.2).collect();
            let mut out = IndexMap::new();
            out.insert("idx".to_string(), Value::Arr(Tensor::row(idx)));
            out.insert("cos".to_string(), Value::Arr(Tensor::row(cos)));
            out.insert("zscore".to_string(), Value::Arr(Tensor::row(zscore)));
            out.insert("norms".to_string(), Value::Arr(Tensor::row(norms)));
            one(Value::strukt(out))
        }
        "ridge_dual" => {
            if a.len() < 2 {
                return Err(err("E-ARGS", "ridge_dual(H_pos, H_neg, [opts...]) needs at least 2 arguments", span));
            }
            let hp = arr(it, &a[0], span)?;
            let hn = arr(it, &a[1], span)?;
            if hp.cols() != hn.cols() {
                return Err(err("E-SHAPE", "ridge_dual: H_pos and H_neg must have the same number of columns", span));
            }
            let mut w_neg = 1.0;
            let mut lam = 10000.0;
            let mut balance = false;
            for (k, v) in opts(a, 2, span)? {
                match k.as_str() {
                    "w_neg" => w_neg = num(it, &v, span, "'w_neg'")?,
                    "lam" => lam = num(it, &v, span, "'lam'")?,
                    "balance" => balance = num(it, &v, span, "'balance'")? != 0.0,
                    other => return Err(err("E-ARGS", format!("unknown ridge_dual option '{other}'"), span)),
                }
            }
            let a_row = ridge_dual_core(&hp.data, hp.rows(), &hn.data, hn.rows(), hp.cols(), w_neg, lam, balance)
                .map_err(|m| err("E-MATH", m, span))?;
            let tag = Tag::combine(hp.tag, hn.tag);
            one(Value::Arr(Tensor::new(vec![1, hp.cols()], a_row, Tag::derived(tag))))
        }
        "alphaedit_solve" => {
            if a.len() < 3 {
                return Err(err("E-ARGS", "alphaedit_solve(K_pos, K_neg, K_pres, [opts...]) needs at least 3 arguments", span));
            }
            let kp = arr(it, &a[0], span)?;
            let kn = arr(it, &a[1], span)?;
            let kpr = arr(it, &a[2], span)?;
            let d = kp.cols();
            if kn.cols() != d || kpr.cols() != d {
                return Err(err("E-SHAPE", "alphaedit_solve: all key matrices must have the same number of columns", span));
            }
            let mut w_pos = 2.0;
            let mut w_neg = 3.5;
            let mut w_pres = 20.0;
            let mut y_pos = 0.25;
            let mut y_neg = -1.10;
            let mut lam = 40.0;
            let mut balance = false;
            for (k, v) in opts(a, 3, span)? {
                match k.as_str() {
                    "w_pos" => w_pos = num(it, &v, span, "'w_pos'")?,
                    "w_neg" => w_neg = num(it, &v, span, "'w_neg'")?,
                    "w_pres" => w_pres = num(it, &v, span, "'w_pres'")?,
                    "y_pos" => y_pos = num(it, &v, span, "'y_pos'")?,
                    "y_neg" => y_neg = num(it, &v, span, "'y_neg'")?,
                    "lam" => lam = num(it, &v, span, "'lam'")?,
                    "balance" => balance = num(it, &v, span, "'balance'")? != 0.0,
                    other => return Err(err("E-ARGS", format!("unknown alphaedit_solve option '{other}'"), span)),
                }
            }
            let scale = |w: f64, rows: usize| {
                if balance && rows > 0 { w * (50.0 / rows as f64) } else { w }
            };
            let wp = scale(w_pos, kp.rows());
            let wn = scale(w_neg, kn.rows());
            let wpr = scale(w_pres, kpr.rows());

            let mut a_mat = vec![0.0; d * d];
            let mut b_vec = vec![0.0; d];
            let mut accum = |mat: &Tensor, w: f64, y: f64| {
                let r = mat.rows();
                for row in 0..r {
                    let base = row * d;
                    for i in 0..d {
                        let xi = mat.data[base + i];
                        if y != 0.0 {
                            b_vec[i] += w * y * xi;
                        }
                        let wxi = w * xi;
                        for j in i..d {
                            a_mat[i * d + j] += wxi * mat.data[base + j];
                        }
                    }
                }
            };
            accum(&kp, wp, y_pos);
            accum(&kn, wn, y_neg);
            accum(&kpr, wpr, 0.0);
            for i in 0..d {
                a_mat[i * d + i] += lam;
                for j in (i + 1)..d {
                    a_mat[j * d + i] = a_mat[i * d + j];
                }
            }
            let dw = solve_linear_system(&a_mat, &b_vec, d).map_err(|m| err("E-MATH", m, span))?;
            let tag = Tag::combine(Tag::combine(kp.tag, kn.tag), kpr.tag);
            one(Value::Arr(Tensor::new(vec![1, d], dw, Tag::derived(tag))))
        }
        "logit_margin" => {
            if a.len() != 4 {
                return Err(err("E-ARGS", "logit_margin(W, h, mask_pos, mask_neg) needs 4 arguments", span));
            }
            let w = arr(it, &a[0], span)?;
            let h = arr(it, &a[1], span)?;
            let mp = arr(it, &a[2], span)?;
            let mn = arr(it, &a[3], span)?;
            let (v_rows, d) = (w.rows(), w.cols());
            if h.numel() != d || mp.numel() != v_rows || mn.numel() != v_rows {
                return Err(err("E-SHAPE", "logit_margin: dimension mismatch", span));
            }
            let (top_pos, top_neg) = (0..v_rows)
                .into_par_iter()
                .fold(
                    || (f64::NEG_INFINITY, f64::NEG_INFINITY),
                    |(mut tp, mut tn), i| {
                        let is_p = mp.data[i] != 0.0;
                        let is_n = mn.data[i] != 0.0;
                        if is_p || is_n {
                            let base = i * d;
                            let mut dot = 0.0;
                            for c in 0..d {
                                dot += w.data[base + c] * h.data[c];
                            }
                            if is_p && dot > tp {
                                tp = dot;
                            }
                            if is_n && dot > tn {
                                tn = dot;
                            }
                        }
                        (tp, tn)
                    },
                )
                .reduce(
                    || (f64::NEG_INFINITY, f64::NEG_INFINITY),
                    |(p1, n1), (p2, n2)| (p1.max(p2), n1.max(n2)),
                );
            let mut out = IndexMap::new();
            out.insert("top_pos".to_string(), Value::num(top_pos));
            out.insert("top_neg".to_string(), Value::num(top_neg));
            out.insert("margin".to_string(), Value::num(top_pos - top_neg));
            one(Value::strukt(out))
        }
        "cv_separability" => {
            if a.len() < 2 {
                return Err(err("E-ARGS", "cv_separability(X_pos, X_neg, [opts...]) needs at least 2 arguments", span));
            }
            let xp = arr(it, &a[0], span)?;
            let xn = arr(it, &a[1], span)?;
            if xp.cols() != xn.cols() {
                return Err(err("E-SHAPE", "cv_separability: X_pos and X_neg must have the same columns", span));
            }
            let mut folds = 5usize;
            let mut lam = 10000.0;
            let mut w_neg = 2.0;
            for (k, v) in opts(a, 2, span)? {
                match k.as_str() {
                    "folds" => folds = (num(it, &v, span, "'folds'")? as usize).max(2),
                    "lam" => lam = num(it, &v, span, "'lam'")?,
                    "w_neg" => w_neg = num(it, &v, span, "'w_neg'")?,
                    other => return Err(err("E-ARGS", format!("unknown cv_separability option '{other}'"), span)),
                }
            }
            let (np, nn, d) = (xp.rows(), xn.rows(), xp.cols());
            let mut pos_scores = Vec::with_capacity(np);
            let mut neg_scores = Vec::with_capacity(nn);
            for f in 0..folds {
                let mut tr_p = Vec::new();
                let mut te_p = Vec::new();
                for i in 0..np {
                    if i % folds == f { te_p.push(i); } else { tr_p.push(i); }
                }
                let mut tr_n = Vec::new();
                let mut te_n = Vec::new();
                for i in 0..nn {
                    if i % folds == f { te_n.push(i); } else { tr_n.push(i); }
                }
                if tr_p.is_empty() || tr_n.is_empty() {
                    continue;
                }
                let mut hp = Vec::with_capacity(tr_p.len() * d);
                for &i in &tr_p {
                    hp.extend_from_slice(&xp.data[i * d..(i + 1) * d]);
                }
                let mut hn = Vec::with_capacity(tr_n.len() * d);
                for &i in &tr_n {
                    hn.extend_from_slice(&xn.data[i * d..(i + 1) * d]);
                }
                let w = ridge_dual_core(&hp, tr_p.len(), &hn, tr_n.len(), d, w_neg, lam, false)
                    .map_err(|m| err("E-MATH", m, span))?;
                for &i in &te_p {
                    let dot: f64 = xp.data[i * d..(i + 1) * d].iter().zip(&w).map(|(x, y)| x * y).sum();
                    pos_scores.push(dot);
                }
                for &i in &te_n {
                    let dot: f64 = xn.data[i * d..(i + 1) * d].iter().zip(&w).map(|(x, y)| x * y).sum();
                    neg_scores.push(dot);
                }
            }
            let pm = pos_scores.iter().sum::<f64>() / pos_scores.len().max(1) as f64;
            let nm = neg_scores.iter().sum::<f64>() / neg_scores.len().max(1) as f64;
            let pv = pos_scores.iter().map(|&x| (x - pm).powi(2)).sum::<f64>() / pos_scores.len().max(1) as f64;
            let nv = neg_scores.iter().map(|&x| (x - nm).powi(2)).sum::<f64>() / neg_scores.len().max(1) as f64;
            let dprime = (pm - nm) / (0.5 * (pv + nv)).sqrt().max(1e-12);
            let mut ps = pos_scores.clone();
            ps.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let mut ns = neg_scores.clone();
            ns.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let pos_p10 = percentile_sorted(&ps, 10.0);
            let neg_p90 = percentile_sorted(&ns, 90.0);
            let above = neg_scores.iter().filter(|&&x| x > pos_p10).count() as f64
                / neg_scores.len().max(1) as f64;
            let mut out = IndexMap::new();
            out.insert("dprime".to_string(), Value::num(dprime));
            out.insert("pos_mean".to_string(), Value::num(pm));
            out.insert("pos_p10".to_string(), Value::num(pos_p10));
            out.insert("neg_mean".to_string(), Value::num(nm));
            out.insert("neg_p90".to_string(), Value::num(neg_p90));
            out.insert("neg_above_p10".to_string(), Value::num(above));
            one(Value::strukt(out))
        }
        "safetensors_read" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "safetensors_read(path_or_dir, tensor_name) needs 2 arguments", span));
            }
            let path = string(&a[0], span, "safetensors path or directory")?;
            let tname = string(&a[1], span, "tensor name")?;
            let t = crate::weight_study::read_st_tensor(&path, &tname)
                .map_err(|m| err("E-IO", m, span))?;
            one(Value::Arr(t))
        }
        "json_read" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "json_read(path) needs 1 argument", span));
            }
            let path = string(&a[0], span, "JSON path")?;
            let text = fs::read_to_string(&path).map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            let j: JVal = serde_json::from_str(&text)
                .map_err(|e| err("E-IO", format!("{path}: invalid JSON: {e}"), span))?;
            one(json_to_value(&j))
        }
        "jsonl_read" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "jsonl_read(path) needs 1 argument", span));
            }
            let path = string(&a[0], span, "JSONL path")?;
            let text = fs::read_to_string(&path).map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            let mut items = Vec::new();
            for (ln, line) in text.lines().enumerate() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                let j: JVal = serde_json::from_str(t).map_err(|e| {
                    err("E-IO", format!("{path}:{}: invalid JSON: {e}", ln + 1), span)
                })?;
                items.push(json_to_value(&j));
            }
            one(Value::cell(items))
        }
        "file_sha256" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "file_sha256(path) needs 1 argument", span));
            }
            let path = string(&a[0], span, "file path")?;
            let mut f = fs::File::open(&path).map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = f.read(&mut buf).map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
            let hex: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
            one(Value::str(hex))
        }
        _ => unreachable!(),
    }
}
