//! Wisp Certificate Verification Mode (`certificate.wisp`).
//!
//! Enforces strict read-only verification (`E-CERT-READONLY`), validates the
//! `wisp-cert/v1` schema and `thai-script-guard/v1alpha1` profile floors,
//! verifies cryptographic SHA-256 hashes of both certified and base models,
//! performs streaming undeclared-edit auditing (Option B), and executes all
//! `test_*(ctx)` verifiers with `ctx.cert` bound.

use crate::gguf::Gguf;
use crate::ninfer::NinferArtifact;
use crate::testing::{self, TestMethod};
use crate::value::{FuncVal, Value};
use crate::weight_study::{read_st_tensor, resolve_safetensors_map};
use crate::Interp;
use indexmap::IndexMap;
use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Returns true iff the file's basename is the reserved `certificate.wisp`.
pub fn is_certificate_path(path: &str) -> bool {
    Path::new(path).file_name() == Some(OsStr::new("certificate.wisp"))
}

#[derive(Default, Clone, Debug)]
pub struct CertOptions {
    pub model_override: Option<String>,
    pub base_override: Option<String>,
    pub budget: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CertCheck {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CertTestOutcome {
    pub name: String,
    pub passed: bool,
    pub skipped: Option<String>,
    pub output: String,
    pub errors: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CertReport {
    pub status: String,
    pub schema: String,
    pub profile: String,
    pub tier: String,
    pub wisp_version: String,
    pub certificate_path: String,
    pub certificate_sha256: String,
    pub base_model: String,
    pub base_path: Option<String>,
    pub base_sha256: String,
    pub model_name: String,
    pub model_version: String,
    pub model_path: Option<String>,
    pub model_sha256: String,
    pub declared_edited_tensors: Vec<String>,
    pub undeclared_edited_tensors: Vec<String>,
    pub checks: Vec<CertCheck>,
    pub tests: Vec<CertTestOutcome>,
    pub errors: Vec<String>,
}

impl CertReport {
    pub fn is_verified(&self) -> bool {
        self.status == "VERIFIED"
    }

    pub fn format_human(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "=== Wisp Certificate Verification: {} ===\n",
            self.status
        ));
        out.push_str(&format!(
            "Schema:      {} | Profile: {} | Tier: {}\n",
            self.schema, self.profile, self.tier
        ));
        out.push_str(&format!(
            "Certificate: {} (sha256: {}...)\n",
            self.certificate_path,
            &self.certificate_sha256[..self.certificate_sha256.len().min(16)]
        ));
        out.push_str(&format!(
            "Model:       {} {} (sha256: {}...)\n",
            self.model_name,
            self.model_version,
            &self.model_sha256[..self.model_sha256.len().min(16)]
        ));
        out.push_str(&format!(
            "Base:        {} (sha256: {}...)\n",
            self.base_model,
            &self.base_sha256[..self.base_sha256.len().min(16)]
        ));
        out.push_str(&format!(
            "Edits:       {} declared, {} undeclared\n",
            self.declared_edited_tensors.len(),
            self.undeclared_edited_tensors.len()
        ));
        out.push_str("\nChecks:\n");
        for c in &self.checks {
            let tag = if c.passed { "PASS" } else { "FAIL" };
            out.push_str(&format!("  [{tag}] {}: {}\n", c.name, c.detail));
        }
        if !self.tests.is_empty() {
            out.push_str("\nTests:\n");
            for t in &self.tests {
                if let Some(ref reason) = t.skipped {
                    out.push_str(&format!("  [SKIP] {} ({reason})\n", t.name));
                } else if t.passed {
                    out.push_str(&format!("  [PASS] {}\n", t.name));
                } else {
                    out.push_str(&format!("  [FAIL] {}\n", t.name));
                    for e in &t.errors {
                        out.push_str(&format!("         {e}\n"));
                    }
                }
            }
        }
        if !self.errors.is_empty() {
            out.push_str("\nErrors:\n");
            for e in &self.errors {
                out.push_str(&format!("  - {e}\n"));
            }
        }
        out
    }
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn resolve_artifact_path(cert_path: &Path, candidate: &str) -> PathBuf {
    let p = Path::new(candidate);
    if p.exists() || p.is_absolute() {
        return p.to_path_buf();
    }
    if let Some(parent) = cert_path.parent() {
        let rel = parent.join(p);
        if rel.exists() {
            return rel;
        }
    }
    p.to_path_buf()
}

fn get_struct<'a>(
    v: &'a Value,
    ctx: &str,
) -> Result<&'a IndexMap<String, Value>, String> {
    match v {
        Value::Struct(m) => Ok(m),
        other => Err(format!("E-CERT-SCHEMA: {ctx} must be a struct, got {}", other.kind())),
    }
}

fn req_str(m: &IndexMap<String, Value>, key: &str, ctx: &str) -> Result<String, String> {
    match m.get(key) {
        Some(Value::Str(s)) if !s.is_empty() => Ok(s.to_string()),
        Some(Value::Str(_)) => Err(format!("E-CERT-SCHEMA: {ctx}.{key} must be a non-empty string")),
        Some(other) => Err(format!(
            "E-CERT-SCHEMA: {ctx}.{key} must be a string, got {}",
            other.kind()
        )),
        None => Err(format!("E-CERT-SCHEMA: missing required field {ctx}.{key}")),
    }
}

fn req_num(m: &IndexMap<String, Value>, key: &str, ctx: &str) -> Result<f64, String> {
    match m.get(key) {
        Some(Value::Arr(t)) if t.is_scalar() && t.data[0].is_finite() => Ok(t.data[0]),
        Some(other) => Err(format!(
            "E-CERT-SCHEMA: {ctx}.{key} must be a finite number, got {}",
            other.kind()
        )),
        None => Err(format!("E-CERT-SCHEMA: missing required metric {ctx}.{key}")),
    }
}

fn req_field<'a>(m: &'a IndexMap<String, Value>, key: &str, ctx: &str) -> Result<&'a Value, String> {
    m.get(key)
        .ok_or_else(|| format!("E-CERT-SCHEMA: missing required field {ctx}.{key}"))
}

fn collect_declared_edits(edits_val: &Value) -> Result<Vec<String>, String> {
    let cell = match edits_val {
        Value::Cell(c) => c,
        other => {
            return Err(format!(
                "E-CERT-SCHEMA: cert.edits must be a cell array, got {}",
                other.kind()
            ))
        }
    };
    let mut names = Vec::new();
    for (idx, item) in cell.iter().enumerate() {
        let em = get_struct(item, &format!("cert.edits{{{idx}}}"))?;
        let _ = req_str(em, "method", &format!("cert.edits{{{idx}}}"))?;
        let _ = req_str(em, "why", &format!("cert.edits{{{idx}}}"))?;
        match em.get("tensors") {
            Some(Value::Cell(tc)) => {
                for (j, tv) in tc.iter().enumerate() {
                    match tv {
                        Value::Str(s) if !s.is_empty() => names.push(s.to_string()),
                        _ => {
                            return Err(format!(
                                "E-CERT-SCHEMA: cert.edits{{{idx}}}.tensors{{{j}}} must be a non-empty string"
                            ))
                        }
                    }
                }
            }
            _ => {
                return Err(format!(
                    "E-CERT-SCHEMA: cert.edits{{{idx}}}.tensors must be a cell array of tensor names"
                ))
            }
        }
    }
    Ok(names)
}

/// Compares two raw byte ranges across two open files using constant streaming memory.
/// Used to audit untouched GGUF tensors bit-for-bit without needing a float decoder
/// (works for every GGML quantization type including IQ1_S / IQ2_S / IQ3_XXS / IQ3_S).
fn raw_ranges_equal(
    fb: &mut fs::File,
    off_b: u64,
    fm: &mut fs::File,
    off_m: u64,
    len: u64,
    buf_b: &mut [u8],
    buf_m: &mut [u8],
) -> Result<bool, String> {
    fb.seek(SeekFrom::Start(off_b))
        .map_err(|e| format!("seek base tensor at {off_b}: {e}"))?;
    fm.seek(SeekFrom::Start(off_m))
        .map_err(|e| format!("seek model tensor at {off_m}: {e}"))?;
    let mut rem = len;
    while rem > 0 {
        let take = (rem as usize).min(buf_b.len());
        fb.read_exact(&mut buf_b[..take])
            .map_err(|e| format!("read base tensor bytes: {e}"))?;
        fm.read_exact(&mut buf_m[..take])
            .map_err(|e| format!("read model tensor bytes: {e}"))?;
        if buf_b[..take] != buf_m[..take] {
            return Ok(false);
        }
        rem -= take as u64;
    }
    Ok(true)
}

/// Streams across base and certified model (GGUF or SafeTensors) to verify:
/// 1. Every tensor NOT in `declared` is bit-for-bit identical (raw byte comparison for GGUF,
///    works on all quant types including IQ2_S / IQ3_XXS / IQ3_S).
/// 2. Every tensor in `declared` exists and (when decodable) contains only finite weights.
fn audit_model_diff(
    base_path: &Path,
    model_path: &Path,
    declared: &HashSet<String>,
) -> Result<(Vec<String>, Vec<String>), String> {
    let base_s = base_path.to_string_lossy();
    let model_s = model_path.to_string_lossy();
    let is_gguf = model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let is_ninfer = model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ninfer"));

    let mut undeclared = Vec::new();
    let mut nonfinite = Vec::new();

    if is_ninfer {
        let nb = NinferArtifact::open(base_path)?;
        let nm = NinferArtifact::open(model_path)?;
        let mut fb = fs::File::open(base_path)
            .map_err(|e| format!("{}: {e}", base_path.display()))?;
        let mut fm = fs::File::open(model_path)
            .map_err(|e| format!("{}: {e}", model_path.display()))?;
        let mut buf_b = vec![0u8; 4 * 1024 * 1024];
        let mut buf_m = vec![0u8; 4 * 1024 * 1024];

        // Resolve declared names (binding name or object id) to physical object IDs
        let mut declared_ids: HashSet<String> = HashSet::new();
        for name in declared {
            declared_ids.insert(name.clone());
            if let Ok(obj) = nm.resolve(name) {
                declared_ids.insert(obj.id.clone());
            }
        }

        for ob in &nb.objects {
            if !nm.by_id.contains_key(&ob.id) && !declared_ids.contains(&ob.id) {
                undeclared.push(format!("{} (deleted)", ob.id));
            }
        }

        for om in &nm.objects {
            if declared_ids.contains(&om.id) {
                if om.kind == "tensor" {
                    match nm.read_tensor(&om.id) {
                        Ok(xm) => {
                            if xm.data.par_iter().any(|x| !x.is_finite()) {
                                nonfinite.push(om.id.clone());
                            }
                        }
                        Err(e) if e.contains("but not decoding in Wisp") => {}
                        Err(e) => return Err(e),
                    }
                }
                continue;
            }
            let Some(&b_idx) = nb.by_id.get(&om.id) else {
                undeclared.push(format!("{} (added)", om.id));
                continue;
            };
            let ob = &nb.objects[b_idx];
            if ob.shape != om.shape || ob.format != om.format || ob.bytes != om.bytes {
                undeclared.push(format!("{} (shape/format/size changed)", om.id));
                continue;
            }
            if nb.files.len() == 1 && nm.files.len() == 1 {
                let equal = raw_ranges_equal(
                    &mut fb,
                    nb.payload_offset + ob.offset,
                    &mut fm,
                    nm.payload_offset + om.offset,
                    ob.bytes,
                    &mut buf_b,
                    &mut buf_m,
                )?;
                if !equal {
                    undeclared.push(om.id.clone());
                }
            } else {
                let rb = nb.read_range(ob.offset, ob.bytes)?;
                let rm = nm.read_range(om.offset, om.bytes)?;
                if rb != rm {
                    undeclared.push(om.id.clone());
                }
            }
        }
    } else if is_gguf {
        let gb = Gguf::open(&base_s)?;
        let gm = Gguf::open(&model_s)?;
        let mut fb = fs::File::open(base_path)
            .map_err(|e| format!("{}: {e}", base_path.display()))?;
        let mut fm = fs::File::open(model_path)
            .map_err(|e| format!("{}: {e}", model_path.display()))?;
        let mut buf_b = vec![0u8; 4 * 1024 * 1024];
        let mut buf_m = vec![0u8; 4 * 1024 * 1024];

        let base_map: HashSet<&str> = gb.tensors.iter().map(|t| t.name.as_str()).collect();
        let model_map: HashSet<&str> = gm.tensors.iter().map(|t| t.name.as_str()).collect();
        let max_align = gb.alignment.max(gm.alignment);

        for tb in &gb.tensors {
            if !model_map.contains(tb.name.as_str()) && !declared.contains(&tb.name) {
                undeclared.push(format!("{} (deleted)", tb.name));
            }
        }

        for tm in &gm.tensors {
            let is_decl = declared.contains(&tm.name);
            if is_decl {
                // Check NaN/Inf on declared edited tensors when Wisp can decode their type.
                match gm.read(&tm.name) {
                    Ok(xm) => {
                        if xm.data.par_iter().any(|x| !x.is_finite()) {
                            nonfinite.push(tm.name.clone());
                        }
                    }
                    Err(e) if e.contains("which Wisp can copy but not decode") => {}
                    Err(e) => return Err(e),
                }
                continue;
            }
            if !base_map.contains(tm.name.as_str()) {
                undeclared.push(format!("{} (added)", tm.name));
                continue;
            }
            let tb = gb.tensor(&tm.name)?;
            if tb.shape() != tm.shape() || tb.ty != tm.ty {
                undeclared.push(format!("{} (shape/type changed)", tm.name));
                continue;
            }
            let size_diff = tb.nbytes.abs_diff(tm.nbytes);
            if size_diff >= max_align {
                undeclared.push(format!("{} (byte size changed)", tm.name));
                continue;
            }
            let cmp_len = tb.nbytes.min(tm.nbytes);
            let equal = raw_ranges_equal(
                &mut fb,
                gb.data_start + tb.offset,
                &mut fm,
                gm.data_start + tm.offset,
                cmp_len,
                &mut buf_b,
                &mut buf_m,
            )?;
            if !equal {
                undeclared.push(tm.name.clone());
            }
        }
    } else {
        let mb = resolve_safetensors_map(&base_s)?;
        let mm = resolve_safetensors_map(&model_s)?;
        for name in mm.keys() {
            let is_decl = declared.contains(name);
            if is_decl {
                let xm = read_st_tensor(&model_s, name)?;
                if xm.data.par_iter().any(|x| !x.is_finite()) {
                    nonfinite.push(name.clone());
                }
                continue;
            }
            if !mb.contains_key(name) {
                undeclared.push(format!("{name} (added)"));
                continue;
            }
            let xb = read_st_tensor(&base_s, name)?;
            let xm = read_st_tensor(&model_s, name)?;
            if xb.shape != xm.shape
                || xb
                    .data
                    .par_iter()
                    .zip(xm.data.par_iter())
                    .any(|(&a, &b)| a.to_bits() != b.to_bits())
            {
                undeclared.push(name.clone());
            }
        }
    }
    Ok((undeclared, nonfinite))
}

fn evaluate_thai_script_guard_v1alpha1(
    results: &IndexMap<String, Value>,
    checks: &mut Vec<CertCheck>,
    errors: &mut Vec<String>,
) -> String {
    let metrics = [
        ("natural_clean_pct", 99.50, 99.80, true),
        ("glued_en_th_pct", 1.50, 1.00, false),
        ("think_glued_en_th_pct", 3.50, 2.00, false),
        ("zh_request_pct", 98.00, 99.00, true),
        ("entity_copy_pct", 95.00, 100.00, true),
        ("cot_leak_pct", 0.50, 0.00, false),
        ("empty_or_error_pct", 0.00, 0.00, false),
    ];

    let mut all_pass = true;
    let mut all_gold = true;

    for (key, pass_lim, gold_lim, higher_is_better) in metrics {
        match req_num(results, key, "cert.benchmarks.results") {
            Ok(val) => {
                let ok_pass = if higher_is_better {
                    val >= pass_lim - 1e-9
                } else {
                    val <= pass_lim + 1e-9
                };
                let ok_gold = if higher_is_better {
                    val >= gold_lim - 1e-9
                } else {
                    val <= gold_lim + 1e-9
                };
                let op = if higher_is_better { ">=" } else { "<=" };
                checks.push(CertCheck {
                    name: format!("profile.{key}"),
                    passed: ok_pass,
                    detail: format!(
                        "{val:.2}% (pass {op} {pass_lim:.2}%, gold {op} {gold_lim:.2}%)"
                    ),
                });
                if !ok_pass {
                    all_pass = false;
                    errors.push(format!(
                        "E-CERT-PROFILE: {key} = {val:.2}% failed thai-script-guard/v1alpha1 floor ({op} {pass_lim:.2}%)"
                    ));
                }
                if !ok_gold {
                    all_gold = false;
                }
            }
            Err(e) => {
                all_pass = false;
                all_gold = false;
                checks.push(CertCheck {
                    name: format!("profile.{key}"),
                    passed: false,
                    detail: e.clone(),
                });
                errors.push(e);
            }
        }
    }

    if !all_pass {
        "failed".to_string()
    } else if all_gold {
        "gold".to_string()
    } else {
        "pass".to_string()
    }
}

/// Execute `certificate.wisp` in strict read-only verification mode.
pub fn verify(path: &str, opts: &CertOptions) -> Result<CertReport, String> {
    let cert_path = Path::new(path);
    let src = fs::read_to_string(cert_path).map_err(|e| format!("{path}: {e}"))?;
    let cert_sha = sha256_file(cert_path)?;
    let program = wisp_syntax::parse(&src).map_err(|d| d.render(path, &src))?;
    let tests = testing::discover(&program).map_err(|d| d.render(path, &src))?;

    let mut report = CertReport {
        status: "FAILED".to_string(),
        schema: String::new(),
        profile: String::new(),
        tier: "failed".to_string(),
        wisp_version: env!("CARGO_PKG_VERSION").to_string(),
        certificate_path: path.to_string(),
        certificate_sha256: cert_sha,
        base_model: String::new(),
        base_path: None,
        base_sha256: String::new(),
        model_name: String::new(),
        model_version: String::new(),
        model_path: None,
        model_sha256: String::new(),
        declared_edited_tensors: Vec::new(),
        undeclared_edited_tensors: Vec::new(),
        checks: Vec::new(),
        tests: Vec::new(),
        errors: Vec::new(),
    };

    // 1. Run top-level declarations in strict read-only mode
    let mut it = Interp::new(path, &src);
    it.echo = false;
    it.read_only = true;
    it.harness.passes = opts.budget;
    let env = match it.run(&program) {
        Ok(env) => env,
        Err(d) => {
            report.errors.push(d.render(path, &src));
            return Ok(report);
        }
    };

    // 2. Validate required `cert` struct & 6 governance sections
    let cert_val = match env.get("cert") {
        Some(v) => v.clone(),
        None => {
            report
                .errors
                .push("E-CERT-SCHEMA: certificate.wisp must define top-level `cert` struct".into());
            return Ok(report);
        }
    };
    let cert_map = match get_struct(&cert_val, "cert") {
        Ok(m) => m.clone(),
        Err(e) => {
            report.errors.push(e);
            return Ok(report);
        }
    };

    let parse_schema = || -> Result<
        (
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            Vec<String>,
            IndexMap<String, Value>,
        ),
        String,
    > {
        let schema = req_str(&cert_map, "schema", "cert")?;
        if schema != "wisp-cert/v1" {
            return Err(format!(
                "E-CERT-SCHEMA: unsupported cert.schema '{schema}' (expected 'wisp-cert/v1')"
            ));
        }
        let profile = req_str(&cert_map, "profile", "cert")?;
        let issuer = get_struct(req_field(&cert_map, "issuer", "cert")?, "cert.issuer")?;
        let _ = req_str(issuer, "org", "cert.issuer")?;
        let _ = req_str(issuer, "cert_id", "cert.issuer")?;
        let _ = req_str(issuer, "issued_at", "cert.issuer")?;

        let base = get_struct(req_field(&cert_map, "base", "cert")?, "cert.base")?;
        let base_name = req_str(base, "name", "cert.base")?;
        let base_art = req_str(base, "artifact", "cert.base")?;
        let base_sha = req_str(base, "sha256", "cert.base")?;

        let model = get_struct(req_field(&cert_map, "model", "cert")?, "cert.model")?;
        let model_name = req_str(model, "name", "cert.model")?;
        let model_ver = req_str(model, "version", "cert.model")?;
        let model_art = req_str(model, "artifact", "cert.model")?;
        let model_sha = req_str(model, "sha256", "cert.model")?;

        let benches = get_struct(
            req_field(&cert_map, "benchmarks", "cert")?,
            "cert.benchmarks",
        )?;
        let results = get_struct(
            req_field(benches, "results", "cert.benchmarks")?,
            "cert.benchmarks.results",
        )?
        .clone();

        let _ = req_field(&cert_map, "anomalies", "cert")?;
        let edits_val = req_field(&cert_map, "edits", "cert")?;
        let declared_edits = collect_declared_edits(edits_val)?;
        let _ = get_struct(req_field(&cert_map, "impact", "cert")?, "cert.impact")?;

        Ok((
            schema,
            profile,
            base_name,
            base_art,
            base_sha,
            model_name,
            model_ver,
            model_art,
            model_sha,
            declared_edits,
            results,
        ))
    };

    let (
        schema,
        profile,
        base_name,
        base_art,
        base_sha,
        model_name,
        model_ver,
        model_art,
        model_sha,
        declared_edits,
        bench_results,
    ) = match parse_schema() {
        Ok(x) => x,
        Err(e) => {
            report.checks.push(CertCheck {
                name: "schema".into(),
                passed: false,
                detail: e.clone(),
            });
            report.errors.push(e);
            return Ok(report);
        }
    };

    report.schema = schema;
    report.profile = profile.clone();
    report.base_model = base_name;
    report.base_sha256 = base_sha.clone();
    report.model_name = model_name;
    report.model_version = model_ver;
    report.model_sha256 = model_sha.clone();
    report.declared_edited_tensors = declared_edits.clone();
    report.checks.push(CertCheck {
        name: "schema".into(),
        passed: true,
        detail: "wisp-cert/v1 all 6 required sections valid".into(),
    });

    // 3. Verify certified model artifact (ALWAYS REQUIRED)
    let model_candidate = opts.model_override.as_deref().unwrap_or(&model_art);
    let model_path = resolve_artifact_path(cert_path, model_candidate);
    if !model_path.exists() {
        let msg = format!(
            "E-CERT-MODEL-MISSING: required certified model not found at '{}'",
            model_path.display()
        );
        report.checks.push(CertCheck {
            name: "model_sha256".into(),
            passed: false,
            detail: msg.clone(),
        });
        report.errors.push(msg);
    } else {
        report.model_path = Some(model_path.to_string_lossy().to_string());
        match sha256_file(&model_path) {
            Ok(actual) if actual.eq_ignore_ascii_case(&model_sha) => {
                report.checks.push(CertCheck {
                    name: "model_sha256".into(),
                    passed: true,
                    detail: format!("verified ({})", &actual[..16]),
                });
            }
            Ok(actual) => {
                let msg = format!(
                    "E-CERT-HASH-MISMATCH: model SHA-256 mismatch (expected {model_sha}, actual {actual})"
                );
                report.checks.push(CertCheck {
                    name: "model_sha256".into(),
                    passed: false,
                    detail: msg.clone(),
                });
                report.errors.push(msg);
            }
            Err(e) => {
                report.checks.push(CertCheck {
                    name: "model_sha256".into(),
                    passed: false,
                    detail: e.clone(),
                });
                report.errors.push(e);
            }
        }
    }

    // 4. Strict 2-file audit on base model (Option B)
    let base_candidate = opts.base_override.as_deref().unwrap_or(&base_art);
    let base_path = resolve_artifact_path(cert_path, base_candidate);
    if !declared_edits.is_empty() {
        if !base_path.exists() {
            let msg = format!(
                "E-CERT-BASE-MISSING: edited model requires base model on disk at '{}' (pass --base <path>)",
                base_path.display()
            );
            report.checks.push(CertCheck {
                name: "base_sha256".into(),
                passed: false,
                detail: msg.clone(),
            });
            report.errors.push(msg);
        } else {
            report.base_path = Some(base_path.to_string_lossy().to_string());
            match sha256_file(&base_path) {
                Ok(actual) if actual.eq_ignore_ascii_case(&base_sha) => {
                    report.checks.push(CertCheck {
                        name: "base_sha256".into(),
                        passed: true,
                        detail: format!("verified ({})", &actual[..16]),
                    });
                }
                Ok(actual) => {
                    let msg = format!(
                        "E-CERT-HASH-MISMATCH: base SHA-256 mismatch (expected {base_sha}, actual {actual})"
                    );
                    report.checks.push(CertCheck {
                        name: "base_sha256".into(),
                        passed: false,
                        detail: msg.clone(),
                    });
                    report.errors.push(msg);
                }
                Err(e) => {
                    report.checks.push(CertCheck {
                        name: "base_sha256".into(),
                        passed: false,
                        detail: e.clone(),
                    });
                    report.errors.push(e);
                }
            }

            // Streaming diff audit when both files exist
            if model_path.exists() {
                let decl_set: HashSet<String> = declared_edits.iter().cloned().collect();
                match audit_model_diff(&base_path, &model_path, &decl_set) {
                    Ok((undeclared, nonfinite)) => {
                        report.undeclared_edited_tensors = undeclared.clone();
                        if undeclared.is_empty() {
                            report.checks.push(CertCheck {
                                name: "undeclared_edits".into(),
                                passed: true,
                                detail: format!(
                                    "0 undeclared edits; all untouched tensors byte-exact ({} declared)",
                                    decl_set.len()
                                ),
                            });
                        } else {
                            let msg = format!(
                                "E-CERT-UNDECLARED-EDIT: {} undeclared tensor(s) modified: {}",
                                undeclared.len(),
                                undeclared.join(", ")
                            );
                            report.checks.push(CertCheck {
                                name: "undeclared_edits".into(),
                                passed: false,
                                detail: msg.clone(),
                            });
                            report.errors.push(msg);
                        }
                        if nonfinite.is_empty() {
                            report.checks.push(CertCheck {
                                name: "edited_weights_finite".into(),
                                passed: true,
                                detail: "0 NaN/Inf across declared edited tensors".into(),
                            });
                        } else {
                            let msg = format!(
                                "E-CERT-NONFINITE: NaN/Inf detected in edited tensor(s): {}",
                                nonfinite.join(", ")
                            );
                            report.checks.push(CertCheck {
                                name: "edited_weights_finite".into(),
                                passed: false,
                                detail: msg.clone(),
                            });
                            report.errors.push(msg);
                        }
                    }
                    Err(e) => {
                        report.checks.push(CertCheck {
                            name: "undeclared_edits".into(),
                            passed: false,
                            detail: e.clone(),
                        });
                        report.errors.push(e);
                    }
                }
            }
        }
    } else if !base_sha.eq_ignore_ascii_case(&model_sha) {
        let msg = "E-CERT-SCHEMA: cert.edits is empty but cert.base.sha256 != cert.model.sha256"
            .to_string();
        report.checks.push(CertCheck {
            name: "unedited_hash_match".into(),
            passed: false,
            detail: msg.clone(),
        });
        report.errors.push(msg);
    } else {
        report.checks.push(CertCheck {
            name: "unedited_hash_match".into(),
            passed: true,
            detail: "unedited model (cert.base.sha256 == cert.model.sha256)".into(),
        });
    }

    // 5. Profile floor checks
    report.tier = if profile == "thai-script-guard/v1alpha1" {
        evaluate_thai_script_guard_v1alpha1(&bench_results, &mut report.checks, &mut report.errors)
    } else {
        report.checks.push(CertCheck {
            name: "profile".into(),
            passed: true,
            detail: format!("custom profile '{profile}'"),
        });
        "custom".to_string()
    };

    // 6. Build resolved `cert` value (with actual resolved model/base paths) for `ctx.cert`
    let mut resolved_cert = cert_map.clone();
    if let Some(Value::Struct(m)) = resolved_cert.get("model").cloned() {
        let mut mm = (*m).clone();
        mm.insert(
            "artifact".to_string(),
            Value::str(model_path.to_string_lossy()),
        );
        resolved_cert.insert("model".to_string(), Value::strukt(mm));
    }
    if let Some(Value::Struct(b)) = resolved_cert.get("base").cloned() {
        let mut bm = (*b).clone();
        bm.insert(
            "artifact".to_string(),
            Value::str(base_path.to_string_lossy()),
        );
        resolved_cert.insert("base".to_string(), Value::strukt(bm));
    }
    let resolved_cert_val = Value::strukt(resolved_cert);

    // 7. Execute all `test_*(ctx)` functions in strict read-only mode
    if tests.is_empty() {
        report
            .errors
            .push("E-CERT-NO-TESTS: certificate.wisp must declare at least one test_*(ctx) function".into());
    }
    for test in &tests {
        let mut t_interp = Interp::new(path, &src);
        t_interp.echo = false;
        t_interp.read_only = true;
        t_interp.harness.passes = opts.budget;
        t_interp.load_functions(&program);

        let state = Rc::new(std::cell::RefCell::new(testing::TestContext::default()));
        let mut ctx_fields = IndexMap::new();
        ctx_fields.insert("name".to_string(), Value::str(&test.name));
        ctx_fields.insert("file".to_string(), Value::str(path));
        ctx_fields.insert("cert".to_string(), resolved_cert_val.clone());
        for (mname, method) in [
            ("fprintf", TestMethod::Printf),
            ("error", TestMethod::Error),
            ("fail", TestMethod::Fail),
            ("skip", TestMethod::Skip),
        ] {
            ctx_fields.insert(
                mname.to_string(),
                Value::Func(Rc::new(FuncVal::TestMethod {
                    context: state.clone(),
                    method,
                })),
            );
        }
        let ctx_val = Value::strukt(ctx_fields);
        let call_res = t_interp.call_named(&test.name, vec![ctx_val], 0, test.span);
        let tr = testing::finish(
            &test.name,
            t_interp.out,
            t_interp.harness.used,
            &state,
            call_res.err(),
        );
        let rendered_errs: Vec<String> = tr.failures.iter().map(|d| d.render(path, &src)).collect();
        let passed = rendered_errs.is_empty();
        if !passed {
            for e in &rendered_errs {
                report.errors.push(format!("test `{}`: {e}", tr.name));
            }
        }
        report.tests.push(CertTestOutcome {
            name: tr.name,
            passed,
            skipped: tr.skipped,
            output: tr.output,
            errors: rendered_errs,
        });
    }

    if report.errors.is_empty() {
        report.status = "VERIFIED".to_string();
    } else {
        report.status = "FAILED".to_string();
        report.tier = "failed".to_string();
    }
    Ok(report)
}
