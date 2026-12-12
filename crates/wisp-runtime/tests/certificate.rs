use std::fs;
use std::path::Path;
use tempfile::tempdir;
use wisp_runtime::certificate::{is_certificate_path, verify, CertOptions};
use wisp_runtime::Interp;

fn run_wisp(code: &str) {
    let program = wisp_syntax::parse(code).unwrap_or_else(|e| panic!("Parse error: {e:?}"));
    let mut it = Interp::new("setup.wisp", code);
    it.echo = false;
    it.run(&program).unwrap_or_else(|e| panic!("Wisp error: {e:?}"));
}

fn sha256_of(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let bytes = fs::read(path).unwrap();
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn build_gguf_pair(dir: &Path, edit_undeclared: bool) -> (String, String, String, String) {
    let base_p = dir.join("base.gguf");
    let model_p = dir.join("certified.gguf");
    let extra = if edit_undeclared {
        "W_untouched2 = W_untouched; W_untouched2[0, 0] = 99.0;"
    } else {
        "W_untouched2 = W_untouched;"
    };
    let code = format!(
        r#"
        W_out = [1, 2; 3, 4; 5, 6];
        W_untouched = [10, 20; 30, 40];
        W_out2 = W_out;
        W_out2[1, 1] = 4.5;
        {extra}
        gguf_write('{base}', struct('output.weight', W_out, 'blk.0.attn_q.weight', W_untouched), 'type', 'F32');
        gguf_write('{model}', struct('output.weight', W_out2, 'blk.0.attn_q.weight', W_untouched2), 'type', 'F32');
        "#,
        base = base_p.to_str().unwrap(),
        model = model_p.to_str().unwrap(),
        extra = extra,
    );
    run_wisp(&code);
    let base_sha = sha256_of(&base_p);
    let model_sha = sha256_of(&model_p);
    (
        base_p.to_str().unwrap().to_string(),
        base_sha,
        model_p.to_str().unwrap().to_string(),
        model_sha,
    )
}

fn cert_source(
    base_art: &str,
    base_sha: &str,
    model_art: &str,
    model_sha: &str,
    natural_clean: f64,
    glued: f64,
    think_glued: f64,
    zh_req: f64,
    entity_copy: f64,
    extra_body: &str,
) -> String {
    format!(
        r#"
cert = struct(
    'schema',  'wisp-cert/v1',
    'profile', 'thai-script-guard/v1alpha1',
    'issuer',  struct('org', 'Centillex Labs', 'cert_id', 'CLX-TEST-001', 'issued_at', '2026-12-11'),
    'base',    struct('name', 'BaseModel', 'artifact', '{base_art}', 'sha256', '{base_sha}'),
    'model',   struct('name', 'CertModel', 'version', 'v1', 'artifact', '{model_art}', 'sha256', '{model_sha}'),
    'benchmarks', struct(
        'results', struct(
            'natural_clean_pct',     {natural_clean},
            'glued_en_th_pct',       {glued},
            'think_glued_en_th_pct', {think_glued},
            'zh_request_pct',        {zh_req},
            'entity_copy_pct',       {entity_copy},
            'cot_leak_pct',          0.00,
            'empty_or_error_pct',    0.00
        )
    ),
    'anomalies', {{
        struct('id', 'ANOM-01', 'severity', 'high', 'status', 'resolved', 'symptom', 'zh_request fail')
    }},
    'edits', {{
        struct('tensors', {{'output.weight'}}, 'method', 'Dual-Ridge', 'why', 'Fix Thai script leaks')
    }},
    'impact', struct(
        'zh_request_pct', struct('before', 86.25, 'after', {zh_req}, 'unit', '%')
    )
);

{extra_body}

function test_weights_and_metrics(ctx)
    rows = gguf_read_rows(ctx.cert.model.artifact, 'output.weight', [1]);
    assert(abs(rows[0, 1] - 4.5) < 1e-6, 'edited weight verified');
    assert(ctx.cert.impact.zh_request_pct.after > ctx.cert.impact.zh_request_pct.before, 'improved');
end
"#
    )
}

#[test]
fn reserved_filename_detection() {
    assert!(is_certificate_path("certificate.wisp"));
    assert!(is_certificate_path("/tmp/model/certificate.wisp"));
    assert!(!is_certificate_path("my_certificate.wisp"));
    assert!(!is_certificate_path("other.wisp"));
}

#[test]
fn verified_gold_and_pass_certificates() {
    let dir = tempdir().unwrap();
    let (base_p, base_sha, model_p, model_sha) = build_gguf_pair(dir.path(), false);
    let cert_p = dir.path().join("certificate.wisp");

    // 1. Gold tier
    let src_gold = cert_source(
        &base_p, &base_sha, &model_p, &model_sha, 99.85, 0.80, 1.50, 99.58, 100.0, "",
    );
    fs::write(&cert_p, src_gold).unwrap();
    let rep = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(rep.is_verified(), "expected VERIFIED, errors: {:?}", rep.errors);
    assert_eq!(rep.tier, "gold");
    assert_eq!(rep.declared_edited_tensors, vec!["output.weight"]);
    assert!(rep.undeclared_edited_tensors.is_empty());
    assert_eq!(rep.tests.len(), 1);
    assert!(rep.tests[0].passed);

    // 2. Pass tier (above pass floors, below gold)
    let src_pass = cert_source(
        &base_p, &base_sha, &model_p, &model_sha, 99.60, 1.20, 3.00, 98.50, 96.0, "",
    );
    fs::write(&cert_p, src_pass).unwrap();
    let rep2 = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(rep2.is_verified(), "expected VERIFIED, errors: {:?}", rep2.errors);
    assert_eq!(rep2.tier, "pass");
}

#[test]
fn blocks_writes_in_readonly_certificate_mode() {
    let dir = tempdir().unwrap();
    let (base_p, base_sha, model_p, model_sha) = build_gguf_pair(dir.path(), false);
    let cert_p = dir.path().join("certificate.wisp");
    let leak_file = dir.path().join("should_not_exist.txt");

    let src = cert_source(
        &base_p,
        &base_sha,
        &model_p,
        &model_sha,
        99.85,
        0.80,
        1.50,
        99.58,
        100.0,
        &format!("writetext('{}', 'tamper');", leak_file.to_str().unwrap()),
    );
    fs::write(&cert_p, src).unwrap();
    let rep = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(!rep.is_verified());
    assert!(
        rep.errors.iter().any(|e| e.contains("E-CERT-READONLY")),
        "expected E-CERT-READONLY, got {:?}",
        rep.errors
    );
    assert!(!leak_file.exists(), "file must not be written in certificate mode");
}

#[test]
fn detects_undeclared_tensor_edit_and_hash_mismatch_and_profile_failure() {
    let dir = tempdir().unwrap();

    // 1. Undeclared tensor edit (Option B strict 2-file audit)
    let (base_p, base_sha, model_p, model_sha) = build_gguf_pair(dir.path(), true);
    let cert_p = dir.path().join("certificate.wisp");
    let src = cert_source(
        &base_p, &base_sha, &model_p, &model_sha, 99.85, 0.80, 1.50, 99.58, 100.0, "",
    );
    fs::write(&cert_p, src).unwrap();
    let rep = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(!rep.is_verified());
    assert_eq!(rep.undeclared_edited_tensors, vec!["blk.0.attn_q.weight"]);
    assert!(rep
        .errors
        .iter()
        .any(|e| e.contains("E-CERT-UNDECLARED-EDIT")));

    // 2. Missing base file when cert.edits is non-empty
    let rep_missing_base = verify(
        cert_p.to_str().unwrap(),
        &CertOptions {
            base_override: Some("/tmp/does_not_exist_base_xyz.gguf".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!rep_missing_base.is_verified());
    assert!(rep_missing_base
        .errors
        .iter()
        .any(|e| e.contains("E-CERT-BASE-MISSING")));

    // 3. Profile floor failure (zh_request_pct = 86.25 < 98.0)
    let (b2, bs2, m2, ms2) = build_gguf_pair(dir.path(), false);
    let src_bad_profile = cert_source(
        &b2, &bs2, &m2, &ms2, 99.85, 0.80, 1.50, 86.25, 100.0, "",
    );
    fs::write(&cert_p, src_bad_profile).unwrap();
    let rep_prof = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(!rep_prof.is_verified());
    assert_eq!(rep_prof.tier, "failed");
    assert!(rep_prof
        .errors
        .iter()
        .any(|e| e.contains("E-CERT-PROFILE")));
}

fn write_gguf_with_iq3s(path: &Path, out_val: f32, iq3s_byte0: u8) {
    let mut buf: Vec<u8> = Vec::new();
    // GGUF v3 header: magic, version=3, n_tensors=2, n_kv=0
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };

    // Tensor 0: output.weight (F32 = ty 0, dims [2, 2], offset 0, 16 bytes -> padded to 32)
    push_str(&mut buf, "output.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

    // Tensor 1: blk.0.ffn_down_exps.weight (IQ3_S = ty 21, dims [256, 1], offset 32)
    push_str(&mut buf, "blk.0.ffn_down_exps.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&256u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&21u32.to_le_bytes()); // IQ3_S (undecodable by Wisp)
    buf.extend_from_slice(&32u64.to_le_bytes()); // offset 32

    // Pad header to 32-byte alignment
    while buf.len() % 32 != 0 {
        buf.push(0);
    }

    // Tensor 0 data (4x f32 = 16 bytes + 16 bytes padding = 32 bytes)
    for v in [1.0f32, 2.0, 3.0, out_val] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&[0u8; 16]);

    // Tensor 1 data (110 bytes IQ3_S block + padding to 128)
    let mut iq_block = vec![0x5Au8; 128];
    iq_block[0] = iq3s_byte0;
    buf.extend_from_slice(&iq_block);

    fs::write(path, buf).unwrap();
}

#[test]
fn audits_undecodable_iq3_s_untouched_tensors_by_raw_bytes() {
    let dir = tempdir().unwrap();
    let base_p = dir.path().join("base_iq3s.gguf");
    let model_ok_p = dir.path().join("model_ok_iq3s.gguf");
    let model_bad_p = dir.path().join("model_bad_iq3s.gguf");

    write_gguf_with_iq3s(&base_p, 4.0, 0xAA);
    write_gguf_with_iq3s(&model_ok_p, 4.5, 0xAA); // only declared output.weight edited
    write_gguf_with_iq3s(&model_bad_p, 4.5, 0xBB); // 1 byte flipped in untouched IQ3_S tensor

    let base_sha = sha256_of(&base_p);
    let ok_sha = sha256_of(&model_ok_p);
    let bad_sha = sha256_of(&model_bad_p);

    // 1. Identical IQ3_S tensor -> VERIFIED GOLD
    let cert_p = dir.path().join("certificate.wisp");
    let src_ok = cert_source(
        base_p.to_str().unwrap(),
        &base_sha,
        model_ok_p.to_str().unwrap(),
        &ok_sha,
        100.0,
        0.78,
        1.00,
        100.0,
        100.0,
        "",
    );
    fs::write(&cert_p, src_ok).unwrap();
    let rep_ok = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(rep_ok.is_verified(), "expected Gold verified, errors={:?}", rep_ok.errors);
    assert_eq!(rep_ok.tier, "gold");
    assert!(rep_ok.undeclared_edited_tensors.is_empty());

    // 2. 1-byte flip in untouched IQ3_S tensor -> E-CERT-UNDECLARED-EDIT
    let src_bad = cert_source(
        base_p.to_str().unwrap(),
        &base_sha,
        model_bad_p.to_str().unwrap(),
        &bad_sha,
        100.0,
        0.78,
        1.00,
        100.0,
        100.0,
        "",
    );
    fs::write(&cert_p, src_bad).unwrap();
    let rep_bad = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(!rep_bad.is_verified());
    assert_eq!(rep_bad.undeclared_edited_tensors, vec!["blk.0.ffn_down_exps.weight"]);
    assert!(rep_bad
        .errors
        .iter()
        .any(|e| e.contains("E-CERT-UNDECLARED-EDIT")));
}
