use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;
use tempfile::tempdir;
use wisp_runtime::certificate::{verify, CertOptions};
use wisp_runtime::ninfer::{align_up, encode_tensor, NinferObject, MAGIC, PAYLOAD_ALIGNMENT, PLANE_ALIGNMENT};
use wisp_runtime::tensor::{Tag, Tensor};
use wisp_runtime::Interp;

fn run_wisp(code: &str) -> String {
    let program = wisp_syntax::parse(code).unwrap_or_else(|e| panic!("Parse error: {e:?}"));
    let mut it = Interp::new("ninfer_test.wisp", code);
    it.echo = false;
    it.run(&program).unwrap_or_else(|e| panic!("Wisp error: {e:?}"));
    it.out
}

fn sha256_of(path: &Path) -> String {
    let bytes = fs::read(path).unwrap();
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Builds a valid NInfer v3 container with:
/// - `weight/000001` (`text/output_head`): `fp8_e4m3fn_row_bf16` [4, 128]
/// - `weight/000002` (`proposal/head`):    `q4_g64_fp16` [4, 128]
/// - `weight/000003` (`blk.0.experts`):    `nvfp4` [4, 128] (opaque raw bytes, untouched!)
/// - `resource/text/tokenizer.json`:       valid HF tokenizer JSON with 4 tokens
fn write_mock_ninfer(path: &Path, lm_vals: &[f64], nvfp4_byte0: u8) {
    let n = 4usize;
    let k = 128usize;

    // 1. Encode fp8_e4m3fn_row_bf16 [4, 128]
    let lm_code_bytes = (n * k) as u64;
    let lm_scale_off = align_up(lm_code_bytes, PLANE_ALIGNMENT);
    let lm_bytes = lm_scale_off + (n * 2) as u64;
    let lm_obj_tmp = NinferObject {
        id: "weight/000001".into(),
        kind: "tensor".into(),
        offset: 0,
        bytes: lm_bytes,
        shape: vec![n, k],
        format: "fp8_e4m3fn_row_bf16".into(),
        layout: "row_scale_v1".into(),
        encoding: String::new(),
    };
    let lm_raw = encode_tensor(&lm_obj_tmp, &Tensor::new(vec![n, k], lm_vals.to_vec(), Tag::W)).unwrap();
    assert_eq!(lm_raw.len() as u64, lm_bytes);

    // 2. Encode q4_g64_fp16 [4, 128]
    let prop_base_bytes = (n * (k / 2)) as u64;
    let prop_scale_off = align_up(prop_base_bytes, PLANE_ALIGNMENT);
    let prop_bytes = prop_scale_off + (n * (k / 64) * 2) as u64;
    let prop_obj_tmp = NinferObject {
        id: "weight/000002".into(),
        kind: "tensor".into(),
        offset: 0,
        bytes: prop_bytes,
        shape: vec![n, k],
        format: "q4_g64_fp16".into(),
        layout: "row_split_k128_v1".into(),
        encoding: String::new(),
    };
    let prop_raw =
        encode_tensor(&prop_obj_tmp, &Tensor::new(vec![n, k], lm_vals.to_vec(), Tag::W)).unwrap();
    assert_eq!(prop_raw.len() as u64, prop_bytes);

    // 3. Opaque nvfp4 expert tensor (512 bytes)
    let mut nvfp4_raw = vec![0x5Au8; 512];
    nvfp4_raw[0] = nvfp4_byte0;

    // 4. Embedded tokenizer.json
    let tok_json = br#"{"version":"1.0","model":{"vocab":{"hello":0,"world":1,"\u0e44\u0e17\u0e22":2}},"added_tokens":[{"id":3,"content":"<|endoftext|>","special":true}]}"#;

    // Layout payload offsets (256-byte aligned)
    let off1 = 0u64;
    let off2 = align_up(off1 + lm_bytes, PLANE_ALIGNMENT);
    let off3 = align_up(off2 + prop_bytes, PLANE_ALIGNMENT);
    let off4 = align_up(off3 + nvfp4_raw.len() as u64, PLANE_ALIGNMENT);
    let payload_bytes = align_up(off4 + tok_json.len() as u64, PLANE_ALIGNMENT);

    let dir = serde_json::json!({
        "metadata": { "name": "MockQwen4-NInfer" },
        "components": {
            "text": {
                "resources": {
                    "tokenizer.json": "resource/text/tokenizer.json"
                }
            }
        },
        "files": [
            { "path": path.file_name().unwrap().to_str().unwrap(), "payload_bytes": payload_bytes }
        ],
        "objects": [
            { "id": "weight/000001", "kind": "tensor", "shape": [n, k], "format": "fp8_e4m3fn_row_bf16", "layout": "row_scale_v1", "offset": off1, "bytes": lm_bytes },
            { "id": "weight/000002", "kind": "tensor", "shape": [n, k], "format": "q4_g64_fp16", "layout": "row_split_k128_v1", "offset": off2, "bytes": prop_bytes },
            { "id": "weight/000003", "kind": "tensor", "shape": [n, k], "format": "nvfp4", "layout": "block_scale_k16_m128x4_v1", "offset": off3, "bytes": nvfp4_raw.len() },
            { "id": "resource/text/tokenizer.json", "kind": "resource", "encoding": "json", "offset": off4, "bytes": tok_json.len() }
        ],
        "bindings": {
            "text/output_head": { "object": "weight/000001" },
            "dflash2/output_head": { "object": "weight/000001" },
            "proposal/head": { "object": "weight/000002" },
            "blk.0.experts": { "object": "weight/000003" }
        }
    });
    let dir_bytes = serde_json::to_vec(&dir).unwrap();
    let payload_offset = align_up(32 + dir_bytes.len() as u64, PAYLOAD_ALIGNMENT);

    let mut file_buf = vec![0u8; (payload_offset + payload_bytes) as usize];
    file_buf[0..8].copy_from_slice(MAGIC);
    file_buf[8..16].copy_from_slice(&(dir_bytes.len() as u64).to_le_bytes());
    file_buf[16..32].copy_from_slice(&[0x12u8; 16]);
    file_buf[32..32 + dir_bytes.len()].copy_from_slice(&dir_bytes);

    let p0 = payload_offset as usize;
    file_buf[p0 + off1 as usize..p0 + off1 as usize + lm_raw.len()].copy_from_slice(&lm_raw);
    file_buf[p0 + off2 as usize..p0 + off2 as usize + prop_raw.len()].copy_from_slice(&prop_raw);
    file_buf[p0 + off3 as usize..p0 + off3 as usize + nvfp4_raw.len()].copy_from_slice(&nvfp4_raw);
    file_buf[p0 + off4 as usize..p0 + off4 as usize + tok_json.len()].copy_from_slice(tok_json);

    fs::write(path, file_buf).unwrap();
}

#[test]
fn ninfer_info_read_tokens_and_inplace_rewrite() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("base.ninfer");
    let dst = dir.path().join("patched.ninfer");

    let mut vals = vec![0.0f64; 4 * 128];
    for r in 0..4 {
        for c in 0..128 {
            vals[r * 128 + c] = ((r as f64 + 1.0) * 0.25) * if c % 2 == 0 { 1.0 } else { -0.5 };
        }
    }
    write_mock_ninfer(&src, &vals, 0xAA);

    let code = format!(
        r#"
        info = ninfer_info('{src}');
        assert(info.version == 3, 'v3');
        assert(strcmp(info.name, 'MockQwen4-NInfer') == 1, 'name');
        assert(info.n_tensors == 3, '3 tensors');

        tok = ninfer_tokens('{src}');
        assert(numel(tok.tokens) == 4, '4 tokens');
        assert(strcmp(tok.tokens{{0}}, 'hello') == 1, 'tok 0');
        assert(tok.token_type[0, 3] == 3, 'special token');

        W = ninfer_read('{src}', 'text/output_head');
        assert(rows(W) == 4 && cols(W) == 128, 'shape [4, 128]');
        assert(abs(W[0, 0] - 0.25) < 0.02, 'fp8 dequant accurate');

        W_new = W + 0.5;
        r = ninfer_rewrite('{src}', '{dst}', {{'text/output_head', 'proposal/head'}}, @(name) W_new);
        assert(r.edited == 2, '2 objects edited');
        assert(r.bytes == info.file_bytes, 'exact byte size preserved');

        W2 = ninfer_read('{dst}', 'text/output_head');
        assert(abs(W2[0, 0] - 0.75) < 0.05, 'fp8 rewrite persisted');

        P2 = ninfer_read('{dst}', 'proposal/head');
        assert(abs(P2[0, 0] - 0.75) < 0.15, 'q4 rewrite persisted');
        fprintf('OK\n');
        "#,
        src = src.to_str().unwrap(),
        dst = dst.to_str().unwrap(),
    );
    let out = run_wisp(&code);
    assert!(out.contains("OK"), "unexpected output: {out}");

    // Verify certificate.wisp deep-audit passes GOLD on patched .ninfer
    let base_sha = sha256_of(&src);
    let dst_sha = sha256_of(&dst);
    let cert_p = dir.path().join("certificate.wisp");
    let cert_src = format!(
        r#"
cert = struct(
    'schema',  'wisp-cert/v1',
    'profile', 'thai-script-guard/v1alpha1',
    'issuer',  struct('org', 'Centillex Labs', 'cert_id', 'CLX-NINFER-TEST', 'issued_at', '2026-12-12'),
    'base',    struct('name', 'BaseNInfer', 'artifact', '{src}', 'sha256', '{base_sha}'),
    'model',   struct('name', 'PatchedNInfer', 'version', 'v3.5', 'artifact', '{dst}', 'sha256', '{dst_sha}'),
    'benchmarks', struct(
        'results', struct(
            'natural_clean_pct',     100.0,
            'glued_en_th_pct',       0.78,
            'think_glued_en_th_pct', 0.00,
            'zh_request_pct',        100.0,
            'entity_copy_pct',       100.0,
            'cot_leak_pct',          0.00,
            'empty_or_error_pct',    0.00
        )
    ),
    'anomalies', {{ struct('id', 'A1', 'severity', 'high', 'status', 'resolved', 'symptom', 'script leak') }},
    'edits', {{ struct('tensors', {{'text/output_head', 'proposal/head'}}, 'method', 'Wisp v3.5', 'why', 'Thai fix') }},
    'impact', struct('glued_en_th_pct', struct('before', 41.18, 'after', 0.78, 'unit', '%'))
);

function test_ninfer_head(ctx)
    W = ninfer_read(ctx.cert.model.artifact, 'text/output_head');
    assert(abs(W[0, 0] - 0.75) < 0.05, 'patched fp8 head verified');
end
"#,
        src = src.to_str().unwrap(),
        dst = dst.to_str().unwrap(),
    );
    fs::write(&cert_p, cert_src).unwrap();
    let rep = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(rep.is_verified(), "expected Gold verified, errors={:?}", rep.errors);
    assert_eq!(rep.tier, "gold");

    // Verify flipping 1 byte of untouched nvfp4 expert tensor triggers E-CERT-UNDECLARED-EDIT
    let bad = dir.path().join("tampered.ninfer");
    write_mock_ninfer(&bad, &vals, 0xBB);
    let bad_sha = sha256_of(&bad);
    let cert_bad = format!(
        r#"
cert = struct(
    'schema',  'wisp-cert/v1',
    'profile', 'thai-script-guard/v1alpha1',
    'issuer',  struct('org', 'Centillex Labs', 'cert_id', 'CLX-NINFER-TEST', 'issued_at', '2026-12-12'),
    'base',    struct('name', 'BaseNInfer', 'artifact', '{src}', 'sha256', '{base_sha}'),
    'model',   struct('name', 'TamperedNInfer', 'version', 'v3.5', 'artifact', '{bad}', 'sha256', '{bad_sha}'),
    'benchmarks', struct(
        'results', struct(
            'natural_clean_pct',     100.0,
            'glued_en_th_pct',       0.78,
            'think_glued_en_th_pct', 0.00,
            'zh_request_pct',        100.0,
            'entity_copy_pct',       100.0,
            'cot_leak_pct',          0.00,
            'empty_or_error_pct',    0.00
        )
    ),
    'anomalies', {{ struct('id', 'A1', 'severity', 'high', 'status', 'resolved', 'symptom', 'script leak') }},
    'edits', {{ struct('tensors', {{'text/output_head'}}, 'method', 'Wisp v3.5', 'why', 'Thai fix') }},
    'impact', struct('glued_en_th_pct', struct('before', 41.18, 'after', 0.78, 'unit', '%'))
);

function test_ninfer_head(ctx)
    W = ninfer_read(ctx.cert.model.artifact, 'text/output_head');
    assert(abs(W[0, 0] - 0.75) < 0.05, 'patched fp8 head verified');
end
"#,
        src = src.to_str().unwrap(),
        bad = bad.to_str().unwrap(),
    );
    fs::write(&cert_p, cert_bad).unwrap();
    let rep_bad = verify(cert_p.to_str().unwrap(), &CertOptions::default()).unwrap();
    assert!(!rep_bad.is_verified());
    assert_eq!(rep_bad.undeclared_edited_tensors, vec!["weight/000003"]);
    assert!(rep_bad
        .errors
        .iter()
        .any(|e| e.contains("E-CERT-UNDECLARED-EDIT")));
}
