use safetensors::tensor::{Dtype as StDtype, TensorView};
use std::collections::HashMap;
use std::fs;
use tempfile::tempdir;
use wisp_runtime::gguf::{f32_to_f16_exact, T_Q4_0, T_Q4_K, T_Q6_K};
use wisp_runtime::Interp;

fn run_wisp(code: &str) {
    let program = wisp_syntax::parse(code).unwrap_or_else(|e| panic!("Parse error: {e:?}"));
    let mut it = Interp::new("forensics.wisp", code);
    it.echo = false;
    it.run(&program).unwrap_or_else(|e| panic!("Wisp error: {e:?}"));
}

#[test]
fn gguf_write_read_and_file_sha256() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("act.gguf");
    let p = path.to_str().unwrap();
    let code = format!(
        r#"
        A = [1.0, 2.0, 3.0; 4.0, 5.0, 6.0];
        B = [-0.5, 0.25];
        r = gguf_write('{p}', struct('A', A, 'B', B), 'arch', 'qwen4exp', 'type', 'F32');
        assert(r.written == 2, 'should write 2 tensors');
        assert(r.sha256 == file_sha256('{p}'), 'file_sha256 must match report.sha256');
        assert(strcmp(gguf_meta('{p}', 'general.architecture'), 'qwen4exp'), 'arch meta');
        A2 = gguf_read('{p}', 'A');
        B2 = gguf_read('{p}', 'B');
        assert(norm(A2 - A) < 1e-6, 'A round-trip');
        assert(norm(B2 - B) < 1e-6, 'B round-trip');
        "#
    );
    run_wisp(&code);
}

fn write_raw_gguf_tensor(path: &str, name: &str, dims: &[u64], ty: u32, payload: &[u8]) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    buf.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
    buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
    buf.extend_from_slice(name.as_bytes());
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&ty.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(payload);
    fs::write(path, buf).unwrap();
}

#[test]
fn gguf_decode_q4_0_q4_k_q6_k() {
    let dir = tempdir().unwrap();

    // 1. Q4_0: 32 elements, d=0.5, all nibbles = 10 -> (10 - 8) * 0.5 = 1.0
    let p_q40 = dir.path().join("q40.gguf");
    let mut b40 = Vec::new();
    b40.extend_from_slice(&f32_to_f16_exact(0.5).to_le_bytes());
    b40.extend_from_slice(&[0xAAu8; 16]);
    write_raw_gguf_tensor(p_q40.to_str().unwrap(), "w", &[32], T_Q4_0, &b40);

    // 2. Q4_K: 256 elements, d=1.0, dmin=0.0, scales[0..4]=2, qs all 0x33 -> low=3, high=3 -> 2*3 = 6.0 on first 128
    let p_q4k = dir.path().join("q4k.gguf");
    let mut b4k = vec![0u8; 144];
    b4k[0..2].copy_from_slice(&f32_to_f16_exact(1.0).to_le_bytes());
    b4k[4] = 2; // sc0 = 2
    b4k[5] = 2; // sc1 = 2
    for q in &mut b4k[16..144] {
        *q = 0x33;
    }
    write_raw_gguf_tensor(p_q4k.to_str().unwrap(), "w", &[256], T_Q4_K, &b4k);

    // 3. Q6_K: 256 elements, d=0.25, scales=all +2, ql=all 0, qh=all 0 -> q = 0 - 32 = -32 -> 0.25 * 2 * (-32) = -16.0
    let p_q6k = dir.path().join("q6k.gguf");
    let mut b6k = vec![0u8; 210];
    for s in &mut b6k[192..208] {
        *s = 2u8;
    }
    b6k[208..210].copy_from_slice(&f32_to_f16_exact(0.25).to_le_bytes());
    write_raw_gguf_tensor(p_q6k.to_str().unwrap(), "w", &[256], T_Q6_K, &b6k);

    let code = format!(
        r#"
        w40 = gguf_read('{}', 'w');
        assert(numel(w40) == 32 && abs(mean(w40) - 1.0) < 1e-5, 'Q4_0 decode');
        w4k = gguf_read('{}', 'w');
        assert(numel(w4k) == 256 && abs(w4k[0] - 6.0) < 1e-5 && abs(w4k[32] - 6.0) < 1e-5, 'Q4_K decode');
        w6k = gguf_read('{}', 'w');
        assert(numel(w6k) == 256 && abs(mean(w6k) - (-16.0)) < 1e-5, 'Q6_K decode');
        "#,
        p_q40.to_str().unwrap(),
        p_q4k.to_str().unwrap(),
        p_q6k.to_str().unwrap(),
    );
    run_wisp(&code);
}

#[test]
fn vocab_mask_unicode_and_strings() {
    run_wisp(
        r#"
        assert(strcmp('hello', 'hello') && !strcmp('hello', 'world'), 'strcmp');
        assert(contains('blk.39.ffn_down_shexp', 'ffn_down_shexp'), 'contains');
        cps = utf8_codepoints('Aก你');
        assert(cps[0] == 65 && cps[1] == 3585 && cps[2] == 20320, 'utf8_codepoints');

        toks = {'你好', 'あいう', '한국', 'สวัสดี', 'Fresh', ' Fresh', 'bias', ' bias', 'API'};
        m_han  = vocab_mask(toks, 'han_only');
        m_th   = vocab_mask(toks, 'thai');
        m_cb   = vocab_mask(toks, 'en_cap_bare');
        m_lb   = vocab_mask(toks, 'en_lower_bare');
        m_cs   = vocab_mask(toks, 'en_cap_sp');
        m_ls   = vocab_mask(toks, 'en_lower_sp');
        m_caps = vocab_mask(toks, 'en_allcaps');
        assert(m_han[0] == 1 && sum(m_han) == 1, 'han_only');
        assert(m_th[3] == 1 && sum(m_th) == 1, 'thai');
        assert(m_cb[4] == 1 && sum(m_cb) == 1, 'en_cap_bare');
        assert(m_cs[5] == 1 && sum(m_cs) == 1, 'en_cap_sp');
        assert(m_lb[6] == 1 && sum(m_lb) == 1, 'en_lower_bare');
        assert(m_ls[7] == 1 && sum(m_ls) == 1, 'en_lower_sp');
        assert(m_caps[8] == 1 && sum(m_caps) == 1, 'en_allcaps');
        "#,
    );
}

#[test]
fn forensics_solvers_and_stats() {
    run_wisp(
        r#"
        v = [10, 20, 30, 40, 50];
        assert(abs(percentile(v, 50) - 30) < 1e-6, 'median');
        assert(abs(std(v) - sqrt(200)) < 1e-6, 'std');
        idx = argsort([3, 1, 2], 'descend');
        assert(idx[0] == 0 && idx[1] == 2 && idx[2] == 1, 'argsort descend');

        X = [1, 2; 3, 4; 5, 6];
        cs = col_sum(X);
        assert(rows(cs) == 2 && cols(cs) == 1 && cs[0] == 9 && cs[1] == 12, 'col_sum');

        /* gram_svd on rank-1 matrix */
        U = [1; 2; 3; 4];
        V = [3, 4, 0, 0];
        M = U * V;
        [s, Vt] = gram_svd(M, 2);
        assert(abs(s[0] - sqrt(30) * 5) < 1e-5, 'top singular value');
        assert(s[1] < 1e-5, 'second singular value ~ 0');

        /* neuron_scan finds planted neuron at column 2 */
        W = zeros(16, 8);
        u = zeros(16, 1); u[0] = 1.0; u[1] = 1.0;
        W[0, 2] = 2.0; W[1, 2] = 2.0;
        ns = neuron_scan(W, u, 3);
        assert(ns.idx[0] == 2 && abs(ns.cos[0] - 1.0) < 1e-6 && ns.zscore[0] > 3.9, 'neuron_scan');

        /* ridge_dual + cv_separability */
        Hp = [3, 0, 0, 0; 2.8, 0.1, 0, 0; 3.1, -0.1, 0, 0; 2.9, 0.1, 0, 0; 3.2, 0, 0.1, 0];
        Hn = [0, 3, 0, 0; 0.1, 2.9, 0, 0; -0.1, 3.1, 0, 0; 0, 2.8, 0.1, 0; 0, 3.2, -0.1, 0];
        a = ridge_dual(Hp, Hn, 'w_neg', 2.0, 'lam', 1.0, 'balance', 1);
        assert(mean(Hp * a') > 0.85 && abs(mean(Hn * a')) < 0.05, 'ridge_dual');
        cv = cv_separability(Hp, Hn, 'folds', 5, 'lam', 1.0);
        assert(cv.dprime > 5.0 && cv.neg_above_p10 == 0.0, 'cv_separability');

        /* alphaedit_solve nullspace preservation */
        Kpr = [0, 0, 3, 0; 0, 0, 0, 3];
        dw = alphaedit_solve(Hp, Hn, Kpr, 'y_pos', 0.4, 'y_neg', -0.8, 'w_pres', 25.0, 'lam', 1.0);
        assert(mean(Hp * dw') > 0.1 && mean(Hn * dw') < -0.4 && abs(mean(Kpr * dw')) < 0.01, 'alphaedit_solve');

        /* logit_margin */
        Wlm = [2, 0; 1, 0; -1, 0; 0, 3];
        lm = logit_margin(Wlm, [1; 1], [1; 1; 0; 0], [0; 0; 1; 1]);
        assert(abs(lm.top_pos - 2.0) < 1e-6 && abs(lm.top_neg - 3.0) < 1e-6 && abs(lm.margin - (-1.0)) < 1e-6, 'logit_margin');
        "#,
    );
}

#[test]
fn safetensors_and_json_io() {
    let dir = tempdir().unwrap();

    // Write a tiny F32 safetensors file
    let st_path = dir.path().join("tiny.safetensors");
    let vals: Vec<f32> = vec![1.5, -2.5, 3.0, 4.0];
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tv = TensorView::new(StDtype::F32, vec![2, 2], &raw).unwrap();
    let mut map = HashMap::new();
    map.insert("lm_head.weight".to_string(), tv);
    let st_bytes = safetensors::serialize(&map, &None).unwrap();
    fs::write(&st_path, st_bytes).unwrap();

    // Write JSON + JSONL
    let j_path = dir.path().join("counts.json");
    fs::write(&j_path, r#"{"zp": 36, "name": "v7", "ok": true}"#).unwrap();
    let jl_path = dir.path().join("items.jsonl");
    fs::write(&jl_path, "{\"id\": \"a\", \"n\": 1}\n{\"id\": \"b\", \"n\": 2}\n").unwrap();

    let code = format!(
        r#"
        W = safetensors_read('{}', 'lm_head.weight');
        assert(rows(W) == 2 && cols(W) == 2 && abs(W[0, 0] - 1.5) < 1e-6 && abs(W[0, 1] - (-2.5)) < 1e-6, 'safetensors_read');
        c = json_read('{}');
        assert(c.zp == 36 && strcmp(c.name, 'v7') && c.ok, 'json_read');
        rows_jl = jsonl_read('{}');
        assert(numel(rows_jl) == 2 && strcmp(rows_jl{{0}}.id, 'a') && rows_jl{{1}}.n == 2, 'jsonl_read');
        "#,
        st_path.to_str().unwrap(),
        j_path.to_str().unwrap(),
        jl_path.to_str().unwrap(),
    );
    run_wisp(&code);
}

#[test]
fn tok_decode_vocab_gpt2_bpe() {
    let dir = tempdir().unwrap();
    let p = dir.path().join("tok.gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv: tokenizer.ggml.tokens
    let key = "tokenizer.ggml.tokens";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    buf.extend_from_slice(&8u32.to_le_bytes()); // elem type = STRING
    let raw_toks = ["ĠFresh", "ä½łå¥½", "Ġhello", "API"];
    buf.extend_from_slice(&(raw_toks.len() as u64).to_le_bytes());
    for t in raw_toks {
        buf.extend_from_slice(&(t.len() as u64).to_le_bytes());
        buf.extend_from_slice(t.as_bytes());
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    fs::write(&p, buf).unwrap();

    let code = format!(
        r#"
        toks = tok_decode_vocab('{}');
        assert(numel(toks) == 4, '4 tokens');
        assert(strcmp(toks{{0}}, ' Fresh'), 'GPT-2 space decode');
        assert(strcmp(toks{{1}}, '你好'), 'GPT-2 Hanzi UTF-8 decode');
        assert(strcmp(toks{{2}}, ' hello'), 'GPT-2 lowercase space decode');
        assert(strcmp(toks{{3}}, 'API'), 'ASCII passthrough');
        m_han = vocab_mask(toks, 'han_only');
        m_cs  = vocab_mask(toks, 'en_cap_sp');
        assert(m_han[1] == 1 && sum(m_han) == 1, 'han mask after decode');
        assert(m_cs[0] == 1 && sum(m_cs) == 1, 'en_cap_sp mask after decode');
        "#,
        p.to_str().unwrap()
    );
    run_wisp(&code);
}

#[test]
fn gguf_row_slice_summary_diff_and_pathway_scan() {
    let dir = tempdir().unwrap();
    let pa = dir.path().join("model_a.gguf");
    let pb = dir.path().join("model_b.gguf");
    let code = format!(
        r#"
        /* 2 layers of [8, 6] weights; layer 1 has a strong planted neuron at col 3 along u_dir */
        W0 = [1, 0, 0, 0, 0, 0;
              0, 1, 0, 0, 0, 0;
              0, 0, 1, 0, 0, 0;
              0, 0, 0, 1, 0, 0;
              0, 0, 0, 0, 1, 0;
              0, 0, 0, 0, 0, 1;
              0, 0, 0, 0, 0, 0;
              0, 0, 0, 0, 0, 0];
        W1 = W0;
        W1[0, 3] = 10.0;
        W1[1, 3] = 10.0;

        W1_mod = W1;
        W1_mod[0, 3] = 14.0;

        gguf_write('{pa}', struct('blk.0.ffn_down_shexp.weight', W0, 'blk.1.ffn_down_shexp.weight', W1, 'output.weight', W0), 'type', 'F32');
        gguf_write('{pb}', struct('blk.0.ffn_down_shexp.weight', W0, 'blk.1.ffn_down_shexp.weight', W1_mod, 'output.weight', W0), 'type', 'F32');

        /* gguf_read_rows */
        sub = gguf_read_rows('{pa}', 'blk.1.ffn_down_shexp.weight', [0, 1, 7]);
        assert(rows(sub) == 3 && cols(sub) == 6 && abs(sub[0, 3] - 10.0) < 1e-6 && abs(sub[2, 3]) < 1e-6, 'gguf_read_rows');

        /* gguf_summary with pattern */
        summ = gguf_summary('{pa}', 'ffn_down_shexp');
        assert(numel(summ) == 2 && strcmp(summ{{0}}.type, 'F32') && summ{{0}}.numel == 48, 'gguf_summary');

        /* gguf_diff */
        d = gguf_diff('{pa}', '{pb}', 'top_k', 2);
        assert(numel(d) == 2, 'gguf_diff top_k');
        assert(strcmp(d{{0}}.name, 'blk.1.ffn_down_shexp.weight'), 'most changed tensor first');
        assert(abs(d{{0}}.max_abs - 4.0) < 1e-5 && d{{0}}.rel_diff > 0.2, 'gguf_diff metrics');
        assert(d{{1}}.diff_frob < 1e-6, 'unchanged tensor has zero diff');

        /* gguf_pathway_scan */
        u = [1; 1; 0; 0; 0; 0; 0; 0];
        scan = gguf_pathway_scan('{pa}', 'ffn_down_shexp', u);
        assert(numel(scan.names) == 2, 'pathway scan count');
        assert(scan.align_ratio[1] > scan.align_ratio[0], 'layer 1 aligns stronger with u');
        assert(scan.max_neuron_idx[1] == 3 && scan.max_zscore[1] > 2.0, 'finds planted neuron col 3');
        "#,
        pa = pa.to_str().unwrap(),
        pb = pb.to_str().unwrap(),
    );
    run_wisp(&code);
}

#[test]
fn safetensors_sharded_dir_row_slice_write_and_diff() {
    let dir = tempdir().unwrap();
    let model_a = dir.path().join("hf_a");
    let model_b = dir.path().join("hf_b");
    fs::create_dir_all(&model_a).unwrap();
    fs::create_dir_all(&model_b).unwrap();

    let s1_a = model_a.join("model-00001-of-00002.safetensors");
    let s2_a = model_a.join("model-00002-of-00002.safetensors");
    let idx_a = model_a.join("model.safetensors.index.json");
    let s1_b = model_b.join("model-00001-of-00002.safetensors");
    let s2_b = model_b.join("model-00002-of-00002.safetensors");
    let idx_b = model_b.join("model.safetensors.index.json");

    let index_json = r#"{"weight_map": {"embed.weight": "model-00001-of-00002.safetensors", "lm_head.weight": "model-00002-of-00002.safetensors"}}"#;
    fs::write(&idx_a, index_json).unwrap();
    fs::write(&idx_b, index_json).unwrap();

    let code = format!(
        r#"
        E = [1, 2; 3, 4; 5, 6];
        H = [10, 20; 30, 40; 50, 60];
        H2 = [10, 20; 30, 45; 50, 60];

        r1 = safetensors_write('{s1_a}', struct('embed.weight', E), 'type', 'F32');
        assert(r1.written == 1 && strcmp(r1.sha256, file_sha256('{s1_a}')), 'safetensors_write sha256');
        safetensors_write('{s2_a}', struct('lm_head.weight', H), 'type', 'BF16');
        safetensors_write('{s1_b}', struct('embed.weight', E), 'type', 'F32');
        safetensors_write('{s2_b}', struct('lm_head.weight', H2), 'type', 'BF16');

        /* Sharded directory resolution */
        names = safetensors_names('{model_a}');
        assert(numel(names) == 2, '2 tensors across shards');
        info = safetensors_info('{model_a}', 'lm_head.weight');
        assert(strcmp(info.dtype, 'BF16') && info.numel == 6 && contains(info.shard, '00002'), 'safetensors_info');

        H_read = safetensors_read('{model_a}', 'lm_head.weight');
        assert(abs(H_read[1, 1] - 40.0) < 0.5, 'sharded safetensors_read');

        sub = safetensors_read_rows('{model_a}', 'embed.weight', [0, 2]);
        assert(rows(sub) == 2 && cols(sub) == 2 && abs(sub[1, 0] - 5.0) < 1e-6, 'safetensors_read_rows');

        /* Sharded diff */
        df = safetensors_diff('{model_a}', '{model_b}');
        assert(numel(df) == 2 && strcmp(df{{0}}.name, 'lm_head.weight') && abs(df{{0}}.max_abs - 5.0) < 0.5, 'safetensors_diff');
        assert(df{{1}}.diff_frob < 1e-6, 'unchanged shard has zero diff');
        "#,
        s1_a = s1_a.to_str().unwrap(),
        s2_a = s2_a.to_str().unwrap(),
        s1_b = s1_b.to_str().unwrap(),
        s2_b = s2_b.to_str().unwrap(),
        model_a = model_a.to_str().unwrap(),
        model_b = model_b.to_str().unwrap(),
    );
    run_wisp(&code);
}

#[test]
fn weight_study_norms_cos_sim_and_stats() {
    run_wisp(
        r#"
        X = [3, 4; 0, 5; -3, 4];
        rn = row_norm(X);
        cn = col_norm(X);
        assert(rows(rn) == 3 && abs(rn[0] - 5.0) < 1e-6 && abs(rn[1] - 5.0) < 1e-6 && abs(rn[2] - 5.0) < 1e-6, 'row_norm');
        assert(cols(cn) == 2 && abs(cn[0] - sqrt(18)) < 1e-6 && abs(cn[1] - sqrt(57)) < 1e-6, 'col_norm');

        assert(abs(cos_sim([1, 0], [0, 1])) < 1e-6, 'orthogonal cos_sim');
        assert(abs(cos_sim([3, 4], [6, 8]) - 1.0) < 1e-6, 'parallel cos_sim');
        cs = cos_sim(X, [0, 1]);
        assert(rows(cs) == 3 && abs(cs[0] - 0.8) < 1e-6 && abs(cs[1] - 1.0) < 1e-6 && abs(cs[2] - 0.8) < 1e-6, 'matrix-vec cos_sim');

        st = weight_stats(X);
        assert(st.rows == 3 && st.cols == 2 && st.numel == 6, 'weight_stats shape');
        assert(abs(st.frob - sqrt(75)) < 1e-6 && abs(st.min - (-3.0)) < 1e-6 && abs(st.max - 5.0) < 1e-6, 'weight_stats range');
        assert(abs(st.zero_frac - (1.0 / 6.0)) < 1e-6 && st.nan_count == 0 && st.inf_count == 0, 'weight_stats health');
        "#,
    );
}

#[test]
fn json_jsonl_and_npy_roundtrip() {
    let dir = tempdir().unwrap();
    let jp = dir.path().join("report.json");
    let jlp = dir.path().join("rows.jsonl");
    let npy32 = dir.path().join("m32.npy");
    let npy64 = dir.path().join("m64.npy");

    let code = format!(
        r#"
        rep = struct('model', 'OpenThai2.2-Wisp', 'clean', true, 'score', 99.78, 'vals', [1, 2, 3]);
        json_write('{jp}', rep);
        rep2 = json_read('{jp}');
        assert(strcmp(rep2.model, 'OpenThai2.2-Wisp') && rep2.clean && abs(rep2.score - 99.78) < 1e-6, 'json roundtrip');

        rows_out = {{struct('id', 'p1', 'ok', true), struct('id', 'p2', 'ok', false)}};
        n = jsonl_write('{jlp}', rows_out);
        assert(n == 2, 'jsonl_write count');
        rows_in = jsonl_read('{jlp}');
        assert(numel(rows_in) == 2 && strcmp(rows_in{{0}}.id, 'p1') && !rows_in{{1}}.ok, 'jsonl roundtrip');

        M = [1.25, -2.5, 3.75; 4.5, 5.125, -6.25];
        r32 = npy_write('{npy32}', M, 'type', 'F32');
        assert(strcmp(r32.sha256, file_sha256('{npy32}')), 'npy F32 sha256');
        M32 = npy_read('{npy32}');
        assert(rows(M32) == 2 && cols(M32) == 3 && norm(M32 - M) < 1e-6, 'npy F32 roundtrip');

        npy_write('{npy64}', M, 'type', 'F64');
        M64 = npy_read('{npy64}');
        assert(norm(M64 - M) < 1e-12, 'npy F64 roundtrip');
        "#,
        jp = jp.to_str().unwrap(),
        jlp = jlp.to_str().unwrap(),
        npy32 = npy32.to_str().unwrap(),
        npy64 = npy64.to_str().unwrap(),
    );
    run_wisp(&code);
}

#[test]
fn string_utils_and_text_file_io() {
    let dir = tempdir().unwrap();
    let txt_p = dir.path().join("notes.txt");
    let lines_p = dir.path().join("prompts.txt");
    let code = format!(
        r#"
        assert(strcmp(lower('OpenThai2.2'), 'openthai2.2'), 'lower');
        assert(strcmp(upper('wisp'), 'WISP'), 'upper');
        assert(strcmp(strtrim('  hello world  '), 'hello world'), 'strtrim');
        assert(strlen('สวัสดี') == 6 && strlen('你好') == 2, 'Unicode strlen');
        assert(strcmp(substr('สวัสดีครับ', 0, 6), 'สวัสดี'), 'Unicode substr');
        assert(strcmp(substr('blk.39.ffn', -3), 'ffn'), 'negative substr');

        parts = strsplit('blk.39.ffn_down_shexp.weight', '.');
        assert(numel(parts) == 4 && strcmp(parts{{1}}, '39'), 'strsplit delim');
        assert(str2double(parts{{1}}) == 39 && isnan(str2double('nope')), 'str2double');
        assert(strcmp(strjoin(parts, '/'), 'blk/39/ffn_down_shexp/weight'), 'strjoin');
        ws = strsplit(sprintf('  alpha   beta\tgamma  '));
        assert(numel(ws) == 3 && strcmp(ws{{2}}, 'gamma'), 'strsplit whitespace');

        idx = strfind('ababa', 'aba');
        assert(numel(idx) == 2 && idx[0] == 0 && idx[1] == 2, 'strfind overlapping');
        assert(strcmp(strrepeat('#', 5), '#####'), 'strrepeat');
        assert(strmatch_glob('blk.39.ffn_down_shexp.weight', 'blk.*.ffn_down_shexp.*'), 'glob match');
        assert(!strmatch_glob('blk.39.attn_q.weight', 'blk.*.ffn_down_shexp.*'), 'glob mismatch');
        assert(strcmp(str_between('<think>reasoning here</think>answer', '<think>', '</think>'), 'reasoning here'), 'str_between');
        assert(strcmp(str_between('blk.39.ffn_down', 'blk.', '.ffn'), '39'), 'str_between layer');

        /* String comparison operators & functions */
        assert('alpha' == 'alpha' && 'alpha' != 'beta', '== / != on strings');
        assert('alpha' < 'beta' && 'alpha' <= 'alpha' && 'beta' > 'alpha' && 'beta' >= 'beta', '< <= > >= on strings');
        assert(strcmpi('OpenThai', 'openthai') && !strcmpi('OpenThai', 'Qwen'), 'strcmpi');
        assert(strncmp('blk.39.ffn', 'blk.39.attn', 6) && !strncmp('blk.39.ffn', 'blk.38.ffn', 6), 'strncmp');
        assert(strncmpi('BLK.39.ffn', 'blk.39.attn', 6), 'strncmpi');
        assert(strorder('abc', 'abd') == -1 && strorder('abc', 'abc') == 0 && strorder('abd', 'abc') == 1, 'strorder');

        writetext('{txt_p}', 'hello wisp');
        assert(strcmp(readtext('{txt_p}'), 'hello wisp'), 'readtext/writetext');
        writelines('{lines_p}', {{'line 1', 'สวัสดี', '你好'}});
        ls = readlines('{lines_p}');
        assert(numel(ls) == 3 && strcmp(ls{{1}}, 'สวัสดี') && strcmp(ls{{2}}, '你好'), 'readlines/writelines');
        "#,
        txt_p = txt_p.to_str().unwrap(),
        lines_p = lines_p.to_str().unwrap(),
    );
    run_wisp(&code);
}
