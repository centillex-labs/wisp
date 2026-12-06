/* Unified Weight-Space Repair & Thai Enterprise VAT/WHT Alignment for Qwen4-35B-A3B (v3.4).

   Self-contained single-pass Wisp program (`qwen4_thai_v34.wisp`, `--budget 0`, zero gradient
   steps, zero observation probes, zero intermediate GGUF files) that transforms upstream
   `Qwen4-35B-A3B-Q4_K_M.gguf` directly into `Qwen4-35B-A3B-TH-Q4_K_M.gguf` (`v3.4`):

   Stage 1 — Causal Mid-Upper Shared-Expert Continuous AlphaEdit / MEMIT (`L26..L29`):
     Reconstructs exact `qwen4exp` gated-SwiGLU Shared-Expert keys (`ff_shexp = 512`):
       sh_w(x_l)    = sigmoid(x_l * w_gate_inp_l)                              in R^[N, 1]
       k_tilde(x_l) = sh_w(x_l) .* (silu(x_l * W_gate_l') .* (x_l * W_up_l')) in R^[N, 512]
     and solves null-space-protected normal equations on `blk.26..29.ffn_down_shexp.weight`
     (`[2048, 512]`, `alpha_null = 18.0`, `gamma = 0.28`, `max_pres_rel = 0.011`) to ground
     Thai VAT/WHT rules (มาตรา 81(1)(ณ), มาตรา 82/5, ท.ป. 4/2528, ภ.พ.30) without disturbing
     late lexical layers `L30..L39`.

   Stage 2 — Subspace-Aligned Rank-3 Thai Script, BPE-Glitch & Post-CoT Detector:
     Solves closed-form decoupled primal Ridge (`A_th` in R^[3, 2048], `lambda = 16000`) on
     post-`L26..L29` aligned `result_norm` hidden states (`QWEN4_TH_ACT`), eliminating hidden-
     subspace rotation drift between Stage 1 FFN edits and the readout head:
       - Col 0 (`a_strict`) : active across all Thai prose & post-`</think>` answers
       - Col 1 (`a_bi`)     : relaxes to `~0.0` inside explicit bilingual CJK/EN glosses & code
       - Col 2 (`a_cot`)    : fires at post-`</think>` answer openings to block untagged CoT
     Decodes all 248,320 GPT-2 Byte-Level BPE tokens into RFC-3629 UTF-8 codepoints in pure Wisp
     to construct `B_th` in R^[248320, 3], including v3.4's dual-channel unrequested-parenthetical
     Hanzi (`Col 0 = -1.2, Col 1 = -6.8`) and hard-foreign (`Col 0 = -7.5, Col 1 = -6.0`) guards.

   Stage 3 — Subspace-Aligned Rank-2 Zero-Prose-Interference Enterprise Tool Gate:
     Solves closed-form Ridge (`A_vat` in R^[2, 2048], `lambda = 14000`) on post-`L26..L29`
     aligned `rn_*` states (`QWEN4_VAT_ACT`) and populates `B_vat` in R^[248320, 2] on ONLY
     3 tool-control subwords (`<tool_call>` `248058`, `_m` `697`, `_w` `1611`), leaving all
     248,317 natural-language vocabulary rows untouched:
       - Col 0 (`a_pp30`)  : suppresses `<tool_call>` when `ภ.พ.30` Input/Output VAT is already
                             pre-computed in the prompt (both `effort=off` and `effort=low`)
       - Col 1 (`a_mixed`) : routes multi-line mixed invoices (`สินค้า + บริการ + ขนส่ง`) to
                             `calc_mixed_invoice` (`_m`) rather than `calc_wht_settlement` (`_w`)

   Stage 4 — Joint Rank-5 BF16 Readout Fusion & Single-Pass Streaming GGUF Rewrite:
     Fuses `W_bf16 + B_th * A_th + B_vat * A_vat` directly onto upstream BF16 `output.weight`
     with zero intermediate Q8_0 double-quantization and streams all 5 edited tensors (`L26..L29`
     Shared Experts + `output.weight` as `Q8_0`) while copying all other 877 tensors byte-for-byte.

   Run:
     QWEN4_SRC=Qwen4-35B-A3B-Q4_K_M.gguf \
     QWEN4_LM_BF16=qwen4_lm_head_bf16.gguf \
     QWEN4_SHEXP_BF16=qwen4_shexp_bf16.gguf \
     QWEN4_TH_ACT=calibration/qwen4_thai_activations_aligned.gguf \
     QWEN4_VAT_ACT=calibration/qwen4_vat_activations.gguf \
     QWEN4_OUT=Qwen4-35B-A3B-TH-Q4_K_M.gguf \
     wisp qwen4_thai_v34.wisp --budget 0
*/

function key = tensor_field_key(tname)
    key = strrep(tname, '.', '_');
end

function s_set = make_set(words)
    s_set = struct();
    for i = 0..last(words)
        s_set.(words{i}) = true;
    end
end

function yes = is_han_cp(cp)
    yes = (cp >= 19968 && cp <= 40959) ...      // CJK Unified Ideographs (U+4E00..9FFF)
       || (cp >= 13312 && cp <= 19903) ...      // CJK Extension A (U+3400..4DBF)
       || (cp >= 131072 && cp <= 195103) ...    // CJK Extensions B..F (U+20000..2FA1F)
       || (cp >= 63744 && cp <= 64255) ...      // CJK Compatibility Ideographs (U+F900..FAFF)
       || (cp >= 11904 && cp <= 12287);         // CJK Radicals Supplement (U+2E80..2FFF)
end

// Scripts never legitimately mixed mid-sentence in Thai (Khmer, Lao, Myanmar, Indic, Cyrillic, Arabic/Hebrew, Ethiopic)
function yes = is_hard_foreign_cp(cp)
    yes = (cp >= 1024 && cp <= 1423 && cp != 1417) ... // Cyrillic & Armenian (U+0400..058F)
       || (cp >= 1425 && cp <= 3572) ...               // Hebrew, Arabic, Syriac, Devanagari..Sinhala (U+0591..0DF4)
       || (cp >= 3712 && cp <= 4351) ...               // Lao, Tibetan, Myanmar, Georgian (U+0E80..10FF)
       || (cp >= 4608 && cp <= 6143) ...               // Ethiopic, Cherokee, Runic, Tagalog, Khmer (U+1200..17FF)
       || (cp >= 43072 && cp <= 44031) ...             // Javanese, Sundanese, Cham, Tai Viet, etc.
       || (cp >= 64285 && cp <= 65023) ...             // Hebrew & Arabic Presentation Forms-A
       || (cp >= 65136 && cp <= 65278);                // Arabic Presentation Forms-B
end

// Foreign scripts that MAY appear inside explicit bilingual glosses: Latin-Ext/Pinyin/Viet, Kana, Hangul
function yes = is_bi_foreign_cp(cp)
    yes = (cp >= 192 && cp <= 687 && cp != 215 && cp != 247) ... // Latin-1 letters (excl × ÷), Latin-Ext, Pinyin, IPA
       || cp == 170 || cp == 186 || cp == 711 ...                // ª º ˇ
       || (cp >= 768 && cp <= 879) ...                           // Combining diacritical marks
       || (cp >= 4352 && cp <= 4607) ...                         // Hangul Jamo (U+1100..11FF)
       || (cp >= 7680 && cp <= 7935) ...                         // Latin Extended Additional incl. Viet U+1EA0..1EF9
       || cp == 12293 ...                                        // 々 Japanese iteration mark
       || (cp >= 12352 && cp <= 12799 && cp != 12444 && cp != 12539) ... // Hiragana, Katakana, Bopomofo, Hangul Compat
       || (cp >= 40960 && cp <= 42191) ...                       // Yi
       || (cp >= 44032 && cp <= 55215) ...                       // Hangul Syllables (U+AC00..D7AF)
       || (cp >= 65313 && cp <= 65338) ...                       // Fullwidth A-Z
       || (cp >= 65345 && cp <= 65370) ...                       // Fullwidth a-z
       || (cp >= 65382 && cp <= 65500);                          // Halfwidth Katakana & Hangul
end

function yes = is_ws_byte(b)
    yes = b == 32 || b == 9 || b == 10 || b == 13;
end

// ---------------------------------------------------------------------------
// Stage 1 Helpers: Causal Shared-Expert AlphaEdit / MEMIT (L26..L29)
// ---------------------------------------------------------------------------
function K = shexp_keys(X, w_gi, W_g, W_u)
    d    = cols(X);
    sh_w = sigmoid(X * reshape(w_gi, [d, 1]));
    G    = X * W_g';
    U    = X * W_u';
    K    = sh_w .* ((G .* sigmoid(G)) .* U);
end

function W_new = solve_shexp_layer(l, src_gguf, shexp_bf16, vat_act, w_sqrt_x1, alpha, gamma, lam_rel, max_pres_rel)
    gi_name = sprintf('blk.%d.ffn_gate_inp_shexp.weight', l);
    g_name  = sprintf('blk.%d.ffn_gate_shexp.weight', l);
    u_name  = sprintf('blk.%d.ffn_up_shexp.weight', l);
    d_name  = sprintf('blk.%d.ffn_down_shexp.weight', l);

    w_gi = gguf_read(src_gguf,   gi_name);
    W_g  = gguf_read(shexp_bf16, g_name);
    W_u  = gguf_read(shexp_bf16, u_name);
    W_d  = gguf_read(shexp_bf16, d_name);

    X0 = gguf_read(vat_act, sprintf('x0_l%d', l));
    X1 = gguf_read(vat_act, sprintf('x1_l%d', l));
    dF = gguf_read(vat_act, sprintf('df_l%d', l));

    K0   = shexp_keys(X0, w_gi, W_g, W_u);
    K1   = shexp_keys(X1, w_gi, W_g, W_u);
    K1_w = K1 .* w_sqrt_x1;

    ffs = cols(K0);
    assert(ffs == 512 && rows(W_d) == 2048 && cols(W_d) == 512, 'unexpected Shared-Expert shape');

    C0 = K0' * K0;
    C1 = K1_w' * K1_w;
    tr_scale = (alpha * sum(sum(K0 .* K0, 1), 2) + sum(sum(K1_w .* K1_w, 1), 2)) / ffs;

    Gram = alpha * C0 + C1 + (lam_rel * tr_scale) .* eye(ffs);
    Rhs  = gamma * (K1_w' * dF);
    dW_T = Gram \ Rhs;

    base_out_norm = norm(K0 * W_d');
    edit_out_norm = norm(K0 * dW_T);
    pres_rel = edit_out_norm / base_out_norm;

    if pres_rel > max_pres_rel
        scale_down = max_pres_rel / pres_rel;
        dW_T = dW_T * scale_down;
        pres_rel = norm(K0 * dW_T) / base_out_norm;
    end

    w_rel = norm(dW_T) / norm(W_d);
    fit_cos_num = sum(sum((K1_w * dW_T) .* dF, 1), 2);
    fit_cos_den = norm(K1_w * dW_T) * norm(dF);
    fit_cos = fit_cos_num / fit_cos_den;

    fprintf('  [L%02d] ||W_d||=%6.2f | ||dW||/||W||=%.4f | pres_drift=%.4f | cos(K1*dW, dF)=%.4f\n', ...
            l, norm(W_d), w_rel, pres_rel, fit_cos);

    assert(pres_rel <= max_pres_rel + 1e-6, 'Shared-Expert preservation drift exceeded safety bound');
    W_new = single(W_d + dW_T');
end

// ---------------------------------------------------------------------------
// Stage 2 Helpers: Subspace-Aligned Rank-3 Thai Anti-Leakage Readout
// ---------------------------------------------------------------------------
function A_th = solve_thai_ridge_detector(th_act, lam_th)
    H_prose = gguf_read(th_act, 'th_prose');
    H_post  = gguf_read(th_act, 'th_post_think');
    H_bi    = gguf_read(th_act, 'bilingual_open');
    H_ctrl  = gguf_read(th_act, 'controls');

    n0 = rows(H_prose);
    n1 = rows(H_post);
    nb = rows(H_bi);
    d  = cols(H_prose);
    assert(cols(H_post) == d && cols(H_bi) == d && cols(H_ctrl) == d, 'all Thai activation sets must have hidden width 2048');

    w0 = 1.0;
    w1 = 1.3;
    wb = 4.5;
    wc = 6.0;

    rhs_th  = sum(H_prose, 1)' * w0 + sum(H_post, 1)' * w1;
    rhs_cot = sum(H_post, 1)' * w1;

    // 1) Strict channel a0: active throughout ALL Thai text (no bilingual_open relaxation)
    Hw_strict   = [H_prose * sqrt(w0); H_post * sqrt(w1); H_ctrl * sqrt(wc)];
    Gram_strict = Hw_strict' * Hw_strict + lam_th * eye(d);
    a0_T        = Gram_strict \ rhs_th;

    // 2) Parenthesis-aware channel a1 & answer-opening CoT guard a2
    Hw_bi   = [H_prose * sqrt(w0); H_post * sqrt(w1); H_bi * sqrt(wb); H_ctrl * sqrt(wc)];
    Gram_bi = Hw_bi' * Hw_bi + lam_th * eye(d);
    a12_T   = Gram_bi \ [rhs_th, rhs_cot];

    A_T  = [a0_T, a12_T];
    A_th = A_T';

    H_raw = [H_prose; H_post; H_bi; H_ctrl];
    N = rows(H_raw);
    P = H_raw * A_T;

    s_prose = mean(P[0..n0-1, 0]);
    s_bi    = mean(P[n0+n1..n0+n1+nb-1, 0]);
    s_ctrl  = mean(abs(P[n0+n1+nb..N-1, 0]));

    b_prose = mean(P[0..n0-1, 1]);
    b_post  = mean(P[n0..n0+n1-1, 1]);
    b_open  = mean(abs(P[n0+n1..n0+n1+nb-1, 1]));
    b_ctrl  = mean(abs(P[n0+n1+nb..N-1, 1]));

    fprintf('Solved Rank-3 Thai Detector A_th [%d, %d] (lambda=%g):\n', rows(A_th), cols(A_th), lam_th);
    fprintf('  ch0 (strict)  : prose=%.4f, bi_open=%.4f, ctrl_MAE=%.4f, ||a0||=%.5f\n', s_prose, s_bi, s_ctrl, norm(A_th[0, :]));
    fprintf('  ch1 (bi-aware): prose=%.4f, post=%.4f, bi_open_MAE=%.4f, ctrl_MAE=%.4f, ||a1||=%.5f\n', b_prose, b_post, b_open, b_ctrl, norm(A_th[1, :]));

    assert(s_prose > 0.85 && s_ctrl < 0.08, 'Strict Thai channel failed calibration gates');
    assert(b_prose > 0.85 && b_open < 0.15 && b_ctrl < 0.08, 'Bilingual-aware Thai channel failed calibration gates');
end

function B = build_thai_mask(tokens, tok_types, w_norms)
    gpt2 = 'ĀāĂăĄąĆćĈĉĊċČčĎďĐđĒēĔĕĖėĘęĚěĜĝĞğĠ!"#$%&''()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_`abcdefghijklmnopqrstuvwxyz{|}~ġĢģĤĥĦħĨĩĪīĬĭĮįİıĲĳĴĵĶķĸĹĺĻļĽľĿŀŁł¡¢£¤¥¦§¨©ª«¬Ń®¯°±²³´µ¶·¸¹º»¼½¾¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ';
    assert(length(gpt2) == 256, 'GPT-2 byte table must have 256 characters');
    bmap = struct();
    for b = 0..255
        bmap.(gpt2[b]) = b;
    end

    // Unaccented Vietnamese + Malay/Indonesian high-frequency leak words
    sea_ascii = make_set({'trong', 'nhung', 'duoc', 'khong', 'nhieu', 'nguoi', 'cung', 'hoac', ...
                          'viec', 'theo', 'giup', 'phan', 'chinh', 'nhu', 'nay', 'voi', ...
                          'cac', 'mot', 'cua', 'khi', 'hay', 'tren', 'duoi', 'giua', 'bang', 'chua', ...
                          'ngay', 'von', 'nam', 'nha', 'con', 'anh', 'chi', 'vat', ...
                          'tempat', 'salah', 'dalam', 'untuk', 'dengan', 'adalah', 'tidak', 'bukan', ...
                          'lebih', 'dapat', 'akan', 'juga', 'dari', 'pada', 'atau', 'oleh', 'serta', ...
                          'bahwa', 'karena', 'sebagai', 'kepada', 'antara', 'seperti', 'masih', 'sudah', 'belum', 'harus'});

    // English prose starter / function words blocked strongly in both lowercase and Titlecase
    en_starters = make_set({'the', 'under', 'when', 'where', 'what', 'which', 'while', 'with', 'within', ...
                            'without', 'for', 'from', 'into', 'over', 'after', 'before', 'between', ...
                            'through', 'during', 'beneath', 'behind', 'beyond', 'once', 'even', 'though', ...
                            'although', 'however', 'moreover', 'walking', 'arriving', 'joining', 'stepping', ...
                            'looking', 'standing', 'offering', 'such', 'this', 'that', 'these', 'those', ...
                            'there', 'here', 'each', 'every', 'another', 'other', 'both', 'most', 'many', ...
                            'some', 'as', 'to', 'of', 'in', 'on', 'at', 'by', 'or', 'and', 'but', 'yet', 'if'});

    // Bare single lowercase letters that never act as logic/math variables right after Thai text
    bare_1char_block = make_set({'b', 'd', 'g', 'h', 'j', 'l', 'u', 'v', 'w', 'z'});

    // Lowercase dev/unit terms allowed when whitespace-separated in Thai technical & math writing
    tech_allow = make_set({'http', 'https', 'json', 'html', 'css', 'sql', 'api', 'cpu', 'gpu', 'ram', ...
                           'ssd', 'nvme', 'usb', 'tcp', 'udp', 'ssh', 'cli', 'sdk', 'url', 'utf', 'pdf', ...
                           'csv', 'git', 'km', 'ms', 'kg', 'mg', 'ml', 'gb', 'tb', 'mb', 'kb', 'hz', 'ghz', ...
                           'kwh', 'mah', 'ph', 'kj', 'mol', 'ios', 'macos'});

    caps_bare_allow = make_set({'ai', 'pdpa', 'gdp', 'sme', 'smes', 'ev', 'hev', 'phev', 'bts', ...
                                'mrt', 'iot', 'it', 'ui', 'ux', 'pr', 'hr', 'ceo', 'kpi', 'okr', 'roi', 'vat', ...
                                'npv', 'irr', 'roe', 'roa', 'esg', 'fdi', 'eec', 'dna', 'rna', 'mrna'});

    // Exact mixed-case brand/tech nouns allowed when properly whitespace-separated
    camel_allow = make_set({'kWh', 'ĠkWh', 'mAh', 'ĠmAh', 'kJ', 'ĠkJ', 'pH', 'ĠpH', 'mRNA', 'ĠmRNA', ...
                            'iOS', 'ĠiOS', 'macOS', 'ĠmacOS', 'GitHub', 'ĠGitHub', 'YouTube', 'ĠYouTube', ...
                            'JavaScript', 'ĠJavaScript', 'TypeScript', 'ĠTypeScript', 'PostgreSQL', 'ĠPostgreSQL', ...
                            'MySQL', 'ĠMySQL', 'MongoDB', 'ĠMongoDB', 'FastAPI', 'ĠFastAPI', 'GraphQL', 'ĠGraphQL', ...
                            'WebSocket', 'ĠWebSocket', 'PyTorch', 'ĠPyTorch', 'OpenAI', 'ĠOpenAI'});

    cot_guard = make_set({'<think>', 'Thinking', 'ĠThinking', 'Process', 'ĠProcess', ...
                          'Let', 'ĠLet', 'Okay', 'ĠOkay', 'Step', 'ĠStep', 'Analysis', 'Reasoning', ...
                          'é¦ĸåħĪ', 'æĢĿèĢĥ', ...
                          'à¸§à¸´à¹Ģà¸Ħà¸£à¸²à¸°à¸«à¹Įà¹Ĥà¸Īà¸Ĺà¸¢à¹Į', ...
                          'à¸ģà¸£à¸°à¸ļà¸§à¸Ļà¸ģà¸²à¸£à¸Ħà¸´à¸Ķ', ...
                          'à¸Ĥà¸±à¹īà¸Ļà¹ģà¸£à¸ģà¸¡à¸²à¸§à¸´à¹Ģà¸Ħà¸£à¸²à¸°à¸«à¹Į'});

    V = numel(tokens);
    B = zeros(V, 3);
    n_bad = 0; n_han = 0; n_for = 0; n_vi = 0; n_cam = 0; n_glu = 0;
    n_enl = 0; n_ent = 0; n_thb = 0; n_zero = 0; n_cot = 0;

    for i = 0..V-1
        s = tokens{i};
        tt = tok_types[i];

        // 1. Special / control tokens
        if tt == 3 || i >= 248044
            if s == '<think>'
                B[i, 2] = -4.5;
                n_cot += 1;
            end
            n_zero += 1;
            continue;
        end

        if isfield(cot_guard, s)
            B[i, 2] = -4.5;
            n_cot += 1;
        end

        L = length(s);
        if L == 0
            n_zero += 1;
            continue;
        end

        // 2. Decode GPT-2 Byte-Level chars -> raw bytes rb[0..L-1]
        rb = zeros(1, L);
        bad_byte = false;
        all_ascii = true;
        for k = 0..L-1
            ch = s[k];
            if isfield(bmap, ch)
                bk = bmap.(ch);
            else
                bk = 255;
            end
            rb[k] = bk;
            if bk == 192 || bk == 193 || bk >= 245
                bad_byte = true;
            end
            if bk >= 128
                all_ascii = false;
            end
        end

        if bad_byte
            B[i, 0] = -6.0;
            n_bad += 1;
            continue;
        end

        // 3. Exhaustive ASCII classifier
        if all_ascii
            if (L >= 3 && rb[0] == 96 && rb[1] == 96 && rb[2] == 96) || (L >= 2 && rb[0] == 92)
                n_zero += 1;
                continue;
            end
            if isfield(camel_allow, s)
                n_zero += 1;
                continue;
            end

            lead_ws = is_ws_byte(rb[0]);
            w0 = 0;
            while w0 < L && is_ws_byte(rb[w0])
                w0 += 1;
            end
            w1 = L - 1;
            while w1 >= w0 && is_ws_byte(rb[w1])
                w1 -= 1;
            end
            wlen = w1 - w0 + 1;
            if wlen <= 0
                n_zero += 1;
                continue;
            end

            n_alpha = 0;
            n_upper = 0;
            n_lower = 0;
            n_digit = 0;
            n_punct = 0;
            first_is_upper = false;
            upper_after_first = false;
            for k = w0..w1
                bk = rb[k];
                if bk >= 65 && bk <= 90
                    if n_alpha == 0 && k == w0
                        first_is_upper = true;
                    else
                        upper_after_first = true;
                    end
                    n_alpha += 1;
                    n_upper += 1;
                elseif bk >= 97 && bk <= 122
                    n_alpha += 1;
                    n_lower += 1;
                elseif bk >= 48 && bk <= 57
                    n_digit += 1;
                else
                    n_punct += 1;
                end
            end

            if n_alpha == 0
                n_zero += 1;
                continue;
            end

            // English contractions ('s, 're, 've, 'll, 'd, 't, n't)
            if rb[w0] == 39 && n_lower >= 1
                B[i, 0] = -4.5;
                B[i, 1] = -1.8;
                n_glu += 1;
                continue;
            end

            // Single-letter ASCII tokens
            if n_alpha == 1
                if n_punct >= 1
                    is_math_p1 = (rb[w0] == 40 || rb[w1] == 41 || rb[w0] == 94 || rb[w0] == 95) && rb[w0] != 42;
                    if is_math_p1
                        n_zero += 1;
                    else
                        B[i, 0] = -5.5;
                        B[i, 1] = -2.0;
                        n_glu += 1;
                    end
                elseif n_digit == 0
                    ch1 = gpt2[rb[w0]];
                    if lead_ws && ch1 == 'a'
                        B[i, 0] = -1.8;
                        B[i, 1] = -3.2;
                        n_enl += 1;
                    elseif lead_ws && ch1 == 'A'
                        B[i, 1] = -1.0;
                        n_ent += 1;
                    elseif !lead_ws && n_lower == 1 && isfield(bare_1char_block, ch1)
                        B[i, 0] = -2.6;
                        B[i, 1] = -3.6;
                        n_enl += 1;
                    else
                        n_zero += 1;
                    end
                else
                    n_zero += 1;
                end
                continue;
            end

            s_low = '';
            if n_alpha >= 2 && n_alpha <= 12 && n_digit == 0
                for k = w0..w1
                    bk = rb[k];
                    if bk >= 65 && bk <= 90
                        s_low = strcat(s_low, gpt2[bk + 32]);
                    elseif bk >= 97 && bk <= 122
                        s_low = strcat(s_low, gpt2[bk]);
                    end
                end
            end

            // 3a. Unaccented Vietnamese & Malay/Indonesian leak words
            if !isempty(s_low) && n_lower > 0 && isfield(sea_ascii, s_low)
                B[i, 0] = -6.5;
                n_vi += 1;
                continue;
            end

            // 3b. camelCase / mixed-case code tokens
            is_simple_title = first_is_upper && !upper_after_first && n_upper == 1 && n_punct == 0 && n_digit == 0;
            if n_upper >= 1 && n_lower >= 1 && !is_simple_title
                B[i, 0] = -4.4;
                B[i, 1] = -1.6;
                n_cam += 1;
                continue;
            end

            // 3c. Punctuation-glued ASCII words
            if n_punct >= 1
                first_alpha_up = rb[w0] >= 65 && rb[w0] <= 90;
                if n_lower == 0 && first_alpha_up && rb[w0] != 47 && rb[w0] != 40
                    n_zero += 1;
                else
                    B[i, 0] = -4.2;
                    B[i, 1] = -1.5;
                    n_glu += 1;
                end
                continue;
            end

            // 3d. Pure ALL-CAPS
            if n_lower == 0
                if lead_ws || (!isempty(s_low) && (isfield(tech_allow, s_low) || isfield(caps_bare_allow, s_low)))
                    n_zero += 1;
                else
                    B[i, 0] = -4.4;
                    B[i, 1] = -1.6;
                    n_glu += 1;
                end
                continue;
            end

            // 3e. Pure lowercase word (wlen >= 2)
            if n_upper == 0 && n_digit == 0
                is_url_scheme = (s_low == 'http' || s_low == 'https');
                if (lead_ws || is_url_scheme) && !isempty(s_low) && isfield(tech_allow, s_low)
                    n_zero += 1;
                elseif !isempty(s_low) && isfield(en_starters, s_low)
                    if lead_ws
                        B[i, 0] = -2.2;
                        B[i, 1] = -3.8;
                    else
                        B[i, 0] = -3.5;
                        B[i, 1] = -4.5;
                    end
                    n_enl += 1;
                elseif lead_ws
                    B[i, 0] = -1.4;
                    B[i, 1] = -2.8;
                    n_enl += 1;
                else
                    B[i, 0] = -3.0;
                    B[i, 1] = -4.2;
                    n_enl += 1;
                end
                continue;
            end

            // 3f. Simple Titlecase word
            if is_simple_title
                if !isempty(s_low) && isfield(en_starters, s_low)
                    B[i, 0] = -2.4;
                    B[i, 1] = -4.0;
                elseif lead_ws
                    B[i, 0] = -1.0;
                    B[i, 1] = -2.4;
                else
                    B[i, 0] = -3.8;
                    B[i, 1] = -1.5;
                end
                n_ent += 1;
                continue;
            end

            n_zero += 1;
            continue;
        end

        // 4. Multi-byte UTF-8 RFC-3629 decode & script classification
        utf8_ok = true;
        has_thai = false;
        has_han = false;
        has_hard_for = false;
        has_bi_for = false;
        only_thai_or_ws = true;
        thai_len = 0;
        first_thai_cp = 0;

        pos = 0;
        while pos < L
            b0 = rb[pos];
            cp = -1;
            if b0 < 128
                cp = b0;
                pos += 1;
            elseif b0 >= 194 && b0 <= 223
                if pos + 1 < L && rb[pos+1] >= 128 && rb[pos+1] <= 191
                    cp = (b0 - 192) * 64 + (rb[pos+1] - 128);
                    pos += 2;
                else
                    utf8_ok = false; break;
                end
            elseif b0 >= 224 && b0 <= 239
                if pos + 2 < L && rb[pos+1] >= 128 && rb[pos+1] <= 191 && rb[pos+2] >= 128 && rb[pos+2] <= 191
                    b1 = rb[pos+1];
                    if (b0 == 224 && b1 < 160) || (b0 == 237 && b1 > 159)
                        utf8_ok = false; break;
                    end
                    cp = (b0 - 224) * 4096 + (b1 - 128) * 64 + (rb[pos+2] - 128);
                    pos += 3;
                else
                    utf8_ok = false; break;
                end
            elseif b0 >= 240 && b0 <= 244
                if pos + 3 < L && rb[pos+1] >= 128 && rb[pos+1] <= 191 && rb[pos+2] >= 128 && rb[pos+2] <= 191 && rb[pos+3] >= 128 && rb[pos+3] <= 191
                    b1 = rb[pos+1];
                    if (b0 == 240 && b1 < 144) || (b0 == 244 && b1 > 143)
                        utf8_ok = false; break;
                    end
                    cp = (b0 - 240) * 262144 + (b1 - 128) * 4096 + (rb[pos+2] - 128) * 64 + (rb[pos+3] - 128);
                    pos += 4;
                else
                    utf8_ok = false; break;
                end
            else
                utf8_ok = false; break;
            end

            if cp >= 3584 && cp <= 3711
                has_thai = true;
                if cp >= 3585 && cp <= 3662
                    if thai_len == 0
                        first_thai_cp = cp;
                    end
                    thai_len += 1;
                else
                    only_thai_or_ws = false;
                end
            elseif is_han_cp(cp)
                has_han = true;
                only_thai_or_ws = false;
            elseif cp >= 128 && is_hard_foreign_cp(cp)
                has_hard_for = true;
                only_thai_or_ws = false;
            elseif cp >= 128 && is_bi_foreign_cp(cp)
                has_bi_for = true;
                only_thai_or_ws = false;
            elseif !is_ws_byte(cp)
                only_thai_or_ws = false;
            end
        end

        if !utf8_ok
            all_cont = true;
            for k = 0..L-1
                if rb[k] < 128 || rb[k] > 191
                    all_cont = false; break;
                end
            end
            is_th_lead = (L == 1 && rb[0] == 224) ...
                      || (L == 2 && rb[0] == 224 && (rb[1] == 184 || rb[1] == 185)) ...
                      || (L == 2 && rb[0] == 32  && rb[1] == 224) ...
                      || (L == 3 && rb[0] == 32  && rb[1] == 224 && (rb[2] == 184 || rb[2] == 185));
            is_han_lead = (rb[0] >= 228 && rb[0] <= 233) ...
                       || (L >= 2 && rb[0] == 32 && rb[1] >= 228 && rb[1] <= 233);
            if all_cont || is_th_lead || rb[0] == 226 || rb[0] == 240
                n_zero += 1;
            elseif is_han_lead
                B[i, 0] = -1.2;
                B[i, 1] = -6.8;
                B[i, 2] = -2.5;
                n_han += 1;
            else
                B[i, 0] = -6.5;
                n_for += 1;
            end
            continue;
        end

        if has_han
            B[i, 0] = -1.2;
            B[i, 1] = -6.8;
            B[i, 2] = -2.5;
            n_han += 1;
        elseif has_hard_for
            B[i, 0] = -7.5;
            B[i, 1] = -6.0;
            B[i, 2] = -2.5;
            n_for += 1;
        elseif has_bi_for
            B[i, 0] = -2.2;
            B[i, 1] = -5.2;
            B[i, 2] = -2.0;
            n_for += 1;
        elseif has_thai
            valid_lead = (first_thai_cp >= 3585 && first_thai_cp <= 3630) ...
                      || (first_thai_cp >= 3648 && first_thai_cp <= 3652);
            nm = w_norms[i];
            if only_thai_or_ws && valid_lead && thai_len >= 2 && thai_len <= 10 && nm >= 0.42 && nm < 0.64
                B[i, 1] = min(0.30, 0.27 * (0.65 - nm) / 0.20);
                n_thb += 1;
            else
                n_zero += 1;
            end
        else
            n_zero += 1;
        end
    end

    fprintf('Built B_th [%d, 3] in Wisp: bad_utf8=%d, han=%d, foreign=%d, sea_ascii=%d, camel=%d, punct_glued=%d, en_low=%d, en_title=%d, th_boost=%d, zero=%d, cot=%d\n', ...
            V, n_bad, n_han, n_for, n_vi, n_cam, n_glu, n_enl, n_ent, n_thb, n_zero, n_cot);
end

// ---------------------------------------------------------------------------
// Stage 3 Helpers: Subspace-Aligned Rank-2 Enterprise VAT Tool Gate
// ---------------------------------------------------------------------------
function [A_vat, B_vat] = solve_rank2_tool_readout(tokens, vat_act, lam_ro)
    H_pp30  = gguf_read(vat_act, 'rn_pp30_direct');
    H_mixed = gguf_read(vat_act, 'rn_mixed_tool');
    H_taxid = gguf_read(vat_act, 'rn_taxid_concise');
    H_trans = gguf_read(vat_act, 'rn_transport_wht');
    H_ctrl  = gguf_read(vat_act, 'rn_ctrl');

    d = cols(H_ctrl);
    assert(d == 2048 && cols(H_pp30) == d && cols(H_mixed) == d, 'result_norm width must be 2048');

    wp = 5.5;
    wm = 5.5;
    wc = 9.0;

    // Include taxid & transport prose states inside negative controls so tool gates stay 0.0 everywhere else
    H_neg = [H_ctrl; H_taxid; H_trans];
    Hw    = [H_pp30 * sqrt(wp); H_mixed * sqrt(wm); H_neg * sqrt(wc)];
    Gram  = Hw' * Hw + lam_ro * eye(d);

    rhs0 = sum(H_pp30,  1)' * wp;
    rhs1 = sum(H_mixed, 1)' * wm;

    A_T   = Gram \ [rhs0, rhs1];
    A_vat = A_T';

    P_pp30  = H_pp30  * A_T;
    P_mixed = H_mixed * A_T;
    P_neg   = H_neg   * A_T;

    fprintf('Solved Rank-2 Tool-Boundary & Routing Gate A_vat [2, 2048] (lambda=%g):\n', lam_ro);
    fprintf('  ch0 (pp30_notool) : pos=%.4f | neg_MAE=%.4f | ||a0||=%.5f\n', ...
            mean(P_pp30[:, 0]),  mean(abs(P_neg[:, 0])), norm(A_vat[0, :]));
    fprintf('  ch1 (mixed_tool)  : pos=%.4f | neg_MAE=%.4f | ||a1||=%.5f\n', ...
            mean(P_mixed[:, 1]), mean(abs(P_neg[:, 1])), norm(A_vat[1, :]));

    assert(mean(P_pp30[:, 0]) > 0.75 && mean(abs(P_neg[:, 0])) < 0.04, 'ch0 VAT calibration failed');
    assert(mean(P_mixed[:, 1]) > 0.75 && mean(abs(P_neg[:, 1])) < 0.04, 'ch1 VAT calibration failed');

    V = numel(tokens);
    B_vat = zeros(V, 2);

    // Verify exact Qwen4 tool-control subwords (ZERO natural-language prose rows touched)
    assert(tokens{248058} == '<tool_call>', 'unexpected token at 248058');
    assert(tokens{697}    == '_m',          'unexpected token at 697');
    assert(tokens{1611}   == '_w',          'unexpected token at 1611');

    B_vat[248058, 0] = -28.0;
    B_vat[697,    1] =   6.5;
    B_vat[1611,   1] =  -6.5;
end

// ---------------------------------------------------------------------------
// Stage 4 Helpers: Joint Rank-5 BF16 Readout Fusion & Tensor Router
// ---------------------------------------------------------------------------
function W_out_new = merge_rank5_output_head(W_bf16, B_th, A_th, B_vat, A_vat)
    V = rows(B_th);
    D = cols(A_th);

    d_th = reshape(B_th[:, 0], [V, 1]) .* reshape(A_th[0, :], [1, D]) ...
         + reshape(B_th[:, 1], [V, 1]) .* reshape(A_th[1, :], [1, D]) ...
         + reshape(B_th[:, 2], [V, 1]) .* reshape(A_th[2, :], [1, D]);
    d_th = single(d_th);

    d_vat = reshape(B_vat[:, 0], [V, 1]) .* reshape(A_vat[0, :], [1, D]) ...
          + reshape(B_vat[:, 1], [V, 1]) .* reshape(A_vat[1, :], [1, D]);
    d_vat = single(d_vat);

    assert(isequal(size(d_th), size(W_bf16)) && isequal(size(d_vat), size(W_bf16)), ...
           'Rank-5 readout delta must match output.weight [vocab, hidden]');

    // Preserve exact v3.3 BF16 rounding on all 248,317 natural-language rows while fusing Rank-2 tool gate in FP32
    W_th      = bf16(single(W_bf16 + d_th));
    W_out_new = single(W_th + d_vat);

    fprintf('Merged Joint Rank-5 output.weight (Rank-3 Thai + Rank-2 VAT Tool Gate):\n');
    fprintf('  ||W_bf16||=%.4f, ||d_th||=%.4f, ||d_vat||=%.5f (3/248320 tool tokens)\n', ...
            norm(W_bf16), norm(d_th), norm(d_vat));
end

function T = pick_v34_tensor(name, edits_map, W_bf16, B_th, A_th, B_vat, A_vat)
    if name == 'output.weight'
        T = merge_rank5_output_head(W_bf16, B_th, A_th, B_vat, A_vat);
    else
        k = tensor_field_key(name);
        T = edits_map.(k);
    end
end

// ---------------------------------------------------------------------------
// Main Unified v3.4 Weight-Space Pipeline (--budget 0)
// ---------------------------------------------------------------------------
tic();
src_gguf   = getenv('QWEN4_SRC',        'Qwen4-35B-A3B-Q4_K_M.gguf');
lm_bf16    = getenv('QWEN4_LM_BF16',    'qwen4_lm_head_bf16.gguf');
shexp_bf16 = getenv('QWEN4_SHEXP_BF16', 'qwen4_shexp_bf16.gguf');
th_act     = getenv('QWEN4_TH_ACT',     'calibration/qwen4_thai_activations_aligned.gguf');
vat_act    = getenv('QWEN4_VAT_ACT',    'calibration/qwen4_vat_activations.gguf');
out_gguf   = getenv('QWEN4_OUT',        'Qwen4-35B-A3B-TH-Q4_K_M.gguf');

l_start      = 26;
l_end        = 29;
alpha_null   = 18.0;
gamma_distil = 0.28;
lam_rel      = 0.35;
max_pres_rel = 0.011;
lam_th       = 16000.0;
lam_ro       = 14000.0;

fprintf('=== [v3.4 Stage 1/4] Solving Shared-Expert AlphaEdit/MEMIT on L%d..L%d ===\n', l_start, l_end);
w_sqrt_x1  = gguf_read(vat_act, 'w_sqrt_x1');
edits_map  = struct();
edit_names = {};
edit_types = {};

idx = 0;
for l = l_start..l_end
    tname = sprintf('blk.%d.ffn_down_shexp.weight', l);
    W_l   = solve_shexp_layer(l, src_gguf, shexp_bf16, vat_act, w_sqrt_x1, ...
                              alpha_null, gamma_distil, lam_rel, max_pres_rel);
    edits_map.(tensor_field_key(tname)) = W_l;
    edit_names{idx} = tname;
    edit_types{idx} = 'Q8_0';
    idx += 1;
end

fprintf('\n=== [v3.4 Stage 2/4] Solving Subspace-Aligned Rank-3 Thai Anti-Leakage Readout ===\n');
A_th      = solve_thai_ridge_detector(th_act, lam_th);
W_bf16    = gguf_read(lm_bf16, 'output.weight');
w_norms   = sqrt(sum(W_bf16 .* W_bf16, 2));
tokens    = gguf_meta(src_gguf, 'tokenizer.ggml.tokens');
tok_types = gguf_meta(src_gguf, 'tokenizer.ggml.token_type');
assert(rows(W_bf16) == numel(tokens), 'output.weight rows must match vocabulary size');
B_th      = build_thai_mask(tokens, tok_types, w_norms);

fprintf('\n=== [v3.4 Stage 3/4] Solving Subspace-Aligned Rank-2 Enterprise VAT Tool Gate ===\n');
[A_vat, B_vat] = solve_rank2_tool_readout(tokens, vat_act, lam_ro);
edit_names{idx} = 'output.weight';
edit_types{idx} = 'Q8_0';

fprintf('\n=== [v3.4 Stage 4/4] Single-Pass Joint Rank-5 BF16 Fusion & Streaming GGUF Rewrite ===\n');
r = gguf_rewrite(src_gguf, out_gguf, edit_names, edit_types, ...
                 @(name) pick_v34_tensor(name, edits_map, W_bf16, B_th, A_th, B_vat, A_vat), ...
                 'meta', {'general.name', 'Qwen4-35B-A3B-TH', ...
                          'wisp.version', '3.4', ...
                          'wisp.method', 'shexp-alphaedit-L26-29+aligned-rank5-bf16-output-head', ...
                          'wisp.vat_layers', sprintf('%d..%d', l_start, l_end), ...
                          'wisp.lambda_th', sprintf('%g', lam_th), ...
                          'wisp.lambda_vat', sprintf('%g', lam_ro)});

assert(r.edited == (l_end - l_start + 2), 'unexpected count of edited tensors');
fprintf('Completed v3.4 %s in %.2fs: edited=%d, copied=%d, bytes=%d, sha256=%s\n', ...
        out_gguf, toc(), r.edited, r.copied, r.bytes, r.sha256);
assert(budget() == 0, 'qwen4_thai_v34.wisp must execute with zero observation probes (--budget 0)');
