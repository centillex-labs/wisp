/* Thai Script, BPE-Glitch & Post-CoT Leakage Repair for Qwen4-35B-A3B (Self-Contained Wisp v3).

   Eliminates Chinese (Hanzi), Vietnamese, Cyrillic/Hangul/Kana, camelCase/punctuation-glued BPE
   code artifacts ('edBy', '(canvas', '/problems'), stray English prose, and untagged post-</think>
   Chain-of-Thought leakage when Qwen4 writes Thai—while preserving intentional Chinese characters
   inside parentheses/quotes/tables (translations, Three Kingdoms, wuxia novels, HSK tables).

   1. Rank-3 Decoupled Closed-Form Ridge Detector (lora_A in R^[3, 2048], lambda = 20000):
      Reads fp32 post-result_norm hidden states from QWEN4_ACT:
        - 'th_prose'       [N0, 2048] : natural Thai prose + post-')' continuations + (AI)/(GDP)
        - 'th_post_think'  [N1, 2048] : post-</think> transition states on Thai prompts
        - 'bilingual_open' [Nb, 2048] : open '('/quote contexts requesting Chinese terms
        - 'controls'       [Nc, 2048] : zh-CN, en/code, vi, ja, ko, eu, inside-<think> CoT

      Solves two primal Ridge systems (Tag::Alg \ Tag::Alg, zero observation probes, --budget 0):
        - Row 0 (a_strict) : trained on [th_prose; th_post_think; controls] (ignores bilingual_open)
                             -> stays +1.0 throughout Thai answers, unconditionally blocking
                                Vietnamese, Cyrillic/Hangul/Kana, invalid UTF-8, camelCase ('edBy'),
                                and punctuation-glued code tokens ('(canvas', '/IP', '/problems').
        - Row 1 (a_bi)     : trained on [th_prose; th_post_think; bilingual_open; controls]
                             -> +1.0 on Thai prose, drops to ~0.0 inside intentional '(' / '"'
                                Chinese glosses so (劉備), (曹操), (武当派) emit without hesitation.
        - Row 2 (a_cot)    : fires +1.0 at the post-</think> answer opening to block untagged CoT.

   2. Token Mask & Norm-Deficit Compensator (lora_B in R^[248320, 3]):
      Decodes all 248,320 GPT-2 Byte-Level BPE tokens into RFC-3629 UTF-8 Unicode codepoints in
      pure Wisp and pairs with BF16 'output.weight' row L2 norms:
        Col 0 (paired with a_strict):
          -5.00 : Invalid UTF-8 bytes (0xC0, 0xC1, 0xF5..0xFF)
          -4.40 : Non-Thai, non-Hanzi foreign scripts (Viet diacritics, Cyrillic, Kana, Hangul, ...)
          -3.80 : Unaccented ASCII Vietnamese function words (trong, nhung, duoc, ngay, von, ...)
          -3.60 : camelCase / internal-uppercase code tokens ('edBy', 'ByName', 'DataTable', ...)
          -3.20 : Punctuation-glued ASCII words & contractions ('(canvas', '(border', '/IP', '''re')
        Col 1 (paired with a_bi):
          -3.80 : CJK Hanzi (U+4E00..9FFF, Ext A-F, Compat, Radicals) & Hanzi partial leads
          -2.50 : Bare no-space lowercase ASCII words glued mid-syllable ('mass', 'cut', 'from')
          -2.00 : Space-prefixed lowercase English prose words
          -1.30 : Titlecase English prose words (2+ chars, including 'By', 'In', 'To', 'Brother')
          +0.03..+0.28 : Norm-deficit compensation on under-normed multi-char native Thai words
        Col 2 (paired with a_cot):
          -4.50 : Untagged CoT / meta-reasoning leak starters (<think>, Thinking, Let, Okay, ...)

   3. Merge & Ship:
      Computes W' = bf16(single(W_bf16 + single(sum_k B[:,k] .* A[k,:]))) and rewrites
      'output.weight' as Q8_0 via gguf_rewrite while copying all other 881 tensors byte-for-byte.

   Run:
      QWEN4_SRC=Qwen4-35B-A3B-Q4_K_M.gguf \
      QWEN4_BF16=qwen4_lm_head_bf16.gguf \
      QWEN4_ACT=qwen4_thai_activations.gguf \
      QWEN4_OUT=Qwen4-35B-A3B-TH-Q4_K_M.gguf \
      wisp qwen4_thai_fix.wisp --budget 0
*/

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

function yes = is_foreign_letter_cp(cp)
    yes = (cp >= 192 && cp <= 687 && cp != 215 && cp != 247) ... // Latin-1 letters (excl × ÷), Latin-Ext, IPA
       || cp == 170 || cp == 181 || cp == 186 || cp == 711 ...   // ª µ º ˇ
       || (cp >= 768 && cp <= 1423 && cp != 1417) ...            // Combining marks, Greek, Cyrillic, Armenian
       || (cp >= 1425 && cp <= 3572) ...                         // Hebrew, Arabic, Syriac, Indic..Sinhala
       || (cp >= 3712 && cp <= 8191) ...                         // Lao, Tibetan, Myanmar, Georgian, Hangul Jamo, Khmer, Viet 1EA0..1EF9
       || cp == 12293 ...                                        // 々 Japanese iteration mark
       || (cp >= 12352 && cp <= 12799 && cp != 12444 && cp != 12539) ... // Hiragana, Katakana, Bopomofo, Hangul Compat
       || (cp >= 40960 && cp <= 55215) ...                       // Yi, Javanese, Sundanese, Hangul Syllables
       || (cp >= 64256 && cp <= 65023) ...                       // Alphabetic & Arabic Presentation Forms-A
       || (cp >= 65136 && cp <= 65278) ...                       // Arabic Presentation Forms-B
       || (cp >= 65313 && cp <= 65338) ...                       // Fullwidth A-Z
       || (cp >= 65345 && cp <= 65370) ...                       // Fullwidth a-z
       || (cp >= 65382 && cp <= 65500);                          // Halfwidth Katakana & Hangul
end

function yes = is_ws_byte(b)
    yes = b == 32 || b == 9 || b == 10 || b == 13;
end

function B = build_thai_mask(tokens, tok_types, w_norms)
    gpt2 = 'ĀāĂăĄąĆćĈĉĊċČčĎďĐđĒēĔĕĖėĘęĚěĜĝĞğĠ!"#$%&''()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_`abcdefghijklmnopqrstuvwxyz{|}~ġĢģĤĥĦħĨĩĪīĬĭĮįİıĲĳĴĵĶķĸĹĺĻļĽľĿŀŁł¡¢£¤¥¦§¨©ª«¬Ń®¯°±²³´µ¶·¸¹º»¼½¾¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ';
    assert(length(gpt2) == 256, 'GPT-2 byte table must have 256 characters');
    bmap = struct();
    for b = 0..255
        bmap.(gpt2[b]) = b;
    end

    vi_ascii = make_set({'trong', 'nhung', 'duoc', 'khong', 'nhieu', 'nguoi', 'cung', 'hoac', ...
                         'viec', 'theo', 'giup', 'phan', 'chinh', 'nhu', 'nay', 'voi', ...
                         'cac', 'mot', 'cua', 'khi', 'hay', 'tren', 'duoi', 'giua', 'bang', 'chua', ...
                         'ngay', 'von', 'nam', 'nha', 'con', 'anh', 'chi'});

    // Lowercase dev/unit/LaTeX terms allowed in Thai technical & math writing
    tech_allow = make_set({'http', 'https', 'json', 'html', 'css', 'sql', 'api', 'cpu', 'gpu', 'ram', ...
                           'ssd', 'nvme', 'usb', 'tcp', 'udp', 'ssh', 'cli', 'sdk', 'url', 'utf', 'pdf', ...
                           'csv', 'git', 'km', 'ms', 'kg', 'mg', 'ml', 'gb', 'tb', 'mb', 'kb', 'hz', 'ghz', ...
                           'kwh', 'mah', 'ph', 'ios', 'macos', 'frac', 'times', 'text', 'sqrt', 'cdot', ...
                           'left', 'right', 'sum', 'prod', 'approx', 'neq', 'leq', 'geq'});

    caps_bare_allow = make_set({'ai', 'pdpa', 'gdp', 'sme', 'smes', 'ev', 'hev', 'phev', 'bts', ...
                                'mrt', 'iot', 'it', 'ui', 'ux', 'pr', 'hr', 'ceo', 'kpi', 'roi', 'vat'});

    // Exact mixed-case brand/tech nouns allowed when properly whitespace-separated
    camel_allow = make_set({'kWh', 'ĠkWh', 'mAh', 'ĠmAh', 'pH', 'ĠpH', 'iOS', 'ĠiOS', 'macOS', 'ĠmacOS', ...
                            'GitHub', 'ĠGitHub', 'YouTube', 'ĠYouTube', 'JavaScript', 'ĠJavaScript', ...
                            'TypeScript', 'ĠTypeScript', 'PostgreSQL', 'ĠPostgreSQL', 'MySQL', 'ĠMySQL', ...
                            'MongoDB', 'ĠMongoDB', 'FastAPI', 'ĠFastAPI', 'GraphQL', 'ĠGraphQL', ...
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
            B[i, 0] = -5.0;
            n_bad += 1;
            continue;
        end

        // 3. Exhaustive ASCII classifier (closes camelCase 'edBy' & glued-punct '(canvas'/'/IP' loopholes)
        if all_ascii
            // Allow markdown code-fence openers ```... and LaTeX backslash commands \frac...
            if (L >= 3 && rb[0] == 96 && rb[1] == 96 && rb[2] == 96) || (L >= 2 && rb[0] == 92)
                n_zero += 1;
                continue;
            end
            if isfield(camel_allow, s)
                n_zero += 1;
                continue;
            end

            lead_ws = is_ws_byte(rb[0]);
            // Trim leading/trailing whitespace only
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

            // Scan trimmed token [w0..w1] for letters, digits, punctuation, and casing transitions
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

            // Pure punctuation / numbers / single ASCII symbol -> 0.0
            if n_alpha == 0
                n_zero += 1;
                continue;
            end

            // English contractions ('s, 're, 've, 'll, 'd, 't, n't) -> strict channel -3.2
            if rb[w0] == 39 && n_lower >= 1
                B[i, 0] = -3.2;
                n_glu += 1;
                continue;
            end

            if n_alpha < 2
                n_zero += 1;
                continue;
            end

            // Build lowercase core of letters (when 2..10 alpha chars) for vi_ascii / tech_allow lookup
            s_low = '';
            if n_alpha >= 2 && n_alpha <= 10 && n_digit == 0
                for k = w0..w1
                    bk = rb[k];
                    if bk >= 65 && bk <= 90
                        s_low = strcat(s_low, gpt2[bk + 32]);
                    elseif bk >= 97 && bk <= 122
                        s_low = strcat(s_low, gpt2[bk]);
                    end
                end
            end

            // 3a. Unaccented Vietnamese function words (unless ALL-CAPS acronym like VON/NAM)
            if !isempty(s_low) && n_lower > 0 && isfield(vi_ascii, s_low)
                B[i, 0] = -3.8;
                n_vi += 1;
                continue;
            end

            // 3b. camelCase / mixed-case code tokens ('edBy', 'ByName', 'CPPrinciple', 'DataTable')
            //     Any token with both upper & lower letters that is NOT simple Titlecase (first upper, rest lower)
            is_simple_title = first_is_upper && !upper_after_first && n_upper == 1 && n_punct == 0 && n_digit == 0;
            if n_upper >= 1 && n_lower >= 1 && !is_simple_title
                B[i, 0] = -3.6;
                n_cam += 1;
                continue;
            end

            // 3c. Punctuation-glued ASCII words ('(canvas', '(border', '/IP', '/problems', '-system', '<div')
            if n_punct >= 1
                // Allow pure ALL-CAPS with hyphen/slash/dot like 'UTF-8', 'I/O', 'U.S.' when n_lower == 0 & rb[w0] is alpha
                first_alpha_up = rb[w0] >= 65 && rb[w0] <= 90;
                if n_lower == 0 && first_alpha_up && rb[w0] != 47 && rb[w0] != 40
                    n_zero += 1;
                else
                    B[i, 0] = -3.2;
                    n_glu += 1;
                end
                continue;
            end

            // 3d. Pure ALL-CAPS: allow space-prefixed (' AI', ' API') & standard acronyms in '(AI)'/'(PDPA)',
            //     but block bare no-space ALL-CAPS BPE fragments ('VML', 'RLF') on strict channel 0
            if n_lower == 0
                if lead_ws || (!isempty(s_low) && (isfield(tech_allow, s_low) || isfield(caps_bare_allow, s_low)))
                    n_zero += 1;
                else
                    B[i, 0] = -3.6;
                    n_glu += 1;
                end
                continue;
            end

            // 3e. Pure lowercase word (wlen >= 2)
            if n_upper == 0 && n_digit == 0
                if !isempty(s_low) && isfield(tech_allow, s_low)
                    n_zero += 1;
                elseif lead_ws
                    B[i, 1] = -2.0;
                    n_enl += 1;
                else
                    // Bare no-space lowercase subword ('hus', 'efs', 'rather', 'goods') -> strict channel 0
                    B[i, 0] = -3.5;
                    n_enl += 1;
                end
                continue;
            end

            // 3f. Simple Titlecase word (2+ letters: 'By', 'In', 'To', 'Brother', 'Stagflation')
            if is_simple_title
                if lead_ws
                    B[i, 1] = -1.3;
                else
                    B[i, 0] = -3.2;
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
        has_foreign = false;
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
            elseif cp >= 128 && is_foreign_letter_cp(cp)
                has_foreign = true;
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
            if all_cont || is_th_lead || rb[0] == 226 || rb[0] == 240
                n_zero += 1;
            elseif rb[0] >= 228 && rb[0] <= 233
                B[i, 1] = -4.1;
                n_han += 1;
            else
                B[i, 0] = -4.4;
                n_for += 1;
            end
            continue;
        end

        if has_han
            B[i, 1] = -4.1;
            n_han += 1;
        elseif has_foreign
            B[i, 0] = -4.4;
            n_for += 1;
        elseif has_thai
            valid_lead = (first_thai_cp >= 3585 && first_thai_cp <= 3630) ...
                      || (first_thai_cp >= 3648 && first_thai_cp <= 3652);
            nm = w_norms[i];
            if only_thai_or_ws && valid_lead && thai_len >= 3 && thai_len <= 10 && nm >= 0.42 && nm < 0.64
                B[i, 1] = min(0.28, 0.25 * (0.65 - nm) / 0.20);
                n_thb += 1;
            else
                n_zero += 1;
            end
        else
            n_zero += 1;
        end
    end

    fprintf('Built B [%d, 3] in Wisp: bad_utf8=%d, han=%d, foreign=%d, vi_ascii=%d, camel=%d, punct_glued=%d, en_low=%d, en_title=%d, th_boost=%d, zero=%d, cot=%d\n', ...
            V, n_bad, n_han, n_for, n_vi, n_cam, n_glu, n_enl, n_ent, n_thb, n_zero, n_cot);
end

function A = solve_ridge_detector(act_file, lam)
    H_prose = gguf_read(act_file, 'th_prose');
    H_post  = gguf_read(act_file, 'th_post_think');
    H_bi    = gguf_read(act_file, 'bilingual_open');
    H_ctrl  = gguf_read(act_file, 'controls');

    n0 = rows(H_prose);
    n1 = rows(H_post);
    nb = rows(H_bi);
    nc = rows(H_ctrl);
    d  = cols(H_prose);
    assert(cols(H_post) == d && cols(H_bi) == d && cols(H_ctrl) == d, 'all activation sets must have hidden width 2048');

    w0 = 1.0;
    w1 = 1.3;
    wb = 4.0;
    wc = 6.0;

    rhs_th  = sum(H_prose, 1)' * w0 + sum(H_post, 1)' * w1;
    rhs_cot = sum(H_post, 1)' * w1;

    // 1) Strict channel a0: active throughout ALL Thai text (no bilingual_open relaxation)
    Hw_strict   = [H_prose * sqrt(w0); H_post * sqrt(w1); H_ctrl * sqrt(wc)];
    Gram_strict = Hw_strict' * Hw_strict + lam * eye(d);
    a0_T        = Gram_strict \ rhs_th;

    // 2) Parenthesis-aware channel a1 & answer-opening CoT guard a2
    Hw_bi   = [H_prose * sqrt(w0); H_post * sqrt(w1); H_bi * sqrt(wb); H_ctrl * sqrt(wc)];
    Gram_bi = Hw_bi' * Hw_bi + lam * eye(d);
    a12_T   = Gram_bi \ [rhs_th, rhs_cot];

    A_T = [a0_T, a12_T];
    A   = A_T';

    // Verification assertions across all 4 calibration subsets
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

    fprintf('Solved Rank-3 A [%d, %d] (lambda=%g):\n', rows(A), cols(A), lam);
    fprintf('  ch0 (strict)  : prose=%.4f, bi_open=%.4f, ctrl_MAE=%.4f, ||a0||=%.5f\n', s_prose, s_bi, s_ctrl, norm(A[0, :]));
    fprintf('  ch1 (bi-aware): prose=%.4f, post=%.4f, bi_open_MAE=%.4f, ctrl_MAE=%.4f, ||a1||=%.5f\n', b_prose, b_post, b_open, b_ctrl, norm(A[1, :]));

    assert(s_prose > 0.75 && s_ctrl < 0.10, 'Strict channel failed calibration gates');
    assert(b_prose > 0.75 && b_open < 0.20 && b_ctrl < 0.10, 'Bilingual-aware channel failed calibration gates');
end

function x = merge_output_head(W_bf16, B, A)
    // Sum of 3 rank-1 outer products via broadcast .* (zero observation probes, --budget 0)
    V = rows(B);
    D = cols(A);
    d = reshape(B[:, 0], [V, 1]) .* reshape(A[0, :], [1, D]) ...
      + reshape(B[:, 1], [V, 1]) .* reshape(A[1, :], [1, D]) ...
      + reshape(B[:, 2], [V, 1]) .* reshape(A[2, :], [1, D]);
    d = single(d);
    assert(isequal(size(d), size(W_bf16)), 'LoRA delta B * A must match output.weight [vocab, hidden]');
    x = bf16(single(W_bf16 + d));
    fprintf('Merged Rank-3 output.weight: ||W||=%.4f, ||dW||=%.4f, relative change=%.5f\n', ...
            norm(W_bf16), norm(d), norm(d) / norm(W_bf16));
end

// ---------------------------------------------------------------------------
// Main Pipeline
// ---------------------------------------------------------------------------
tic();
src  = getenv('QWEN4_SRC',  'Qwen4-35B-A3B-Q4_K_M.gguf');
base = getenv('QWEN4_BF16', 'qwen4_lm_head_bf16.gguf');
act  = getenv('QWEN4_ACT',  'qwen4_thai_activations.gguf');
out  = getenv('QWEN4_OUT',  'Qwen4-35B-A3B-TH-Q4_K_M.gguf');
lam  = 20000.0;

// 1. Solve closed-form Rank-3 Ridge detector A [3, 2048]
A = solve_ridge_detector(act, lam);

// 2. Read BF16 output.weight [248320, 2048], compute row norms, and build B [248320, 3] in pure Wisp
W_bf16  = gguf_read(base, 'output.weight');
w_norms = sqrt(sum(W_bf16 .* W_bf16, 2));
tokens    = gguf_meta(src, 'tokenizer.ggml.tokens');
tok_types = gguf_meta(src, 'tokenizer.ggml.token_type');
assert(rows(W_bf16) == numel(tokens), 'output.weight rows must match vocabulary size');

B = build_thai_mask(tokens, tok_types, w_norms);

// 3. Rewrite output.weight as Q8_0 and copy all other 881 tensors byte-for-byte
r = gguf_rewrite(src, out, {'output.weight'}, {'Q8_0'}, ...
                 @(name) merge_output_head(W_bf16, B, A), ...
                 'meta', {'general.name', 'Qwen4-35B-A3B-TH', ...
                          'wisp.method', 'closed-form-ridge-rank3-output-head', ...
                          'wisp.lambda', sprintf('%g', lam)});

assert(r.edited == 1);
fprintf('Wrote %s in %.2fs: edited=%d, copied=%d, bytes=%d, sha256=%s\n', ...
        out, toc(), r.edited, r.copied, r.bytes, r.sha256);
assert(budget() == 0);
