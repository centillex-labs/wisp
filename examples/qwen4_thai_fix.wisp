/* Thai Script, BPE-Glitch & Post-CoT Leakage Repair for Qwen4-35B-A3B (Self-Contained Wisp v3.3).

   Eliminates Chinese (Hanzi), Vietnamese, Malay/Indonesian, Cyrillic/Hangul/Kana/Khmer/Indic,
   camelCase/punctuation-glued/mid-syllable BPE artifacts ('edBy', 'airother', 'ahrain', 'atte',
   '(canvas', '/IP'), stray English prose, and untagged post-</think> Chain-of-Thought leakage
   when Qwen4 writes Thai—while preserving intentional Chinese/Japanese/Korean/Vietnamese terms
   inside parentheses/quotes/tables and embedded code blocks inside Thai responses.

   1. Rank-3 Decoupled Closed-Form Ridge Detector (lora_A in R^[3, 2048], lambda = 16000):
      Reads fp32 post-result_norm hidden states from QWEN4_ACT:
        - 'th_prose'       [N0, 2048] : chat-templated & raw Thai prose across bullets+numbers,
                                        recipes, narrative/fiction, loanword stems, royal/legal,
                                        Thai-only parentheticals, and post-')' continuations
        - 'th_post_think'  [N1, 2048] : post-</think> transition states on Thai prompts
        - 'bilingual_open' [Nb, 2048] : open '('/quote/table contexts explicitly requesting CJK/foreign terms
        - 'controls'       [Nc, 2048] : zh-CN, en/code, embedded ```code``` blocks in Thai answers,
                                        vi, ja, ko, eu, and inside-<think> CoT

      Solves two primal Ridge systems (Tag::Alg \ Tag::Alg, zero observation probes, --budget 0):
        - Row 0 (a_strict) : trained on [th_prose; th_post_think; controls] (ignores bilingual_open)
        - Row 1 (a_bi)     : trained on [th_prose; th_post_think; bilingual_open; controls]
        - Row 2 (a_cot)    : fires +1.0 at the post-</think> answer opening to block untagged CoT.

   2. Token Mask & Norm-Deficit Compensator (lora_B in R^[248320, 3]):
      Decodes all 248,320 GPT-2 Byte-Level BPE tokens into RFC-3629 UTF-8 Unicode codepoints in
      pure Wisp and pairs with BF16 'output.weight' row L2 norms:
        - Hard-block scripts (Khmer, Lao, Myanmar, Indic/Devanagari, Cyrillic, Arabic/Hebrew):
            Col 0 = -7.50, Col 2 = -2.50
        - Bilingual-capable foreign scripts (Latin-Ext/Viet/Pinyin, Kana, Hangul):
            Col 0 = -2.20, Col 1 = -5.20, Col 2 = -2.00  (total -7.40 on pure Thai, ~-0.95 inside explicit parens)
        - CJK Hanzi (U+4E00..9FFF, Ext A-F, Compat, Radicals) & partial Hanzi byte leads:
            Col 1 = -6.80, Col 2 = -2.50  (-6.80 on pure Thai, ~0.00 inside explicit Chinese parens/tables)
        - Unaccented Vietnamese & Malay/Indonesian leak words ('tempat', 'salah', 'trong', 'nhung', ...):
            Col 0 = -6.50
        - Bare no-space lowercase ASCII subwords ('airother', 'ahrain', 'atte', 'macaque', 'iran', ...):
            Col 0 = -2.80, Col 1 = -4.20  (total -7.00 mid-Thai syllable, ~-0.95 inside embedded code)
        - camelCase, bare ALL-CAPS fragments ('VML', 'RLF'), & punctuation-glued ('(canvas', '/IP'):
            Col 0 = -4.40, Col 1 = -1.60  (total -6.00 on pure Thai)
        - Space-prefixed lowercase English prose words (excl. tech/unit allowlist):
            Col 0 = -1.20, Col 1 = -2.60  (total -3.80 on pure Thai, ~-0.50 inside embedded code)
        - Norm-deficit compensation (+0.03..+0.28 on Col 1) for under-normed multi-char native Thai words.
        - Untagged CoT / meta-reasoning leak starters (<think>, Thinking, Let, Okay, ...):
            Col 2 = -4.50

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
    // (LaTeX commands like \frac, \sum, \tan, \sqrt already start with '\' rb[0]==92 and pass above)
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

            // Single-letter ASCII tokens (closes '*d' -> *dák*, bare 'j' -> juxtaposition, and ' A'/' a' prose starters)
            if n_alpha == 1
                if n_punct >= 1
                    // Allow math/choice parens & sub/superscripts like '(p', 'p)', '(A)', '^n', '_i'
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

            // Build lowercase core of letters (when 2..12 alpha chars) for sea_ascii / tech_allow lookup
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

            // 3a. Unaccented Vietnamese & Malay/Indonesian leak words ('tempat', 'salah', 'trong', ...)
            if !isempty(s_low) && n_lower > 0 && isfield(sea_ascii, s_low)
                B[i, 0] = -6.5;
                n_vi += 1;
                continue;
            end

            // 3b. camelCase / mixed-case code tokens ('edBy', 'ByName', 'DataTable')
            is_simple_title = first_is_upper && !upper_after_first && n_upper == 1 && n_punct == 0 && n_digit == 0;
            if n_upper >= 1 && n_lower >= 1 && !is_simple_title
                B[i, 0] = -4.4;
                B[i, 1] = -1.6;
                n_cam += 1;
                continue;
            end

            // 3c. Punctuation-glued ASCII words ('(canvas', '(border', '/IP', '-system', '<div')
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

            // 3d. Pure ALL-CAPS: allow space-prefixed (' AI', ' API') & standard acronyms in '(AI)'/'(PDPA)',
            //     but block bare no-space ALL-CAPS BPE fragments ('VML', 'RLF')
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
                    // Space-prefixed lowercase English prose (' causing', ' tap', ' oil')
                    B[i, 0] = -1.4;
                    B[i, 1] = -2.8;
                    n_enl += 1;
                else
                    // Bare no-space lowercase subword ('airother', 'ahrain', 'atte', 'macaque', 'iran', 'tan', 'sum')
                    B[i, 0] = -3.0;
                    B[i, 1] = -4.2;
                    n_enl += 1;
                end
                continue;
            end

            // 3f. Simple Titlecase word (2+ letters: 'Under', 'Walking', 'When', 'For', 'Phuket', 'Than')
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

    fprintf('Built B [%d, 3] in Wisp: bad_utf8=%d, han=%d, foreign=%d, sea_ascii=%d, camel=%d, punct_glued=%d, en_low=%d, en_title=%d, th_boost=%d, zero=%d, cot=%d\n', ...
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
    wb = 4.5;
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

    assert(s_prose > 0.85 && s_ctrl < 0.08, 'Strict channel failed calibration gates');
    assert(b_prose > 0.85 && b_open < 0.15 && b_ctrl < 0.08, 'Bilingual-aware channel failed calibration gates');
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
lam  = 16000.0;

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
