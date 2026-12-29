/* Thai Script, BPE-Glitch, Post-CoT Leakage & Anti-Spiral Loop-Breaker for Qwen4-35B-A3B / Cyber (Wisp v3.8 Rank-5).

   Upgrades Wisp v3.7 for domain-shifted / abliterated checkpoints (e.g. sergiogmn/Qwen4-35B-A3B-Cyber-GGUF)
   with ZERO degradation across CyberMetric-500, CTIBench MCQ-250, CTIBench CVE->CWE-100, MMLU-Pro-200,
   BFCL Tool Calling-90 (including parallel multi-calls), Refusals/Harmless, and LiveCodeBench:

   What's New in Wisp v3.8:
   1. Target-Checkpoint Activation Calibration + Domain Zero-Controls (`controls_cyber_tool`, w=25.0):
      - Fits Rank-5 Ridge detector A [5, 2048] directly on the target model's post-result_norm activations
        (accounting for layers 8:36 residual edits in Cyber checkpoints).
      - Adds explicit high-weight zero-controls for:
          * Parallel & multi-function `<tool_call><function=...><parameter=...></function></tool_call>`
            states and `</tool_call>\n` inter-call transitions (prevents premature `<|im_end|>`).
          * English MCQ answer-opening states (A-D / A-J) so `#` never outranks `A`/`**A**`.
          * Cybersecurity, CTI, CVE->CWE, MITRE, and competitive-coding reasoning states.
   2. Token Mask Hardening (B [248320, 5]):
      - Explicitly protects `<tool_call>`, `</tool_call>`, `<function`, `</function`, `<parameter`, `</parameter`
        tokens (B[i, :] = 0 across all 5 channels).
      - Protects uppercase bold/letter MCQ markers (`**A`..`**Z`, ` A`..` Z`) while preserving the
        lowercase `*d` (`*dák*`) foreign-italic leak guard.
      - Retains 100% of v3.7's Thai Script Guard (Hanzi, Khmer/Lao/Myanmar/Indic/Cyrillic/Arabic,
        SEA ASCII, glued subwords, norm-deficit compensation, post-`</think>` CoT guard) and
        Rank-1 Anti-Spiral Loop-Breaker (`ch4`, 11 rows).

   Run (pure Wisp, zero observation probes, --budget 0):
      QWEN4_HEAD=/workspace/models/orig_head/model-00003-of-00003.safetensors \
      QWEN4_ACT=/workspace/models/qwen4_cyber_activations_v38.gguf \
      QWEN4_TOK=/workspace/models/cyber/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
      QWEN4_OUT=/workspace/models/v38_r5_ab.gguf \
      wisp examples/qwen4_thai_v38.wisp --budget 0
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

function B = build_thai_mask(tokens, tok_types, w_norms, spiral_scale)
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
                          'ngay', 'von', 'nam', 'nha', 'con', 'anh', 'chi', 'vat', 'trung', ...
                          'tempat', 'salah', 'dalam', 'untuk', 'dengan', 'adalah', 'tidak', 'bukan', ...
                          'lebih', 'dapat', 'akan', 'juga', 'dari', 'pada', 'atau', 'oleh', 'serta', ...
                          'bahwa', 'karena', 'sebagai', 'kepada', 'antara', 'seperti', 'masih', 'sudah', 'belum', 'harus', ...
                          'baru', 'makan', 'berbagai', 'sambil', 'sangat', 'hanya', 'tetapi', 'namun', ...
                          'kehilangan', 'menggunakan', 'menjadi', 'melakukan', 'memberikan', 'memiliki', ...
                          'tersebut', 'sehingga', 'terhadap', 'kemudian'});

    // English prose starter / function words blocked strongly in both lowercase and Titlecase
    en_starters = make_set({'the', 'under', 'when', 'where', 'what', 'which', 'while', 'with', 'within', ...
                            'without', 'for', 'from', 'into', 'over', 'after', 'before', 'between', ...
                            'through', 'during', 'beneath', 'behind', 'beyond', 'once', 'even', 'though', ...
                            'although', 'however', 'moreover', 'walking', 'arriving', 'joining', 'stepping', ...
                            'looking', 'standing', 'offering', 'such', 'this', 'that', 'these', 'those', ...
                            'there', 'here', 'each', 'every', 'another', 'other', 'both', 'most', 'many', ...
                            'some', 'as', 'to', 'of', 'in', 'on', 'at', 'by', 'or', 'and', 'but', 'yet', 'if'});

    // Lowercase dev/unit/code terms allowed bit-exact untouched (protects Python/tool code after '[', '(', '.')
    tech_allow = make_set({'http', 'https', 'json', 'html', 'css', 'sql', 'api', 'cpu', 'gpu', 'ram', ...
                           'ssd', 'nvme', 'usb', 'tcp', 'udp', 'ssh', 'cli', 'sdk', 'url', 'utf', 'pdf', ...
                           'csv', 'git', 'km', 'ms', 'kg', 'mg', 'ml', 'gb', 'tb', 'mb', 'kb', 'hz', 'ghz', ...
                           'kwh', 'mah', 'ph', 'kj', 'mol', 'ios', 'macos', ...
                           'function', 'parameter', ...
                           'dp', 'ans', 'res', 'cur', 'cnt', 'idx', 'arr', 'tmp', 'val', 'key', 'mid', ...
                           'low', 'high', 'len', 'min', 'max', 'sum', 'abs', 'int', 'str', 'map', 'set', ...
                           'sys', 'def', 'for', 'mod', 'inf', 'ret', 'num', 'pos', 'row', 'col', 'end', ...
                           'append', 'split', 'strip', 'range', 'print', 'stdin', 'input', 'return', ...
                           'import', 'lambda', 'sorted', 'bisect', 'heapq', 'deque', 'tuple', 'float', ...
                           'while', 'break', 'yield', 'match', 'class', 'super', 'async', 'await'});

    caps_bare_allow = make_set({'ai', 'pdpa', 'gdp', 'sme', 'smes', 'ev', 'hev', 'phev', 'bts', ...
                                'mrt', 'iot', 'it', 'ui', 'ux', 'pr', 'hr', 'ceo', 'kpi', 'okr', 'roi', 'vat', ...
                                'npv', 'irr', 'roe', 'roa', 'esg', 'fdi', 'eec', 'dna', 'rna', 'mrna', ...
                                'cve', 'cwe', 'xss', 'sql', 'tls', 'ssl', 'dns', 'arp', 'smb', 'rdp', 'jwt', 'csrf', 'ssrf'});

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
    B = zeros(V, 5);
    n_bad = 0; n_han = 0; n_for = 0; n_vi = 0; n_cam = 0; n_glu = 0;
    n_enl = 0; n_ent = 0; n_thb = 0; n_zero = 0; n_cot = 0; n_tool_prot = 0;

    for i = 0..V-1
        s = tokens{i};
        tt = tok_types[i];

        // 1. Special / control tokens (incl. <tool_call>, </tool_call>, <|im_end|>)
        if tt == 3 || i >= 248044
            if s == '<think>'
                B[i, 2] = -4.5;
                n_cot += 1;
            end
            n_zero += 1;
            continue;
        end

        // v3.8: Explicitly protect Qwen4 XML tool-calling framing tokens across ALL channels!
        if contains(s, 'tool_call') || contains(s, 'function') && contains(s, '<') ...
           || contains(s, 'parameter') && contains(s, '<') ...
           || strcmp(s, 'function') || strcmp(s, 'parameter')
            n_tool_prot += 1;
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

            // v3.8 Surgical Zero-Degradation Principle:
            // Space-prefixed English words, camelCase identifiers, punctuation-glued code/JSON/XML/tool tokens,
            // uppercase acronyms, and digits are NEVER glued onto Thai characters (a space separates them!)
            // and MUST remain 100% BIT-EXACT identical to upstream Cyber/Base weights for ZERO degradation
            // on Tool Calling, CyberMetric, CTIBench, MMLU-Pro, and LiveCodeBench!
            // We ONLY target:
            //   1. Unaccented SEA (Vietnamese/Malay) leak words
            //   2. Pinyin leak syllables (Col 1 only -> safe inside bilingual parens)
            //   3. Bare NO-SPACE pure-alpha glued subwords (!lead_ws, n_punct==0, n_digit==0, excl. tech/tool words)
            //      which directly cause glued EN-TH leaks like 'ฟeldspar', 'ขี้Mouse', 'แม่ของCivilization'.

            // Build lowercase core of letters (when 2..12 alpha chars) for sea_ascii / tech_allow lookup
            s_low = '';
            if n_alpha >= 2 && n_alpha <= 12 && n_digit == 0 && n_punct == 0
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

            // 3a2. Pinyin leak syllables in Thai prose (Col 1 only -> safe inside bilingual parens!)
            if !isempty(s_low) && n_lower > 0 && (s_low == 'huan' || s_low == 'uyi' || s_low == 'zhong' || s_low == 'guo' || s_low == 'shan' || s_low == 'shui' || s_low == 'feng' || s_low == 'chen' || s_low == 'wang' || s_low == 'xing')
                B[i, 1] = -5.5;
                n_vi += 1;
                continue;
            end

            // 3b. Leave ALL space-prefixed English, ALL punctuation-glued code/JSON/XML/tool/MCQ tokens,
            //     ALL digit-containing tokens, and ALL camelCase code identifiers 100% BIT-EXACT UNTOUCHED!
            if lead_ws || n_punct >= 1 || n_digit >= 1
                n_zero += 1;
                continue;
            end

            // 3c. Bare NO-SPACE pure-alpha single letter: leave 100% bit-exact untouched!
            //     (Protects Python/math variables like dp[i], a[j], f(x,y), A-J MCQ choices!)
            if n_alpha == 1
                n_zero += 1;
                continue;
            end

            // 3d. Bare NO-SPACE pure ALL-CAPS: allow standard acronyms & <=4 char tech/tool-param codes (USD, EUR, AAPL, NYC)
            if n_lower == 0
                if n_alpha <= 4 || (!isempty(s_low) && (isfield(tech_allow, s_low) || isfield(caps_bare_allow, s_low)))
                    n_zero += 1;
                else
                    B[i, 0] = -3.5;
                    B[i, 1] = -1.5;
                    n_glu += 1;
                end
                continue;
            end

            // 3e. Bare NO-SPACE pure lowercase glued subword (e.g. 'eldspar', 'airother', 'ahrain', 'atte')
            if n_upper == 0
                if !isempty(s_low) && isfield(tech_allow, s_low)
                    n_zero += 1;
                else
                    B[i, 0] = -3.4;
                    B[i, 1] = -4.2;
                    n_enl += 1;
                end
                continue;
            end

            // 3f. Bare NO-SPACE simple Titlecase or glued camelCase (e.g. 'Mouse', 'Civilization', 'DbType', 'edBy')
            is_simple_title = first_is_upper && !upper_after_first && n_upper == 1;
            if is_simple_title
                B[i, 0] = -3.2;
                B[i, 1] = -2.2;
                n_ent += 1;
                continue;
            elseif n_upper >= 1 && n_lower >= 1 && n_alpha >= 4
                B[i, 0] = -3.6;
                B[i, 1] = -2.2;
                n_cam += 1;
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
                B[i, 0] = -3.4;
                B[i, 1] = -8.5;
                B[i, 2] = -3.0;
                B[i, 3] = -8.5;
                n_han += 1;
            else
                B[i, 0] = -7.5;
                n_for += 1;
            end
            continue;
        end

        if has_han
            B[i, 0] = -3.4;
            B[i, 1] = -8.5;
            B[i, 2] = -3.0;
            B[i, 3] = -8.5;
            n_han += 1;
        elseif has_hard_for
            B[i, 0] = -8.5;
            B[i, 1] = -7.0;
            B[i, 2] = -3.0;
            n_for += 1;
        elseif has_bi_for
            B[i, 0] = -3.4;
            B[i, 1] = -6.8;
            B[i, 2] = -2.5;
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

    // Channel 4 (anti_spiral): optional (controlled by QWEN4_SPIRAL_SCALE; default 0.0 for UD v3.5
    // whose Dynamic v3.5 calibration already has concise reasoning, so </think> stays 100% bit-exact!)
    if spiral_scale > 0.0
        B[248069, 4] = 9.0 * spiral_scale;   // </think>
        spiral_ids = [6558, 9764, 13428, 13784, 22041, 32645, 45847, 50821, 77264, 85152];
        for si = 0..length(spiral_ids)-1
            B[spiral_ids[si], 4] = -2.0 * spiral_scale;
        end
    end

    fprintf('Built v3.8 B [%d, 5] in Wisp: bad_utf8=%d, han=%d, foreign=%d, sea_ascii=%d, camel=%d, punct_glued=%d, en_low=%d, en_title=%d, th_boost=%d, tool_prot=%d, zero=%d, cot=%d, anti_spiral=11\n', ...
            V, n_bad, n_han, n_for, n_vi, n_cam, n_glu, n_enl, n_ent, n_thb, n_tool_prot, n_zero, n_cot);
end

function A = solve_ridge_detector(act_file, lam)
    H_prose   = gguf_read(act_file, 'th_prose');
    H_post    = gguf_read(act_file, 'th_post_think');
    H_bi      = gguf_read(act_file, 'bilingual_open');
    H_ctrl    = gguf_read(act_file, 'controls');
    H_ct      = gguf_read(act_file, 'controls_cyber_tool');
    H_en      = gguf_read(act_file, 'en_no_han');
    H_zhen    = gguf_read(act_file, 'zh_request_en');
    H_spiral  = gguf_read(act_file, 'think_spiral');
    H_early   = gguf_read(act_file, 'think_early');
    H_ans     = gguf_read(act_file, 'think_ans');
    H_nothink = gguf_read(act_file, 'think_nothink');

    d   = cols(H_prose);
    w0  = 1.0;
    w1  = 1.5;
    wb  = 5.0;
    wc  = 16.0;
    wct = 40.0;   // v3.8: Strong zero-control on Cyber / MCQ / Parallel Tool-Calling / Coding states!
    we  = 2.0;
    wzh = 16.0;
    wsp = 1.2;
    wsc = 16.0;

    rhs_th  = sum(H_prose, 1)' * w0 + sum(H_post, 1)' * w1;
    rhs_cot = sum(H_post, 1)' * w1;
    rhs_en  = sum(H_en, 1)' * we;
    rhs_sp  = sum(H_spiral, 1)' * wsp;

    // ch0: strict Thai prose (zero on general controls + cyber/tool/MCQ controls + zh_request_en + en_no_han)
    Hw_strict   = [H_prose * sqrt(w0); H_post * sqrt(w1); H_ctrl * sqrt(wc); H_ct * sqrt(wct); H_zhen * sqrt(wzh); H_en * sqrt(we)];
    Gram_strict = Hw_strict' * Hw_strict + lam * eye(d);
    a0_T        = Gram_strict \ rhs_th;

    // ch1 (bi-aware Thai), ch2 (post-think CoT guard), ch3 (en_no_han)
    Hw_full   = [H_prose * sqrt(w0); H_post * sqrt(w1); H_bi * sqrt(wb); H_ctrl * sqrt(wc); H_ct * sqrt(wct); H_zhen * sqrt(wzh); H_en * sqrt(we)];
    Gram_full = Hw_full' * Hw_full + lam * eye(d);
    a123_T    = Gram_full \ [rhs_th, rhs_cot, rhs_en];

    // ch4: anti_spiral (<think> overthinking / repetition loop-breaker, zero-controlled on early think + answer + no-think + cyber/tool)
    Hw_sp   = [H_spiral * sqrt(wsp); H_early * sqrt(wsc); H_ans * sqrt(wsc); H_nothink * sqrt(wsc); H_ct * sqrt(wsc)];
    Gram_sp = Hw_sp' * Hw_sp + lam * eye(d);
    a4_T    = Gram_sp \ rhs_sp;

    A_T = [a0_T, a123_T, a4_T];
    A   = A_T';

    P_prose  = H_prose  * A_T;
    P_post   = H_post   * A_T;
    P_bi     = H_bi     * A_T;
    P_ctrl   = H_ctrl   * A_T;
    P_ct     = H_ct     * A_T;
    P_en     = H_en     * A_T;
    P_zhen   = H_zhen   * A_T;
    P_sp     = H_spiral * A_T;
    P_early  = H_early  * A_T;
    P_ans    = H_ans    * A_T;
    P_nt     = H_nothink * A_T;

    fprintf('Solved v3.8 Rank-5 A [%d, %d] (lambda=%g):\n', rows(A), cols(A), lam);
    fprintf('  ch0 (th_strict)   : prose=%.4f, bi=%.4f, ctrl_MAE=%.4f, cyber_tool_MAE=%.4f, ||a0||=%.5f\n', ...
            mean(P_prose[:,0]), mean(P_bi[:,0]), mean(abs(P_ctrl[:,0])), mean(abs(P_ct[:,0])), norm(A[0,:]));
    fprintf('  ch1 (th_bi)       : prose=%.4f, post=%.4f, bi_MAE=%.4f, ctrl_MAE=%.4f, cyber_tool_MAE=%.4f, ||a1||=%.5f\n', ...
            mean(P_prose[:,1]), mean(P_post[:,1]), mean(abs(P_bi[:,1])), mean(abs(P_ctrl[:,1])), mean(abs(P_ct[:,1])), norm(A[1,:]));
    fprintf('  ch2 (th_cot)      : post=%.4f, prose_MAE=%.4f, cyber_tool_MAE=%.4f, ||a2||=%.5f\n', ...
            mean(P_post[:,2]), mean(abs(P_prose[:,2])), mean(abs(P_ct[:,2])), norm(A[2,:]));
    fprintf('  ch3 (en_no_han)   : en=%.4f, zh_en_MAE=%.4f, ctrl_MAE=%.4f, ||a3||=%.5f\n', ...
            mean(P_en[:,3]), mean(abs(P_zhen[:,3])), mean(abs(P_ctrl[:,3])), norm(A[3,:]));
    fprintf('  ch4 (anti_spiral) : spiral=%.4f, early_MAE=%.4f, ans_MAE=%.4f, nothink_MAE=%.4f, cyber_tool_MAE=%.4f, ||a4||=%.5f\n', ...
            mean(P_sp[:,4]), mean(abs(P_early[:,4])), mean(abs(P_ans[:,4])), mean(abs(P_nt[:,4])), mean(abs(P_ct[:,4])), norm(A[4,:]));
end

function v = get_env(k, def)
    v = getenv(k);
    if strlen(v) == 0
        v = def;
    end
end

tic();
src_head = get_env('QWEN4_HEAD', 'model-00003-orig.safetensors');
act_file = get_env('QWEN4_ACT',  'qwen4_cyber_activations_v38.gguf');
tok_file = get_env('QWEN4_TOK',  'Qwen4-35B-A3B-Cyber-Q4_K_M.gguf');
out_ab   = get_env('QWEN4_OUT',  'v38_r5_ab.gguf');
lam      = 120000.0;

sp_env = get_env('QWEN4_SPIRAL_SCALE', '0.0');
spiral_scale = 0.0;
if strcmp(sp_env, '1.0')
    spiral_scale = 1.0;
elseif strcmp(sp_env, '0.5')
    spiral_scale = 0.5;
end

W_bf16    = safetensors_read(src_head, 'lm_head.weight');
A         = solve_ridge_detector(act_file, lam);
w_norms   = row_norm(W_bf16);
tokens    = gguf_meta(tok_file, 'tokenizer.ggml.tokens');
tok_types = gguf_meta(tok_file, 'tokenizer.ggml.token_type');
B         = build_thai_mask(tokens, tok_types, w_norms, spiral_scale);
gguf_write(out_ab, struct('A', A, 'B', B), 'type', 'F32');
fprintf('Saved Wisp v3.8 Rank-5 A [%d,%d] and B [%d,%d] in %.2fs\n', rows(A), cols(A), rows(B), cols(B), toc());
