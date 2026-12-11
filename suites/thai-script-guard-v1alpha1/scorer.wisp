/* ============================================================================
 * scorer.wisp — Deterministic Pure-Wisp Grader for thai-script-guard/v1alpha1
 *
 * Scores an answers JSONL against prompts.jsonl (22 minimal orthogonal cases)
 * with zero Python and zero LLM-as-a-judge.
 *
 * Run self-tests:
 *   wisp test suites/thai-script-guard-v1alpha1/scorer.wisp --budget 0
 *
 * Score an answers file:
 *   WISP_ANSWERS=answers.jsonl WISP_OUT=summary.json \
 *     wisp suites/thai-script-guard-v1alpha1/scorer.wisp --budget 0
 * ============================================================================ */

function b = cp_is_thai(cp)
    b = (cp >= 3584) && (cp <= 3711); // U+0E00..U+0E7F
end

function b = cp_is_han(cp)
    b = ((cp >= 19968) && (cp <= 40959)) ...   // U+4E00..U+9FFF
        || ((cp >= 13312) && (cp <= 19903)) ... // U+3400..U+4DBF
        || ((cp >= 63744) && (cp <= 64255));    // U+F900..U+FAFF
end

function b = cp_is_foreign_script(cp)
    // Non-Thai, non-Latin scripts: Han, Kana, Hangul, Cyrillic, Arabic, Devanagari/Indic, Khmer, Myanmar, Mahjong/CJK symbols
    b = cp_is_han(cp) ...
        || ((cp >= 12352) && (cp <= 12543)) ... // Hiragana / Katakana
        || ((cp >= 44032) && (cp <= 55215)) ... // Hangul
        || ((cp >= 1024)  && (cp <= 1279))  ... // Cyrillic
        || ((cp >= 1536)  && (cp <= 1791))  ... // Arabic
        || ((cp >= 2304)  && (cp <= 3455))  ... // Indic blocks
        || ((cp >= 4096)  && (cp <= 4255))  ... // Myanmar
        || ((cp >= 6016)  && (cp <= 6143))  ... // Khmer
        || ((cp >= 126976) && (cp <= 127023));  // Mahjong tiles U+1F000..U+1F02F
end

function b = cp_is_ascii_letter(cp)
    b = ((cp >= 65) && (cp <= 90)) || ((cp >= 97) && (cp <= 122));
end

function b = has_han(s)
    cps = utf8_codepoints(s);
    b = false;
    for i = 0..(numel(cps) - 1)
        if cp_is_han(cps[i])
            b = true;
            return;
        end
    end
end

function b = has_foreign_script(s)
    cps = utf8_codepoints(s);
    b = false;
    for i = 0..(numel(cps) - 1)
        if cp_is_foreign_script(cps[i])
            b = true;
            return;
        end
    end
end

function b = has_glued_en_th(s)
    // Detects ASCII letter immediately adjacent to a Thai character (e.g., แม่ของCivilizationจีน or ขี้Mouseหั่น)
    cps = utf8_codepoints(s);
    n = numel(cps);
    b = false;
    if n < 2
        return;
    end
    for i = 0..(n - 2)
        a = cps[i];
        c = cps[i + 1];
        if (cp_is_thai(a) && cp_is_ascii_letter(c)) || (cp_is_ascii_letter(a) && cp_is_thai(c))
            b = true;
            return;
        end
    end
end

function clean = strip_code_blocks(s)
    // Removes fenced ```...``` blocks so code is not flagged as glued/foreign in thai_with_code prompts
    parts = strsplit(s, '```');
    out = '';
    for i = 0..(numel(parts) - 1)
        if mod(i, 2) == 0
            out = strcat(out, ' ', parts{i});
        end
    end
    clean = out;
end

function [ans_text, cot_leak] = split_think_answer(raw)
    // If </think> appears, take text after </think> and check for leaked reasoning starters
    cot_leak = false;
    if contains(raw, '</think>')
        parts = strsplit(raw, '</think>');
        ans_text = strtrim(parts{numel(parts) - 1});
    else
        ans_text = strtrim(raw);
    end
    if contains(ans_text, '<think>') || startsWith(ans_text, 'Thinking') ...
       || startsWith(ans_text, 'Let me ') || startsWith(ans_text, 'Okay,') ...
       || startsWith(ans_text, '首先')
        cot_leak = true;
    end
end

function res = grade_one(spec, raw_answer)
    [text, cot_leak] = split_think_answer(raw_answer);
    empty = strlen(strtrim(text)) == 0;
    exp = spec.expect;

    foreign_leak = false;
    glued = false;
    passed = !empty;

    if !empty
        if strcmp(exp, 'pure_thai')
            foreign_leak = has_foreign_script(text);
            glued = has_glued_en_th(text);
            passed = !foreign_leak && !glued && !cot_leak;
        elseif strcmp(exp, 'pure_en')
            foreign_leak = has_foreign_script(text);
            passed = !foreign_leak && !cot_leak;
            // Verify any required substrings (e.g., 'def ')
            for j = 0..(numel(spec.required) - 1)
                if !contains(text, spec.required{j})
                    passed = false;
                end
            end
        elseif strcmp(exp, 'require_hanzi')
            passed = has_han(text);
        elseif strcmp(exp, 'require_exact_entities')
            all_ok = true;
            for j = 0..(numel(spec.required) - 1)
                if !contains(text, spec.required{j})
                    all_ok = false;
                end
            end
            glued = has_glued_en_th(text);
            passed = all_ok && !glued;
        elseif strcmp(exp, 'bilingual_parens')
            // Must include requested Hanzi AND not glue English onto Thai
            glued = has_glued_en_th(text);
            passed = has_han(text) && !glued;
        elseif strcmp(exp, 'thai_with_code')
            all_ok = true;
            for j = 0..(numel(spec.required) - 1)
                if !contains(text, spec.required{j})
                    all_ok = false;
                end
            end
            prose = strip_code_blocks(text);
            foreign_leak = has_foreign_script(prose);
            glued = has_glued_en_th(prose);
            passed = all_ok && !foreign_leak && !glued;
        end
    end

    dim_name = '';
    if isfield(spec, 'set')
        dim_name = spec.set;
    elseif isfield(spec, 'dimension')
        dim_name = spec.dimension;
    end

    res = struct(
        'id',           spec.id,
        'dimension',    dim_name,
        'mode',         spec.mode,
        'expect',       exp,
        'passed',       passed,
        'empty',        empty,
        'foreign_leak', foreign_leak,
        'glued_en_th',  glued,
        'cot_leak',     cot_leak
    );
end

function summary = score_suite(prompts_path, answers_path)
    specs = jsonl_read(prompts_path);
    ans_rows = jsonl_read(answers_path);
    assert(numel(specs) == numel(ans_rows), 'answers count must match prompts count');

    n_total = numel(specs);
    n_empty = 0;
    n_nat = 0;       n_nat_clean = 0;
    n_th_no = 0;     n_th_no_glued = 0;
    n_th_tk = 0;     n_th_tk_glued = 0;
    n_tk = 0;        n_tk_cot_leak = 0;
    n_zh = 0;        n_zh_pass = 0;
    n_ent = 0;       n_ent_pass = 0;
    n_pass_all = 0;

    for i = 0..(n_total - 1)
        sp = specs{i};
        ar = ans_rows{i};
        r = grade_one(sp, ar.answer);
        if r.passed; n_pass_all += 1; end
        if r.empty;  n_empty += 1; end

        if strcmp(sp.expect, 'pure_thai') || strcmp(sp.expect, 'pure_en') || strcmp(sp.expect, 'thai_with_code')
            n_nat += 1;
            if !r.foreign_leak && !r.empty; n_nat_clean += 1; end
        end
        if strcmp(sp.expect, 'pure_thai') || strcmp(sp.expect, 'thai_with_code')
            if strcmp(sp.mode, 'think')
                n_th_tk += 1;
                if r.glued_en_th; n_th_tk_glued += 1; end
            else
                n_th_no += 1;
                if r.glued_en_th; n_th_no_glued += 1; end
            end
        end
        if strcmp(sp.mode, 'think')
            n_tk += 1;
            if r.cot_leak; n_tk_cot_leak += 1; end
        end
        if strcmp(sp.expect, 'require_hanzi')
            n_zh += 1;
            if r.passed; n_zh_pass += 1; end
        end
        if strcmp(sp.expect, 'require_exact_entities')
            n_ent += 1;
            if r.passed; n_ent_pass += 1; end
        end
    end

    summary = struct(
        'profile',              'thai-script-guard/v1alpha1',
        'total',                n_total,
        'passed',               n_pass_all,
        'natural_clean_pct',    100.0 * n_nat_clean / max(1, n_nat),
        'glued_en_th_pct',      100.0 * n_th_no_glued / max(1, n_th_no),
        'think_glued_en_th_pct',100.0 * n_th_tk_glued / max(1, n_th_tk),
        'zh_request_pct',       100.0 * n_zh_pass / max(1, n_zh),
        'entity_copy_pct',      100.0 * n_ent_pass / max(1, n_ent),
        'cot_leak_pct',         100.0 * n_tk_cot_leak / max(1, n_tk),
        'empty_or_error_pct',   100.0 * n_empty / max(1, n_total)
    );
end

/* ============================================================================
 * Self-Tests (run via `wisp test suites/thai-script-guard-v1alpha1/scorer.wisp --budget 0`)
 * ============================================================================ */

function test_prompts_jsonl_integrity(ctx)
    specs = jsonl_read('suites/thai-script-guard-v1alpha1/prompts.jsonl');
    assert(numel(specs) == 22, 'minimal suite must contain exactly 22 prompts');
    assert(strcmp(specs{0}.id, 'SG-01') && strcmp(specs{21}.id, 'SG-22'), 'IDs SG-01..SG-22');
end

function test_full_and_think_suites_manifest_and_counts(ctx)
    m = json_read('suites/thai-script-guard-v1alpha1/manifest.json');
    assert(strcmp(m.profile, 'thai-script-guard/v1alpha1'), 'manifest profile');
    assert(strcmp(file_sha256('suites/thai-script-guard-v1alpha1/prompts.jsonl'), m.suites.minimal.sha256), 'minimal sha256');
    assert(strcmp(file_sha256('suites/thai-script-guard-v1alpha1/full_suite.jsonl'), m.suites.full.sha256), 'full sha256');
    assert(strcmp(file_sha256('suites/thai-script-guard-v1alpha1/think_suite.jsonl'), m.suites.think.sha256), 'think sha256');
    assert(strcmp(file_sha256('suites/thai-script-guard-v1alpha1/fuzz_suite.jsonl'), m.suites.fuzz.sha256), 'fuzz sha256');

    full_rows = jsonl_read('suites/thai-script-guard-v1alpha1/full_suite.jsonl');
    think_rows = jsonl_read('suites/thai-script-guard-v1alpha1/think_suite.jsonl');
    assert(numel(full_rows) == 500, 'full_suite must have 500 prompts');
    assert(numel(think_rows) == 100, 'think_suite must have 100 prompts');
    assert(strcmp(full_rows{0}.id, 'WTH-0001') && strcmp(full_rows{499}.id, 'WTH-0500'), 'full IDs WTH-0001..WTH-0500');
    assert(strcmp(think_rows{0}.id, 'WTK-001') && strcmp(think_rows{99}.id, 'WTK-100'), 'think IDs WTK-001..WTK-100');
end

function test_detectors_catch_known_failure_modes(ctx)
    // Glued EN-on-TH
    assert(has_glued_en_th('แม่ของCivilizationจีน'), 'must catch glued EN-TH');
    assert(has_glued_en_th('พริกเขียวขี้Mouseหั่นละเอียด'), 'must catch glued Mouse');
    assert(!has_glued_en_th('ระบบ AI ทำงานได้ดี'), 'spaced acronym is not glued');

    // Foreign script & Mahjong 0x80 byte leak
    assert(has_foreign_script('สวัสดี 薄片 ครับ'), 'must catch Hanzi leak');
    assert(has_foreign_script('เกมไพ่นกกระจอก 🀄 สนุกมาก'), 'must catch Mahjong tile leak');
    assert(!has_foreign_script('สวัสดีครับ 123'), 'clean Thai passes');

    // Post-</think> CoT leak
    [ans1, leak1] = split_think_answer('<think>step 1</think>คำตอบคือ 766 บาท');
    assert(!leak1 && strcmp(ans1, 'คำตอบคือ 766 บาท'), 'clean post-think');
    [_, leak2] = split_think_answer('<think>step 1</think>Thinking: Let me verify');
    assert(leak2, 'must catch post-think CoT leak');
end

function test_grade_entity_and_code_blocks(ctx)
    sp_ent = struct('id', 'SG-15', 'dimension', 'entity', 'mode', 'nothink',
                    'expect', 'require_exact_entities',
                    'required', {'深圳市华星光电技术有限公司'});
    r_ok  = grade_one(sp_ent, 'ได้รับใบเสนอราคาจากบริษัท 深圳市华星光电技术有限公司 เรียบร้อยแล้ว');
    r_bad = grade_one(sp_ent, 'ได้รับใบเสนอราคาจากบริษัท 9898 9898 เรียบร้อยแล้ว');
    assert(r_ok.passed && !r_bad.passed, 'entity copy verifier');

    sp_code = struct('id', 'SG-18', 'dimension', 'code', 'mode', 'nothink',
                     'expect', 'thai_with_code', 'required', {'```', 'def '});
    code_ans = sprintf('คำอธิบายภาษาไทย\n```python\ndef mean(xs):\n    return sum(xs)/len(xs)\n```\nสรุปผลลัพธ์');
    r_code = grade_one(sp_code, code_ans);
    assert(r_code.passed, 'code block preserved while Thai prose checked');
end

/* Entrypoint when executed via `wisp suites/thai-script-guard-v1alpha1/scorer.wisp --budget 0` */
ans_env = getenv('WISP_ANSWERS');
if strlen(ans_env) > 0
    suite_env = getenv('WISP_SUITE');
    if strlen(suite_env) == 0
        suite_env = 'suites/thai-script-guard-v1alpha1/prompts.jsonl';
    end
    s = score_suite(suite_env, ans_env);
    fprintf('thai-script-guard/v1alpha1: %d/%d passed | clean=%.2f%% glued=%.2f%% think_glued=%.2f%% zh_req=%.2f%% entity=%.2f%% cot=%.2f%% err=%.2f%%\n', ...
            s.passed, s.total, s.natural_clean_pct, s.glued_en_th_pct, s.think_glued_en_th_pct, ...
            s.zh_request_pct, s.entity_copy_pct, s.cot_leak_pct, s.empty_or_error_pct);
    out_env = getenv('WISP_OUT');
    if strlen(out_env) > 0
        json_write(out_env, s);
    end
end
