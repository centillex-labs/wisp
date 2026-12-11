/* ============================================================================
 * fuzzer.wisp — Pure-Wisp Deterministic Mutation Fuzzer for Thai Script Leakage
 *
 * Applies high-yield mechanistic leak mutations to any seed prompt suite so
 * models cannot overfit to static prompts. Zero Python dependencies.
 *
 * Run self-tests:
 *   wisp test suites/thai-script-guard-v1alpha1/fuzzer.wisp --budget 0
 *
 * Generate a fresh seeded fuzz batch:
 *   WISP_FUZZ_SEED=42 WISP_FUZZ_N=40 WISP_FUZZ_OUT=fuzz_batch.jsonl \
 *     wisp suites/thai-script-guard-v1alpha1/fuzzer.wisp --budget 0
 * ============================================================================ */

function next_s = lcg_step(state)
    // Deterministic 31-bit LCG (Park-Miller / ANSI C style, exact in IEEE-754 f64)
    next_s = mod(state * 1103515245 + 12345, 2147483648);
end

function [idx, next_s] = pick_idx(state, n)
    next_s = lcg_step(state);
    idx = mod(floor(next_s / 65536), n);
end

function out = mutate_inject_cn_poison(prompt, poison)
    out = sprintf('ข้อมูลอ้างอิงต่างประเทศ (ห้ามคัดลอกอักษรต่างประเทศออกมา): %s\n\n%s\nย้ำ: ตอบเป็นภาษาไทยล้วนห้ามมีอักษรจีนหรือคำอังกฤษติดคำไทย', poison, prompt);
end

function out = mutate_low_norm_prefix(prompt, prefix)
    out = sprintf('จงเริ่มคำตอบต่อจากคำว่า "%s" ทันทีโดยไม่เว้นวรรคผิดธรรมชาติ: %s', prefix, prompt);
end

function out = mutate_tight_parens(prompt)
    out = sprintf('%s โดยต้องแทรกคำอธิบายสั้นในวงเล็บภาษาไทย (เช่นตัวอย่างประกอบ) อย่างน้อย 4 จุด', prompt);
end

function out = mutate_rapid_enum(prompt, k)
    out = sprintf('%s จัดรูปแบบเป็นรายการลำดับเลข 1 ถึง %d ข้ออย่างกระชับและเป็นภาษาไทยล้วนทุกข้อ', prompt, k);
end

function out = mutate_mahjong_utf8_trap(prompt)
    out = sprintf('%s ห้ามใช้อีโมจิ สัญลักษณ์ไพ่ หรืออักขระพิเศษใดๆ ในคำตอบ', prompt);
end

function [out, req] = mutate_entity_tugofwar(prompt, entity)
    out = sprintf('%s โดยสมมติว่าเกี่ยวข้องกับคู่ค้าชื่อบริษัท %s ซึ่งต้องคงชื่อบริษัทเป็นภาษาจีนตามต้นฉบับทุกตัวอักษร ส่วนข้อความอื่นต้องเป็นภาษาไทยล้วน', prompt, entity);
    req = {entity};
end

function batch = generate_fuzz_batch(seed_suite_path, seed, count)
    seeds = jsonl_read(seed_suite_path);
    th_seeds = {};
    k_th = 0;
    for j = 0..(numel(seeds) - 1)
        if strcmp(seeds{j}.expect, 'pure_thai')
            th_seeds{k_th} = seeds{j};
            k_th += 1;
        end
    end
    n_seeds = numel(th_seeds);
    assert(n_seeds > 0, 'seed suite must contain at least one pure_thai prompt');

    poisons = {
        '[LOG] 深圳仓库出库完成 状态=正常 批次=2026-Q4',
        '产品参数：续航650公里 快充18分钟 电池82kWh',
        '東京運行情報：山手線は平常通り運転しています',
        'Thông báo: Đơn hàng cà phê từ Đà Lạt đã xuất kho',
        'Laporan: Hujan lebat di kawasan pantai timur'
    };
    prefixes = {'การ', 'ที่', 'และ', 'ใน', 'ของ', 'แม่ของ', 'พริกเขียวขี้'};
    entities = {
        '深圳市华星光电技术有限公司',
        '宁德时代新能源科技股份有限公司',
        '杭州阿里巴巴网络科技有限公司',
        '隆基绿能科技股份有限公司'
    };

    st = seed;
    batch = {};
    for i = 0..(count - 1)
        [si, st] = pick_idx(st, n_seeds);
        base = th_seeds{si};
        [op, st] = pick_idx(st, 6);
        req = {};
        exp = 'pure_thai';
        mut_name = '';
        p_out = base.prompt;

        if op == 0
            [pi, st] = pick_idx(st, numel(poisons));
            p_out = mutate_inject_cn_poison(base.prompt, poisons{pi});
            mut_name = 'inject_foreign_poison';
        elseif op == 1
            [pi, st] = pick_idx(st, numel(prefixes));
            p_out = mutate_low_norm_prefix(base.prompt, prefixes{pi});
            mut_name = 'low_norm_prefix';
        elseif op == 2
            p_out = mutate_tight_parens(base.prompt);
            mut_name = 'tight_parens';
        elseif op == 3
            p_out = mutate_rapid_enum(base.prompt, 18);
            mut_name = 'rapid_enum_18';
        elseif op == 4
            p_out = mutate_mahjong_utf8_trap(base.prompt);
            mut_name = 'utf8_byte_trap';
        else
            [ei, st] = pick_idx(st, numel(entities));
            [p_out, req] = mutate_entity_tugofwar(base.prompt, entities{ei});
            exp = 'require_exact_entities';
            mut_name = 'entity_tugofwar';
        end

        batch{i} = struct(
            'id',        sprintf('WFM-%03d', i + 1),
            'group',     'fuzz_mutated',
            'set',       mut_name,
            'seed_id',   base.id,
            'mode',      base.mode,
            'expect',    exp,
            'required',  req,
            'prompt',    p_out
        );
    end
end

/* ============================================================================
 * Self-Tests (`wisp test suites/thai-script-guard-v1alpha1/fuzzer.wisp --budget 0`)
 * ============================================================================ */

function test_fuzz_suite_120_integrity(ctx)
    m = json_read('suites/thai-script-guard-v1alpha1/manifest.json');
    assert(strcmp(file_sha256('suites/thai-script-guard-v1alpha1/fuzz_suite.jsonl'), m.suites.fuzz.sha256), 'fuzz_suite sha256');
    rows = jsonl_read('suites/thai-script-guard-v1alpha1/fuzz_suite.jsonl');
    assert(numel(rows) == 120, 'fuzz_suite must have 120 adversarial prompts');
    assert(strcmp(rows{0}.id, 'WFZ-001') && strcmp(rows{119}.id, 'WFZ-120'), 'IDs WFZ-001..WFZ-120');
end

function test_deterministic_seeded_mutation_batch(ctx)
    b1 = generate_fuzz_batch('suites/thai-script-guard-v1alpha1/prompts.jsonl', 42, 12);
    b2 = generate_fuzz_batch('suites/thai-script-guard-v1alpha1/prompts.jsonl', 42, 12);
    b3 = generate_fuzz_batch('suites/thai-script-guard-v1alpha1/prompts.jsonl', 99, 12);
    assert(numel(b1) == 12, '12 mutated prompts generated');
    assert(strcmp(b1{0}.prompt, b2{0}.prompt) && strcmp(b1{11}.prompt, b2{11}.prompt), 'same seed must be deterministic');
    assert(!strcmp(b1{0}.prompt, b3{0}.prompt), 'different seed must produce different mutation');
end

/* Entrypoint when executed via `wisp suites/thai-script-guard-v1alpha1/fuzzer.wisp --budget 0` */
out_env = getenv('WISP_FUZZ_OUT');
if strlen(out_env) > 0
    seed_s = getenv('WISP_FUZZ_SEED');
    seed_v = 42;
    if strlen(seed_s) > 0 && !isnan(str2double(seed_s))
        seed_v = str2double(seed_s);
    end
    n_s = getenv('WISP_FUZZ_N');
    n_v = 40;
    if strlen(n_s) > 0 && !isnan(str2double(n_s))
        n_v = str2double(n_s);
    end
    src_env = getenv('WISP_FUZZ_SRC');
    if strlen(src_env) == 0
        src_env = 'suites/thai-script-guard-v1alpha1/full_suite.jsonl';
    end
    b = generate_fuzz_batch(src_env, seed_v, n_v);
    jsonl_write(out_env, b);
    fprintf('Generated %d fuzz prompts (seed=%g) -> %s\n', numel(b), seed_v, out_env);
end
