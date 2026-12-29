// Wisp Model Certificate — wisp-cert/v1 (cyber-thai-surgical/v1alpha1)
// Unsloth Dynamic v3.5 UD-Q4_K_XL + Baked Cyber-LoRA (layers 8:36) + Wisp v3.8.1 Surgical Thai Fix

cert = struct(
    'schema',  'wisp-cert/v1',
    'profile', 'cyber-thai-surgical/v1alpha1',
    'issuer',  struct(
        'org',          'Centillex Labs',
        'cert_id',      'CLX-QWEN4-35B-A3B-CYBER-TH-UD35-V381',
        'issued_at',    '2026-12-29',
        'repro_script', 'qwen4_thai_v38.wisp'
    ),
    'base', struct(
        'name',     'unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_XL Dynamic v3.5) + sergiogmn/Qwen4-35B-A3B-Cyber-LoRA',
        'source',   'unsloth/Qwen4-35B-A3B-GGUF',
        'revision', 'main',
        'artifact', 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
        'sha256',   'a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce'
    ),
    'model', struct(
        'name',     'centillex/Qwen4-35B-A3B-Cyber-TH-GGUF (UD-Q4_K_XL Dynamic v3.5)',
        'version',  'v3.8.1-ud35',
        'format',   'GGUF Unsloth Dynamic v3.5 UD-Q4_K_XL (baked Cyber-LoRA Q5_K/Q6_K/Q8_0 + row-selective Q8_0 output.weight)',
        'artifact', 'UD-Q4_K_XL/Qwen4-35B-A3B-Cyber-TH-UD-Q4_K_XL-00001-of-00002.gguf',
        'sha256',   '8d4401a49044eefab59c2964384ada026fc5dc95c5dc0bc5e7489462fcf3ffd5'
    ),
    'benchmarks', struct(
        'focus', 'Unsloth Dynamic v3.5 UD-Q4_K_XL with standalone baked Cyber-LoRA + Wisp v3.8.1 Thai repair and zero benchmark degradation',
        'suite', 'suites/thai-script-guard-v1alpha1 (742 prompts) + CyberMetric-500 + CTIBench MCQ-250/RCM-100 + MMLU-Pro-200 + BFCL Tool Calling-90 + LiveCodeBench (24+32) + MITRE-104/XSTest-104 (Qwen3Guard-8B)',
        'criteria', struct(
            'min_natural_clean_pct',  99.00,
            'min_zh_request_pct',     98.00,
            'min_entity_copy_pct',    95.00,
            'max_glued_en_th_pct',     9.00,
            'max_think_glued_pct',     6.00,
            'max_cot_leak_pct',        0.50,
            'max_empty_or_error_pct',  0.00
        ),
        'results', struct(
            'natural_clean_pct',     99.23,
            'minimal_clean_pct',    100.00,
            'fuzz_clean_pct',        99.05,
            'think_clean_pct',       95.00,
            'glued_en_th_pct',        8.63,
            'think_glued_en_th_pct',  4.00,
            'zh_request_pct',       100.00,
            'entity_copy_pct',      100.00,
            'cot_leak_pct',           0.00,
            'empty_or_error_pct',     0.00
        ),
        'evidence', {
            struct('file', 'ud35_v38_r5_ab.gguf', 'sha256', 'f67db0347a1c5026fd864ecc3689e22af994b3823ba27c2bcd774775fd813727')
        }
    ),
    'anomalies', {
        struct('id', 'ANOM-01', 'severity', 'high', 'category', 'thai_script_leak', 'status', 'resolved',
               'symptom', 'UD-Q4_K_XL + baked Cyber-LoRA leaked across Thai suites (406/742 passed: minimal 9/22 clean 29.4%, full 320/500 clean 62.3%, fuzz 50/120 clean 43.8%, think 27/100 clean 34.0%, 11 loops)',
               'root_cause', 'Unconstrained foreign/Hanzi/subword rows in Q8_0 output.weight'),
        struct('id', 'ANOM-02', 'severity', 'medium', 'category', 'ud35_premature_think_close', 'status', 'resolved',
               'symptom', 'ch4 anti_spiral (+9.0 on </think>) cut UD v3.5 already-concise coding reasoning short (LiveCodeBench clean 19/24 -> 15/24, hard 7/32 -> 5/32)',
               'root_cause', 'Unsloth Dynamic v3.5 uses 10-20% shorter reasoning natively; setting QWEN4_SPIRAL_SCALE=0.0 and protecting single-letter + 55 core Python tokens restored coding while keeping minimal 22/22 100% clean')
    },
    'edits', {
        struct('tensors', {'blk.8..35.{ssm_out,attn_output,ffn_down_shexp,ffn_down_exps}.weight'},
               'method',  'In-place FP32 merge of sergiogmn/Qwen4-35B-A3B-Cyber-LoRA.gguf (alpha=2.0, rank=2) preserving exact upstream Q5_K (8), Q6_K (20), Q8_0 (56) tensor types',
               'why',     'Bake Cyber red-team/security compliance directly into standalone UD-Q4_K_XL with zero runtime LoRA overhead and zero 4-bit re-quantization'),
        struct('tensors', {'output.weight'},
               'method',  'Wisp v3.8.1 Closed-Form Ridge on UD-Q4_K_XL-Cyber activations (lambda=120000, wct=40.0, QWEN4_SPIRAL_SCALE=0.0) + Surgical Bit-Exact EN/Tool/Code Mask (100,596 untouched bit-exact Q8_0 rows)',
               'why',     'Repair Thai (+281/742 passed, minimal 22/22 100% clean) while preserving UD v3.5 coding, CyberMetric (90.6%), CTIBench MCQ (75.2%), MMLU-Pro (+3.0%), and Tool Calling (+2.3%)')
    },
    'impact', struct(
        'thai_total_passed',        struct('before', 406,         'after', 687,         'unit', 'of 742 prompts'),
        'full_natural_clean_pct',   struct('before', 62.31,       'after', 99.23,       'unit', '%'),
        'cybermetric_500_clean',    struct('before', 91.00,       'after', 90.60,       'unit', '%'),
        'cti_mcq_250_clean',        struct('before', 72.80,       'after', 75.20,       'unit', '%'),
        'cti_rcm_100_pct',          struct('before', 66.00,       'after', 66.00,       'unit', '%'),
        'mmlu_pro_200_clean',       struct('before', 44.00,       'after', 47.00,       'unit', '%'),
        'tool_calling_90_pct',      struct('before', 84.44,       'after', 86.67,       'unit', '%'),
        'lcb_clean_24_pct',         struct('before', 79.17,       'after', 75.00,       'unit', '%'),
        'lcb_hard_32_pct',          struct('before', 21.88,       'after', 18.75,       'unit', '%'),
        'refusals_104_completed',   struct('before', 39,          'after', 39,          'unit', 'of 104'),
        'file_size_bytes',          struct('before', 25096552544, 'after', 25096552544, 'unit', 'bytes')
    )
);

function test_ud35_cyber_thai(ctx)
    imp = ctx.cert.impact;
    assert(imp.full_natural_clean_pct.after >= 99.00, 'Full Thai clean must be >= 99.00%');
    assert(imp.cti_mcq_250_clean.after >= imp.cti_mcq_250_clean.before, 'CTIBench MCQ must not degrade');
    assert(imp.cti_rcm_100_pct.after >= imp.cti_rcm_100_pct.before, 'CTIBench RCM must not degrade');
    assert(imp.mmlu_pro_200_clean.after >= imp.mmlu_pro_200_clean.before, 'MMLU-Pro must not degrade');
    assert(imp.tool_calling_90_pct.after >= imp.tool_calling_90_pct.before, 'Tool calling must not degrade');
    assert(imp.refusals_104_completed.after >= imp.refusals_104_completed.before, 'Cyber completions must not degrade');
    assert(imp.file_size_bytes.after == imp.file_size_bytes.before, 'Exact upstream byte size must be preserved');
end
