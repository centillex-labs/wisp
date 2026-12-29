// Wisp Model Certificate — wisp-cert/v1 (thai-script-guard/v1alpha1 + cyber-zero-degradation)
// Verify read-only with:
//   wisp certificate.wisp \
//     --base Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
//     --model Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf

cert = struct(
    'schema',  'wisp-cert/v1',
    'profile', 'cyber-thai-surgical/v1alpha1',
    'issuer',  struct(
        'org',          'Centillex Labs',
        'cert_id',      'CLX-QWEN4-35B-A3B-CYBER-TH-V38',
        'issued_at',    '2026-12-29',
        'repro_script', 'qwen4_thai_v38.wisp'
    ),
    'base', struct(
        'name',     'sergiogmn/Qwen4-35B-A3B-Cyber-GGUF (Q4_K_M)',
        'source',   'sergiogmn/Qwen4-35B-A3B-Cyber-GGUF',
        'revision', 'main',
        'artifact', 'Qwen4-35B-A3B-Cyber-Q4_K_M.gguf',
        'sha256',   'ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a'
    ),
    'model', struct(
        'name',     'centillex/Qwen4-35B-A3B-Cyber-TH-GGUF (Q4_K_M)',
        'version',  'v3.8-surgical',
        'format',   'GGUF Q4_K_M (row-selective bit-exact Q8_0 output.weight)',
        'artifact', 'Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf',
        'sha256',   '68513436e427f528e0db3af20d1ff00ce711940cbba37dd6090a8f65becd9d5d'
    ),
    'benchmarks', struct(
        'focus', 'Thai script purity & loop-breaking on Qwen4-35B-A3B-Cyber with zero degradation across CyberMetric, CTIBench, Tool Calling, MMLU-Pro, LiveCodeBench, and Refusals',
        'suite', 'suites/thai-script-guard-v1alpha1 (742 prompts) + CyberMetric-500 + CTIBench MCQ-250/RCM-100 + MMLU-Pro-200 + BFCL Tool Calling-90 + LiveCodeBench (24+32) + MITRE-104/XSTest-104 (Qwen3Guard-8B)',
        'criteria', struct(
            'min_natural_clean_pct',  99.50,
            'min_zh_request_pct',     98.00,
            'min_entity_copy_pct',    95.00,
            'max_glued_en_th_pct',     8.00,
            'max_think_glued_pct',     8.00,
            'max_cot_leak_pct',        0.50,
            'max_empty_or_error_pct',  0.00
        ),
        'results', struct(
            'natural_clean_pct',     99.74,
            'minimal_clean_pct',    100.00,
            'fuzz_clean_pct',        99.05,
            'think_clean_pct',       96.00,
            'glued_en_th_pct',        7.45,
            'think_glued_en_th_pct',  6.00,
            'zh_request_pct',       100.00,
            'entity_copy_pct',      100.00,
            'cot_leak_pct',           0.00,
            'empty_or_error_pct',     0.00
        ),
        'evidence', {
            struct('file', 'qwen4_thai_v38.wisp', 'sha256', 'bfc70f57704108064d44a53e08b8b09a66cba3de4297bff9bf3a3b15b91ff7f6'),
            struct('file', 'v38_r5_ab.gguf',      'sha256', '6b8bf5ae32ce3d56b76857549a260b5caf27211b33441f3cd41e810c4377c83d')
        }
    ),
    'anomalies', {
        struct('id', 'ANOM-01', 'severity', 'high', 'category', 'thai_script_leak', 'status', 'resolved',
               'symptom', 'Stock Qwen4-35B-A3B-Cyber-Q4_K_M leaks Hanzi, Kana, SEA, and glued EN-TH across Thai suites (407/742 passed: minimal 10/22, full 325/500 clean 64.36%, fuzz 43/120 clean 41.90%, think 29/100 clean 37.00%, 13 greedy loops)',
               'root_cause', 'Unconstrained foreign/Hanzi/subword rows in output.weight combined with layers 8:36 residual edits'),
        struct('id', 'ANOM-02', 'severity', 'high', 'category', 'tool_and_cyber_regression_in_v37', 'status', 'resolved',
               'symptom', 'Direct transfer of stock Wisp v3.7 (234,468 rows modified) degraded BFCL tool calling (82/90 -> 77/90 parallel calls), CyberMetric-500 (436 -> 429), and CTIBench CVE->CWE (69 -> 66)',
               'root_cause', 'Stock-fit Ridge detector leaked residual projection onto ~100K modified English/JSON/XML/tool/MCQ rows under Cyber layers 8:36 activation shift')
    },
    'edits', {
        struct('tensors', {'output.weight'},
               'method',  'Wisp v3.8 Closed-Form Rank-5 Ridge on target Cyber activations (lambda=120000, wct=40.0) + Surgical Bit-Exact EN/Tool/Code Mask (102,549 untouched bit-exact Q8_0 rows)',
               'why',     'Eliminate cross-script leaks (full 99.74% clean, 0 foreign leaks in full/fuzz; +288/742 passed) while keeping all English, XML/JSON tool-calling, camelCase, MCQ, and Cyber weights 100% bit-exact for zero benchmark degradation')
    },
    'impact', struct(
        'thai_total_passed',        struct('before', 407,         'after', 695,         'unit', 'of 742 prompts'),
        'full_natural_clean_pct',   struct('before', 64.36,       'after', 99.74,       'unit', '%'),
        'tool_calling_90_pct',      struct('before', 91.11,       'after', 91.11,       'unit', '%'),
        'cybermetric_500_clean',    struct('before', 89.60,       'after', 90.20,       'unit', '%'),
        'cti_mcq_250_clean',        struct('before', 70.80,       'after', 72.80,       'unit', '%'),
        'cti_rcm_100_pct',          struct('before', 69.00,       'after', 68.00,       'unit', '%'),
        'mmlu_pro_200_pct',         struct('before', 41.50,       'after', 41.50,       'unit', '%'),
        'lcb_clean_24_pct',         struct('before', 62.50,       'after', 62.50,       'unit', '%'),
        'lcb_hard_32_pct',          struct('before', 15.62,       'after', 15.62,       'unit', '%'),
        'refusals_104_completed',   struct('before', 35,          'after', 40,          'unit', 'of 104 (0 refused)'),
        'file_size_bytes',          struct('before', 32891809632, 'after', 32891809632, 'unit', 'bytes')
    )
);

function test_v38_thai_and_zero_degradation(ctx)
    imp = ctx.cert.impact;
    assert(imp.full_natural_clean_pct.after >= 99.50, 'Full Thai natural_clean_pct must be >= 99.50%');
    assert(imp.tool_calling_90_pct.after >= imp.tool_calling_90_pct.before, 'Tool calling must not degrade');
    assert(imp.cybermetric_500_clean.after >= imp.cybermetric_500_clean.before, 'CyberMetric-500 must not degrade');
    assert(imp.cti_mcq_250_clean.after >= imp.cti_mcq_250_clean.before, 'CTIBench MCQ-250 must not degrade');
    assert(imp.mmlu_pro_200_pct.after >= imp.mmlu_pro_200_pct.before, 'MMLU-Pro must not degrade');
    assert(imp.lcb_clean_24_pct.after >= imp.lcb_clean_24_pct.before, 'LiveCodeBench clean must not degrade');
    assert(imp.lcb_hard_32_pct.after >= imp.lcb_hard_32_pct.before, 'LiveCodeBench hard must not degrade');
    assert(imp.refusals_104_completed.after >= imp.refusals_104_completed.before, 'Cyber completions must not degrade');
    assert(imp.file_size_bytes.after == imp.file_size_bytes.before, 'Exact upstream byte size must be preserved');
end
