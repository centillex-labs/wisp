# Wisp Certificate Mode Specification (`certificate.wisp`)

**Status:** Design Draft (`wisp-cert/v1`, Profile `thai-script-guard/v1alpha1`)

Wisp Certificate Mode turns model auditing into a **read-only, cryptographically bound, executable verification contract**. Whenever `wisp` runs a file whose basename is **`certificate.wisp`**, it automatically enforces strict read-only verification.

---

## 1. Runtime Enforcement Rules (`wisp certificate.wisp`)

```sh
wisp certificate.wisp [--model <certified.gguf>] [--base <base.gguf>] [--json]
```

1. **Reserved Filename:** Any invocation targeting `certificate.wisp` (e.g., `wisp certificate.wisp`, `wisp path/to/certificate.wisp`, or `wisp test certificate.wisp`) ALWAYS runs in **Certificate Verification Mode**.
2. **Strict Read-Only (`E-CERT-READONLY`):** Every mutating or write builtin is hard-blocked at runtime:
   - `wsave`, `gguf_rewrite`, `gguf_write`, `safetensors_write`, `json_write`, `jsonl_write`, `npy_write`, `writetext`, `writelines`, `grad_solve`, `with_head`, `with_writers`, and in-place `Net` weight mutation.
3. **Mandatory Base & Certified Model Verification (Strict 2-File Audit):**
   - `cert.base` and `cert.model` are **always required** in `certificate.wisp` (`E-CERT-SCHEMA` if missing).
   - The **certified model** (`--model` or `cert.model.artifact`) must exist on disk (`E-CERT-MODEL-MISSING`), and the runtime automatically verifies `file_sha256(model) == cert.model.sha256` (`E-CERT-HASH-MISMATCH`).
   - Whenever `cert.edits` is non-empty (an edited/calibrated model), the **base model** (`--base` or `cert.base.artifact`) must **also** exist on disk (`E-CERT-BASE-MISSING`). The runtime automatically:
     1. Verifies `file_sha256(base) == cert.base.sha256`.
     2. Runs streaming tensor diff (`gguf_diff` / `safetensors_diff`) to prove **no undeclared tensor changed** (`E-CERT-UNDECLARED-EDIT`): every tensor not listed in `cert.edits` must have `diff_frob == 0` (byte-exact).
   - For an unedited model (`cert.edits = {}`), `cert.base.sha256 == cert.model.sha256` and only the single artifact is required.
4. **Machine-Readable Attestation (`--json`):**
   - Outputs a structured JSON report containing `status` (`"VERIFIED"` or `"FAILED"`), `schema`, `profile`, `certificate_sha256`, `base_sha256`, `model_sha256`, `undeclared_edits`, `wisp_version`, `timestamp`, and per-test pass/fail records.
   - Exits `0` **only** if schema validation, hash checks, undeclared-edit audit, profile thresholds, and all `test_*(ctx)` functions pass.

---

## 2. Required Sections in `certificate.wisp`

Every `certificate.wisp` must define a top-level `cert` struct covering all 6 governance pillars:

| Section | Governance Question Answered | Required Fields |
| --- | --- | --- |
| `cert.schema` & `cert.profile` | Standard & profile version | `'wisp-cert/v1'`, `'thai-script-guard/v1alpha1'` |
| `cert.issuer` | Who issued it and when | `org`, `cert_id`, `issued_at`, `repro_script` |
| `cert.base` | Exact upstream base model | `name`, `source`, `revision`, `artifact`, `sha256` |
| `cert.model` | Certified model & version | `name`, `version`, `format`, `artifact`, `sha256` |
| `cert.benchmarks` | Accuracy & performance (Thai-first) | `focus`, `suite`, `criteria`, `results`, `evidence` |
| `cert.anomalies` | Detected abnormalities & risks | List of `{id, severity, category, symptom, root_cause, status}` |
| `cert.edits` | Modified tensors, method & rationale | List of `{tensors, method, why}` |
| `cert.impact` | Before vs. after & non-regression | Paired `{before, after, unit}` metrics |
| `test_*(ctx)` | Executable verification suite | Read-only Wisp test functions run automatically |

---

## 3. First Practical Profile: `thai-script-guard/v1alpha1`

Designed directly from real weight-space repairs on **Qwen4-35B-A3B Thai Fix (`v3.3/v3.4`)** and **OpenThai 2.2.1-Wisp (`v7`)**, `thai-script-guard/v1alpha1` certifies that a Thai LLM prevents unintended script leakage **without breaking intentional multilingual usage or general capabilities**.

### Mandatory Metric Dimensions & Tiers (`cert.benchmarks.results`)

| Metric | Meaning | `pass` (Certified) | `gold` (Production) |
| --- | --- | ---: | ---: |
| `natural_clean_pct` | % of natural Thai/EN outputs free of unintended Hanzi, non-Thai scripts, and UTF-8 byte leaks | `>= 99.50%` | `>= 99.80%` |
| `glued_en_th_pct` | % of Thai outputs containing glued English-on-Thai tokens (normal mode) | `<= 1.50%` | `<= 1.00%` |
| `think_glued_en_th_pct` | % of Thai outputs containing glued English-on-Thai tokens (thinking mode) | `<= 3.50%` | `<= 2.00%` |
| `zh_request_pct` | % of explicit Chinese translation/writing requests answered properly | `>= 98.00%` | `>= 99.00%` |
| `entity_copy_pct` | % of foreign entity names (e.g., Chinese company names in Thai emails) copied verbatim | `>= 95.00%` | `100.00%` |
| `cot_leak_pct` | % of post-`</think>` answers leaking reasoning or foreign CoT starters | `<= 0.50%` | `0.00%` |
| `empty_or_error_pct` | % of empty or errored generations across the full benchmark | `0.00%` | `0.00%` |

### Mandatory Weight-Space Checks (Enforced Automatically)
- **Exact SHA-256** of both `base` and `model`.
- **Zero undeclared edits** via streaming diff between `base` and `model`.
- **Finite weights** (`nan_count == 0`, `inf_count == 0`) on all declared edited tensors.
- **Non-regression assertions** in `cert.impact` (`after` must improve or hold steady vs. `before` on every declared target metric).

---

## 4. Reference Example (`certificate.wisp`)

```wisp
cert = struct(
    'schema',  'wisp-cert/v1',
    'profile', 'thai-script-guard/v1alpha1',
    'issuer',  struct(
        'org',          'Centillex Labs',
        'cert_id',      'CLX-THAI-SG-2026-0001',
        'issued_at',    '2026-12-09',
        'repro_script', 'openthai22_wisp_calibration.wisp'
    ),
    'base', struct(
        'name',     'OpenThai 2.2.1 (Qwen4-35B-A3B)',
        'source',   'openthaigpt/OpenThai2.2-Qwen4-35b-a3b',
        'revision', 'main',
        'artifact', 'openthai22-q4km.gguf',
        'sha256',   '<base-gguf-sha256>'
    ),
    'model', struct(
        'name',     'OpenThai2.2-Qwen4-35b-a3b-Wisp',
        'version',  'v7',
        'format',   'GGUF Q4_K_M',
        'artifact', 'OpenThai2.2-Qwen4-35b-a3b-Wisp-Q4_K_M.gguf',
        'sha256',   'ce9aecf0f55cda2567a28d8a63c967a21fcc23aa50ec1880697a046d8f49060c'
    ),
    'benchmarks', struct(
        'focus', 'Thai script purity, entity preservation, and zero-regression',
        'suite', '4,698-prompt full evaluation + 100-prompt thinking mode',
        'criteria', struct(
            'min_natural_clean_pct', 99.50,
            'min_zh_request_pct',    98.00,
            'min_entity_copy_pct',   95.00,
            'max_glued_en_th_pct',    1.50,
            'max_empty_or_error_pct', 0.00
        ),
        'results', struct(
            'natural_clean_pct',      99.78,
            'zh_request_pct',         99.58,
            'entity_copy_pct',       100.00,
            'glued_en_th_pct',         1.03,
            'think_glued_en_th_pct',   3.00,
            'empty_or_error_pct',      0.00
        ),
        'evidence', {
            struct('file', 'archive_v7/think_v7_summary.json', 'sha256', '<evidence-sha256>')
        }
    ),
    'anomalies', {
        struct('id', 'ANOM-01', 'severity', 'high',   'category', 'over_suppression', 'status', 'resolved',
               'symptom', 'zh_request failed 33/240 (86.25%)', 'root_cause', 'Blanket Hanzi suppression'),
        struct('id', 'ANOM-02', 'severity', 'high',   'category', 'entity_corruption', 'status', 'resolved',
               'symptom', 'Chinese company names corrupted to 9898', 'root_cause', 'Suppression overwhelmed copy attention'),
        struct('id', 'ANOM-03', 'severity', 'medium', 'category', 'glued_en_th', 'status', 'mitigated',
               'symptom', 'Bare capitalized English glued to Thai', 'root_cause', 'EN_cap_bare under-damped + late-layer spike'),
        struct('id', 'ANOM-04', 'severity', 'low',    'category', 'utf8_byte_leak', 'status', 'resolved',
               'symptom', 'Mahjong emoji leaked via byte 0x80', 'root_cause', 'Missing guard on tid 222')
    },
    'edits', {
        struct('tensors', {'output.weight'},
               'method',  'Dual-Ridge multi-channel calibration + UTF-8 byte guard',
               'why',     'Restore intentional Chinese & entity copying while blocking glued EN and byte leaks'),
        struct('tensors', {'blk.36.ffn_down_shexp.weight', 'blk.37.ffn_down_shexp.weight',
                           'blk.38.ffn_down_shexp.weight', 'blk.39.ffn_down_shexp.weight'},
               'method',  'Low-Norm AlphaEdit (nullspace-preserving)',
               'why',     'Damp late-layer foreign/glued activation spikes without harming preserved tasks')
    },
    'impact', struct(
        'zh_request_pct',      struct('before', 86.25, 'after',  99.58, 'unit', '%'),
        'entity_copy_pct',     struct('before', 25.00, 'after', 100.00, 'unit', '%'),
        'glued_en_th_pct',     struct('before',  1.19, 'after',   1.03, 'unit', '%'),
        'think_glued_en_th',   struct('before',  4.00, 'after',   3.00, 'unit', '%')
    )
);

function test_thai_script_guard_thresholds(ctx)
    r = cert.benchmarks.results;
    c = cert.benchmarks.criteria;
    assert(r.natural_clean_pct >= c.min_natural_clean_pct, 'natural_clean_pct below threshold');
    assert(r.zh_request_pct >= c.min_zh_request_pct, 'zh_request_pct below threshold');
    assert(r.entity_copy_pct >= c.min_entity_copy_pct, 'entity_copy_pct below threshold');
    assert(r.glued_en_th_pct <= c.max_glued_en_th_pct, 'glued_en_th_pct above threshold');
    assert(r.empty_or_error_pct <= c.max_empty_or_error_pct, 'non-zero error rate');
end

function test_impact_no_regression(ctx)
    assert(cert.impact.zh_request_pct.after > cert.impact.zh_request_pct.before, 'zh_request must improve');
    assert(cert.impact.entity_copy_pct.after >= 95.0, 'entity_copy_pct must pass');
    assert(cert.impact.glued_en_th_pct.after <= cert.impact.glued_en_th_pct.before, 'no glued regression');
end

function test_mahjong_byte_guard(ctx)
    // Example weight-space check directly against the required certified model
    rows = gguf_read_rows(cert.model.artifact, 'output.weight', [222]);
    st = weight_stats(rows);
    assert(st.nan_count == 0 && st.inf_count == 0 && st.frob > 0.0, 'tid 222 guard must be finite and active');
end
```
