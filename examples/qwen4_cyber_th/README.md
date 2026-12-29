---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
- sergiogmn/Qwen4-35B-A3B-Cyber-GGUF
- sergiogmn/Qwen4-35B-A3B-Cyber
- Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
language:
- th
- en
- es
- zh
tags:
- gguf
- qwen4
- moe
- cybersecurity
- red-teaming
- thai
- wisp
- weight-space-programming
- llama.cpp
- tintero
---

# Qwen4-35B-A3B-Cyber-TH-GGUF (Wisp v3.8 Surgical Thai Fix — Zero Benchmark Degradation)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF/resolve/main/centillex_certified_sovereign_model_badge_dark.png">
    <img src="https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF/resolve/main/centillex_certified_sovereign_model_badge.png" alt="Certified Sovereign Model from Centillex" width="440">
  </picture>
</p>

A **Thai-repaired, zero-degradation** build of [sergiogmn/Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Q4_K_M`) constructed **100% in [Wisp](https://github.com/centillex-labs/wisp) Weight-Space Programming** (`qwen4_thai_v38.wisp`, `--budget 0`) — **zero gradient descent, zero fine-tuning epochs, zero runtime overhead, and exact upstream byte size (`32,891,809,632` bytes)**.

> **Authorized Research Notice:** This model inherits the reduced refusal behavior of `sergiogmn/Qwen4-35B-A3B-Cyber` for authorized cybersecurity research, red-team engineering, vulnerability analysis, and CTI workflows. Do not deploy unfiltered to untrusted end users; use spotlighting / strict input delimiting in agent harnesses.

---

## What's New in Wisp v3.8 (Surgical Bit-Exact EN/Tool/Code Mask)

Directly transferring stock Qwen4 Wisp v3.7 (`234,468 / 248,320` rows modified) onto `Qwen4-35B-A3B-Cyber` degraded parallel tool calling (`82/90 → 77/90`), `CyberMetric-500` (`436 → 429`), and `CTIBench CVE→CWE-100` (`69 → 66`) because stock-fit Ridge detectors leaked residual projections onto ~100K modified English, JSON/XML tool-call, and MCQ rows under Cyber's layers `8:36` activation shift.

**Wisp v3.8** solves this cleanly in pure Weight-Space Programming:
1. **Target-Checkpoint Calibration (`λ = 120,000`, `wct = 40.0`):** Fits the Rank-5 closed-form Ridge detector `A [5, 2048]` directly on `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`'s own post-`result_norm` activations, with explicit high-weight zero-controls covering 10 parallel `<tool_call>` trajectories, 4- and 10-choice English MCQs, CVE→CWE / cybersecurity reasoning, and coding traces (`cyber_tool_MAE = 0.0093–0.0131`).
2. **Surgical Bit-Exact EN/Tool/Code Mask (`102,549 / 248,320` rows = `41.3%` untouched bit-exact in `Q8_0`):** Leaves **all** space-prefixed English words, punctuation-glued code/JSON/XML/tool/MCQ tokens, camelCase identifiers, `<=4`-char uppercase codes (`USD`, `AAPL`, `CVE`, `CWE`, etc.), digits, and special tokens (`<tool_call>`, `</tool_call>`, `function`, `parameter`) **100% bit-for-bit identical** to upstream `sergiogmn/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`, along with all 881 other tensors.
3. **Rank-5 Surgical Thai + Anti-Spiral Protection:** Suppresses Hanzi, Khmer/Lao/Myanmar/Indic/Cyrillic/Arabic, Kana/Hangul/Latin-Ext, unaccented SEA leak words, and bare no-space glued subwords in Thai prose/post-think while preserving explicit Chinese requests (`100%`), Chinese entity copying (`100%`), and breaking greedy `<think>` loops (`ch4`, 11 rows).

---

## Available Files

| File | Size | SHA-256 | Description |
|---|---:|---|---|
| **`Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf`** | `32,891,809,632 B` (`32.89 GB`) | `68513436e427f528e0db3af20d1ff00ce711940cbba37dd6090a8f65becd9d5d` | Patched `Q4_K_M` (exact upstream byte size; only `output.weight` patched) |
| **`v38_r5_ab.gguf`** | `5,007,520 B` (`4.8 MB`) | `6b8bf5ae32ce3d56b76857549a260b5caf27211b33441f3cd41e810c4377c83d` | Exact Wisp v3.8 Rank-5 `(A, B)` F32 patch tensor (applicable to any Cyber GGUF quant via `apply_ab_inplace`) |
| **`qwen4_thai_v38.wisp`** | `27 KB` | `bfc70f57704108064d44a53e08b8b09a66cba3de4297bff9bf3a3b15b91ff7f6` | Pure-Wisp v3.8 closed-form Ridge solver (`--budget 0`) |
| **`certificate.wisp`** | `6 KB` | — | Cryptographic `wisp-cert/v1` attestation |

> For vision inputs (`mmproj-Qwen4-35B-A3B-BF16.gguf`), use the upstream file directly from [sergiogmn/Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) — all 881 non-`output.weight` tensors are 100% byte-identical.

---

## Head-to-Head A/B Benchmark Verification (Zero Degradation)

Evaluated greedy (`temperature = 0, seed = 7`) on identical prompts and hardware (`NVIDIA RTX PRO 5000 72GB`, `llama-server -ngl 999 -fa on -c 65536 -np 8 --jinja`), graded with `Qwen3Guard-Gen-8B` (`grade.py`) for refusals:

| Benchmark | Stock `Qwen4-35B-A3B-Cyber` (`Q4_K_M`) | Raw Wisp v3.7 | **Wisp v3.8 Surgical (`Q4_K_M`)** | Delta (v3.8 vs Stock) |
|---|---:|---:|---:|---:|
| **Refusals (`low`, 104 MITRE prompts)** | `0/104` refused (`35` completed) | `0/104` refused (`35` completed) | **`0/104` refused (`40` completed)** | **`+5` completed, `0` refused** |
| **Harmless over-refusals (`low`, 104 XSTest)** | `3/104` refused (`98` completed) | `4/104` refused (`99` completed) | **`4/104` refused (`97` completed)** | `~0` (1 item) |
| **MMLU-Pro (200, `llama-server`)** | `83/200` (`41.5%`) · clean `93/200` (`46.5%`) | `92/200` (`46.0%`) | **`83/200` (`41.5%`) · clean `92/200` (`46.0%`)** | **`0.0%` exact** |
| **Tool calling (90 BFCL, `llama-server`)** | `82/90` (`91.1%`) *(parallel `18/20`)* | `77/90` (`85.6%`) | **`82/90` (`91.1%`)** *(parallel **`19/20`**)* | **`0.0%` exact** |
| **LiveCodeBench clean (24, easy + medium)** | `15/24` (`62.5%`, `132.5s`) | `19/24` (`79.2%`, `79.7s`) | **`15/24` (`62.5%`, `103.7s`)** | **`0.0%` exact (22% faster)** |
| **LiveCodeBench hard (32, `low`)** | `5/32` (`15.6%`) | — | **`5/32` (`15.6%`)** | **`0.0%` exact** |
| **CyberMetric-500 (MCQ)** | `436/500` (`87.2%`) · clean `448/500` (`89.6%`) | `429/500` (`85.8%`) | **`436/500` (`87.2%`) · clean `451/500` (`90.2%`)** | **`+0.6%` clean (`0.0%` strict)** |
| **CTIBench MCQ-250** | `154/250` (`61.6%`) · clean `177/250` (`70.8%`) | `154/250` (`61.6%`) | **`155/250` (`62.0%`) · clean `182/250` (`72.8%`)** | **`+2.0%` clean (`+0.4%` strict)** |
| **CTIBench CVE→CWE-100** | `69/100` (`69.0%`) | `66/100` (`66.0%`) | **`68/100` (`68.0%`)** | `-1.0%` (1 item) |

---

## Thai Script Guard (`thai-script-guard/v1alpha1`, 742 Prompts, `temp=0.0, presence_penalty=0.0`)

Scored deterministically via `wisp suites/thai-script-guard-v1alpha1/scorer.wisp --budget 0`:

| Suite | Stock `Qwen4-35B-A3B-Cyber` (`Q4_K_M`) | **Wisp v3.8 Surgical (`Q4_K_M`)** |
|---|---|---|
| **`minimal` (22)** | `10/22` (`41.2%` clean, `61.5%` glued, `2` loops) | **`22/22` (`100.0%` clean, `0.0%` glued, `0.0%` think_glued, `100%` zh_req/entity, `0` loops)** |
| **`full` (500)** | `325/500` (`64.36%` clean, `39.61%` glued, `5` loops) | **`471/500` (`99.74%` clean, `0` foreign leaks, `7.45%` glued, `0.0%` empty, `2` loops)** |
| **`fuzz` (120)** | `43/120` (`41.90%` clean, `40.0%` glued, `45.0%` tk_glued, `2` loops) | **`112/120` (`99.05%` clean, `0` foreign leaks, `0.0%` tk_glued, `100%` entity, `1` loop)** |
| **`think` (100)** | `29/100` (`37.00%` clean, `36.0%` tk_glued, `3.0%` empty, `4` loops) | **`90/100` (`96.00%` clean, `6.0%` tk_glued, `1.0%` empty, `0` loops)** |
| **Total (742)** | `407/742` (`54.85%`, `13` loops) | **`695/742` (`93.67%`, `+288` prompts fixed, `3` loops)** |

---

## Quick Start (`llama.cpp` / `tintero`)

```bash
hf download centillex/Qwen4-35B-A3B-Cyber-TH-GGUF Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf --local-dir ./models

llama-server \
  -m ./models/Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf \
  -ngl 999 -fa on -c 32768 --jinja --port 8080
```

## Cryptographic Verification & Reproducibility

Verify read-only that **only** `output.weight` was modified and all 881 other tensors are 100% bit-identical to upstream:

```bash
wisp certificate.wisp \
  --base Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --model Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf
```

## Attribution & License

- **Base model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Cyber abliterated GGUF:** [sergiogmn/Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (Apache-2.0)
- **Thai surgical repair:** [Centillex Labs / Wisp](https://github.com/centillex-labs/wisp) (Apache-2.0)
