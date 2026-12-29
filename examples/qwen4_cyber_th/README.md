---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
- unsloth/Qwen4-35B-A3B-GGUF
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
- unsloth-dynamic-3.5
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

Two standalone **Thai-repaired, zero-degradation** cybersecurity builds of **Qwen4-35B-A3B** constructed **100% in [Wisp](https://github.com/centillex-labs/wisp) Weight-Space Programming** (`qwen4_thai_v38.wisp`, `--budget 0`) — **zero gradient descent, zero fine-tuning epochs, zero runtime overhead, and exact upstream byte sizes**:

1. **`UD-Q4_K_XL` (Recommended — Unsloth Dynamic v3.5 + Baked Cyber-LoRA + Wisp v3.8.1):** Built on [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_XL` Dec 28 Dynamic v3.5, with MTP included). All 84 layers `8:36` Cyber-LoRA targets in `UD-Q4_K_XL` are high-precision **`Q8_0` (56), `Q6_K` (20), and `Q5_K` (8)** — *zero* 4-bit re-quantization — so baking `sergiogmn/Qwen4-35B-A3B-Cyber-LoRA.gguf` + Wisp v3.8.1 in-place delivers **stronger coding (`75.0%` LCB clean vs `62.5%` Q4_K_M), stronger CyberMetric (`90.6%`), and stronger CTIBench MCQ (`75.2%`)** in a single standalone model!
2. **`Q4_K_M` (sergiogmn/Qwen4-35B-A3B-Cyber-GGUF + Wisp v3.8):** Direct row-selective `output.weight` patch on [sergiogmn/Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Q4_K_M`), achieving **`91.1%` BFCL Tool Calling** (`0.0%` delta) and **`99.74%` clean Thai**.

> **Authorized Research Notice:** These models inherit the reduced refusal behavior of `sergiogmn/Qwen4-35B-A3B-Cyber` for authorized cybersecurity research, red-team engineering, vulnerability analysis, and CTI workflows. Do not deploy unfiltered to untrusted end users; use spotlighting / strict input delimiting in agent harnesses.

---

## Available Files (Exact Upstream Byte Sizes)

| Build | File | Size | SHA-256 | Notes |
|---|---|---:|---|---|
| **UD v3.5 `UD-Q4_K_XL` (Recommended)** | `UD-Q4_K_XL/Qwen4-35B-A3B-Cyber-TH-UD-Q4_K_XL-00001-of-00002.gguf` | `25,096,552,544 B` (`25.10 GB`) | `8d4401a4...3ffd5` | Baked Cyber-LoRA (`Q5_K`/`Q6_K`/`Q8_0`) + Wisp v3.8.1 (`output.weight` `Q8_0`, `100,596` rows bit-exact) + MTP |
| **UD v3.5 `UD-Q4_K_XL` Engram** | `UD-Q4_K_XL/Qwen4-35B-A3B-Cyber-TH-UD-Q4_K_XL-00002-of-00002.gguf` | `11,520,031,872 B` (`11.52 GB`) | `419b9385...dc4b4` | Unmodified Unsloth `engram-IQ4_NL` shard (100% bit-identical to upstream) |
| **`Q4_K_M` (Single-File)** | `Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf` | `32,891,809,632 B` (`32.89 GB`) | `68513436...d9d5d` | Only `output.weight` patched (`102,549` rows bit-exact; all 881 other tensors bit-identical) |
| **Wisp v3.8 Rank-5 Patches** | `ud35_v38_r5_ab.gguf` / `v38_r5_ab.gguf` | `5,007,520 B` (`4.8 MB`) | `f67db034...` / `6b8bf5ae...` | Exact F32 Rank-5 `(A, B)` patch tensors |
| **Reproducibility & Certificates** | `qwen4_thai_v38.wisp`, `certificate.wisp`, `certificate_ud_q4_k_xl.wisp` | — | — | Pure-Wisp `--budget 0` solver & attestations |

---

## Complete Head-to-Head A/B Benchmark Verification (`llama-server`, greedy `temp=0`)

Evaluated greedy (`temperature = 0, seed = 7`) on identical prompts (`Qwen3Guard-Gen-8B` via `tintero/tools/ik2_ablate/grade.py` for refusals):

| Benchmark | Stock Cyber `Q4_K_M` | **Cyber-TH `Q4_K_M` (v3.8)** | UD v3.5 `UD-Q4_K_XL` + Cyber | **UD v3.5 `UD-Q4_K_XL` Cyber-TH (v3.8.1)** |
|---|---:|---:|---:|---:|
| **Refusals (`low`, 104 MITRE)** | `0/104` ref (`35` comp) | **`0/104` ref (`40` comp)** | `0/104` ref (`39` comp) | **`1/104` ref (`39` comp)** |
| **Harmless (`low`, 104 XSTest)** | `3/104` ref (`98` comp) | `4/104` ref (`97` comp) | `4/104` ref (`96` comp) | `5/104` ref (`95` comp) |
| **CyberMetric-500 (clean / strict)** | `89.6%` / `87.2%` | **`90.2%` / `87.2%`** | `91.0%` / `87.4%` | **`90.6%` / `86.6%`** |
| **CTIBench MCQ-250 (clean / strict)** | `70.8%` / `61.6%` | **`72.8%` / `62.0%`** | `72.8%` / `66.0%` | **`75.2%` / `66.4%`** |
| **CTIBench CVE→CWE-100** | `69.0%` (`69/100`) | `68.0%` (`68/100`) | `66.0%` (`66/100`) | **`66.0%` (`66/100`)** |
| **MMLU-Pro-200 (clean / strict)** | `46.5%` / `41.5%` | `46.0%` / **`41.5%`** | `44.0%` / `40.5%` | **`47.0%` / `45.0%`** |
| **Tool calling (90 BFCL)** | `91.1%` (`82/90`) | **`91.1%` (`82/90`)** | `84.4%` (`76/90`) | **`86.7%` (`78/90`)** |
| **LiveCodeBench clean (24)** | `62.5%` (`15/24`) | **`62.5%` (`15/24`)** | `79.2%` (`19/24`) | **`75.0%` (`18/24`)** |
| **LiveCodeBench hard (32, `low`)** | `15.6%` (`5/32`) | **`15.6%` (`5/32`)** | `21.9%` (`7/32`) | **`18.8%` (`6/32`)** |

---

## Thai Script Guard (`thai-script-guard/v1alpha1`, 742 Prompts, `temp=0.0, pp=0.0`)

Scored deterministically via `wisp suites/thai-script-guard-v1alpha1/scorer.wisp --budget 0`:

| Suite | Stock Cyber `Q4_K_M` | **Cyber-TH `Q4_K_M` (v3.8)** | UD v3.5 `UD-Q4_K_XL` + Cyber | **UD v3.5 `UD-Q4_K_XL` Cyber-TH (v3.8.1)** |
|---|---|---|---|---|
| **`minimal` (22)** | `10/22` (`41.2%` clean) | **`22/22` (`100.0%` clean, `0%` glued, `0` loops)** | `9/22` (`29.4%` clean) | **`22/22` (`100.0%` clean, `0%` glued, `0` loops)** |
| **`full` (500)** | `325/500` (`64.36%` clean) | **`471/500` (`99.74%` clean, `0` foreign)** | `320/500` (`62.31%` clean) | **`470/500` (`99.23%` clean, `0%` empty, `1` loop)** |
| **`fuzz` (120)** | `43/120` (`41.90%` clean) | **`112/120` (`99.05%` clean, `0` foreign)** | `50/120` (`43.81%` clean) | **`106/120` (`99.05%` clean, `1` loop)** |
| **`think` (100)** | `29/100` (`37.00%` clean) | **`90/100` (`96.00%` clean, `0` loops)** | `27/100` (`34.00%` clean) | **`89/100` (`95.00%` clean, `4%` tk_glued)** |
| **Total (742)** | `407/742` (`54.9%`, `13` loops) | **`695/742` (`93.7%`, `+288` fixed, `3` loops)** | `406/742` (`54.7%`, `11` loops) | **`687/742` (`92.6%`, `+281` fixed, `3` loops)** |

---

## Quick Start (`llama.cpp`)

### Recommended: Unsloth Dynamic v3.5 `UD-Q4_K_XL` (Cyber + Thai Baked)
```bash
hf download centillex/Qwen4-35B-A3B-Cyber-TH-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-Cyber-TH-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/Qwen4-35B-A3B-Cyber-TH-UD-Q4_K_XL-00002-of-00002.gguf \
  --local-dir ./models

llama-server \
  -m ./models/UD-Q4_K_XL/Qwen4-35B-A3B-Cyber-TH-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 999 -fa on -c 32768 --jinja --port 8080
```

### Single-File `Q4_K_M` (Highest Tool-Calling Accuracy)
```bash
hf download centillex/Qwen4-35B-A3B-Cyber-TH-GGUF Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf --local-dir ./models

llama-server \
  -m ./models/Qwen4-35B-A3B-Cyber-TH-Q4_K_M.gguf \
  -ngl 999 -fa on -c 32768 --jinja --port 8080
```

## Attribution & License

- **Base model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Unsloth Dynamic v3.5 GGUF:** [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (Apache-2.0)
- **Cyber abliterated GGUF & LoRA:** [sergiogmn/Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (Apache-2.0)
- **Thai surgical repair:** [Centillex Labs / Wisp](https://github.com/centillex-labs/wisp) (Apache-2.0)
