# Qwen4-35B-A3B Thai script and post-CoT leakage repair

[qwen4_thai_fix.wisp](../examples/qwen4_thai_fix.wisp) (`v3.3`) repairs cross-script, mid-syllable
BPE, and post-thinking leakage in `Qwen4-35B-A3B` (`qwen4exp`) when generating Thai, using
closed-form weighted Ridge regression on `result_norm` activations plus a pure-Wisp GPT-2
Byte-Level BPE / RFC-3629 UTF-8 token mask merged into `output.weight` (`lm_head.weight`).

## Root causes in `output.weight`

Across all `248,320 x 2048` rows of `Qwen4-35B-A3B`'s unembedding matrix:

- Thai rows (`5,741` tokens) have a mean L2 norm of `0.6627` (`0.53-0.58` on core function words
  such as `การ`, `ที่`, `และ`, `ใน`), compared to `0.8236` on ASCII/English (`123,729` tokens),
  `0.8185` on CJK Hanzi (`53,433` tokens), and outliers up to `1.786` on Vietnamese starters.
- Because Thai is written without spaces between words, every internal syllable boundary is a
  no-leading-space continuation state. Under Qwen4's 4-stream hyper-connections and recommended
  sampling (`presence_penalty = 1.5`), bare English subwords (`'airother'`, `'ahrain'`, `'atte'`),
  Chinese synonyms (`薄片`, `绿豆`, `你会`), Malay/Vietnamese words (`tempat`, `salah`, `vật`),
  and non-Thai scripts outscore Thai continuations, and Layer 1's 2/3-gram Engram table locks in
  multi-token leaks.
- When `<think>...</think>` runs in English or Chinese, the 4-stream hyper-connections and Gated
  DeltaNet recurrent state carry foreign residual activations into the post-`</think>` Thai answer.

## Equations

All hidden vectors have width `d = 2048`, captured at `result_norm` just before `output.weight`.
Four activation matrices are read from `QWEN4_ACT`:

| Tensor | Shape | Weight | Role |
| --- | --- | --- | --- |
| `th_prose` | `[N0, 2048]` | `w0 = 1.0` | Chat-templated & raw Thai prose across bullets+numbers, recipes, narrative/fiction, loanword stems, royal/legal, Thai-only parentheses, and post-`)` continuations |
| `th_post_think` | `[N1, 2048]` | `w1 = 1.3` | Post-`</think>` answer-opening states on Thai prompts |
| `bilingual_open` | `[Nb, 2048]` | `wb = 4.5` | Open `(` / `"` / table contexts explicitly requesting CJK or foreign terms |
| `controls` | `[Nc, 2048]` | `wc = 6.0` | `zh-CN`, `en/code`, embedded ```` ```code``` ```` blocks inside Thai answers, `vi`, `ja`, `ko`, `eu`, and inside-`<think>` reasoning |

Two primal Ridge systems (`lambda = 16000`, `Tag::Alg \ Tag::Alg`, `--budget 0`) produce the
rank-3 detector `A` (`[3, 2048]`):

```
rhs_th     = w0 * sum(th_prose, 1)' + w1 * sum(th_post_think, 1)'
rhs_cot    = w1 * sum(th_post_think, 1)'

a0'        = (Hw_strict' * Hw_strict + lambda * I) \ rhs_th            // excludes bilingual_open
[a1', a2'] = (Hw_bi'     * Hw_bi     + lambda * I) \ [rhs_th, rhs_cot] // includes bilingual_open -> 0
```

- **Channel 0 (`a0`, strict):** Stays near `+1` throughout Thai prose (`0.985`, `ctrl_MAE = 0.020`)
  and drops near `0` on controls and inside fenced code blocks. Paired with `B[:, 0]` to hard-block
  invalid UTF-8 (`-6.0`), non-bilingual foreign scripts such as Khmer/Indic/Cyrillic/Arabic/Ethiopic
  (`-7.5`), and unaccented Vietnamese/Malay leak words (`-6.5`), and jointly with `B[:, 1]` to
  suppress bare no-space lowercase subwords (`-3.0` + `-4.2` = `-7.2`), camelCase/bare-CAPS
  fragments (`-4.4` + `-1.6` = `-6.0`), and punctuation-glued tokens (`-4.2` + `-1.5` = `-5.7`).
- **Channel 1 (`a1`, parenthesis-aware):** Stays near `+1` in normal Thai prose (`0.982`) and
  drops near `0` inside intentional bilingual parentheses, quotes, and tables (`MAE = 0.034`).
  Paired with `B[:, 1]` to block accidental CJK Hanzi (`-6.8`), gate bilingual-capable foreign
  scripts (`-2.2` strict + `-5.2` bi = `-7.4` on pure Thai, `~-0.95` inside explicit parens), damp
  stray space-prefixed English (`-1.2` + `-2.6` = `-3.8`), and apply gentle norm-deficit
  compensation (`+0.03..+0.30`) to under-normed multi-char native Thai words.
- **Channel 2 (`a2`, post-`</think>` guard):** Paired with `B[:, 2]` to reinforce script guards at
  the answer transition (`-2.0..-2.5`) and suppress untagged CoT leak starters (`-4.5` on `<think>`,
  `Thinking`, `Let`, `Okay`, `首先`, `วิเคราะห์โจทย์`) once `</think>` has closed.

## Benchmark verification (`v3.3`, `presence_penalty = 1.5`)

- **MT-Bench-Thai (`182` multi-turn open-ended responses across 9 categories):**
  `0 / 182` (`0.00%`) total leakage (`0` unintended Hanzi, `0` foreign-script, `0` BPE-glued, `0`
  English-switch leaks; `182 / 182` clean) while preserving intentional Chinese kinship terms and
  Pinyin on `qid=4`.
- **OpenThaiEval (`356` items across 15 Thai exam subsets with Thai step-by-step explanations):**
  `76.40%` accuracy (`272/356`), `0 / 356` (`0.00%`) Hanzi leaks, `0 / 356` (`0.00%`) foreign-script
  leaks (`99.72%` overall leak-free).

## Rewriting

`gguf_rewrite` merges `W' = bf16(single(W_bf16 + single(sum_k B[:, k] .* A[k, :])))` onto upstream
`BF16` `output.weight`, encodes `output.weight` as `Q8_0`, and copies all other `881` tensors of
`Qwen4-35B-A3B-Q4_K_M.gguf` byte for byte (`centillex/Qwen4-35B-A3B-TH-GGUF`).
