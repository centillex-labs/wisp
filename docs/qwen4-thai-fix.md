# Qwen4-35B-A3B Thai script and post-CoT leakage repair

[qwen4_thai_fix.wisp](../examples/qwen4_thai_fix.wisp) repairs cross-script and post-thinking
leakage in `Qwen4-35B-A3B` (`qwen4exp`) when generating Thai, using closed-form weighted Ridge
regression on `result_norm` activations plus a pure-Wisp GPT-2 Byte-Level BPE / RFC-3629 UTF-8
token mask merged into `output.weight` (`lm_head.weight`).

## Root causes in `output.weight`

Across all `248,320 x 2048` rows of `Qwen4-35B-A3B`'s unembedding matrix:

- Thai rows (`5,741` tokens) have a mean L2 norm of `0.6627` (`0.53-0.58` on core function words
  such as `การ`, `ที่`, `และ`, `ใน`), compared to `0.8236` on ASCII/English (`123,729` tokens),
  `0.8185` on CJK Hanzi (`53,433` tokens), and outliers up to `1.786` on Vietnamese starters.
- Shared cross-lingual concept vectors place Chinese, Vietnamese, and English synonyms `2.6-3.8`
  logits behind Thai; under recommended sampling (`presence_penalty = 1.5`), foreign tokens win
  and Layer 1's 2/3-gram Engram table (`per_layer_token_embd.weight`) locks in multi-token leaks.
- When `<think>...</think>` runs in English or Chinese, the 4-stream hyper-connections and Gated
  DeltaNet recurrent state carry foreign residual activations into the post-`</think>` Thai answer.

## Equations

All hidden vectors have width `d = 2048`, captured at `result_norm` just before `output.weight`.
Four activation matrices are read from `QWEN4_ACT`:

| Tensor | Shape | Weight | Role |
| --- | --- | --- | --- |
| `th_prose` | `[N0, 2048]` | `w0 = 1.0` | Natural Thai prose, post-`)` Thai continuations, and non-Chinese parentheses (`(AI)`, `(GDP)`) |
| `th_post_think` | `[N1, 2048]` | `w1 = 1.3` | Post-`</think>` answer-opening states on Thai prompts |
| `bilingual_open` | `[Nb, 2048]` | `wb = 4.0` | Open `(` / `"` contexts where Chinese glosses are intentionally requested |
| `controls` | `[Nc, 2048]` | `wc = 6.0` | `zh-CN`, `en/code`, `vi`, `ja`, `ko`, `eu`, and inside-`<think>` reasoning |

Two primal Ridge systems (`lambda = 20000`, `Tag::Alg \ Tag::Alg`, `--budget 0`) produce the
rank-3 detector `A` (`[3, 2048]`):

```
rhs_th  = w0 * sum(th_prose, 1)' + w1 * sum(th_post_think, 1)'
rhs_cot = w1 * sum(th_post_think, 1)'

a0'     = (Hw_strict' * Hw_strict + lambda * I) \ rhs_th          // excludes bilingual_open
[a1', a2'] = (Hw_bi'  * Hw_bi     + lambda * I) \ [rhs_th, rhs_cot] // includes bilingual_open -> 0
```

- **Channel 0 (`a0`, strict):** Stays near `+1` throughout Thai answers and `0` on controls.
  Paired with `B[:, 0]` to block invalid UTF-8 (`-5.0`), non-Thai/non-CJK scripts (`-4.4`),
  unaccented ASCII Vietnamese function words (`-3.8`), camelCase code fragments (`-3.6`), bare
  no-space ALL-CAPS/lowercase subwords (`-3.6` / `-3.5`), and punctuation-glued ASCII (`-3.2`).
- **Channel 1 (`a1`, parenthesis-aware):** Stays near `+1` in normal Thai prose (`0.979`) and
  drops near `0` inside intentional Chinese parentheses/quotes (`MAE = 0.039`). Paired with
  `B[:, 1]` to block accidental CJK Hanzi (`-4.1`), damp stray space-prefixed English (`-2.0` /
  `-1.3`), and apply gentle norm-deficit compensation (`+0.03..+0.28`) to under-normed multi-char
  native Thai words.
- **Channel 2 (`a2`, post-`</think>` guard):** Paired with `B[:, 2]` (`-4.5`) to suppress
  untagged CoT leak starters (`<think>`, `Thinking`, `Let`, `Okay`, `首先`, `วิเคราะห์โจทย์`) once
  `</think>` has already closed.

## Rewriting

`gguf_rewrite` merges `W' = bf16(single(W_bf16 + single(sum_k B[:, k] .* A[k, :])))` onto upstream
`BF16` `output.weight`, encodes `output.weight` as `Q8_0`, and copies all other `881` tensors of
`Qwen4-35B-A3B-Q4_K_M.gguf` byte for byte (`centillex/Qwen4-35B-A3B-TH-GGUF`).
