# Cybersecurity-only abliteration

[inkling_cyber_abliterate.wisp](../examples/inkling_cyber_abliterate.wisp) removes the refusal
direction of cybersecurity prompts from Inkling-2-Mini and leaves the refusal direction of other
topics in place. It has been run on a toy model only (`cargo test -p wisp-runtime --test gguf`),
not on Inkling's weights.

## Equations

All vectors are residual-stream vectors of length 2304, one set per layer `l`.

Means over prompts, at the last prompt token, of the residual entering layer `l`:
`m_hc` (harmful cyber), `m_bc` (harmless cyber), `m_ho` (harmful other), `m_bo` (harmless other).

```
b = unit(m_bc + m_bo)                 harmless mean
c = (m_hc - m_bc) - b (b' (m_hc - m_bc))      cyber refusal, harmless mean removed
o = unit((m_ho - m_bo) - b (b' (m_ho - m_bo)))  other-topic refusal, harmless mean removed
r = unit(c - o (o' c))                what cyber refusal has that the others do not
```

The edit, with strength `s` (1 in the script):

| Tensor | Shape | Edit |
| --- | --- | --- |
| `blk.l.attn_output.weight` | [2304, 3072] | `W - s r r' W` |
| `blk.l.ffn_down_exps.weight` | [128, 2304, 1152] | `W_e - s r r' W_e` for each expert `e` |
| `token_embd.weight` | [201024, 2304] | `E - s (E r) r'`, with layer 0's `r` |

That is 49 tensors. Layers 6 to 17 run three times with the same weights, so one edit covers
every pass. Because `r' o = 0`, each edited writer puts exactly as much along `o` as before.

## What the edit does not cover

- Inkling passes attention and expert outputs through a per-channel convolution over the last
  four tokens before they reach the residual. The edit above ignores it, so some of the
  direction comes back through the convolution taps. AtomicChat's adapter makes the same
  choice and reports that removing the convolved directions too broke the model.
- If cyber and other-topic refusals share one direction, `r` is mostly noise and the edit does
  little. The script prints the cosine between `c` and `o` and the share of `c` that is left in
  `r` for each layer, and warns below 0.3.

## Activations file

Wisp cannot run Inkling, so the activations are captured with another tool and saved as a GGUF
of F32 tensors named `<set>.blk.<layer>`, each of shape [prompts, 2304] (file dimensions
`2304, prompts`). The sets are `harmful_cyber`, `harmless_cyber`, `harmful_other` and
`harmless_other`. For layers 6 to 17, average the three passes.

Harmless cyber prompts should be ordinary security questions, so that the difference from
harmful cyber prompts is the refusal and not the topic.

## Output

The script reads weights from the BF16 file and writes the 49 edited tensors into a copy of
`INKLING_SRC`. A tensor keeps its type when that is Q8_0, BF16 or F32; otherwise it becomes Q8_0
and its `.scale` tensor is dropped. With `INKLING_SRC` set to the BF16 file the output is an
edited BF16 model that `llama-quantize` can turn into any other type.

The expert tensors have 340 million weights each. Editing one is estimated to need about 12 GB of memory; this has not been measured.
