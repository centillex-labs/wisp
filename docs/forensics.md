# Weight-Space Forensics & Closed-Form Solvers

Wisp provides a complete, Rayon-parallel Rust forensics and weight-study toolkit so you can inspect, diff, slice, scan, and solve closed-form weight updates on multi-gigabyte GGUF and sharded SafeTensors checkpoints with **zero Python** and **`--budget 0`**.

---

## 1. GGUF Inspection, Row Slicing, Diffing & Pathway Scanning

### `gguf_read(path, tensor_name)`
Decodes a GGUF tensor into a row-major Wisp array. Supports **`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, and `Q6_K`** (exact `llama.cpp` block dequantization).

### `gguf_read_rows(path, tensor_name, row_indices)`
Seeks directly to and decodes **only** the requested 0-based rows of a 2D GGUF tensor (including K-quants), avoiding multi-GB full loads on `output.weight` or `token_embd.weight`:

```wisp
sub = gguf_read_rows('model-q4km.gguf', 'output.weight', [0, 42, 1024]);
```

### `gguf_summary(path, [pattern])`
Instant metadata-only listing of tensors (optionally filtered by substring `pattern`). Returns a cell array of structs `{name, type, shape, numel, bytes}`.

### `gguf_write(path, tensors_struct, ['arch', name], ['type', 'F32'|'F16'|'BF16'|'Q8_0'], ['meta', struct])`
Writes a standalone GGUF v3 file from a struct of Wisp tensors. Returns `{written, bytes, sha256}`.

### `gguf_diff(path_a, path_b, [pattern], ['top_k', N])`
Streams tensor-by-tensor across two GGUF models (never holds both models in RAM simultaneously) and returns a cell array of structs sorted by `rel_diff` descending:

| Field | Meaning |
| --- | --- |
| `name`, `shape`, `type_a`, `type_b` | Tensor metadata |
| `frob_a`, `frob_b`, `diff_frob` | Frobenius norms of `A`, `B`, and `B - A` |
| `rel_diff` | `||B - A||_F / ||A||_F` |
| `max_abs` | `max(|B - A|)` |
| `cos` | Cosine similarity between flattened `A` and `B` |

### `gguf_pathway_scan(path, pattern, u_dir)`
Scans every 2D tensor matching `pattern` (e.g., `'ffn_down_shexp'`) against a direction vector `u_dir`, auto-orienting along the matching dimension (`rows == d` or `cols == d`). Returns a struct:

- `names` — cell array of matching tensor names
- `frob`, `iso` — Frobenius norm and isotropic baseline `frob / sqrt(d)`
- `proj_norm`, `align_ratio` — `||W^T u||_2` and `proj_norm / iso`
- `max_neuron`, `max_neuron_idx`, `max_zscore` — strongest single neuron projection, 0-based index, and z-score

```wisp
scan = gguf_pathway_scan('model-q4km.gguf', 'ffn_down_shexp', u_ban);
for i = 0..(numel(scan.names) - 1)
    fprintf('%-34s align=%5.2fx (n%d, z=%5.1f)\n',
            scan.names{i}, scan.align_ratio[i], scan.max_neuron_idx[i], scan.max_zscore[i]);
end
```

---

## 2. SafeTensors Suite (Single File & Sharded HF Directories)

All SafeTensors read/inspect functions accept a single `.safetensors` file, a `model.safetensors.index.json` path, **or a sharded Hugging Face model directory** (auto-resolving shards via `weight_map`).

| Function | Description |
| --- | --- |
| `safetensors_names(path_or_dir)` | Cell array of all tensor names across a file or all shards |
| `safetensors_info(path_or_dir, name)` | `{dtype, shape, numel, shard}` without decoding weights |
| `safetensors_read(path_or_dir, name)` | Decode tensor (`F32`, `F64`, `F16`, `BF16`, `I32`, `I64`, `U8`, `I8`) |
| `safetensors_read_rows(path_or_dir, name, row_ids)` | Zero-copy slice & decode of specific 0-based rows |
| `safetensors_write(path, tensors_struct, ['type', 'F32'\|'F16'\|'BF16'\|'F64'])` | Write `.safetensors`, returning `{written, bytes, sha256}` |
| `safetensors_diff(path_a, path_b, [pattern], ['top_k', N])` | Streaming diff across single files or sharded HF directories |

---

## 3. Vocabulary Decoding & Unicode Script Masks

### `tok_decode_vocab(gguf_path)`
Reads `tokenizer.ggml.tokens` from a GGUF file and decodes all tokens in parallel using GPT-2 byte-level BPE decoding (e.g., Qwen / Llama-3 / GPT-2). Returns a cell array of UTF-8 strings.

### `vocab_mask(tokens, kind)`
Builds a `0/1` column vector mask over a decoded vocabulary cell array:

| `kind` | Matches |
| --- | --- |
| `'han'` | Contains any CJK Unified Ideograph |
| `'han_only'` | Contains Hanzi and no Thai/Kana/Hangul |
| `'kana'` | Contains Hiragana or Katakana |
| `'hangul'` | Contains Hangul syllables |
| `'thai'` | Contains Thai characters (`U+0E00..U+0E7F`) |
| `'cjk_punct'` | Contains CJK punctuation or fullwidth forms |
| `'en_cap_bare'` | Bare capitalized ASCII word (`^[A-Z][a-z]+$`, no leading space) |
| `'en_lower_bare'` | Bare lowercase ASCII word (`^[a-z]{2,}$`, no leading space) |
| `'en_cap_sp'` | Space-prefixed capitalized ASCII word (`^ [A-Z][a-z]+$`) |
| `'en_lower_sp'` | Space-prefixed lowercase ASCII word (`^ [a-z]{2,}$`) |
| `'en_allcaps'` | Optional space + uppercase ASCII acronym (`^ ?[A-Z]{2,}$`) |

---

## 4. Linear Algebra, Norms & Spectral Forensics

| Function | Signature & Behavior |
| --- | --- |
| `row_norm(X)` | Rayon-parallel L2 norm of each row (`[R, 1]`) |
| `col_norm(X)` | Rayon-parallel L2 norm of each column (`[1, C]`) |
| `col_sum(X)` | Column sum returned as `[C, 1]` |
| `cos_sim(A, B)` | Vector-vector cosine similarity (scalar) or matrix `[N, D]` vs vector `[D]` (`[N, 1]`) |
| `weight_stats(X)` | `{rows, cols, numel, frob, mean, std, min, max, p01, p50, p99, abs_max, zero_frac, nan_count, inf_count}` |
| `std(x, [dim])` | Standard deviation |
| `percentile(x, p)` | Linear-interpolated `p`-th percentile (`0..100`) |
| `argsort(x, ['descend'])` | 0-based sort permutation indices |
| `[s, Vt] = gram_svd(X, [k])` | Top-`k` singular values and right singular vectors via Gram matrix `X^T X` (exact Jacobi for `D <= 128`, parallel deflated power iteration for large `D`) |
| `neuron_scan(W, u_dir, [top_k])` | Scans columns of `W` against `u_dir` -> `{idx, cos, zscore, norms}` |
| `logit_margin(W, h, mask_pos, mask_neg)` | Computes `{top_pos, top_neg, margin}` of `W * h` across two vocab masks |

---

## 5. Closed-Form Calibration Solvers

### `ridge_dual(H_pos, H_neg, ['w_neg', 1.0], ['lam', 100.0], ['balance', 1])`
Solves the weighted Dual-Ridge linear detector `a` (`[1, D]`) in closed form (via Cholesky on the `N x N` Gram system when `N < D`, or `D x D` primal):

$$\min_a \; w_+ \|H_{\text{pos}} a^\top - \mathbf{1}\|^2 + w_- \|H_{\text{neg}} a^\top\|^2 + \lambda \|a\|^2$$

With `'balance', 1` (default), class weights are normalized by sample counts so imbalanced activation sets do not bias the decision boundary.

### `cv_separability(X_pos, X_neg, ['folds', 5], ['lam', 100.0], ['w_neg', 1.0])`
Runs `k`-fold out-of-sample cross-validation using `ridge_dual` and returns `{dprime, pos_mean, pos_p10, neg_mean, neg_p90, neg_above_p10}`.

### `alphaedit_solve(K_pos, K_neg, K_pres, [options])`
Solves a nullspace-preserving closed-form linear edit `dw` (`[1, D]`) that pushes `K_pos` toward `y_pos`, pushes `K_neg` toward `y_neg`, and keeps `K_pres` near `0` (with weight `w_pres`):

- Options: `'w_pos'` (default `1.0`), `'w_neg'` (default `1.0`), `'w_pres'` (default `10.0`), `'y_pos'` (default `0.25`), `'y_neg'` (default `-0.95`), `'lam'` (default `100.0`), `'balance'` (default `1`).

```wisp
dw = alphaedit_solve(K39_zp, K39_hn, K39_pr,
                     'y_pos', 0.25, 'y_neg', -0.95,
                     'w_pres', 15.0, 'lam', 450.0, 'balance', 1);
```
