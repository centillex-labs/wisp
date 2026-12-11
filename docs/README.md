# Wisp Documentation

Welcome to the Wisp documentation — a language and static runtime for **Weight-Space Programming** (inspecting, diffing, calibrating, and testing neural network weights directly without Python).

## 1. Getting Started
- [Getting Started](getting-started.md) — Install `wisp` on Linux, macOS, or Windows, CLI overview, and your first weight-inspection & test script.
- [Wisp Syntax](syntax.md) — Complete language guide: types, 0-based indexing, matrix/string operators, ranges, control flow, functions, and lambdas.
- [Inclusive Ranges](ranges.md) — `start..end`, `start..step..end`, and `start..end by step`.
- [Unit Testing](testing.md) — Writing and running `test_*` functions with `wisp test`.

## 2. Weight-Space Forensics, Solvers & I/O
- [Weight-Space Forensics & Closed-Form Solvers](forensics.md) — Complete reference for `gguf_diff`, `gguf_pathway_scan`, `gguf_read_rows`, sharded SafeTensors, `tok_decode_vocab`, `vocab_mask`, `gram_svd`, `neuron_scan`, `ridge_dual`, `alphaedit_solve`, `cv_separability`, `logit_margin`, `row_norm`, `col_norm`, `cos_sim`, and `weight_stats`.
- [Strings, Comparisons & File I/O](strings-and-io.md) — String operators (`==`, `!=`, `<`, `<=`, `>`, `>=`), `strutil` functions, glob matching, JSON/JSONL, NumPy `.npy`, plain-text I/O, and `file_sha256`.
- [GGUF Files](gguf.md) — Reading F32/F16/BF16/Q8_0/K-quants (`Q4_0`..`Q6_K`), streaming `gguf_rewrite`, standalone `gguf_write`, and byte-exact preservation.
- [Hugging Face Integration](huggingface.md) — Downloading and caching checkpoints with pinned revisions and checksums.
- [Certificate Mode Spec](certificate-spec.md) — Read-only `certificate.wisp` verification mode and the `thai-script-guard/v1alpha1` profile.
- [Thai Evaluation Datasets](thai-datasets.md) — Curated catalog of Thai exams, instruction, reasoning, domain, safety, and script-leak benchmarks.
- [Suite Verification Plan](suite-verification-plan.md) — 4 falsifiable proofs (mutant recall, `gram_svd` subspace/tail coverage, Good–Turing fuzz saturation, and 95% CI statistical power).

## 3. Observation Harness & Safety Guarantees
- [Budgets](budgets.md) — Observation pass budgets and changed-weight limits.
- [Observations & Confirmation](observations.md) — Teacher forcing, generation, paired metrics, and fresh held-out confirmation sets.

## 4. Runtimes & Frontends
- [Kernel Mode](kernel.md) — Persistent JSON-RPC session for interactive agent reasoning over weights.
- [Wispy (Embedded Python Frontend)](wispy.md) — Calling Wisp builtins from embedded RustPython.
- [Wispy Security & Host Policy](python-security.md) — Policy flags, grants, and security boundaries.
- [Native Convolutional OCR](openthai2-ocr.md) — Running and editing OpenThai2.0 OCR directly in Wisp.

## 5. Case Studies & Experiments
- [Qwen4-35B-A3B Thai Script Repair](qwen4-thai-fix.md) — Closed-form Ridge & AlphaEdit repair on 35B MoE weights.
- [Inkling Cybersecurity Abliteration](abliteration.md) — Rank-1 directional editing on a 17.6 GB GGUF checkpoint.
- [Strawberry Character Counting](strawberry.md) — Editing output rows on Bonsai-1.7B.
- [Bonsai Behavior Repair](bonsai-behavior-repair.md) — Output-row repair and paired confirmation.
- [Bonsai 1.7B Sign-Only Edits](bonsai-17.md) — Preserving block scales while flipping weight signs.
- [Bonsai Refusal Path Probe](bonsai-refusal.md) — Tracing and repairing refusal directions.
- [Qwen 0.8B Experiments](qwen-08.md) — Small-model weight-space studies.
