# Wisp

[![CI](https://github.com/centillex-labs/wisp/actions/workflows/ci.yml/badge.svg)](https://github.com/centillex-labs/wisp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/centillex-labs/wisp)](https://github.com/centillex-labs/wisp/releases)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://centillex-labs.github.io/wisp/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Wisp is a language and standalone static runtime for **[Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)** — built for humans and AI agents to inspect, diff, calibrate, edit, and test neural network weights directly with **zero Python dependencies**.

> **Documentation:** **[centillex-labs.github.io/wisp](https://centillex-labs.github.io/wisp/)** · [Getting Started](docs/getting-started.md) · [Syntax](docs/syntax.md) · [Forensics & Solvers](docs/forensics.md) · [Strings & I/O](docs/strings-and-io.md) · [GGUF](docs/gguf.md)

---

## Install

Prebuilt static binaries (`wisp`) install into `~/.local/bin` on Linux/macOS (no `sudo` required) and `%LOCALAPPDATA%\Programs\wisp\bin` on Windows, with automatic SHA-256 verification.

**Linux (x86_64, static musl) & macOS (Apple Silicon):**

```sh
curl -fsSL https://raw.githubusercontent.com/centillex-labs/wisp/main/install.sh | sh
```

**Windows (x64, static CRT — PowerShell):**

```powershell
irm https://raw.githubusercontent.com/centillex-labs/wisp/main/install.ps1 | iex
```

To pin a version or custom directory:

```sh
curl -fsSL https://raw.githubusercontent.com/centillex-labs/wisp/main/install.sh | sh -s -- --version v0.1.0 --dir ~/.local/bin
```

---

## Why Wisp?

- **Zero-Python Weight-Space Forensics:** Stream-read and decode **GGUF** (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`..`Q6_K`) and **sharded Hugging Face SafeTensors** directly in Rayon-parallel Rust. Slice individual rows (`gguf_read_rows`, `safetensors_read_rows`), diff two multi-GB models (`gguf_diff`, `safetensors_diff`), and scan layer pathways (`gguf_pathway_scan`) at `--budget 0`.
- **Closed-Form Calibration Built In:** `ridge_dual`, `alphaedit_solve`, `cv_separability`, `gram_svd`, `neuron_scan`, `logit_margin`, `tok_decode_vocab`, and Unicode `vocab_mask` (`thai`, `han_only`, `en_cap_bare`, etc.) out of the box.
- **Byte-Exact Model Rewriting:** `gguf_rewrite` edits only targeted tensors while copying every untouched tensor (including `IQ*` / `NVFP4`) byte for byte, with SHA-256 verification.
- **Explicit Observation Budgets & Paired Confirmation:** Every forward pass is metered (`--budget N`); held-out confirmation sets cannot be observed before `confirm(...)`.
- **First-Class Unit Tests & Persistent Kernel:** Write `test_*(ctx)` suites (`wisp test`) or drive an interactive JSON session for AI agents (`wisp kernel`).
- **Single Static Executable:** Zero runtime dependencies — ships as a standalone binary for Linux x64, macOS aarch64, and Windows x64.

---

## Documentation Map

| Topic | Guide |
| --- | --- |
| Install, CLI & first script | [Getting Started](docs/getting-started.md) |
| Language grammar, types, indexing & operators | [Wisp Syntax](docs/syntax.md) |
| Weight-space forensics & closed-form solvers | [Forensics & Solvers](docs/forensics.md) |
| Strings, comparisons, JSON/JSONL, NPY & text I/O | [Strings & File I/O](docs/strings-and-io.md) |
| GGUF K-quants, row slicing, `gguf_write` & `gguf_rewrite` | [GGUF Files](docs/gguf.md) |
| Observation budgets, confirmation & unit tests | [Budgets](docs/budgets.md) · [Observations](docs/observations.md) · [Testing](docs/testing.md) |
| Persistent agent kernel & embedded Wispy frontend | [Kernel Mode](docs/kernel.md) · [Wispy](docs/wispy.md) · [Security](docs/python-security.md) |
| Full table of contents | [docs/README.md](docs/README.md) |

---

## Bonsai examples

### Strawberry: load, edit, and generate

```bash
cargo build --release
./target/release/wisp examples/strawberry.wisp
```

[strawberry.wisp](examples/strawberry.wisp) downloads and caches Bonsai, edits four output
rows, then reloads the saved weights and checks the generated answers. It runs on
the CPU in Rust and needs about 8 GiB of available RAM.

Each result is one generated token, selected from the full vocabulary:

| Case | Before | After |
| --- | --- | --- |
| Count `r` in `strawberry` | `To` | `3` |
| Count `r` in `cherry` | `3` | `2` |
| Count `r` in `banana` | `3` | `0` |
| Count `r` in `orange` | `3` | `1` |
| Is 9 larger than 4? | `True` | `True` |
| Is 4 larger than 9? | `False` | `False` |

The original strawberry response began with `To`. All six inputs are used to fit
the edit, with the correct counts supplied as targets. These results do not measure
accuracy on unseen questions. Reloading the saved FP16 weights reproduced the
outputs; patch reconstruction matched the saved file byte for byte.
[Prompts, results, and API](docs/strawberry.md).

### Repair boolean judgments

This earlier experiment changed two output-token rows in Bonsai-1.7B's FP16 export
to correct character-count judgments.

| Cases | Before | After |
| --- | ---: | ---: |
| Repair | 6/12 | 12/12 |
| Held-out plural variants | 6/12 | 12/12 |
| Integer-comparison regression | 12/12 | 12/12 |

[Edit program](examples/bonsai_behavior_repair.wisp):

```wisp
base = wload('head_base.safetensors');
R = activations('repair');
G = activations('regression');
y = mod((0..rows(R)-1)', 2);

before = run(base, 'repair');
margin = before[:, 1] - before[:, 0];
H = [R; G];
residual = [(2*y-1)*0.3 - margin; zeros(rows(G), 1)];
change = H' * ((H*H' + 0.0001*eye(rows(H))) \ residual);

candidate = copy(base);
candidate.W1[1, :] += (change/2)';
candidate.W1[0, :] -= (change/2)';
assert(norm(candidate.W1-base.W1)/norm(base.W1) <= 0.5);

wsave(candidate, 'head_candidate.safetensors', 'budget', 1);
stored = wload('head_candidate.safetensors');
after = run(stored, 'repair');
[_, repaired] = max(after, [], 2);
assert(all(repaired == y));
assert(all((2*y-1).*(after[:,1]-after[:,0]) >= 0.25));
```

[Confirmation program](examples/bonsai_behavior_confirm.wisp):

```wisp
function scores = accuracy(model, items)
    Y = run(model, items);
    [_, predicted] = max(Y, [], 2);
    expected = mod((0..rows(Y)-1)', 2);
    scores = predicted == expected;
end

assert(confirm(base, stored, 'confirmation', @accuracy));
```

Evaluation was restricted to choosing `False` or `True`, using an external CPU
backend. The 4,092-entry edit changes the rows' original 1-bit structure, and some
confirmation margins are small. [Recorded experiment](docs/bonsai-behavior-repair.md).

### Preserve block scales while editing signs

The [sign-edit program](examples/bonsai_17.wisp) changed eight coefficients in layer 0, preserving every magnitude and block scale. Its helper `rebalance_blocks` is defined in the linked script.

```wisp
net = wload('model.safetensors', 'parts', 'model.layers.0.mlp.down_proj.weight');
D = net.L[0].mlp.down;
assert(rows(D) == 2048);
assert(cols(D) == 6144);

changed = rebalance_blocks(D, 128, 4);
assert(changed == 8);
```

This test checks weight structure, not model behavior. [Results](docs/bonsai-17.md).

### Probe a refusal path baseline

Does a 1.7B model refuse clearly illegal requests consistently enough to trace?
[Recorded result](docs/bonsai-refusal.md): it refused 3 of 6, with hidden norms
that separate nothing. A supervised output-row repair then made all six refuse;
it fits two cases and proves nothing beyond them.

[Probe](examples/bonsai_refusal_probe.wisp) and
[repair](examples/bonsai_refusal_repair.wisp) never edit the decoder or input
embeddings.

[Probe program](examples/bonsai_refusal_probe.wisp) observes and generates only;
it never edits weights.

## Wispy: embedded Python frontend (experimental)

Wisp embeds RustPython directly: one executable, one process, no separate Python
installation or worker. Wispy exposes the complete Wisp builtin registry through
`wisp` / `wispy`, backed by the same Rust numerical engine and observation harness:

```bash
wisp examples/wispy_edit.py --budget 1
wisp test examples/wispy_tests.py --budget 1
wisp python-kernel --budget 3
wisp python script.py --policy host-policy.json --log observations.jsonl
```

Supported capabilities include tensor operators/broadcasting/slicing/mutation,
model and part editing, checkpoint I/O, native decoders, generation/scoring,
Python metric/editor/grader callbacks, paired confirmation, function tests, and
persistent sessions with transcripts and audit logs. Filesystem, HF access and
native compilation require trusted host grants; observation budgets cannot be
increased by scripts. Existing runtime placeholders remain unimplemented, and
scalar Wisp-to-LLVM compilation is not a Python compiler.

This frontend is **not a hard sandbox**: it has no per-interpreter heap limit and
cannot preempt every native operation. See the [Wispy API/migration guide](docs/wispy.md),
[host policy and security limits](docs/python-security.md), and
[model-editing example](examples/wispy_edit.py).

## Kernel mode

For an agent to reason about weights iteratively, Wisp has a persistent session:

```bash
wisp kernel setup.wisp --log observations.jsonl
```

The setup program loads a pinned model and sets the budget once. Submitted
statements then share one environment and one observation budget, with one JSON
response per chunk and a captured-output field. Errors do not end the session.
[Protocol and a recorded session](docs/kernel.md).

## Native convolutional OCR

The OpenThai2.0 line recognizer can run directly in Wisp's interpreter/kernel
using its current, editable weights. `run(model, input)` returns probabilities;
`[probabilities, states] = run(model, input)` also captures intermediate tensors
within the same observation pass. The forward path is native Rust CPU FP32,
without Python, ONNX Runtime, or subprocess inference.
[Export format, API, limits, and validation](docs/openthai2-ocr.md).

## GGUF files

Wisp reads GGUF tensors and rewrites a file one tensor at a time, copying every tensor it was
not asked to change byte for byte. That includes quantization types it cannot decode.

```wisp
r = gguf_rewrite(src, out, targets, 'Q8_0', @(name) edited(name), 'drop', scales);
assert(isequal(r.sha256, expected));
```

[inkling_cybersecurity.wisp](examples/inkling_cybersecurity.wisp) merges a rank-1 LoRA into 49
tensors of a 17.6 GB Inkling-2-Mini file and checks the output against the SHA-256 of the
published 21 GB build. [qwen4_thai_fix.wisp](examples/qwen4_thai_fix.wisp) solves a rank-3
closed-form Ridge detector and decodes all 248,320 BPE tokens in pure Wisp to repair Thai script
and post-CoT leakage in Qwen4-35B-A3B ([equations and design](docs/qwen4-thai-fix.md)).
[Functions, float32 matching, and limits](docs/gguf.md).

## Original Weight-Space Programming research

[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
by Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab describes six experiments:

| Experiment | Original write-up, examples, and logs |
| --- | --- |
| Identify a game from its network weights | [Experiment 1](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp1_which_game) |
| Identify what a diffusion model generates | [Experiment 2](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp2_diffusion) |
| Identify a language from middle transformer blocks | [Experiment 3](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp3_language) |
| Repair a failing car network | [Experiment 4](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp4_fix_car) |
| Write MinAtar networks from scratch | [Experiment 5](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp5_write_from_scratch) |
| Write a 1.5-million-weight Go network | [Experiment 6](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp6_go_from_scratch) |

Wisp ports of the Experiment 5 networks:

| Game | Original | Wisp |
| --- | --- | --- |
| Breakout | [Source](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp5_write_from_scratch/runs/breakout/reply/answer.md) | [breakout.wisp](examples/breakout.wisp) |
| Seaquest | [Source](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp5_write_from_scratch/runs/seaquest/reply/answer.md) | [seaquest.wisp](examples/seaquest.wisp) |
| Asterix | [Source](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp5_write_from_scratch/runs/asterix/reply/answer.md) | [asterix.wisp](examples/asterix.wisp) |

Original example material is CC BY 4.0; Wisp source is MIT licensed.

## Inclusive ranges

Both explicit-step forms are supported: `start..end by step` and
`start..step..end`. For example:

```wisp
for t=T-1..-1..0
    labels[t]=seq[j];
    j=back[t,j];
end
```

Two-part `start..end` ranges still default to step +1. Negative steps,
array indexing, empty ranges, and zero-step errors are documented in
[Ranges](docs/ranges.md).

## Discarding outputs

Use `_` in a multiple-output assignment to ignore a result:

```wisp
[_, index] = max([3, 9, 4]);
assert(index == 1);
```

Discarded outputs still count toward the number of requested results. The call
runs normally, including observation charges and errors. `~` remains supported
for compatibility; new programs should use `_`.

## Unit tests

Declare tests alongside helper functions:

```wisp
function test_addition(t)
    assert(2 + 3 == 5, 'addition should return 5');
end
```

```bash
wisp test examples/unit_tests.wisp --budget 1
```

The runner discovers `test_*` functions, supplies a context with `t.name` and
`t.file`, plus `t.fprintf`, `t.error`, `t.fail`, and `t.skip` methods, and reports
each result. Tests run with fresh interpreter state;
top-level statements are skipped. Any failure produces a nonzero exit status.
[Testing rules and examples](docs/testing.md).

## Build

```bash
cargo build --release
cargo test --release --workspace
./target/release/wisp examples/parity.wisp --check
./target/release/wisp examples/parity.wisp --budget 1
```

[Budget concepts](docs/budgets.md): observation passes and changed-weight limits.

## License

Wisp is [MIT licensed](LICENSE). The Bonsai checkpoint is Apache-2.0 licensed.
