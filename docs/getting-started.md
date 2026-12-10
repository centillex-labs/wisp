# Getting Started with Wisp

Wisp ships as two standalone static binaries — **`wisp`** (interpreter, test runner, and persistent kernel) and **`wispc`** (ahead-of-time packager) — with zero runtime dependencies (no Python, no OpenSSL, no libc version requirements on Linux, no MSVC runtime DLLs on Windows).

## Installation

### Linux (x86_64) & macOS (Apple Silicon)

Installs `wisp` and `wispc` into `~/.local/bin` (no `sudo` required) and verifies SHA-256 checksums against the GitHub Release:

```sh
curl -fsSL https://raw.githubusercontent.com/centillex-labs/wisp/main/install.sh | sh
```

Pin a specific release or custom directory:

```sh
curl -fsSL https://raw.githubusercontent.com/centillex-labs/wisp/main/install.sh \
  | sh -s -- --version v0.1.0 --dir ~/.local/bin
```

If `~/.local/bin` is not yet in your `PATH`, add to `~/.bashrc` or `~/.zshrc`:

```sh
export PATH="$HOME/.local/bin:$PATH"
```

### Windows (x64 PowerShell)

Installs `wisp.exe` and `wispc.exe` into `%LOCALAPPDATA%\Programs\wisp\bin`, verifies SHA-256, and adds the directory to your User `PATH`:

```powershell
irm https://raw.githubusercontent.com/centillex-labs/wisp/main/install.ps1 | iex
```

### Build from Source

Requires Rust `>= 1.95`:

```sh
git clone https://github.com/centillex-labs/wisp.git
cd wisp
cargo build --release
./target/release/wisp --help
```

## CLI Quick Reference

| Command | Purpose |
| --- | --- |
| `wisp script.wisp [--budget N]` | Run a Wisp program with an observation pass budget (`0` for pure weight-space math/forensics) |
| `wisp script.wisp --check` | Syntax-check a script without running it |
| `wisp test suite.wisp [--budget N]` | Discover and run all `test_*(ctx)` functions in isolation |
| `wisp kernel setup.wisp [--log FILE]` | Start a persistent JSON-over-stdio session sharing one environment and budget |
| `wispc script.wisp -o app` | Package a Wisp program into a standalone executable |

## Your First Zero-Python Weight Study

Create `inspect_model.wisp`:

```wisp
/* Inspect a GGUF checkpoint with zero forward passes (--budget 0) */
path = 'model-q4km.gguf';

/* 1. Metadata-only tensor summary (instant even on 20+ GB files) */
shexp = gguf_summary(path, 'ffn_down_shexp');
fprintf('Found %d shared-expert down projections\n', numel(shexp));

/* 2. Decode GPT-2 BPE vocabulary and build Unicode script masks */
toks = tok_decode_vocab(path);
m_han  = find(vocab_mask(toks, 'han_only') > 0);
m_thai = find(vocab_mask(toks, 'thai') > 0);
fprintf('Vocab=%d | Han=%d | Thai=%d\n', numel(toks), numel(m_han), numel(m_thai));

/* 3. Slice only specific rows from output.weight without loading the full matrix */
W_thai = gguf_read_rows(path, 'output.weight', m_thai[0..99]);
st = weight_stats(W_thai);
fprintf('Thai sample frob=%.2f mean=%.4f std=%.4f\n', st.frob, st.mean, st.std);

/* 4. Dump structured report to JSON */
json_write('summary.json', struct('n_shexp', numel(shexp), 'n_han', numel(m_han), 'thai_frob', st.frob));
```

Run it with zero observation budget:

```sh
wisp inspect_model.wisp --budget 0
```

## Writing Self-Contained Unit Tests

```wisp
function test_dual_ridge(ctx)
    Hp = [3, 0, 0; 2.9, 0.1, 0; 3.1, -0.1, 0];
    Hn = [0, 3, 0; 0.1, 2.9, 0; -0.1, 3.1, 0];
    a = ridge_dual(Hp, Hn, 'w_neg', 2.0, 'lam', 1.0, 'balance', 1);
    assert(mean(Hp * a') > 0.85, 'positive set should score high');
    assert(abs(mean(Hn * a')) < 0.05, 'negative set should score near zero');
end
```

```sh
wisp test my_tests.wisp --budget 0
```

## Next Steps
- [Weight-Space Forensics & Closed-Form Solvers](forensics.md)
- [Strings, Comparisons & File I/O](strings-and-io.md)
- [GGUF Files](gguf.md)
- [Budgets & Observations](budgets.md)
