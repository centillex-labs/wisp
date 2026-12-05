# Wispy embedding, host policy, and security limits

Wispy embeds `rustpython-vm = 0.6.0` in Wisp's executable. There is no Monty,
external Python executable, Python worker, RPC boundary, `libpython`, Python
home, or installed Python standard library. RustPython executes Python syntax;
Wisp's existing Rust runtime implements tensors, models, observations and tests.
See [the API/migration guide](wispy.md) for functionality and examples.

**This is capability restriction and defense in depth, not a proven sandbox for
arbitrary hostile code.** A RustPython/native bug, Python heap exhaustion, or a
long non-preemptible native operation can affect the embedding process.

## Build and embedding

```sh
cargo build -p wisp-cli
./target/debug/wisp examples/restricted_python.py
cargo check -p wisp-cli --no-default-features  # legacy-only build
```

Python support is enabled by default. RustPython requires a recent Rust toolchain
(the resolved dependency set may require newer Rust than RustPython's minimum).
The RustPython Ruff dependency family is pinned together to 0.16.5 for AST/API
compatibility. RustPython uses `default-features = false` with `compiler` and
`gc`; `host_env`, its Rust stdlib and frozen filesystem stdlib are not enabled.
Cargo feature unification matters: enabling these through another dependency
requires a new capability review.

Rust hosts use `with_session` / `with_session_config`, or `Session::new` /
`Session::with_config`. The helpers synchronously run on an **in-process** thread
with a 16 MiB native stack, needed by RustPython bootstrap in debug builds. They
are not process isolation. `Session::execute` preserves globals and host quotas
between feeds. Any failed feed closes the session; `close` drops its handles and
interpreter. Host APIs `set_value`, `register_dataset`, and
`register_activations` provision trusted runtime values without executing an
unrestricted setup script. Legacy named/AST callables are rejected by the bridge;
trusted Rust host callbacks remain part of the host's authority. `observations_used`, `observation_log`, and `output`
provide snapshots even after a failed execution.

## Trusted policy

The default denies filesystem access, process environment disclosure, HF access,
and native compilation. The observation budget defaults to **zero**. These
settings live in Rust, not in writable Python globals.

Use `--policy policy.json` with a trusted JSON document (unknown fields fail):

```json
{
  "read_roots": ["/srv/models"],
  "write_roots": ["/srv/wisp-output"],
  "environment": {"MODEL_NAME": "approved-model"},
  "allow_huggingface": false,
  "allow_native_compile": false,
  "observation_budget": 4,
  "allowed_observations": [],
  "protected_parts": [],
  "forbidden_datasets": [],
  "max_tensor_elements": 65536,
  "max_retained_elements": 262144,
  "max_handles": 4096,
  "max_call_work": 1000000,
  "max_total_work": 10000000,
  "max_host_calls": 1000,
  "max_trace_events": 100000,
  "execution_seconds": 2
}
```

Roots must already exist and be directories. Relative roots resolve from the
host working directory. The host canonicalizes paths and checks existing file
or new-file parent containment. It checks Wisp save/patch/sidecar destinations
and existing load sidecars too, including symlinks. There is no general Python
`open`, directory listing, or process launch API. Containment checks are **not**
a race-free OS filesystem sandbox: independently mutable directories/mounts
require stronger host isolation.

`getenv` reads only the supplied map, not the process environment. `--budget N`
sets a host budget; combined with a policy it may only lower that policy's
budget. Script `budget()` queries the remaining count and `budget(n)` may not
increase it. Datasets, paired tests, held-out restrictions, provenance, protected
parts and covered observations are enforced by the shared Rust harness. Empty
`allowed_observations` means the runtime's default operation allow policy, not
an observation grant: a positive budget is still required. `forbidden_datasets`
uses the runtime's test-set restriction; it is distinct from registering a
held-out dataset for scoring.

HF permission deliberately grants the backend's network/cache behavior and use
of host-configured HF credentials/cache environment. It is not constrained to
`write_roots`. Native compilation deliberately permits Wisp's compiler backend
to invoke clang and load generated native code. Neither grant permits arbitrary
Python subprocess APIs, but both enlarge the trusted surface substantially.
Without HF permission, `read_weights` also requires an authorized checkpoint
root. Ordinary `wload`/`wsave` always require their filesystem grants.

## Language and reflection policy

Source is parsed and AST-validated before compilation. Supported constructs
include ordinary functions/lambdas, conditionals, loops, comprehensions,
containers, public methods, and model/struct/index assignment.

Imports, user classes, private names/attributes (except the discard identifier
`_`), exception handlers, context managers, decorators, annotations, generators,
async and dynamic scope are excluded. Reflective attributes such as frame/code
links and `mro`, plus reflective string `format`/`format_map`, are rejected.
Exception handling is excluded so scripts cannot catch a trace-limit exception
and continue after interpreter tracing is disabled.

The builtin dictionary contains a small set of pure Python operations and
captured `print`. It excludes `open`, `input`, `eval`, `exec`, Python `compile`,
`getattr`, `setattr`, `globals`, `locals`, `vars`, and import/introspection helpers.
The trusted prelude installs opaque wrappers and the `wisp` namespace, but
permission, size/work checks and budgets are implemented in Rust. Monkey-patching
public Python names does not replace the Rust policy. Hidden handle IDs, bridge
entry points and wrapper machinery are not source-accessible.

## Quotas and their scope

| Default | Limit |
|---|---:|
| Source per submission | 64 KiB |
| Submissions per session | 64 |
| AST depth / nodes | 100 / 10,000 |
| Captured output per session | 64 KiB |
| Host bridge calls per session | 1,000 |
| Trace events per submission | 100,000 |
| Cooperative elapsed check | 2 seconds |
| Python recursion | 100 |
| Tensor/value elements | 65,536 |
| Accounted retained elements | 262,144 |
| Session handles | 4,096 |
| Coarse work per call / session | 1,000,000 / 10,000,000 |

The last resource settings and trace/time limits are configurable by the host.
Handle/storage/work/call/output accounting persists across submissions; deleting
or replacing Python wrappers does not replenish it. Accounting is conservative:
shared model wrappers can be charged more than once. Common constructors,
linear algebra, indexing/growth and model constructors have preflight checks;
returned runtime values are also checked. This is **not** a complete allocator
accounting system for every runtime/backend operation. Native file/model loads
and backend intermediates can allocate before returned-value checks.

Tracing observes Python events/opcodes and checks elapsed time. It cannot
interrupt every native operation while that operation is running. Output and
error rendering are bounded at the capture interface, but some native formatting
can construct its string before capture. Ordinary Python containers, integers
and strings have **no hard heap/RSS limit**; strings and lists can exhaust host
memory without many trace events. Stack exhaustion, aborts and native crashes
are not contained by the embedding thread.

For adversarial multi-tenant use, supply external OS/container limits and a
separate trust boundary. Those controls are not provided by this in-process
frontend, and the interpreter has not received an independent sandbox audit.
Legacy `.wisp` execution does not inherit this policy.

## Verification scope

Tests cover persistent quotas, reflection/import/file denial, default-deny and
authorized model I/O, sidecar symlink escape denial, shared model references,
array operations and growth, nested callbacks, budget/data-scope enforcement,
function-test contexts, kernel policy/replay/audit behavior, native MLP compilation
and offline native decoder capture/generation/scoring/bindings and OCR graph
execution. Registered dataset/cache storage is included in retained accounting. CLI tests execute
with an empty environment and no PATH/Python home. These checks establish
specific behavior, not a proof of general hostile-code safety.
