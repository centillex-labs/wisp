# Wispy: embedded Python over Wisp's Rust engine

Wispy runs inside the Wisp executable using RustPython. It needs no Python
installation, worker process, NumPy, or separately installed runtime. The Python
frontend now dispatches the complete Wisp builtin registry to the existing Rust
runtime, rather than maintaining a separate miniature tensor implementation.

```sh
cargo build -p wisp-cli
wisp examples/wispy_edit.py --budget 1
wisp python examples/restricted_python.py
wisp wispy examples/restricted_python.py
wisp check examples/wispy_edit.py
wisp test examples/wispy_tests.py --budget 1
wisp python-kernel --budget 3
```

This is API parity with the **implemented runtime**, not unrestricted CPython,
NumPy compatibility, or a Python-to-LLVM compiler. See the limitations below and
[security/host policy](python-security.md).

## Namespaces and calling conventions

Every registered builtin is available through `wisp` (also named `wispy`). Use
`wisp.capabilities()` to inspect registered names and `wisp.call(name, *args,
**options)` for dynamic dispatch. Most names also have convenient global aliases.
Python builtins retain their meanings: use `wisp.sum`, `wisp.max`, `wisp.min`,
`wisp.round`, `wisp.any`, and `wisp.all` for Wisp reductions. Use `wisp.compile`
for native model compilation, and `assert_` or Python `assert` for assertions.
`pi`, `Inf`, and `NaN` are constants, including on the namespace.

Wisp option pairs become Python keywords. Multiple outputs use `nargout`:

```python
m = mlp([2, 4, 1], 'tanh')
x = randn(4, 2, seed=7)
values, indices = wisp.max(x, [], 2, nargout=2)
```

Builtin positional arguments and reduction dimensions retain Wisp semantics:
**dimension 1 reduces rows, dimension 2 reduces columns**. Matrix reductions
without a dimension reduce along rows; vectors reduce fully. Array indexing is
zero-based, and Python slices have **exclusive** stops and support negative
indices/steps. `a[:]` is flattened linear indexing. `a[row, :]` preserves a row
dimension. Scalar indices select one element; masks and numeric index arrays are
supported. Ordinary tensor slices are copies; model-part handles remain live.

```python
a = tensor([[1, 2], [3, 4]])
a[1, :] += tensor([10, 20])
a[a > 9] = 0
b = a @ a.T                   # matrix product and transpose
c = a * a                    # elementwise, with Wisp broadcasting
x = solve(eye(2), tensor([2, 4]).T)
print(c.shape(), c.values())
```

`+ - * / % **`, comparisons, logical `& | ~`, unary minus, and `abs` route to
Rust. Scalar wrappers support `float`, `int`, and exact-integer indexing.
`tensor(flat_values, *shape)` constructs higher-rank arrays; rectangular nested
numeric lists infer a matrix. `concatenate(arrays, axis=0)`, `vstack`, `hstack`,
`cells(values)`, and inclusive `irange(start, stop, step=1)` replace Wisp's
matrix/cell/range literal syntax. These helpers are also on `wisp`.

Numeric lists/tuples passed to builtins become tensors; mixed/ragged sequences
become cells; dictionaries become structs. Use `cells` to force cell semantics,
for example token sequences of equal length. Structs support fields and string
keys; names colliding with wrapper methods (such as `shape`) use string keys.
Cells support iteration, indexing and assignment. `cell(n)` creates n
empty entries (it is not a NumPy shape constructor).

## Capability coverage

All names below share their implementation with the legacy frontend:

| Family | APIs |
|---|---|
| Shape/construction | `size`, `numel`, `length`, `rows`, `cols`, `zeros`, `ones`, `eye`, `reshape`, `repmat`, `linspace`, `rand`, `randn`, `last` |
| Arithmetic/reductions | `sum`, `prod`, `cumsum`, `mean`, `max`, `min`, `abs`, `sqrt`, `exp`, `log`, `tanh`, `relu`, `sigmoid`, `floor`, `ceil`, `round`, `mod`, `rem`, `sign`, `norm`, `dot`, `kron` |
| Selection/conversion | `sort`, `find`, `maxk`, `mink`, `any`, `all`, `isempty`, `ind2sub`, `sub2ind`, `isequal`, `logical`, `double`, `isnan` |
| Strings/containers | `sprintf`, `fprintf`, `disp`, `error`, `assert`, `startsWith`, `strcat`, `dec2bin`, `num2str`, `count`, `struct`, `cell`, `isfield`, `fieldnames`, `tic`, `toc` |
| Models/editing | `mlp`, `transformer`, `copy`, `parts`, `writers`, `readers`, `names`, `layout`, `channels`, `tok`, `keep_top`, `remove`, `delta`, `wdiff` |
| Observation/testing | `budget`, `dataset`, `protect`, `activations`, `run`, `gen`, `tf`, `attn`, `pair`, `cause`, `confirm` |
| OCR | Native OpenThai2 graph forward execution and intermediate states through `run(model, images, nargout=2)` |
| Native decoders | `hf_model`, `capture`, `token_head`, `with_head`, `with_writers`, `read_weights`, `score` |
| Privileged operations | `wload`, `wsave`, `isfile`, `getenv`, `hf_download`, `hf_model`, `compile` — subject to host policy |

Model parts and namespaces support live edits, including `m.W1[0, :] = ...`,
`m.L[0].attn.q[:] = ...`, and `parts(m, 'W*')[0][:] = ...`. Native compiled MLP
code is invalidated after edits. `copy(m)` is the explicit independent model
copy operation. Checkpoint formats, patch manifests, protected parts, provenance,
and decoder binding validation remain owned by the Rust runtime.

Python functions and lambdas can be used as metrics, editors, and graders.
Callbacks re-enter the **same** interpreter/harness: they cannot reset budgets,
change a paired test's data scope, or get free observations by nesting calls.
Tagged Rust values retain provenance; extracting `.values()` or converting to a
Python scalar does not magically preserve activation provenance for statistical
confirmation.

```python
base = mlp([1, 1], 'linear')
base.W1[:] = 0
base.b1[:] = 0
candidate = copy(base)
candidate.W1[:] = 2
dataset('fresh', tensor([[1], [2]]))
def metric(model, items):
    return run(model, items)
assert confirm(base, candidate, 'fresh', metric)  # one host-granted observation
```

## Function tests

`wisp test suite.py` discovers top-level `test_*` definitions in declaration
order. Each takes one context argument and runs in a fresh embedded VM with a
fresh per-test host budget. Top-level statements are not executed. Other
function definitions are available as helpers. The context provides `name`,
`file`, `fprintf`, sticky `error`/`fail`, and `skip`.

```python
def test_edit(t):
    m = mlp([1, 1], 'linear')
    m.W1[:] = 2
    m.b1[:] = 0
    assert run(m, tensor([[3]])) == 6
    t.fprintf('edited model passed\n')
```

## Persistent kernel and audit

`wisp python-kernel [setup.py]` (or `wisp kernel setup.py`) accepts one JSON
**string containing Python source** per stdin line. Each feed yields one JSON
object containing `ok`, `output`, `observations_used`, and `error` on failure.
Setup, if supplied, also produces a response. A failed submission closes the
session. EOF ends it. This is not the legacy blank-line kernel protocol.

`--log FILE` appends runtime observation JSON lines. Runtime locations currently
identify the bridge rather than precise Python source spans. `--transcript FILE` appends
source/response records, including setup. `--resume FILE` re-executes a finite
successful transcript under the current host policy before reading new feeds;
it does not print replay outputs. Do not also pass setup when resuming. Replayed
work consumes quotas normally. Replay is **not** deserialization or rollback:
programs must be deterministic, and granted external side effects happen again.
Transcript/audit destinations are trusted CLI paths, not script capabilities.

## Deliberate boundaries

- `wcanon`, `walign`, `baseline`, `rollout`, and `grad_solve` are registered but
  still report the existing runtime's `E-UNIMPLEMENTED`; the Python bridge does
  not invent implementations for these legacy placeholders.
- `wispc`, scalar `jit`, and scalar `emit-llvm` still compile the Wisp language,
  not Python. Native MLP compilation is available through `wisp.compile(model)`
  when granted. Existing patch/apply and conversion CLI tools remain usable
  with files produced by Wispy.
- Full model files/downloads can exceed the deliberately small default resource
  limits. Trusted hosts must set appropriate model/storage/work limits and
  observation budgets. Permissions do not automatically increase limits.
- Live HF downloads require an explicit grant and are not exercised by the
  offline parity suite. Native decoder tests use the checked-in tiny Qwen3
  fixture; model compilation tests require the existing clang toolchain.
- The embedded interpreter is restricted, not a proven hostile-code sandbox.
  In particular, Python heap exhaustion and long native operations do not have
  hard in-process isolation. See [the security model](python-security.md).
