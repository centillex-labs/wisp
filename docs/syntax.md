# Wisp Syntax

Wisp is a concise, MATLAB-inspired language designed for **Weight-Space Programming** — combining matrix linear algebra (`A * B`, `A \ b`, `A'`), **0-based indexing with `[]`**, and clean separation between function calls `f(x)` and indexing `A[i]`.

---

## 1. Comments & Line Continuation

```wisp
// Single-line comment
/* Multi-line
   block comment */

// Use `...` to continue a long statement onto the next line:
a = ridge_dual(Hp, Hn, ...
               'w_neg', 4.0, 'lam', 10000.0, 'balance', 1);
```

> Note: `%` is **not** a comment in Wisp (use `//` or `/* ... */`).

---

## 2. Statements & Semicolons

Statements end at a newline or `;`. A trailing `;` suppresses printing the result (useful in interactive/kernel mode); omitting `;` echoes the value.

```wisp
x = 10;          // silent assignment
y = [1, 2, 3];   // silent assignment
```

---

## 3. Types & Literals

| Type | Literal / Constructor | Notes |
| --- | --- | --- |
| Number | `42`, `3.14`, `1e-4`, `pi`, `Inf`, `NaN` | IEEE 754 `f64` scalar (1×1 array) |
| Boolean | `true`, `false` | Logical 1×1 array |
| String | `'hello'`, `'สวัสดี'`, `'你好'` | Immutable UTF-8 string (no separate `char` type) |
| Matrix / Array | `[1, 2, 3; 4, 5, 6]` | Row-major `f64` matrix (`;` starts a new row, `,` or spaces separate columns) |
| Cell Array | `{'a', 1, [2, 3]}` | Heterogeneous list, indexed with `{i}` |
| Struct | `struct('k', 1, 'name', 'v7')` | Ordered key-value map (`s.k` or dynamic `s.(expr)`) |
| Function Handle | `@my_fn`, `@(x) x * 2` | First-class functions and anonymous lambdas |

### The Quote Rule (`'` String vs. Transpose)
Just like MATLAB, single quote `'` is **transpose** immediately after a value/identifier/closing bracket (`A'`, `(A + B)'`, `C{0}'`) and starts a **string literal** everywhere else (`'hello'`, `f('a')`). Inside a string, `''` escapes a literal single quote.

---

## 4. Indexing (0-Based)

Wisp is **0-based** and uses distinct brackets for calls, array indexing, and cell indexing:

| Syntax | Meaning |
| --- | --- |
| `f(x, y)` | Function call |
| `A[i]` | Linear 0-based element access |
| `A[r, c]` | 2D row/column element access |
| `A[:, c]` / `A[r, :]` | Full column / full row slice |
| `A[0..3, :]` | Inclusive row slice (`0, 1, 2, 3`) |
| `A[last]` / `A[0..last-1]` | `last` refers to the final 0-based index along that axis |
| `C{i}` | 0-based element of a cell array |
| `s.field` / `s.(name_expr)` | Static or dynamic struct field access |

---

## 5. Operators

### Arithmetic & Linear Algebra
| Operator | Meaning |
| --- | --- |
| `+`, `-` | Addition, subtraction (with broadcasting) |
| `*` | Matrix multiplication (or scalar multiplication) |
| `/` | Scalar / right division |
| `\` | Matrix left solve (`A \ b` solves `A * x = b`) |
| `^` | Matrix / scalar power |
| `.*`, `./`, `.^` | Elementwise multiply, divide, power |
| `'`, `.'` | Matrix transpose |

### Comparison & Logical
| Operator | Meaning |
| --- | --- |
| `==`, `!=` | Equality / inequality (numbers, arrays, **and strings**) |
| `<`, `<=`, `>`, `>=` | Ordering (numbers, arrays, **and strings**) |
| `&&`, `||` | Short-circuit logical AND / OR |
| `!` (or `~`) | Logical NOT |

> Note: Elementwise mask intersection uses `.*` (e.g., `(m_han .* not_big) > 0`), since `&` is not a binary operator.

### Assignment & Multi-Output Discard
```wisp
x = 1;
x += 2;   // also -=, *=, /=
A[0, :] += delta;

// Multi-output capture
[s, Vt] = gram_svd(X, 5);

// Discard unwanted outputs with `_` (or legacy `~`)
[_, best_idx] = max(scores);
```

---

## 6. Inclusive Ranges

Ranges are **inclusive** on both ends (see [Inclusive Ranges](ranges.md) for full details):

```wisp
0..4            // [0, 1, 2, 3, 4]
0..2..10        // [0, 2, 4, 6, 8, 10]
0..10 by 2      // [0, 2, 4, 6, 8, 10]
5..-1..0        // [5, 4, 3, 2, 1, 0]
```

---

## 7. Control Flow

```wisp
if x > 0
    disp('positive');
elseif x < 0
    disp('negative');
else
    disp('zero');
end

for i = 0..9
    if i == 5
        continue;
    end
    if i == 8
        break;
    end
end

while err > 1e-6
    err = err * 0.5;
end
```

---

## 8. Functions & Lambdas

Functions can return zero, one, or multiple outputs and can be declared anywhere in a file:

```wisp
// Single output
function u = unit_vec(v)
    u = v / norm(v);
end

// Multiple outputs
function [mu, sigma] = stats(x)
    mu = mean(x);
    sigma = std(x);
end

// No outputs (e.g., unit tests or side effects)
function test_unit_vec(ctx)
    u = unit_vec([3, 4]);
    assert(abs(norm(u) - 1.0) < 1e-9);
end
```

Anonymous lambdas and function handles are used with higher-order builtins like `gguf_rewrite` and `confirm`:

```wisp
scale = @(name) single(gguf_read(src, name) * 0.5);
r = gguf_rewrite(src, out, targets, 'Q8_0', scale);

assert(confirm(base, edited, 'confirmation', @accuracy));
```

---

## 9. Keywords

The 14 reserved keywords in Wisp are:

`function`, `end`, `if`, `elseif`, `else`, `for`, `while`, `break`, `continue`, `return`, `by`, `last`, `true`, `false`.
