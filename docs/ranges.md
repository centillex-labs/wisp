# Inclusive ranges

Wisp supports three range spellings:

```wisp
start..end             // implicit step +1
start..end by step     // explicit step
start..step..end       // explicit step, equivalent to the preceding form
```

The three-part form puts the **step in the middle**, not the end. All forms use
scalar operands. Values start at `start`, advance by `step`, and stop before
passing `end`. The endpoint is included when the progression reaches it.

```wisp
assert(isequal(0..2..6, [0 2 4 6]));
assert(isequal(5..-2..0, [5 3 1]));
assert(isequal(0..0.25..1, [0 0.25 0.5 0.75 1]));
assert(isequal(5..-2..0, 5..0 by -2));
```

As with existing ranges, floating-point endpoint calculations use the runtime's
small rounding tolerance. This is a numeric progression, not a Python-exclusive
slice and not a generator.

## Descending loops and indexing

```wisp
for t=T-1..-1..0
    labels[t]=seq[j];
    j=back[t,j];
end

x=[10 20 30 40 50];
assert(isequal(x[4..-2..0], [50 30 10]));
```

Arithmetic binds more tightly than `..`, so `T-1` is the start expression and
`-1` is the step. Parenthesized scalar expressions can be used for each operand.
Ranges work as array values, matrix-literal components, indices, and loop inputs
in the interpreter/kernel. Native scalar JIT supports them in its existing
scalar `for` loop subset; this does not add native array/indexing support.

## Empty and invalid ranges

- A step pointing away from the endpoint produces an empty range:
  `0..-1..3` and `3..1..0` are empty.
- Two-part ranges still default to **+1**, even for descending endpoints:
  `3..0` is empty. Use `3..-1..0` or `3..0 by -1` to count down.
- Equal endpoints produce one value for either nonzero step direction.
- A zero step or nonscalar operand raises `E-SHAPE`.
- Mixed/chained forms such as `1..2..3 by 4` or `1..2..3..4` raise `E-PARSE`.

Both explicit-step spellings lower to the existing `Range(start,end,step)` AST.
The existing range evaluator, provenance propagation, indexing behavior, and
native loop code generation are reused rather than implemented separately.
