# Run: wisp examples/wispy_edit.py --budget 1
# All computations use the existing Rust engine; observations share one harness.
base = mlp([1, 1], 'linear')
base.W1[:] = 0
base.b1[:] = 0
candidate = copy(base)
candidate.W1[:] = 2

dataset('fresh', tensor([[1], [2]]))

def metric(model, items):
    return run(model, items)

assert confirm(base, candidate, 'fresh', metric)
assert budget() == 0
assert base.W1.values() == [0.0]
assert candidate.W1.values() == [2.0]
print('Confirmed edit with one observation; base model unchanged.')
