# Run: wisp test examples/wispy_tests.py --budget 1

def test_tensor_edit(t):
    a = tensor([[1, 2], [3, 4]])
    a[1, :] += tensor([10, 20])
    assert a.values() == [1.0, 2.0, 13.0, 24.0]
    assert (eye(2) @ a).values() == a.values()
    t.fprintf('tensor editing passed\n')

def test_model_edit(t):
    model = mlp([1, 1], 'linear')
    model.W1[:] = 2
    model.b1[:] = 0
    assert run(model, tensor([[3]])) == 6
    assert budget() == 0

def test_fresh_budget(t):
    assert budget() == 1
