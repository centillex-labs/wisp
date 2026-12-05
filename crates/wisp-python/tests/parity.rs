use wisp_python::{with_session_config, Config};

fn run(source: &str, budget: u64) {
    let source = source.to_owned();
    let config = Config {
        observation_budget: budget,
        max_host_calls: 10000,
        max_trace_events: 1000000,
        execution_seconds: 30,
        max_handles: 10000,
        max_retained_elements: 1000000,
        ..Config::default()
    };
    with_session_config(config, move |session| {
        session.execute(&source)?;
        Ok(())
    })
    .unwrap();
}

#[test]
fn numerics_operators_broadcasting_slices_and_multi_outputs() {
    run(
        r#"
a = tensor([[1, 2], [3, 4]])
assert sqrt(a * a) == a
assert (a + tensor([10, 20])).values() == [11., 22., 13., 24.]
assert (2 * a - a / 2).values() == [1.5, 3., 4.5, 6.]
assert (a ** 2).values() == [1., 4., 9., 16.]
assert abs(-a) == a
assert wisp.sum(a[:]) == 10
assert mean(a[:]) == 2.5
assert rows(a) == 2 and cols(a) == 2
v, idx = wisp.max(a, [], 2, nargout=2)
assert v.values() == [2., 4.] and idx.values() == [1., 1.]
a[1, :] += tensor([10, 20])
assert a.values() == [1., 2., 13., 24.]
a[:, 0] = 9
assert a.values() == [9., 2., 9., 24.]
assert a[-1] == 24
assert a[::-1].values() == [24., 9., 2., 9.]
assert a[0, :].shape() == (1, 2)
a[a > 9] = 0
assert a.values() == [9., 2., 9., 0.]
assert solve(eye(2), tensor([2, 4]).T).values() == [2., 4.]
assert kron(eye(2), ones(1, 2)).shape() == (2, 4)
assert reshape(linspace(0, 3, 4), 2, 2).values() == [0., 1., 2., 3.]
assert isequal(randn(2, 2, seed=3), randn(2, 2, seed=3))
assert wisp.all(a >= 0)
assert wisp.any(((a > 0) & (a < 5))[:])
assert wisp.sum((~(a > 0))[:]) == 1
"#,
        0,
    );
}

#[test]
fn model_parts_structs_cells_and_shared_references() {
    run(
        r#"
n = mlp([2, 2], 'linear')
n.W1 = eye(2)
n.b1[:] = 0
part = n.W1
part[0, 1] = 3
assert n.W1.values() == [1., 3., 0., 1.]
other = copy(n)
other.W1[0, :] *= 2
assert n.W1[0, 0] == 1 and other.W1[0, 0] == 2
assert list(names(n)) == ['W1', 'b1']
group = parts(n, 'W*')
group[0][1, 1] = 4
assert n.W1[1, 1] == 4
s = struct('nested', struct('x', 1), 'label', 'ok')
s.nested.x = 4
assert s.nested.x == 4 and s.label == 'ok'
c = cell(2)
c[0] = n
c[1] = 'label'
c[0].W1[0, 0] = 5
assert n.W1[0, 0] == 5 and c[1] == 'label'
assert isfield(s, 'nested')
assert 'label' in list(fieldnames(s))
"#,
        0,
    );
}

#[test]
fn observations_and_python_callbacks_share_one_budget() {
    run(
        r#"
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
"#,
        1,
    );
    run(
        r#"
m = mlp([1, 1], 'linear')
dataset('data', tensor([[1], [2]]))
def metric(model, items):
    return run(model, items)
gain, se = pair(m, copy(m), 'data', metric)
assert gain == 0 and se == 0
assert budget() == 0
"#,
        1,
    );
}

#[test]
fn cause_callbacks_can_construct_edit_and_observe_models() {
    run(
        r#"
def edit(dose):
    model = mlp([1, 1], 'linear')
    model.W1[:] = dose
    model.b1[:] = 0
    return model
def metric(model):
    return mean(run(model, tensor([[1], [2]])))
claim = cause('dose', edit, tensor([1, 2]), metric)
assert claim.best == 2
assert claim.scores.values() == [1.5, 3.]
assert budget() == 0
"#,
        2,
    );
}

#[test]
fn budget_provenance_and_callback_data_restrictions_survive_bridge() {
    for source in [
        "m=mlp([1,1]); run(m, tensor([[1]]))",
        "m=mlp([2,2]); x=m.W1 @ tensor([[1,0],[0,1]])",
        "budget(1)",
        "dataset('held', tensor([[1]]), heldout=True); run(mlp([1,1]), 'held')",
    ] {
        let source = source.to_owned();
        with_session_config(Config::default(), move |s| {
            assert!(s.execute(&source).is_err());
            Ok(())
        })
        .unwrap();
    }
    let config = Config {
        observation_budget: 1,
        ..Config::default()
    };
    with_session_config(config,|s|{
        let error=s.execute("m=mlp([1,1]); dataset('a', tensor([[1],[2]])); dataset('b', tensor([[3],[4]]))\ndef bad(model, items):\n return run(model, 'b')\npair(m,m,'a',bad)").err().unwrap();
        assert!(error.contains("E-FORBIDDEN"),"{error}");
        assert_eq!(s.observations_used(),1);
        assert!(!s.observation_log().is_empty());
        Ok(())
    }).unwrap();
}

#[test]
fn builtin_namespace_is_complete_and_python_builtins_are_not_shadowed() {
    let count = wisp_runtime::builtins::NAMES.len();
    run(&format!("assert len(wisp.capabilities()) == {count}\nassert sum([1,2,3]) == 6\nassert max([1,2]) == 2\nassert abs(-3) == 3\nassert wisp.pi > 3\nassert wisp.call('numel', tensor([1,2])) == 2\nassert wispy is wisp"),0);
}
