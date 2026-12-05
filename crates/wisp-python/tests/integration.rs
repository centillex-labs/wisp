use wisp_python::{with_session_config, Config};
use wisp_runtime::{
    decoder::Model,
    net::{Arch, NetData},
    value::Value,
};

#[test]
fn authorized_io_roundtrip_and_environment_are_host_controlled() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let quoted = serde_json::to_string(path.to_str().unwrap()).unwrap();
    let mut config = Config {
        read_roots: vec![dir.path().to_owned()],
        write_roots: vec![dir.path().to_owned()],
        ..Config::default()
    };
    config.environment.insert("EXPLICIT".into(), "value".into());
    with_session_config(config,move|s|{
        s.execute(&format!("n=mlp([2,1]); n.W1[:]=2; wsave(n,{quoted}); loaded=wload({quoted}); assert loaded.W1 == n.W1; assert isfile({quoted})\nassert getenv('EXPLICIT') == 'value'\nassert getenv('PATH','missing') == 'missing'"))?;Ok(())
    }).unwrap();
    assert!(path.is_file());
    assert!(dir.path().join("model.patch.json").is_file());
    let quoted = serde_json::to_string(path.to_str().unwrap()).unwrap();
    with_session_config(Config::default(), move |s| {
        assert!(s.execute(&format!("wload({quoted})")).is_err());
        Ok(())
    })
    .unwrap();
}

#[cfg(unix)]
#[test]
fn symlink_targets_and_save_sidecars_cannot_escape_granted_roots() {
    use std::os::unix::fs::symlink;
    let allowed = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let secret = outside.path().join("secret");
    std::fs::write(&secret, "unchanged").unwrap();
    let output = allowed.path().join("model.safetensors");
    symlink(&secret, allowed.path().join("model.patch.json")).unwrap();
    let config = Config {
        write_roots: vec![allowed.path().to_owned()],
        ..Config::default()
    };
    let quoted = serde_json::to_string(output.to_str().unwrap()).unwrap();
    with_session_config(config, move |s| {
        let e = s
            .execute(&format!("wsave(mlp([1,1]),{quoted})"))
            .err()
            .unwrap();
        assert!(e.contains("denies"), "{e}");
        Ok(())
    })
    .unwrap();
    assert!(!output.exists());
    assert_eq!(std::fs::read_to_string(secret).unwrap(), "unchanged");
}

#[test]
fn tiny_native_decoder_capture_generation_scoring_and_weight_bindings() {
    let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../wisp-runtime/tests/data/qwen3");
    let config = Config {
        observation_budget: 5,
        read_roots: vec![fixture.clone()],
        max_host_calls: 10000,
        max_trace_events: 1000000,
        execution_seconds: 30,
        max_retained_elements: 1000000,
        ..Config::default()
    };
    with_session_config(config, move |s| {
        let model = Model::load(
            &fixture.join("model.safetensors"),
            &fixture.join("config.json"),
            &fixture.join("tokenizer.json"),
        )
        .map_err(|e| e.to_string())?;
        let mut net = NetData::new("fixture", Arch::Unknown);
        net.source = Some(fixture.join("model.safetensors").display().to_string());
        net.decoder = Some(model);
        s.set_value("model", Value::Net(net.into_ref()))?;
        s.execute(
            r#"
dataset('fit', ['a b', 'b a'])
dataset('held', ['a', 'b'], heldout=True)
captured = capture(model, 'fit')
head = token_head(model, ['3', '2'])
assert rows(head.W1) == 2
edited = with_head(model, head)
writers = read_weights(model, ['model.layers.0.mlp.down_proj.weight'])
writer_model = with_writers(model, writers)
text = gen(edited, 'fit', 1)
def grade(text):
    return 1
scores = score(edited, 'held', 1, grade)
assert scores.mean == 1
assert len(scores.texts) == 2
assert budget() == 2
"#,
        )?;
        assert_eq!(s.observations_used(), 3);
        Ok(())
    })
    .unwrap();
}

#[test]
fn native_ocr_graph_observations_and_live_weight_edits() {
    let config = Config {
        observation_budget: 2,
        execution_seconds: 30,
        ..Config::default()
    };
    with_session_config(config,|s|{
        let graph=serde_json::from_value(serde_json::json!({"version":1,"input":"input","output":"prob","weights":{"head":{"shape":[3,530]}},"nodes":[
            {"op":"AveragePool","in":["input"],"out":"pooled","attrs":{"kernel_shape":[48,1],"strides":[48,1]}},
            {"op":"Squeeze","in":["pooled"],"out":"squeezed","attrs":{"axes":[2]}},
            {"op":"Transpose","in":["squeezed"],"out":"features","attrs":{"perm":[0,2,1]}},
            {"op":"MatMul","in":["features","head"],"out":"logits","attrs":{}},
            {"op":"Softmax","in":["logits"],"out":"prob","attrs":{"axis":2}}
        ]})).map_err(|e|e.to_string())?;
        let mut model=NetData::new("ocr",Arch::OpenThai2(graph));
        model.parts.insert("head".into(),wisp_runtime::net::PartData::new(vec![3,530],"head"));model.snapshot_base();
        s.set_value("model",Value::Net(model.into_ref()))?;
        s.register_dataset("images",Value::Arr(wisp_runtime::tensor::Tensor::new(vec![2,3,48,16],vec![1.;2*3*48*16],wisp_runtime::tensor::Tag::Lit)),false)?;
        s.execute("y, states = run(model, 'images', nargout=2)\nassert y.shape() == (2,16,530)\ncandidate=copy(model)\ncandidate.head[0,1] += 1\nchanged=run(candidate,'images')\nassert norm(reshape(changed-y,1,numel(y))) > 0\nassert budget() == 0")?;
        Ok(())
    }).unwrap();
}

#[test]
fn legacy_transformer_and_namespace_indexing() {
    let config = Config {
        observation_budget: 3,
        max_host_calls: 10000,
        max_trace_events: 1000000,
        execution_seconds: 30,
        ..Config::default()
    };
    with_session_config(config, |s| {
        s.execute(
            r#"
m = transformer(vocab=['a','b'], ctx=4, layers=1, heads=1, d=2, ff=2)
m.L[0].attn.q[:] = eye(2)
assert m.L[0].attn.q == eye(2)
dataset('seqs', cells([[0], [1]]))
y = run(m, 'seqs')
assert y.shape() == (2, 2)
trace = tf(m, 'seqs')
assert budget() == 1
"#,
        )?;
        Ok(())
    })
    .unwrap();
}

#[test]
fn function_tests_discover_without_top_level_effects_and_keep_contexts_fresh() {
    with_session_config(Config::default(), |_| {
        let source = r#"
error('top-level must not execute')
def helper(t):
    t.fprintf('helper %d\n', 7)
def test_ok(t):
    assert t.name == 'test_ok'
    helper(t)
def test_fail(t):
    t.error('sticky failure')
    t.fprintf('still running\n')
def test_skip(t):
    t.skip('optional model')
    error('not reached')
def test_after(t):
    assert budget() == 0
"#;
        let results = wisp_python::testing::run("suite.py", source, &Config::default())?;
        assert_eq!(results.len(), 4);
        assert!(results[0].failures.is_empty());
        assert!(results[0].output.contains("helper 7"));
        assert_eq!(results[1].failures.len(), 1);
        assert!(results[1].output.contains("still running"));
        assert_eq!(results[2].skipped.as_deref(), Some("optional model"));
        assert!(results[2].failures.is_empty());
        assert!(results[3].failures.is_empty());
        Ok(())
    })
    .unwrap();
}

#[test]
fn native_and_python_callback_output_stays_in_order() {
    with_session_config(Config{observation_budget:2,..Config::default()},|s|{
        s.execute("def edit(dose):\n print('edit')\n m=mlp([1,1]); m.W1[:]=dose; m.b1[:]=0\n return m\ndef metric(m):\n return run(m,tensor([[1]]))\ncause('order',edit,[1,2],metric)")?;
        assert!(s.output().find("cause 'order': dose 1").unwrap()<s.output().rfind("edit").unwrap());Ok(())
    }).unwrap();
}

#[test]
fn trusted_activation_caches_and_dataset_storage_limits() {
    with_session_config(
        Config {
            observation_budget: 1,
            ..Config::default()
        },
        |s| {
            s.register_activations(
                "cache",
                Value::Arr(wisp_runtime::tensor::Tensor::row(vec![2., 3.])),
            )?;
            s.execute(
                "a=activations('cache'); assert a.values() == [2.,3.]; assert budget() == 0",
            )?;
            assert_eq!(s.observations_used(), 1);
            Ok(())
        },
    )
    .unwrap();
    with_session_config(
        Config {
            max_retained_elements: 8,
            ..Config::default()
        },
        |s| {
            s.execute("dataset('a', [1,2,3,4,5])")?;
            let error = s.execute("dataset('b', [1,2,3,4,5])").err().unwrap();
            assert!(error.contains("storage limit"), "{error}");
            Ok(())
        },
    )
    .unwrap();
}

#[test]
fn shape_growth_limits_and_foreign_callable_rejection() {
    for source in [
        "tensor([1], 2**62, 2**62)",
        "zeros(0, 10**12)",
        "transformer(vocab=[], ctx=0, layers=0, heads=1, d=10**12, ff=1)",
    ] {
        let source = source.to_owned();
        with_session_config(Config::default(), move |s| {
            assert!(s.execute(&source).is_err());
            Ok(())
        })
        .unwrap();
    }
    with_session_config(
        Config {
            max_retained_elements: 8,
            ..Config::default()
        },
        |s| {
            s.execute("a=zeros(1,1); b=zeros(1,1); a[4]=1")?;
            assert!(s.execute("b[4]=1").is_err());
            Ok(())
        },
    )
    .unwrap();
    with_session_config(Config::default(), |s| {
        let foreign = Value::Func(std::rc::Rc::new(wisp_runtime::value::FuncVal::Named(
            "getenv".into(),
        )));
        assert!(s.set_value("foreign", foreign).is_err());
        Ok(())
    })
    .unwrap();
}

#[test]
fn native_model_compilation_is_opt_in_and_edits_invalidate_cached_code() {
    with_session_config(Config::default(), |s| {
        assert!(s.execute("wisp.compile(mlp([1,1]))").is_err());
        Ok(())
    })
    .unwrap();
    let config = Config {
        allow_native_compile: true,
        observation_budget: 2,
        execution_seconds: 30,
        ..Config::default()
    };
    with_session_config(config,|s|{
        s.execute("m=mlp([1,1]); m.W1[:]=1; m.b1[:]=0; wisp.compile(m); assert run(m,tensor([[2]])) == 2; m.W1[:]=3; assert run(m,tensor([[2]])) == 6")?;
        assert_eq!(s.observations_used(),2);Ok(())
    }).unwrap();
}

#[test]
fn concatenation_cells_growth_and_inclusive_ranges() {
    with_session_config(Config::default(), |s| {
        s.execute(
            r#"
a = tensor([])
a[3] = 7
assert a.values() == [0., 0., 0., 7.]
assert irange(3, 0, -1).values() == [3., 2., 1., 0.]
assert irange(0, 1, .5).values() == [0., .5, 1.]
assert vstack([ones(1,2), zeros(1,2)]).values() == [1.,1.,0.,0.]
assert hstack([ones(2,1), zeros(2,1)]).values() == [1.,0.,1.,0.]
assert solve(eye(2), ones(2,3)).shape() == (2,3)
assert len(cells([[1],[2]])) == 2
assert a[:last(a)+1].values() == a.values()
"#,
        )?;
        Ok(())
    })
    .unwrap();
}
