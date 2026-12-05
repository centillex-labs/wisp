//! Wispy's single bridge to Wisp runtime values and the shared observation harness.
use crate::{config::Config, Host};
use indexmap::IndexMap;
use rustpython_vm::{
    builtins::{PyBool, PyDict, PyFloat, PyInt, PyList, PySlice, PyStr, PyTuple},
    function::FuncArgs,
    scope::Scope,
    PyObjectRef, PyResult, VirtualMachine,
};
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    sync::{Arc, Mutex},
};
use wisp_runtime::{
    builtins,
    index::{self, Idx},
    interp::{err, write_part},
    net::Resolved,
    tensor::{Tag, Tensor},
    value::{FuncVal, Value},
    Interp,
};
use wisp_syntax::{ast::BinOp, Span};

include!("access.rs");
include!("construct.rs");

const SPAN: Span = Span { start: 0, end: 0 };
type Shared = Rc<RefCell<Bridge>>;
enum Slot {
    Owned(Value),
    Field(usize, String),
    Cell(usize, usize),
}
pub(crate) struct Bridge {
    slots: Vec<Slot>,
    pub(crate) interp: Option<Interp>,
    factory: Option<PyObjectRef>,
    output_host: Option<Arc<Mutex<Host>>>,
    pub(crate) config: Config,
    retained: usize,
    work: usize,
}
fn runtime() -> Interp {
    let mut i = Interp::new("<wispy>", "");
    i.echo = false;
    i
}
fn failure(vm: &VirtualMachine, e: impl ToString) -> rustpython_vm::builtins::PyBaseExceptionRef {
    vm.new_runtime_error(e.to_string())
}
fn diag(e: wisp_syntax::Diag) -> String {
    format!("{}: {}", e.code, e.message)
}

impl Bridge {
    pub(crate) fn new(config: Config) -> Shared {
        let mut interp = runtime();
        interp.harness.passes = Some(config.observation_budget);
        interp.harness.allow = config.allowed_observations.clone();
        interp.harness.protect = config.protected_parts.clone();
        interp.harness.test_sets = config.forbidden_datasets.clone();
        Rc::new(RefCell::new(Self {
            slots: vec![],
            interp: Some(interp),
            factory: None,
            output_host: None,
            config,
            retained: 0,
            work: 0,
        }))
    }
    fn value(&self, id: usize, depth: usize) -> Result<Value, String> {
        if depth > 100 {
            return Err("value reference depth limit exceeded".into());
        }
        match self.slots.get(id).ok_or("unknown Wispy value handle")? {
            Slot::Owned(v) => Ok(v.clone()),
            Slot::Field(parent, key) => match self.value(*parent, depth + 1)? {
                Value::Struct(s) => s.get(key).cloned().ok_or_else(|| format!("no field {key}")),
                _ => Err("field owner is no longer a struct".into()),
            },
            Slot::Cell(parent, index) => match self.value(*parent, depth + 1)? {
                Value::Cell(c) => c
                    .get(*index)
                    .cloned()
                    .ok_or_else(|| "cell index out of range".into()),
                _ => Err("index owner is no longer a cell".into()),
            },
        }
    }
    fn update(&mut self, id: usize, value: Value, depth: usize) -> Result<(), String> {
        if depth > 100 {
            return Err("value reference depth limit exceeded".into());
        }
        match self.slots.get(id).ok_or("unknown Wispy value handle")? {
            Slot::Owned(old) => {
                let old_size = self.check_value(old)?;
                let new_size = self.check_value(&value)?;
                let extra = new_size.saturating_sub(old_size);
                if extra
                    > self
                        .config
                        .max_retained_elements
                        .saturating_sub(self.retained)
                {
                    return Err("session tensor storage limit exceeded".into());
                }
                self.retained += extra;
                self.slots[id] = Slot::Owned(value);
                Ok(())
            }
            Slot::Field(parent, key) => {
                let (parent, key) = (*parent, key.clone());
                let Value::Struct(mut fields) = self.value(parent, depth + 1)? else {
                    return Err("not a struct".into());
                };
                Rc::make_mut(&mut fields).insert(key, value);
                self.update(parent, Value::Struct(fields), depth + 1)
            }
            Slot::Cell(parent, index) => {
                let (parent, index) = (*parent, *index);
                let Value::Cell(mut values) = self.value(parent, depth + 1)? else {
                    return Err("not a cell".into());
                };
                *Rc::make_mut(&mut values)
                    .get_mut(index)
                    .ok_or("cell index out of range")? = value;
                self.update(parent, Value::Cell(values), depth + 1)
            }
        }
    }
    fn check_value(&self, value: &Value) -> Result<usize, String> {
        fn count(v: &Value, cap: usize, depth: usize) -> Result<usize, String> {
            if depth > 100 {
                return Err("value nesting limit exceeded".into());
            }
            let dimensions = |dims: &[usize]| -> Result<(), String> {
                if dims.iter().any(|n| *n > cap) {
                    Err("tensor dimension limit exceeded".into())
                } else {
                    Ok(())
                }
            };
            let n = match v {
                Value::Func(f)
                    if matches!(f.as_ref(), FuncVal::Named(_) | FuncVal::Lambda { .. }) =>
                {
                    return Err(
                        "legacy Wisp callables cannot be exposed to restricted Python".into(),
                    );
                }
                Value::Arr(t) => {
                    dimensions(&t.shape)?;
                    t.numel()
                }
                Value::Part(net, part) => {
                    dimensions(&net.borrow().parts[part.as_ref()].shape)?;
                    0
                }
                Value::Net(net) => {
                    let net = net.borrow();
                    for part in net.parts.values() {
                        dimensions(&part.shape)?;
                    }
                    match &net.arch {
                        wisp_runtime::net::Arch::Mlp { sizes, .. } => dimensions(sizes)?,
                        wisp_runtime::net::Arch::Transformer(c) => dimensions(&[
                            c.d,
                            c.ctx,
                            c.ff,
                            c.layers,
                            c.heads,
                            c.head_dim,
                            c.vocab.len(),
                        ])?,
                        _ => {}
                    }
                    net.total_weights()
                        .checked_add(net.decoder.as_ref().map_or(0, |m| m.parameter_count()))
                        .ok_or("model size overflow")?
                }
                Value::Cell(c) => c.iter().try_fold(0usize, |n, v| {
                    n.checked_add(count(v, cap, depth + 1)?)
                        .ok_or_else(|| "value size overflow".to_owned())
                })?,
                Value::Struct(s) => s.values().try_fold(0usize, |n, v| {
                    n.checked_add(count(v, cap, depth + 1)?)
                        .ok_or_else(|| "value size overflow".to_owned())
                })?,
                _ => 0,
            };
            if n > cap {
                Err("tensor/value size limit exceeded".into())
            } else {
                Ok(n)
            }
        }
        count(value, self.config.max_tensor_elements, 0)
    }
    pub(crate) fn retain_value(&mut self, value: &Value) -> Result<(), String> {
        let n = self.check_value(value)?;
        if n > self
            .config
            .max_retained_elements
            .saturating_sub(self.retained)
        {
            return Err("session tensor storage limit exceeded".into());
        }
        self.retained += n;
        Ok(())
    }
    fn store(&mut self, slot: Slot) -> Result<usize, String> {
        if self.slots.len() >= self.config.max_handles {
            return Err("session handle limit exceeded".into());
        }
        if let Slot::Owned(ref v) = slot {
            self.retain_value(v)?;
        }
        let id = self.slots.len();
        self.slots.push(slot);
        Ok(id)
    }
    fn charge_work(&mut self, amount: usize) -> Result<(), String> {
        if amount > self.config.max_call_work
            || amount > self.config.max_total_work.saturating_sub(self.work)
        {
            return Err("session tensor work limit exceeded".into());
        }
        self.work += amount;
        Ok(())
    }
    fn flush_output(&mut self) -> Result<(), String> {
        let output = self
            .interp
            .as_mut()
            .map(|i| std::mem::take(&mut i.out))
            .unwrap_or_default();
        if output.is_empty() {
            return Ok(());
        }
        let mut host = self
            .output_host
            .as_ref()
            .ok_or("output host unavailable")?
            .lock()
            .unwrap();
        if output.len() > crate::MAX_OUTPUT_BYTES.saturating_sub(host.output_bytes) {
            host.exhausted = true;
            return Err("session output limit exceeded".into());
        }
        host.output_bytes += output.len();
        host.output.push_str(&output);
        Ok(())
    }
    pub(crate) fn clear(&mut self) {
        self.output_host.take();
        self.slots.clear();
        self.factory.take();
        self.interp.take();
    }
}

fn get(state: &Shared, id: usize, vm: &VirtualMachine) -> PyResult<Value> {
    state.borrow().value(id, 0).map_err(|e| failure(vm, e))
}
fn integer(obj: &PyObjectRef, vm: &VirtualMachine) -> PyResult<i64> {
    obj.try_index(vm)?.try_to_primitive(vm)
}
fn text(obj: &PyObjectRef, vm: &VirtualMachine) -> PyResult<String> {
    obj.downcast_ref::<PyStr>()
        .map(|s| s.to_string_lossy().into_owned())
        .ok_or_else(|| vm.new_type_error("expected a string"))
}
fn id(obj: &PyObjectRef, vm: &VirtualMachine) -> PyResult<usize> {
    usize::try_from(integer(obj, vm)?).map_err(|_| vm.new_value_error("negative value handle"))
}
fn wrap_slot(state: &Shared, slot: Slot, vm: &VirtualMachine) -> PyResult {
    let (handle, factory) = {
        let mut s = state.borrow_mut();
        let h = s.store(slot).map_err(|e| failure(vm, e))?;
        (
            h,
            s.factory
                .clone()
                .ok_or_else(|| failure(vm, "Wispy not initialized"))?,
        )
    };
    factory.call((handle,), vm)
}
pub(crate) fn to_python(state: &Shared, value: Value, vm: &VirtualMachine) -> PyResult {
    match value {
        Value::Nothing => Ok(vm.ctx.none()),
        Value::Str(s) => Ok(vm.ctx.new_str(s.as_ref()).into()),
        other => wrap_slot(state, Slot::Owned(other), vm),
    }
}
fn outputs(state: &Shared, values: Vec<Value>, vm: &VirtualMachine) -> PyResult {
    match values.len() {
        0 => Ok(vm.ctx.none()),
        1 => to_python(state, values.into_iter().next().unwrap(), vm),
        _ => Ok(vm
            .ctx
            .new_tuple(
                values
                    .into_iter()
                    .map(|v| to_python(state, v, vm))
                    .collect::<PyResult<Vec<_>>>()?,
            )
            .into()),
    }
}

fn from_python(
    state: &Shared,
    obj: &PyObjectRef,
    vm: &VirtualMachine,
    depth: usize,
) -> PyResult<Value> {
    if depth > 100 {
        return Err(failure(vm, "Python value nesting limit exceeded"));
    }
    if vm.is_none(obj) {
        return Ok(Value::Nothing);
    }
    if obj.downcast_ref::<PyBool>().is_some() {
        return Ok(Value::boolean(obj.try_to_bool(vm)?));
    }
    if let Some(v) = obj.downcast_ref::<PyInt>() {
        return Ok(Value::num(v.try_to_primitive::<i64>(vm)? as f64));
    }
    if let Some(v) = obj.downcast_ref::<PyFloat>() {
        return Ok(Value::num(v.to_f64()));
    }
    if let Some(v) = obj.downcast_ref::<PyStr>() {
        return Ok(Value::str(v.to_string_lossy()));
    }
    let sequence = if let Some(v) = obj.downcast_ref::<PyList>() {
        Some(v.borrow_vec().to_vec())
    } else {
        obj.downcast_ref::<PyTuple>().map(|v| v.as_slice().to_vec())
    };
    if let Some(sequence) = sequence {
        if sequence.len() > state.borrow().config.max_tensor_elements {
            return Err(failure(vm, "sequence size limit exceeded"));
        }
        let nested = sequence
            .iter()
            .any(|v| v.downcast_ref::<PyList>().is_some() || v.downcast_ref::<PyTuple>().is_some());
        let values = sequence
            .iter()
            .map(|v| from_python(state, v, vm, depth + 1))
            .collect::<PyResult<Vec<_>>>()?;
        if values.is_empty() {
            return Ok(Value::Arr(Tensor::empty()));
        }
        // Rectangular numeric sequences become row-major arrays; mixed/ragged
        // sequences become cells. Preserve provenance when stacking wrappers.
        if values.iter().all(|v| matches!(v, Value::Arr(_))) {
            let tensors = values
                .iter()
                .map(|v| {
                    if let Value::Arr(t) = v {
                        t
                    } else {
                        unreachable!()
                    }
                })
                .collect::<Vec<_>>();
            if tensors.iter().all(|t| t.shape == tensors[0].shape) {
                let n = tensors
                    .len()
                    .checked_mul(tensors[0].numel())
                    .ok_or_else(|| failure(vm, "tensor size overflow"))?;
                if n > state.borrow().config.max_tensor_elements {
                    return Err(failure(vm, "tensor size limit exceeded"));
                }
                let shape = if tensors[0].is_scalar() && !nested {
                    vec![1, tensors.len()]
                } else if tensors[0].shape.len() == 2 && tensors[0].rows() == 1 {
                    vec![tensors.len(), tensors[0].cols()]
                } else {
                    let mut s = vec![tensors.len()];
                    s.extend(&tensors[0].shape);
                    s
                };
                let tag = tensors.iter().map(|t| t.tag).max().unwrap_or(Tag::Lit);
                let mut tensor = Tensor::new(
                    shape,
                    tensors
                        .iter()
                        .flat_map(|t| t.data.iter().copied())
                        .collect(),
                    tag,
                );
                tensor.logical = tensors.iter().all(|t| t.logical);
                return Ok(Value::Arr(tensor));
            }
        }
        return Ok(Value::cell(values));
    }
    if let Some(dict) = obj.downcast_ref::<PyDict>() {
        let items = dict.items_vec();
        if items.len() > state.borrow().config.max_handles {
            return Err(failure(vm, "struct size limit exceeded"));
        }
        let mut fields = IndexMap::new();
        for (k, v) in items {
            fields.insert(text(&k, vm)?, from_python(state, &v, vm, depth + 1)?);
        }
        return Ok(Value::strukt(fields));
    }
    if let Ok(handle) = obj.get_attr("_wispy_id", vm) {
        return get(state, id(&handle, vm)?, vm);
    }
    if obj.is_callable() {
        let weak = Rc::downgrade(state);
        let callback = obj.clone();
        return Ok(Value::Func(Rc::new(FuncVal::Host(Rc::new(
            move |interp, args, nargout, span| {
                callback_call(&weak, &callback, interp, args, nargout, span)
            },
        )))));
    }
    Err(vm.new_type_error("value cannot be passed to the Wisp runtime"))
}

fn callback_call(
    weak: &Weak<RefCell<Bridge>>,
    callback: &PyObjectRef,
    interp: &mut Interp,
    args: Vec<Value>,
    nargout: usize,
    span: Span,
) -> wisp_runtime::interp::R<Vec<Value>> {
    let state = weak
        .upgrade()
        .ok_or_else(|| err("E-CALLBACK", "Wispy session closed", span))?;
    // Temporarily return the SAME interpreter to the bridge so nested Python
    // callbacks can invoke run()/score()/etc. No cloned/reset harness, no unsafe alias.
    if state.borrow().interp.is_some() {
        return Err(err("E-CALLBACK", "invalid callback nesting", span));
    }
    state.borrow_mut().interp = Some(std::mem::replace(interp, runtime()));
    let result = rustpython_vm::vm::thread::try_with_current_vm(|vm| {
        let result = (|| -> PyResult<Vec<Value>> {
            state
                .borrow_mut()
                .flush_output()
                .map_err(|e| failure(vm, e))?;
            let args = args
                .into_iter()
                .map(|v| to_python(&state, v, vm))
                .collect::<PyResult<Vec<_>>>()?;
            let output = callback.call(FuncArgs::from(args), vm)?;
            if nargout > 1 {
                if let Some(tuple) = output.downcast_ref::<PyTuple>() {
                    return tuple
                        .as_slice()
                        .iter()
                        .map(|v| from_python(&state, v, vm, 0))
                        .collect();
                }
            }
            Ok(vec![from_python(&state, &output, vm, 0)?])
        })();
        result.map_err(|e| err("E-CALLBACK", crate::exception(vm, &e), span))
    })
    .unwrap_or_else(|| Err(err("E-CALLBACK", "no embedded Python VM is active", span)));
    *interp = state
        .borrow_mut()
        .interp
        .take()
        .expect("callback must restore interpreter ownership");
    result
}

fn with_runtime<T>(
    state: &Shared,
    vm: &VirtualMachine,
    f: impl FnOnce(&mut Interp) -> Result<T, String>,
) -> PyResult<T> {
    let mut interp = state
        .borrow_mut()
        .interp
        .take()
        .ok_or_else(|| failure(vm, "runtime re-entry without callback handoff"))?;
    let result = f(&mut interp);
    state.borrow_mut().interp = Some(interp);
    result.map_err(|e| failure(vm, e))
}

fn authorize(state: &Shared, name: &str, args: &mut [Value]) -> Result<Option<Vec<Value>>, String> {
    let s = state.borrow();
    let config = &s.config;
    let path_arg = |i: usize, args: &mut [Value], write: bool| -> Result<String, String> {
        let path = args
            .get(i)
            .and_then(Value::as_str)
            .ok_or("path argument must be a string")?;
        let checked = config.path(path, write)?;
        args[i] = Value::str(&checked);
        Ok(checked)
    };
    match name {
        "getenv" => {
            if !(1..=2).contains(&args.len()) {
                return Err("getenv expects a name and optional default".into());
            }
            let name = args[0]
                .as_str()
                .ok_or("environment name must be a string")?;
            let fallback = args
                .get(1)
                .map(|v| v.as_str().ok_or("default must be a string"))
                .transpose()?
                .unwrap_or("");
            return Ok(Some(vec![Value::str(
                config
                    .environment
                    .get(name)
                    .map(String::as_str)
                    .unwrap_or(fallback),
            )]));
        }
        "wload" => {
            let p = path_arg(0, args, false)?;
            let side = format!("{p}.wisp.json");
            if std::path::Path::new(&side).symlink_metadata().is_ok() {
                config.path(&side, false)?;
            }
        }
        "isfile" | "gguf_names" | "gguf_type" | "gguf_size" | "gguf_meta" | "gguf_read" => {
            path_arg(0, args, false)?;
        }
        "gguf_rewrite" => {
            path_arg(0, args, false)?;
            let p = path_arg(1, args, true)?;
            config.path(&format!("{p}.partial"), true)?;
        }
        "read_weights" if !config.allow_huggingface => {
            let Some(Value::Net(n)) = args.first() else {
                return Err("read_weights needs a model".into());
            };
            let n = n.borrow();
            let source = n
                .source
                .as_deref()
                .ok_or("model has no source checkpoint")?;
            let path = config.path(source, false)?;
            let side = format!("{path}.wisp.json");
            if std::path::Path::new(&side).symlink_metadata().is_ok() {
                config.path(&side, false)?;
            }
        }
        "wsave" => {
            let p = path_arg(1, args, true)?;
            config.path(&format!("{p}.wisp.json"), true)?;
            config.path(
                &(p.trim_end_matches(".safetensors").to_owned() + ".patch.json"),
                true,
            )?;
        }
        "hf_download" | "hf_model" if !config.allow_huggingface => {
            return Err("host policy denies Hugging Face cache/network access".into())
        }
        "compile" if !config.allow_native_compile => {
            return Err("host policy denies native compiler execution".into())
        }
        "budget" if !args.is_empty() => {
            let requested = scalar(&args[0])?;
            let cap = s
                .interp
                .as_ref()
                .and_then(|i| i.harness.passes)
                .unwrap_or(config.observation_budget);
            if requested > cap as f64 {
                return Err("observation budget cannot be increased by Python".into());
            }
        }
        _ => {}
    }
    Ok(None)
}
fn scalar(value: &Value) -> Result<f64, String> {
    match value {
        Value::Arr(t) => t.scalar_value().ok_or_else(|| "expected a scalar".into()),
        _ => Err("expected a scalar".into()),
    }
}
fn dimension(v: &Value) -> Result<usize, String> {
    let n = scalar(v)?;
    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > usize::MAX as f64 {
        Err("invalid dimension".into())
    } else {
        Ok(n as usize)
    }
}
fn product(dims: &[usize]) -> Result<usize, String> {
    dims.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d).ok_or_else(|| "shape/work overflow".into())
    })
}
fn dims(args: &[Value]) -> Result<Vec<usize>, String> {
    if let Some(Value::Arr(t)) = args.first() {
        if !t.is_scalar() {
            return t.data.iter().map(|&n| dimension(&Value::num(n))).collect();
        }
    }
    let mut d = args
        .iter()
        .take_while(|v| !matches!(v, Value::Str(_)))
        .map(dimension)
        .collect::<Result<Vec<_>, _>>()?;
    if d.len() == 1 {
        d.push(d[0]);
    }
    if d.is_empty() {
        d = vec![1, 1];
    }
    Ok(d)
}
fn preflight(state: &Shared, name: &str, args: &[Value]) -> Result<(), String> {
    let s = state.borrow();
    let cap = s.config.max_tensor_elements;
    for v in args {
        s.check_value(v)?;
    }
    let tensor_size = |v: &Value| -> Result<usize, String> {
        match v {
            Value::Arr(t) => Ok(t.numel()),
            Value::Part(n, p) => Ok(n.borrow().parts[p.as_ref()].data.len()),
            _ => Ok(1),
        }
    };
    let n = match name {
        "zeros" | "ones" | "eye" | "rand" | "randn" => product(&dims(args)?)?,
        "cell" => args.first().map(dimension).transpose()?.unwrap_or(0),
        "reshape" => product(&dims(args.get(1..).unwrap_or(&[]))?)?,
        "linspace" if args.len() >= 3 => dimension(&args[2])?,
        "repmat" if args.len() >= 2 => tensor_size(&args[0])?
            .checked_mul(product(&dims(&args[1..])?)?)
            .ok_or("shape overflow")?,
        "kron" if args.len() >= 2 => tensor_size(&args[0])?
            .checked_mul(tensor_size(&args[1])?)
            .ok_or("shape overflow")?,
        "mlp" => {
            let Some(Value::Arr(t)) = args.first() else {
                return Err("mlp needs numeric sizes".into());
            };
            let sizes = t
                .data
                .iter()
                .map(|&v| dimension(&Value::num(v)))
                .collect::<Result<Vec<_>, _>>()?;
            if sizes
                .iter()
                .any(|n| *n > state.borrow().config.max_tensor_elements)
            {
                return Err("model dimension limit exceeded".into());
            }
            if sizes.contains(&0) {
                return Err("mlp sizes must be positive".into());
            }
            sizes
                .windows(2)
                .try_fold(0usize, |sum, p| {
                    sum.checked_add(p[0].checked_mul(p[1])?.checked_add(p[1])?)
                })
                .ok_or("model size overflow")?
        }
        "transformer" => {
            let opts = args
                .chunks(2)
                .filter_map(|p| {
                    if p.len() == 2 {
                        Some((p[0].as_str()?, &p[1]))
                    } else {
                        None
                    }
                })
                .collect::<std::collections::HashMap<_, _>>();
            let d = opts
                .get("d")
                .map(|v| dimension(v))
                .transpose()?
                .unwrap_or(0);
            let h = opts
                .get("heads")
                .map(|v| dimension(v))
                .transpose()?
                .unwrap_or(0);
            if d == 0 || h == 0 {
                return Err("transformer d and heads must be positive".into());
            }
            let ff = opts
                .get("ff")
                .map(|v| dimension(v))
                .transpose()?
                .unwrap_or(0);
            let l = opts
                .get("layers")
                .map(|v| dimension(v))
                .transpose()?
                .unwrap_or(0);
            let c = opts
                .get("ctx")
                .map(|v| dimension(v))
                .transpose()?
                .unwrap_or(0);
            let hd = opts
                .get("head_dim")
                .map(|v| dimension(v))
                .transpose()?
                .unwrap_or(d / h);
            let vocab = match opts.get("vocab") {
                Some(Value::Cell(v)) => v.len(),
                Some(Value::Str(_)) => 1,
                _ => 0,
            };
            if [d, h, hd, l, ff, c, vocab]
                .iter()
                .any(|n| *n > state.borrow().config.max_tensor_elements)
            {
                return Err("model dimension limit exceeded".into());
            }
            product(&[l, d, h, hd, 4])?
                .checked_add(product(&[l, d, ff, 2])?)
                .and_then(|n| n.checked_add(product(&[l, ff.checked_add(d)?]).ok()?))
                .and_then(|n| n.checked_add(product(&[d, vocab, 2]).ok()?))
                .and_then(|n| n.checked_add(product(&[c, d]).ok()?))
                .ok_or("model size overflow")?
        }
        _ => 0,
    };
    if n > cap {
        return Err("tensor/model size limit exceeded".into());
    }
    drop(s);
    if n > 0 {
        state.borrow_mut().charge_work(n)?;
    }
    Ok(())
}

fn call_builtin(
    state: &Shared,
    name: &str,
    mut args: Vec<Value>,
    nargout: usize,
    vm: &VirtualMachine,
) -> PyResult {
    if !builtins::exists(name) {
        return Err(failure(vm, "unknown Wisp capability"));
    }
    if nargout > 16 {
        return Err(failure(vm, "at most 16 outputs may be requested"));
    }
    let special = authorize(state, name, &mut args).map_err(|e| failure(vm, e))?;
    if let Some(values) = special {
        return outputs(state, values, vm);
    }
    preflight(state, name, &args).map_err(|e| failure(vm, e))?;
    if matches!(name, "dataset" | "activations") && args.len() >= 2 {
        state
            .borrow_mut()
            .retain_value(&args[1])
            .map_err(|e| failure(vm, e))?;
    }
    let values = with_runtime(state, vm, |i| {
        builtins::call(i, name, args, nargout, SPAN).map_err(diag)
    })?;
    outputs(state, values, vm)
}

pub(crate) fn install(
    state: &Shared,
    host: &Arc<Mutex<Host>>,
    scope: &Scope,
    vm: &VirtualMachine,
) -> PyResult<()> {
    state.borrow_mut().output_host = Some(host.clone());
    for name in [
        "_wispy_call",
        "_wispy_tensor",
        "_wispy_binary",
        "_wispy_unary",
        "_wispy_field",
        "_wispy_setfield",
        "_wispy_getitem",
        "_wispy_setitem",
        "_wispy_values",
        "_wispy_shape",
        "_wispy_len",
        "_wispy_bool",
        "_wispy_scalar",
        "_wispy_index",
        "_wispy_repr",
        "_wispy_invoke",
        "_wispy_cells",
        "_wispy_concat",
        "_wispy_range",
    ] {
        let weak = Rc::downgrade(state);
        let host = host.clone();
        let func = vm.new_function(
            name,
            move |args: FuncArgs, vm: &VirtualMachine| -> PyResult {
                let state = weak
                    .upgrade()
                    .ok_or_else(|| failure(vm, "Wispy session closed"))?;
                {
                    crate::charge(&mut host.lock().unwrap(), vm)?;
                }
                let result = dispatch(&state, name, args, vm);
                // Interp captures native output; merge into the same bounded stream as print.
                state
                    .borrow_mut()
                    .flush_output()
                    .map_err(|e| failure(vm, e))?;
                result
            },
        );
        scope.globals.set_item(name, func.into(), vm)?;
    }
    scope.globals.set_item(
        "_wispy_names",
        vm.ctx
            .new_tuple(
                builtins::NAMES
                    .iter()
                    .map(|&s| vm.ctx.new_str(s).into())
                    .collect(),
            )
            .into(),
        vm,
    )?;
    Ok(())
}
pub(crate) fn finish(state: &Shared, scope: &Scope, vm: &VirtualMachine) -> PyResult<()> {
    state.borrow_mut().factory = Some(scope.globals.get_item("_WispValue", vm)?);
    Ok(())
}

fn dispatch(state: &Shared, name: &str, args: FuncArgs, vm: &VirtualMachine) -> PyResult {
    if !args.kwargs.is_empty() {
        return Err(vm.new_type_error("internal bridge accepts positional arguments"));
    }
    let a = &args.args;
    let arity = match name {
        "_wispy_call" | "_wispy_binary" | "_wispy_setfield" | "_wispy_setitem" | "_wispy_range" => {
            3
        }
        "_wispy_tensor" | "_wispy_field" | "_wispy_getitem" | "_wispy_unary" | "_wispy_invoke"
        | "_wispy_concat" => 2,
        _ => 1,
    };
    if a.len() != arity {
        return Err(vm.new_type_error("invalid bridge arity"));
    }
    if name == "_wispy_call" {
        let name = text(&a[0], vm)?;
        let positional = a[1]
            .downcast_ref::<PyTuple>()
            .ok_or_else(|| vm.new_type_error("expected argument tuple"))?;
        let kwargs = a[2]
            .downcast_ref::<PyDict>()
            .ok_or_else(|| vm.new_type_error("expected options dictionary"))?;
        let mut values = positional
            .as_slice()
            .iter()
            .map(|v| from_python(state, v, vm, 0))
            .collect::<PyResult<Vec<_>>>()?;
        let mut nargout = 1;
        for (k, v) in kwargs.items_vec() {
            let k = text(&k, vm)?;
            if k == "nargout" {
                nargout = id(&v, vm)?;
            } else {
                values.push(Value::str(k));
                values.push(from_python(state, &v, vm, 0)?);
            }
        }
        return call_builtin(state, &name, values, nargout, vm);
    }
    if name == "_wispy_tensor" {
        let value = from_python(state, &a[0], vm, 0)?;
        let mut t = with_runtime(state, vm, |i| i.to_arr(value, SPAN).map_err(diag))?;
        if !vm.is_none(&a[1]) {
            let Value::Arr(shape) = from_python(state, &a[1], vm, 0)? else {
                return Err(vm.new_type_error("shape must be numeric"));
            };
            let shape = shape
                .data
                .iter()
                .map(|&x| dimension(&Value::num(x)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| failure(vm, e))?;
            let size = product(&shape).map_err(|e| failure(vm, e))?;
            if shape.len() > 16 || size > state.borrow().config.max_tensor_elements {
                return Err(failure(vm, "tensor shape limit exceeded"));
            }
            t = t.reshape(shape).map_err(|e| failure(vm, e))?;
        }
        return to_python(state, Value::Arr(t), vm);
    }
    if name == "_wispy_binary" {
        let op = text(&a[0], vm)?;
        let left = from_python(state, &a[1], vm, 0)?;
        let right = from_python(state, &a[2], vm, 0)?;
        return binary(state, &op, left, right, vm);
    }
    if matches!(name, "_wispy_cells" | "_wispy_concat" | "_wispy_range") {
        return construct(state, name, a, vm);
    }
    let handle = id(&a[0], vm)?;
    let value = get(state, handle, vm)?;
    match name {
        "_wispy_field" => field(state, handle, value, &text(&a[1], vm)?, vm),
        "_wispy_setfield" => {
            let v = from_python(state, &a[2], vm, 0)?;
            setfield(state, handle, value, &text(&a[1], vm)?, v, vm)?;
            Ok(vm.ctx.none())
        }
        "_wispy_getitem" => getitem(state, handle, value, &a[1], vm),
        "_wispy_setitem" => {
            let v = from_python(state, &a[2], vm, 0)?;
            setitem(state, handle, value, &a[1], v, vm)?;
            Ok(vm.ctx.none())
        }
        "_wispy_unary" => {
            let op = text(&a[1], vm)?;
            if op == "neg" {
                return binary(state, "mul", Value::num(-1.0), value, vm);
            }
            let t = with_runtime(state, vm, |i| i.to_arr(value, SPAN).map_err(diag))?;
            let result = match op.as_str() {
                "transpose" => t.transpose().map_err(|e| failure(vm, e))?,
                "abs" => t.map(f64::abs),
                "invert" => {
                    let mut r = t.map(|x| if x == 0.0 { 1.0 } else { 0.0 });
                    r.logical = true;
                    r
                }
                _ => return Err(failure(vm, "unknown unary operation")),
            };
            to_python(state, Value::Arr(result), vm)
        }
        "_wispy_bool" => Ok(vm
            .ctx
            .new_bool(with_runtime(state, vm, |i| {
                i.truthy(&value, SPAN).map_err(diag)
            })?)
            .into()),
        "_wispy_repr" => Ok(vm
            .ctx
            .new_str(with_runtime(state, vm, |i| {
                Ok(builtins::display(i, &value))
            })?)
            .into()),
        "_wispy_len" => {
            let n = match value {
                Value::Cell(c) => c.len(),
                Value::Struct(s) => s.len(),
                Value::Group(g) => g.len(),
                Value::Path(n, p) => n.borrow().sub_indices(&p).len(),
                v => with_runtime(state, vm, |i| {
                    i.to_arr(v, SPAN).map(|t| t.numel()).map_err(diag)
                })?,
            };
            Ok(vm.ctx.new_int(n).into())
        }
        "_wispy_shape" | "_wispy_values" | "_wispy_scalar" | "_wispy_index" => {
            let t = with_runtime(state, vm, |i| i.to_arr(value, SPAN).map_err(diag))?;
            if name == "_wispy_index" {
                let x = t
                    .scalar_value()
                    .ok_or_else(|| vm.new_type_error("index must be scalar"))?;
                if !x.is_finite() || x.fract() != 0.0 || x < i64::MIN as f64 || x >= i64::MAX as f64
                {
                    return Err(vm.new_type_error("index must be an exact integer"));
                }
                return Ok(vm.ctx.new_int(x as i64).into());
            }
            match name {
                "_wispy_shape" => Ok(vm
                    .ctx
                    .new_tuple(t.shape.iter().map(|&d| vm.ctx.new_int(d).into()).collect())
                    .into()),
                "_wispy_scalar" => Ok(vm
                    .ctx
                    .new_float(
                        t.scalar_value()
                            .ok_or_else(|| vm.new_type_error("expected a scalar tensor"))?,
                    )
                    .into()),
                _ => Ok(vm
                    .ctx
                    .new_list(t.data.iter().map(|&x| vm.ctx.new_float(x).into()).collect())
                    .into()),
            }
        }
        "_wispy_invoke" => {
            let Value::Func(func) = value else {
                return Err(vm.new_type_error("not a function"));
            };
            let args = a[1]
                .downcast_ref::<PyTuple>()
                .ok_or_else(|| vm.new_type_error("expected tuple"))?
                .as_slice()
                .iter()
                .map(|a| from_python(state, a, vm, 0))
                .collect::<PyResult<Vec<_>>>()?;
            let out = with_runtime(state, vm, |i| {
                i.call_value(&func, args, 1, SPAN).map_err(diag)
            })?;
            outputs(state, out, vm)
        }
        _ => Err(failure(vm, "unknown bridge operation")),
    }
}
