// Included in bridge.rs: value operations all share its interpreter and policy.
fn binary(state: &Shared, op: &str, left: Value, right: Value, vm: &VirtualMachine) -> PyResult {
    let operation = match op {
        "add" => BinOp::Add,
        "sub" => BinOp::Sub,
        "mul" => BinOp::ElMul,
        "div" => BinOp::ElDiv,
        "pow" => BinOp::ElPow,
        "matmul" => BinOp::MatMul,
        "solve" => BinOp::LeftDiv,
        "eq" => BinOp::Eq,
        "ne" => BinOp::Ne,
        "lt" => BinOp::Lt,
        "le" => BinOp::Le,
        "gt" => BinOp::Gt,
        "ge" => BinOp::Ge,
        "and" | "or" => BinOp::Add,
        _ => return Err(failure(vm, "unknown tensor operator")),
    };
    if !matches!(left, Value::Net(_)) && !matches!(right, Value::Net(_)) {
        let (a, b) = with_runtime(state, vm, |i| {
            Ok((
                i.to_arr(left.clone(), SPAN).map_err(diag)?,
                i.to_arr(right.clone(), SPAN).map_err(diag)?,
            ))
        })?;
        let shape = if op == "solve" {
            vec![a.cols(), b.cols()]
        } else if op == "matmul" && !a.is_scalar() && !b.is_scalar() {
            vec![a.rows(), b.cols()]
        } else {
            wisp_runtime::tensor::broadcast_shape(&a.shape, &b.shape)
                .ok_or_else(|| failure(vm, "incompatible tensor shapes"))?
        };
        let n = product(&shape).map_err(|e| failure(vm, e))?;
        if n > state.borrow().config.max_tensor_elements {
            return Err(failure(vm, "broadcast/output size limit exceeded"));
        }
        let work = if op == "matmul" {
            product(&[a.rows(), a.cols(), b.cols()])
        } else if op == "solve" {
            product(&[a.rows(), a.rows(), a.rows().saturating_add(b.cols())])
        } else {
            Ok(n)
        }
        .map_err(|e| failure(vm, e))?;
        state
            .borrow_mut()
            .charge_work(work)
            .map_err(|e| failure(vm, e))?;
        if op == "and" || op == "or" {
            let mut out = a
                .zip(&b, |x, y| {
                    if if op == "and" {
                        x != 0.0 && y != 0.0
                    } else {
                        x != 0.0 || y != 0.0
                    } {
                        1.0
                    } else {
                        0.0
                    }
                })
                .map_err(|e| failure(vm, e))?;
            out.logical = true;
            return to_python(state, Value::Arr(out), vm);
        }
    }
    let value = with_runtime(state, vm, |i| {
        i.binop(operation, left, right, SPAN).map_err(diag)
    })?;
    to_python(state, value, vm)
}
fn public_field(name: &str, vm: &VirtualMachine) -> PyResult<()> {
    if name.starts_with('_') {
        Err(failure(vm, "private fields are not available"))
    } else {
        Ok(())
    }
}
fn field(state: &Shared, handle: usize, value: Value, name: &str, vm: &VirtualMachine) -> PyResult {
    public_field(name, vm)?;
    if let Value::Struct(fields) = &value {
        let v = fields
            .get(name)
            .ok_or_else(|| failure(vm, format!("no field {name}")))?;
        return if matches!(v, Value::Str(_) | Value::Nothing) {
            to_python(state, v.clone(), vm)
        } else {
            wrap_slot(state, Slot::Field(handle, name.into()), vm)
        };
    }
    let v = with_runtime(state, vm, |i| i.field(value, name, SPAN).map_err(diag))?;
    to_python(state, v, vm)
}
fn setfield(
    state: &Shared,
    handle: usize,
    owner: Value,
    name: &str,
    value: Value,
    vm: &VirtualMachine,
) -> PyResult<()> {
    public_field(name, vm)?;
    match owner {
        Value::Struct(mut fields) => {
            Rc::make_mut(&mut fields).insert(name.into(), value);
            state
                .borrow_mut()
                .update(handle, Value::Struct(fields), 0)
                .map_err(|e| failure(vm, e))
        }
        owner @ (Value::Net(_) | Value::Path(..)) => {
            let part = with_runtime(state, vm, |i| i.field(owner, name, SPAN).map_err(diag))?;
            let Value::Part(net, path) = part else {
                return Err(failure(vm, "only existing model parts can be assigned"));
            };
            let tensor = with_runtime(state, vm, |i| i.to_arr(value, SPAN).map_err(diag))?;
            let mut net = net.borrow_mut();
            let part = net
                .parts
                .get_mut(path.as_ref())
                .ok_or_else(|| failure(vm, "missing model part"))?;
            let shape = part.tensor().shape;
            let n = part.data.len();
            write_part(part, &shape, &[Idx::All(n)], &tensor).map_err(|e| failure(vm, e))?;
            net.native = None;
            Ok(())
        }
        _ => Err(vm.new_type_error("fields can only be assigned on structs and models")),
    }
}
fn scalar_index(
    state: &Shared,
    obj: &PyObjectRef,
    dim: usize,
    vm: &VirtualMachine,
) -> PyResult<usize> {
    let v = from_python(state, obj, vm, 0)?;
    let n = scalar(&v).map_err(|e| failure(vm, e))?;
    if !n.is_finite() || n.fract() != 0.0 {
        return Err(vm.new_index_error("index must be an integer"));
    }
    let n = if n < 0.0 { dim as f64 + n } else { n };
    if n < 0.0 || n >= dim as f64 {
        return Err(vm.new_index_error("index out of range"));
    }
    Ok(n as usize)
}
fn axis_index(state: &Shared, obj: &PyObjectRef, dim: usize, vm: &VirtualMachine) -> PyResult<Idx> {
    axis_index_mode(state, obj, dim, false, vm)
}
fn axis_index_mode(
    state: &Shared,
    obj: &PyObjectRef,
    dim: usize,
    grow: bool,
    vm: &VirtualMachine,
) -> PyResult<Idx> {
    if let Some(slice) = obj.downcast_ref::<PySlice>() {
        let number = |obj: Option<&PyObjectRef>| -> PyResult<Option<i64>> {
            obj.filter(|v| !vm.is_none(v))
                .map(|v| integer(v, vm))
                .transpose()
        };
        let step = number(slice.step.as_ref())?.unwrap_or(1);
        if step == 0 {
            return Err(vm.new_value_error("slice step cannot be zero"));
        }
        let len = i64::try_from(dim).map_err(|_| failure(vm, "dimension too large"))?;
        let start = number(slice.start.as_ref())?;
        let stop = number(Some(&slice.stop))?;
        if step == 1 && start.is_none() && stop.is_none() {
            return Ok(Idx::All(dim));
        }
        let norm = |x: i64| {
            let x = if x < 0 { x.saturating_add(len) } else { x };
            if step < 0 {
                x.clamp(-1, len - 1)
            } else {
                x.clamp(0, len)
            }
        };
        let mut at = start
            .map(norm)
            .unwrap_or(if step < 0 { len - 1 } else { 0 });
        let stop = stop.map(norm).unwrap_or(if step < 0 { -1 } else { len });
        let mut positions = vec![];
        while if step < 0 { at > stop } else { at < stop } {
            positions.push(at as usize);
            let Some(next) = at.checked_add(step) else {
                break;
            };
            at = next;
        }
        let n = positions.len();
        return Ok(Idx::List(positions, vec![1, n]));
    }
    let v = from_python(state, obj, vm, 0)?;
    let Value::Arr(mut t) = v else {
        return Err(vm.new_index_error("index must be numeric or a slice"));
    };
    if !t.logical {
        for x in &mut t.data {
            if *x < 0.0 {
                *x += dim as f64;
            }
        }
    }
    Idx::from_tensor(&t, dim, grow).map_err(|e| vm.new_index_error(e))
}
fn indices(
    state: &Shared,
    key: &PyObjectRef,
    shape: &[usize],
    vm: &VirtualMachine,
) -> PyResult<Vec<Idx>> {
    indices_mode(state, key, shape, false, vm)
}
fn indices_mode(
    state: &Shared,
    key: &PyObjectRef,
    shape: &[usize],
    grow: bool,
    vm: &VirtualMachine,
) -> PyResult<Vec<Idx>> {
    let keys = key
        .downcast_ref::<PyTuple>()
        .map(|t| t.as_slice().to_vec())
        .unwrap_or_else(|| vec![key.clone()]);
    if keys.is_empty() {
        return Err(vm.new_index_error("empty index tuple is unsupported"));
    }
    let linear = keys.len() == 1;
    let dims = if linear {
        vec![product(shape).map_err(|e| failure(vm, e))?]
    } else {
        shape.to_vec()
    };
    if !linear && keys.len() < dims.len() && dims[keys.len()..].iter().any(|&n| n != 1) {
        return Err(vm.new_index_error("too few tensor indices"));
    }
    keys.iter()
        .enumerate()
        .map(|(i, k)| axis_index_mode(state, k, dims.get(i).copied().unwrap_or(1), grow, vm))
        .collect()
}
fn getitem(
    state: &Shared,
    handle: usize,
    value: Value,
    key: &PyObjectRef,
    vm: &VirtualMachine,
) -> PyResult {
    if let Some(name) = key.downcast_ref::<PyStr>() {
        return field(state, handle, value, &name.to_string_lossy(), vm);
    }
    match value {
        Value::Cell(c) => {
            if key.downcast_ref::<PySlice>().is_some() {
                let idx = axis_index(state, key, c.len(), vm)?;
                return to_python(
                    state,
                    Value::cell(idx.positions().iter().map(|&i| c[i].clone()).collect()),
                    vm,
                );
            }
            let i = scalar_index(state, key, c.len(), vm)?;
            if matches!(c[i], Value::Str(_) | Value::Nothing) {
                to_python(state, c[i].clone(), vm)
            } else {
                wrap_slot(state, Slot::Cell(handle, i), vm)
            }
        }
        Value::Group(g) => {
            let idx = axis_index(state, key, g.len(), vm)?;
            let pos = idx.positions();
            if matches!(idx, Idx::Scalar(_)) {
                let (n, p) = &g[pos[0]];
                to_python(state, Value::Part(n.clone(), Rc::from(p.as_str())), vm)
            } else {
                to_python(
                    state,
                    Value::Group(Rc::new(pos.iter().map(|&i| g[i].clone()).collect())),
                    vm,
                )
            }
        }
        Value::Path(net, prefix) => {
            let available = net.borrow().sub_indices(&prefix);
            let raw = integer(key, vm)?;
            let index = if raw < 0 {
                *available
                    .get(scalar_index(state, key, available.len(), vm)?)
                    .ok_or_else(|| vm.new_index_error("index out of range"))?
            } else {
                usize::try_from(raw).map_err(|_| vm.new_index_error("invalid index"))?
            };
            let path = format!("{prefix}[{index}]");
            let resolved = net.borrow().resolve(&path);
            match resolved {
                Resolved::Part => to_python(state, Value::Part(net, Rc::from(path)), vm),
                Resolved::Prefix => to_python(state, Value::Path(net, Rc::from(path)), vm),
                _ => Err(vm.new_index_error("model index does not exist")),
            }
        }
        value => {
            let t = with_runtime(state, vm, |i| i.to_arr(value, SPAN).map_err(diag))?;
            let idx = indices(state, key, &t.shape, vm)?;
            let out = index::read(&t, &idx).map_err(|e| vm.new_index_error(e))?;
            to_python(state, Value::Arr(out), vm)
        }
    }
}
fn setitem(
    state: &Shared,
    handle: usize,
    owner: Value,
    key: &PyObjectRef,
    value: Value,
    vm: &VirtualMachine,
) -> PyResult<()> {
    if let Some(name) = key.downcast_ref::<PyStr>() {
        return setfield(state, handle, owner, &name.to_string_lossy(), value, vm);
    }
    if let Value::Cell(mut c) = owner {
        let index = scalar_index(state, key, c.len(), vm)?;
        Rc::make_mut(&mut c)[index] = value;
        return state
            .borrow_mut()
            .update(handle, Value::Cell(c), 0)
            .map_err(|e| failure(vm, e));
    }
    let tensor = with_runtime(state, vm, |i| i.to_arr(value, SPAN).map_err(diag))?;
    match owner {
        Value::Part(net, path) => {
            let shape = net.borrow().parts[path.as_ref()].tensor().shape;
            let idx = indices(state, key, &shape, vm)?;
            let mut net = net.borrow_mut();
            write_part(
                net.parts.get_mut(path.as_ref()).unwrap(),
                &shape,
                &idx,
                &tensor,
            )
            .map_err(|e| failure(vm, e))?;
            net.native = None;
            Ok(())
        }
        Value::Arr(mut t) => {
            let idx = indices_mode(state, key, &t.shape, true, vm)?;
            let needs = idx
                .iter()
                .map(|i| {
                    i.max_pos()
                        .map(|p| {
                            p.checked_add(1)
                                .ok_or_else(|| failure(vm, "index overflow"))
                        })
                        .transpose()
                        .map(|n| n.unwrap_or(0))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let size = if idx.len() == 1 {
                needs[0].max(t.numel())
            } else {
                let mut shape = t.shape.clone();
                shape.resize(shape.len().max(idx.len()), 1);
                for (i, n) in needs.iter().enumerate() {
                    shape[i] = shape[i].max(*n);
                }
                product(&shape).map_err(|e| failure(vm, e))?
            };
            {
                let s = state.borrow();
                if size > s.config.max_tensor_elements
                    || size.saturating_sub(t.numel())
                        > s.config.max_retained_elements.saturating_sub(s.retained)
                {
                    return Err(failure(vm, "array growth size limit exceeded"));
                }
            }
            index::grow_for(&mut t, &idx).map_err(|e| failure(vm, e))?;
            index::write(&mut t, &idx, &tensor).map_err(|e| failure(vm, e))?;
            state
                .borrow_mut()
                .update(handle, Value::Arr(t), 0)
                .map_err(|e| failure(vm, e))
        }
        _ => Err(vm.new_type_error("indexed assignment requires a tensor, model part or cell")),
    }
}
