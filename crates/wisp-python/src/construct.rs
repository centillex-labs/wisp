// Included by bridge.rs: constructors that replace Wisp matrix/cell/range syntax.
fn construct(state: &Shared, name: &str, a: &[PyObjectRef], vm: &VirtualMachine) -> PyResult {
    if name == "_wispy_range" {
        let values = a
            .iter()
            .map(|v| from_python(state, v, vm, 0))
            .collect::<PyResult<Vec<_>>>()?;
        let tensors = with_runtime(state, vm, |i| {
            values
                .into_iter()
                .map(|v| i.to_arr(v, SPAN).map_err(diag))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let x = tensors
            .iter()
            .map(|t| {
                t.scalar_value()
                    .ok_or_else(|| failure(vm, "range ends and step must be scalars"))
            })
            .collect::<PyResult<Vec<_>>>()?;
        if x.iter().any(|x| !x.is_finite()) || x[2] == 0.0 {
            return Err(vm.new_value_error("range requires finite ends and a nonzero step"));
        }
        let count = (((x[1] - x[0]) / x[2] + 1e-9).floor() + 1.0).max(0.0);
        if count > state.borrow().config.max_tensor_elements as f64 {
            return Err(failure(vm, "range size limit exceeded"));
        }
        let n = count as usize;
        state
            .borrow_mut()
            .charge_work(n)
            .map_err(|e| failure(vm, e))?;
        let tag = Tag::derived(tensors.iter().map(|t| t.tag).max().unwrap_or(Tag::Lit));
        return to_python(
            state,
            Value::Arr(Tensor::new(
                vec![1, n],
                (0..n).map(|i| x[0] + i as f64 * x[2]).collect(),
                tag,
            )),
            vm,
        );
    }
    let items = if let Some(v) = a[0].downcast_ref::<PyList>() {
        v.borrow_vec().to_vec()
    } else if let Some(v) = a[0].downcast_ref::<PyTuple>() {
        v.as_slice().to_vec()
    } else {
        return Err(vm.new_type_error("expected a list or tuple"));
    };
    if items.len() > state.borrow().config.max_tensor_elements {
        return Err(failure(vm, "sequence size limit exceeded"));
    }
    let values = items
        .iter()
        .map(|v| from_python(state, v, vm, 0))
        .collect::<PyResult<Vec<_>>>()?;
    if name == "_wispy_cells" {
        return to_python(state, Value::cell(values), vm);
    }
    let tensors = with_runtime(state, vm, |i| {
        values
            .into_iter()
            .map(|v| i.to_arr(v, SPAN).map_err(diag))
            .collect::<Result<Vec<_>, _>>()
    })?;
    if tensors.is_empty() {
        return to_python(state, Value::Arr(Tensor::empty()), vm);
    }
    let mut shape = tensors[0].shape.clone();
    let mut axis = integer(&a[1], vm)?;
    if axis < 0 {
        axis += shape.len() as i64;
    }
    if axis < 0 || axis as usize >= shape.len() {
        return Err(vm.new_value_error("concatenation axis out of range"));
    }
    let axis = axis as usize;
    shape[axis] = 0;
    for t in &tensors {
        if t.shape.len() != shape.len()
            || t.shape
                .iter()
                .zip(&shape)
                .enumerate()
                .any(|(i, (a, b))| i != axis && a != b)
        {
            return Err(vm.new_value_error("concatenation shapes differ"));
        }
        shape[axis] = shape[axis]
            .checked_add(t.shape[axis])
            .ok_or_else(|| failure(vm, "shape overflow"))?;
    }
    let n = product(&shape).map_err(|e| failure(vm, e))?;
    if n > state.borrow().config.max_tensor_elements {
        return Err(failure(vm, "concatenation size limit exceeded"));
    }
    state
        .borrow_mut()
        .charge_work(n)
        .map_err(|e| failure(vm, e))?;
    let outer = product(&shape[..axis]).map_err(|e| failure(vm, e))?;
    let inner = product(&shape[axis + 1..]).map_err(|e| failure(vm, e))?;
    let mut data = Vec::with_capacity(n);
    for i in 0..outer {
        for t in &tensors {
            let count = t.shape[axis] * inner;
            data.extend_from_slice(&t.data[i * count..(i + 1) * count]);
        }
    }
    let tag = tensors.iter().map(|t| t.tag).max().unwrap_or(Tag::Lit);
    let logical = tensors.iter().all(|t| t.logical);
    let mut tensor = Tensor::new(shape, data, tag);
    tensor.logical = logical;
    to_python(state, Value::Arr(tensor), vm)
}
