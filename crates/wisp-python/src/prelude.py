# Trusted, embedded bindings. Private bridge names are unavailable to user source.
_setattr = object.__setattr__
_AttributeError = AttributeError
_int = int
_global_namespace = globals()

class _WispValue:
    def __init__(self, handle):
        _setattr(self, '_wispy_id', handle)

    def __getattr__(self, name):
        if name.startswith('_'):
            raise _AttributeError(name)
        return _wispy_field(self._wispy_id, name)

    def __setattr__(self, name, value):
        return _wispy_setfield(self._wispy_id, name, value)

    def __getitem__(self, key):
        return _wispy_getitem(self._wispy_id, key)

    def __setitem__(self, key, value):
        return _wispy_setitem(self._wispy_id, key, value)

    def __call__(self, *args):
        return _wispy_invoke(self._wispy_id, args)

    def shape(self):
        return _wispy_shape(self._wispy_id)

    def values(self):
        return _wispy_values(self._wispy_id)

    def transpose(self):
        return _wispy_unary(self._wispy_id, 'transpose')

    @property
    def T(self):
        return self.transpose()

    def __len__(self):
        return _wispy_len(self._wispy_id)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __bool__(self):
        return _wispy_bool(self._wispy_id)

    def __float__(self):
        return _wispy_scalar(self._wispy_id)

    def __int__(self):
        return _int(_wispy_scalar(self._wispy_id))

    def __index__(self):
        return _wispy_index(self._wispy_id)

    def __repr__(self):
        return _wispy_repr(self._wispy_id)

    def __add__(self, other):
        return _wispy_binary('add', self, other)
    def __radd__(self, other):
        return _wispy_binary('add', other, self)
    def __sub__(self, other):
        return _wispy_binary('sub', self, other)
    def __rsub__(self, other):
        return _wispy_binary('sub', other, self)
    def __mul__(self, other):
        return _wispy_binary('mul', self, other)
    def __rmul__(self, other):
        return _wispy_binary('mul', other, self)
    def __truediv__(self, other):
        return _wispy_binary('div', self, other)
    def __rtruediv__(self, other):
        return _wispy_binary('div', other, self)
    def __pow__(self, other):
        return _wispy_binary('pow', self, other)
    def __rpow__(self, other):
        return _wispy_binary('pow', other, self)
    def __matmul__(self, other):
        return _wispy_binary('matmul', self, other)
    def __rmatmul__(self, other):
        return _wispy_binary('matmul', other, self)
    def __eq__(self, other):
        return _wispy_binary('eq', self, other)
    def __ne__(self, other):
        return _wispy_binary('ne', self, other)
    def __lt__(self, other):
        return _wispy_binary('lt', self, other)
    def __le__(self, other):
        return _wispy_binary('le', self, other)
    def __gt__(self, other):
        return _wispy_binary('gt', self, other)
    def __ge__(self, other):
        return _wispy_binary('ge', self, other)
    def __and__(self, other):
        return _wispy_binary('and', self, other)
    def __or__(self, other):
        return _wispy_binary('or', self, other)
    def __invert__(self):
        return _wispy_unary(self._wispy_id, 'invert')
    def __neg__(self):
        return _wispy_unary(self._wispy_id, 'neg')
    def __pos__(self):
        return self
    def __abs__(self):
        return _wispy_unary(self._wispy_id, 'abs')
    def add(self, other):
        return self + other
    def matmul(self, other):
        return self @ other


def tensor(data, *shape):
    return _wispy_tensor(data, shape if shape else None)


def solve(a, b):
    return _wispy_binary('solve', a, b)


def cells(values):
    return _wispy_cells(values)


def concatenate(values, axis=0):
    return _wispy_concat(values, axis)


def vstack(values):
    return concatenate(values, 0)


def hstack(values):
    return concatenate(values, 1)


def irange(start, stop, step=1):
    return _wispy_range(start, stop, step)


def _function(name):
    def bound(*args, **kwargs):
        return _wispy_call(name, args, kwargs)
    return bound


_constants = {'pi': 3.141592653589793, 'Inf': float('inf'), 'NaN': float('nan')}
_helpers = {'tensor': tensor, 'cells': cells, 'solve': solve, 'concatenate': concatenate,
            'vstack': vstack, 'hstack': hstack, 'irange': irange}

class _WispAPI:
    def __getattr__(self, name):
        if name in _helpers:
            return _helpers[name]
        if name in _constants:
            return _constants[name]
        if name == 'assert_':
            name = 'assert'
        if name not in _wispy_names:
            raise _AttributeError(name)
        return _function(name)

    def call(self, name, *args, **kwargs):
        return _wispy_call(name, args, kwargs)

    def capabilities(self):
        return _wispy_names

wisp = _WispAPI()
wispy = wisp
# Preserve Python builtin meanings. Their Wisp variants are always on wisp.*.
for _name in _wispy_names:
    if _name not in ('abs', 'all', 'any', 'max', 'min', 'round', 'sum', 'compile', 'assert', 'pi', 'Inf', 'NaN'):
        _global_namespace[_name] = _function(_name)
assert_ = _function('assert')
pi = _constants['pi']
Inf = _constants['Inf']
NaN = _constants['NaN']
