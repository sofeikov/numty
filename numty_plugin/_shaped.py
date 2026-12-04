"""_shaped.py — np.resize, np.indices, np.meshgrid, the window functions,
np.unravel_index, np.ravel_multi_index, np.lexsort, np.sort_complex,
np.diag_indices and np.tril_indices/triu_indices: arrays whose shape is
read from a shape or size argument, as np.zeros reads one, or from the
sizes of the inputs; np.unstack, a tuple of one array per entry of an
axis; np.shape, the tuple `.shape` gives; np.packbits and np.unpackbits,
eight bits to a byte along an axis; ndarray.view, items of another size
along the last axis.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import AnyType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarType, get_proper_type

from ._errors import _swallowed
from ._rules import AnyDim, Known, _names, _sr
from ._types import (
    NDARRAY_FULLNAME, _dim_add_const, _dim_div, _dim_eq, _dim_mul_const, _dim_value, _int_value, _ndarray_parts,
    _ndarray_type, _rule_size, shape_attribute_hook,
)
from ._reshape import (
    _all_positionals_expanded, _construct_dtype, _dtype_fullname, _dtype_kind_size, _fold_flag, _formal_pair,
    _is_none_type, _normalize_axis,
)
from ._builders import _builder_shape
from ._linalg import _dtype_base, _string_value
from ._reductions import _flatten_total_dim
from ._matrix import _size_arg


def _shape_arg(ctx: FunctionContext, name: str) -> list[int | Type] | None:
    """The dims of shape argument `name`, else None.

    A negative literal size (which numpy refuses) is left to the stubs
    without a report: the hook runs per overload candidate, and a report
    would fail each one, so mypy would add an `[arg-type]` error against
    the first overload, whose shape formal no such shape fits.
    """
    pair = _formal_pair(ctx, name)
    if pair is None:
        return None
    dims = _builder_shape(ctx, pair[0], pair[1], ctx.default_return_type, shaped_stub=False)
    if dims is not None and any(isinstance(d, int) and d < 0 for d in dims):
        return None
    return dims


def resize_function_hook(ctx: FunctionContext) -> Type:
    """np.resize(a, new_shape): new_shape, in a's dtype (a is repeated or cut)."""
    try:
        a_pair = _formal_pair(ctx, "a")
        parts = None if a_pair is None else _ndarray_parts(a_pair[0])
        dims = None if parts is None else _shape_arg(ctx, "new_shape")
        if parts is None or dims is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, dims, parts[1])
    except Exception:
        _swallowed(ctx, "resize_function_hook")
        return ctx.default_return_type


def indices_function_hook(ctx: FunctionContext) -> Type:
    """np.indices(dimensions): (len(dimensions), *dimensions), in the stubs' dtype.

    sparse=True (a tuple of broadcastable grids) stays with the stubs.
    """
    try:
        sparse = _formal_pair(ctx, "sparse")
        if sparse is not None and _fold_flag(sparse) is not False:
            return ctx.default_return_type
        default = get_proper_type(ctx.default_return_type)
        if not isinstance(default, Instance) or len(default.args) != 2:
            return ctx.default_return_type
        dims = _shape_arg(ctx, "dimensions")
        if dims is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, [len(dims), *dims], default.args[1])
    except Exception:
        _swallowed(ctx, "indices_function_hook")
        return ctx.default_return_type


def window_function_hook(ctx: FunctionContext) -> Type:
    """np.hamming/hanning/blackman/bartlett/kaiser(M): (M,) float64.

    M is read like eye's N (a literal, a size, arithmetic over sizes, a
    plain `int` that stays `int`); a literal below 1 gives (0,) or (1,)
    as numpy does, never an error. A float M (numpy truncates it) stays
    with the stubs.
    """
    try:
        pair = _formal_pair(ctx, "M")
        size = None if pair is None else _size_arg(ctx, pair)
        dtype = _construct_dtype(ctx, "numpy.float64")
        if size is None or dtype is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, [max(size, 0) if isinstance(size, int) else size], dtype)
    except Exception:
        _swallowed(ctx, "window_function_hook")
        return ctx.default_return_type


def meshgrid_function_hook(ctx: FunctionContext) -> Type:
    """np.meshgrid(*xs): one grid per input, all of the inputs' sizes.

    Each input is flattened, so an (n, m) input counts n*m. With the
    default indexing="xy" the first two sizes swap: meshgrid(x, y) of
    (N,) and (K,) is two (K, N) grids. sparse=True keeps each size on its
    own axis and 1 on the others. Each grid has its input's dtype. A
    list input, a `*` of unknown length, or an indexing or sparse that is
    not a literal keeps the stubs' answer.
    """
    try:
        pairs = _all_positionals_expanded(ctx)
        indexing_pair = _formal_pair(ctx, "indexing")
        indexing = "xy" if indexing_pair is None else _string_value(indexing_pair[0])
        sparse_pair = _formal_pair(ctx, "sparse")
        sparse = False if sparse_pair is None else _fold_flag(sparse_pair)
        if not pairs or indexing not in ("xy", "ij") or sparse is None:
            return ctx.default_return_type
        sizes: list[int | Type] = []
        dtypes: list[Type] = []
        for tp, _ in pairs:
            parts = _ndarray_parts(tp)
            dims = None if parts is None else list(parts[0])
            size = None if dims is None else dims[0] if len(dims) == 1 else _flatten_total_dim(ctx, dims, "meshgrid")
            if parts is None or size is None:
                return ctx.default_return_type
            sizes.append(size)
            dtypes.append(parts[1])
        order = list(range(len(sizes)))
        if indexing == "xy" and len(order) > 1:
            order[0], order[1] = 1, 0
        grids: list[Type] = [
            _ndarray_type(ctx, [sizes[j] if not sparse or j == i else 1 for j in order], dtype)
            for i, dtype in enumerate(dtypes)
        ]
        default = get_proper_type(ctx.default_return_type)
        if isinstance(default, TupleType):
            fallback = default.partial_fallback
        else:
            fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
        return TupleType(grids, fallback)
    except Exception:
        _swallowed(ctx, "meshgrid_function_hook")
        return ctx.default_return_type


def shape_function_hook(ctx: FunctionContext) -> Type:
    """np.shape(a): the tuple `a.shape` gives, for an array or a union of arrays.

    Anything else (a list, a scalar) keeps the stubs' answer.
    """
    try:
        pair = _formal_pair(ctx, "a")
        if pair is None:
            return ctx.default_return_type
        attribute = AttributeContext(get_proper_type(pair[0]), ctx.default_return_type, False, ctx.context, ctx.api)
        return shape_attribute_hook(attribute)
    except Exception:
        _swallowed(ctx, "shape_function_hook")
        return ctx.default_return_type


def _int_index_dims(tp: Type) -> list[int | Type] | None:
    """The sizes of an integer or bool index array, [] for an integer scalar, else None."""
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    if isinstance(proper, Instance) and proper.type.fullname == "builtins.int":
        return []
    if isinstance(proper, Instance) and proper.type.has_base("numpy.integer"):
        return []
    parts = _ndarray_parts(tp)
    if parts is None or not parts[0] or _dtype_base(parts[1]) not in ("b", "i", "u"):
        return None
    return list(parts[0])


def unravel_index_function_hook(ctx: FunctionContext) -> Type:
    """np.unravel_index(indices, shape): len(shape) arrays of indices' shape.

    One intp array per axis of `shape`, each with the shape of `indices`;
    a scalar index gives that many intp scalars. A `shape` of unknown
    length, a 0-d array and non-integer indices keep the stubs' answer.
    """
    try:
        default = get_proper_type(ctx.default_return_type)
        sizes = _shape_arg(ctx, "shape")
        pair = _formal_pair(ctx, "indices")
        dims = None if pair is None else _int_index_dims(pair[0])
        if not isinstance(default, Instance) or len(default.args) != 1 or not sizes or dims is None:
            return ctx.default_return_type
        element = get_proper_type(default.args[0])
        if not dims:
            item: Type = element
        elif isinstance(element, Instance) and element.type.fullname == NDARRAY_FULLNAME:
            item = _ndarray_type(ctx, dims, element.args[1])
        else:
            return ctx.default_return_type
        return TupleType([item] * len(sizes), default)
    except Exception:
        _swallowed(ctx, "unravel_index_function_hook")
        return ctx.default_return_type


def ravel_multi_index_function_hook(ctx: FunctionContext) -> Type:
    """np.ravel_multi_index(multi_index, dims): the index arrays' shape, in intp.

    `multi_index` is a tuple with one integer array or scalar per entry
    of `dims`. Arrays of different shapes (numpy broadcasts them), a
    count that does not match `dims` (numpy raises) and a list keep the
    stubs' answer.
    """
    try:
        default = get_proper_type(ctx.default_return_type)
        sizes = _shape_arg(ctx, "dims")
        pair = _formal_pair(ctx, "multi_index")
        multi = None if pair is None else get_proper_type(pair[0])
        if not isinstance(default, Instance) or default.type.fullname != NDARRAY_FULLNAME:
            return ctx.default_return_type
        if sizes is None or not isinstance(multi, TupleType) or len(multi.items) != len(sizes):
            return ctx.default_return_type
        shapes = [_int_index_dims(item) for item in multi.items]
        arrays = [s for s in shapes if s is not None and s]
        if any(s is None for s in shapes) or not arrays:
            return ctx.default_return_type
        first = arrays[0]
        if any(len(s) != len(first) or not all(_dim_eq(a, b) for a, b in zip(s, first)) for s in arrays):
            return ctx.default_return_type
        return _ndarray_type(ctx, first, default.args[1])
    except Exception:
        _swallowed(ctx, "ravel_multi_index_function_hook")
        return ctx.default_return_type


def _key_dims(tp: Type) -> list[int | Type] | None:
    """The sizes of one lexsort key: a numeric array of rank 1 or more, else None."""
    parts = _ndarray_parts(tp)
    if parts is None or not parts[0] or _dtype_base(parts[1]) not in ("b", "i", "u", "f"):
        return None
    return list(parts[0])


def lexsort_function_hook(ctx: FunctionContext) -> Type:
    """np.lexsort(keys): the shape of one key, in intp.

    `keys` is a tuple of arrays of one shape, or an array whose first
    axis counts the keys. Keys of different shapes (numpy broadcasts
    them), a 1-D array of keys (numpy answers a scalar), complex keys
    and a written `axis` keep the stubs' answer.
    """
    try:
        default = get_proper_type(ctx.default_return_type)
        pair = _formal_pair(ctx, "keys")
        if pair is None or _formal_pair(ctx, "axis") is not None:
            return ctx.default_return_type
        if not isinstance(default, Instance) or default.type.fullname != NDARRAY_FULLNAME:
            return ctx.default_return_type
        keys = get_proper_type(pair[0])
        dims: list[int | Type] | None
        if isinstance(keys, TupleType) and keys.items:
            shapes = [_key_dims(item) for item in keys.items]
            first = shapes[0]
            same = first is not None and all(
                s is not None and len(s) == len(first) and all(map(_dim_eq, s, first)) for s in shapes
            )
            if first is None or not same:
                return ctx.default_return_type
            dims = first
        else:
            whole = _key_dims(keys)
            dims = whole[1:] if whole is not None and len(whole) > 1 else None
        return ctx.default_return_type if dims is None else _ndarray_type(ctx, dims, default.args[1])
    except Exception:
        _swallowed(ctx, "lexsort_function_hook")
        return ctx.default_return_type


_TO_COMPLEX64 = frozenset(f"numpy.{name}" for name in ("int8", "int16", "uint8", "uint16"))
_TO_COMPLEX128 = frozenset(
    f"numpy.{name}" for name in ("bool", "int32", "int64", "uint32", "uint64", "float16", "float32", "float64")
)


def sort_complex_function_hook(ctx: FunctionContext) -> Type:
    """np.sort_complex(a): a's shape, sorted along the last axis, as complex.

    A complex64 or complex128 `a` keeps its dtype. numpy turns int8,
    int16, uint8 and uint16 into complex64 and the other real dtypes
    (float32 included) into complex128. A 0-d `a` (numpy raises) and a
    long double keep the stubs' answer.
    """
    try:
        pair = _formal_pair(ctx, "a")
        parts = None if pair is None else _ndarray_parts(pair[0])
        if parts is None or not parts[0]:
            return ctx.default_return_type
        dims, dtype = list(parts[0]), parts[1]
        name = _dtype_fullname(dtype)
        if name in ("numpy.complex64", "numpy.complex128"):
            return _ndarray_type(ctx, dims, dtype)
        if name in _TO_COMPLEX64:
            out = _construct_dtype(ctx, "numpy.complex64")
        elif name in _TO_COMPLEX128:
            out = _construct_dtype(ctx, "numpy.complex128")
        else:
            return ctx.default_return_type
        return ctx.default_return_type if out is None else _ndarray_type(ctx, dims, out)
    except Exception:
        _swallowed(ctx, "sort_complex_function_hook")
        return ctx.default_return_type


def _index_tuple(ctx: FunctionContext, size: int | Type, count: int) -> Type:
    """`count` intp arrays of shape (size,), in the stubs' dtype and tuple fallback."""
    default = get_proper_type(ctx.default_return_type)
    first = get_proper_type(default.items[0]) if isinstance(default, TupleType) and default.items else None
    if isinstance(default, Instance) and default.args:
        first = get_proper_type(default.args[0])
    if not isinstance(first, Instance) or first.type.fullname != NDARRAY_FULLNAME or count < 1:
        return ctx.default_return_type
    fallback = default.partial_fallback if isinstance(default, TupleType) else default
    assert isinstance(fallback, Instance)
    return TupleType([_ndarray_type(ctx, [size], first.args[1])] * count, fallback)


def diag_indices_function_hook(ctx: FunctionContext) -> Type:
    """np.diag_indices(n, ndim=2): ndim intp arrays of shape (n,).

    n is read like eye's N. A negative literal n, and an ndim that is
    not a literal int of 1 or more, keep the stubs' answer.
    """
    try:
        n_pair, ndim_pair = _formal_pair(ctx, "n"), _formal_pair(ctx, "ndim")
        size = None if n_pair is None else _size_arg(ctx, n_pair)
        ndim = 2 if ndim_pair is None else _int_value(ndim_pair[0])
        if size is None or ndim is None or (isinstance(size, int) and size < 0):
            return ctx.default_return_type
        return _index_tuple(ctx, size, ndim)
    except Exception:
        _swallowed(ctx, "diag_indices_function_hook")
        return ctx.default_return_type


def diag_indices_from_function_hook(ctx: FunctionContext) -> Type:
    """np.diag_indices_from(arr): arr.ndim intp arrays of shape (n,), arr being (n, ..., n).

    An array of rank below 2 or with sizes that are not all one size
    (numpy raises) keeps the stubs' answer.
    """
    try:
        pair = _formal_pair(ctx, "arr")
        parts = None if pair is None else _ndarray_parts(pair[0])
        if parts is None or len(parts[0]) < 2 or not all(_dim_eq(d, parts[0][0]) for d in parts[0]):
            return ctx.default_return_type
        return _index_tuple(ctx, parts[0][0], len(parts[0]))
    except Exception:
        _swallowed(ctx, "diag_indices_from_function_hook")
        return ctx.default_return_type


def _triangle_count(op: str, n: int, m: int, k: int) -> int:
    """How many (i, j) of an (n, m) grid np.tril (j <= i + k) or np.triu (j >= i + k) keeps."""
    if op.startswith("tril"):
        return sum(max(0, min(m, i + k + 1)) for i in range(n))
    return sum(max(0, m - max(0, i + k)) for i in range(n))


def _triangle_indices(ctx: FunctionContext, op: str, n: int | Type, m: int | Type) -> Type:
    """Two intp arrays of one length: counted for literal sizes, a fresh unknown otherwise."""
    from numty_plugin import _fresh_unknown
    k_pair = _formal_pair(ctx, "k")
    k = 0 if k_pair is None else _int_value(k_pair[0])
    if k is None:
        return ctx.default_return_type
    if isinstance(n, int) and isinstance(m, int):
        if n < 0 or m < 0:
            return ctx.default_return_type
        length: int | Type = _triangle_count(op, n, m, k)
    else:
        length = _fresh_unknown(ctx, op, 0)
    return _index_tuple(ctx, length, 2)


def tril_indices_function_hook(ctx: FunctionContext, op: str = "tril_indices") -> Type:
    """np.tril_indices(n, k=0, m=None) and triu_indices: (rows, cols) of one length.

    The length is counted for literal sizes and a literal k; a size that
    is not a literal gives a fresh unknown, which the two arrays share.
    n and m are read like eye's N and M. A k that is not a literal int and
    a negative literal size keep the stubs' answer.
    """
    try:
        n_pair, m_pair = _formal_pair(ctx, "n"), _formal_pair(ctx, "m")
        n = None if n_pair is None else _size_arg(ctx, n_pair)
        m = n if m_pair is None or _is_none_type(m_pair[0]) else _size_arg(ctx, m_pair)
        if n is None or m is None:
            return ctx.default_return_type
        return _triangle_indices(ctx, op, n, m)
    except Exception:
        _swallowed(ctx, "tril_indices_function_hook")
        return ctx.default_return_type


def tril_indices_from_function_hook(ctx: FunctionContext, op: str = "tril_indices_from") -> Type:
    """np.tril_indices_from(arr, k=0) and triu_indices_from: the indices of a 2-D arr's triangle.

    Any other rank (numpy raises) keeps the stubs' answer.
    """
    try:
        pair = _formal_pair(ctx, "arr")
        parts = None if pair is None else _ndarray_parts(pair[0])
        if parts is None or len(parts[0]) != 2:
            return ctx.default_return_type
        return _triangle_indices(ctx, op, parts[0][0], parts[0][1])
    except Exception:
        _swallowed(ctx, "tril_indices_from_function_hook")
        return ctx.default_return_type


# A literal axis longer than this unstacks to tuple[A, ...] rather than
# a tuple type of that many items.
_UNSTACK_ITEMS = 32


def unstack_function_hook(ctx: FunctionContext) -> Type:
    """np.unstack(x, /, *, axis=0): one array per entry of `axis`, each without that axis.

    A literal size up to 32 gives a tuple of that many items, so
    unpacking it is checked; any other size gives `tuple[A, ...]`. A 0-d
    `x` (numpy raises) and an axis out of range keep the stubs' answer.
    """
    try:
        pairs = _all_positionals_expanded(ctx)
        parts = None if not pairs else _ndarray_parts(pairs[0][0])
        if parts is None or not parts[0]:
            return ctx.default_return_type
        dims, dtype = list(parts[0]), parts[1]
        axis_pair = _formal_pair(ctx, "axis")
        axis = 0 if axis_pair is None else _int_value(axis_pair[0])
        ax = None if axis is None else _normalize_axis(axis, len(dims))
        if ax is None:
            return ctx.default_return_type
        item = _ndarray_type(ctx, dims[:ax] + dims[ax + 1 :], dtype)
        fallback = ctx.api.named_generic_type("builtins.tuple", [item])
        size = dims[ax]
        if isinstance(size, int) and size <= _UNSTACK_ITEMS:
            return TupleType([item] * size, fallback)
        return fallback
    except Exception:
        _swallowed(ctx, "unstack_function_hook")
        return ctx.default_return_type


def _bytes_for_bits(ctx: FunctionContext, op: str, index: int, size: int | Type) -> int | Type | None:
    """ceil(size / 8), the bytes that hold `size` bits.

    That is the length of `range(0, size, 8)`, so shaperules' slice rule
    spells it as `x[::8]` has it: `(K+7)//8`, the same variable.
    """
    from numty_plugin import _materialize_dim
    if isinstance(size, int):
        return -(-size // 8)
    answer = _sr.slice_length(_rule_size(size, {}), slice(None, None, 8))
    if not isinstance(answer, Known):
        return None
    length = answer.value
    if isinstance(length, int):
        return length
    if isinstance(length, AnyDim) or any("#" in name for name in _names(length)):
        return None
    return _materialize_dim(ctx, op, index, length)


def _bits_for_bytes(ctx: FunctionContext, op: str, index: int, size: int | Type) -> int | Type | None:
    """8 * size bits, or `count` of them: a negative count drops that many from the end.

    A count that is a size (`count=x.shape[1]`) is that size.
    """
    count_pair = _formal_pair(ctx, "count")
    if count_pair is not None and not _is_none_type(count_pair[0]):
        count = _int_value(count_pair[0])
        if count is None:
            named = _dim_value(count_pair[0])
            return named if isinstance(named, TypeVarType) else None
        if count >= 0:
            return count
        bits = _dim_add_const(ctx, op, index, _dim_mul_const(ctx, op, index, size, 8), count)
        return None if isinstance(bits, int) and bits < 0 else bits
    return _dim_mul_const(ctx, op, index, size, 8)


def _bits_solve(ctx: FunctionContext, op: str) -> Type:
    """np.packbits / np.unpackbits: the size along `axis` in bytes / bits, as uint8.

    No axis flattens first, as numpy does. packbits takes integer or bool
    input and unpackbits uint8; other input, an axis that is not a
    literal in range, and a size the algebra cannot spell keep the stubs'
    answer (a report would fail each of the stubs' overloads).
    """
    pack = op == "packbits"
    # `a` is positional-only in the stubs, so it has no formal name.
    parts = _ndarray_parts(ctx.arg_types[0][0]) if ctx.arg_types and len(ctx.arg_types[0]) == 1 else None
    if parts is None:
        return ctx.default_return_type
    dims, dtype = list(parts[0]), parts[1]
    if (_dtype_base(dtype) not in ("b", "i", "u")) if pack else (_dtype_fullname(dtype) != "numpy.uint8"):
        return ctx.default_return_type
    axis_pair = _formal_pair(ctx, "axis")
    if axis_pair is None or _is_none_type(axis_pair[0]):
        total = _flatten_total_dim(ctx, dims, op)
        if total is None:
            return ctx.default_return_type
        dims, target = [total], 0
    else:
        axis = _int_value(axis_pair[0])
        normalized = None if axis is None else _normalize_axis(axis, len(dims))
        if normalized is None:
            return ctx.default_return_type
        target = normalized
    size = (_bytes_for_bits if pack else _bits_for_bytes)(ctx, op, target, dims[target])
    uint8 = _construct_dtype(ctx, "numpy.uint8")
    if size is None or uint8 is None:
        return ctx.default_return_type
    dims[target] = size
    return _ndarray_type(ctx, dims, uint8)


def packbits_function_hook(ctx: FunctionContext) -> Type:
    try:
        return _bits_solve(ctx, "packbits")
    except Exception:
        _swallowed(ctx, "packbits_function_hook")
        return ctx.default_return_type


def unpackbits_function_hook(ctx: FunctionContext) -> Type:
    try:
        return _bits_solve(ctx, "unpackbits")
    except Exception:
        _swallowed(ctx, "unpackbits_function_hook")
        return ctx.default_return_type


def _view_last(ctx: MethodContext, last: int | Type, index: int, old: int, new: int) -> int | Type | None:
    """The last axis once `old`-byte items are read as `new`-byte ones; None where numpy raises."""
    if new < old:
        return last * (old // new) if isinstance(last, int) else _dim_mul_const(ctx, "view", index, last, old // new)
    if isinstance(last, int):
        return None if (last * old) % new else last * old // new
    return _dim_div(ctx, "view", index, last, new // old, 0)


def _view_solve(ctx: MethodContext) -> Type:
    """ndarray.view(dtype): the last axis scales by the ratio of the item sizes.

    The stubs keep the shape. float64 read as float32 doubles the last
    axis; float32 read as float64 halves it (numpy raises unless its bytes
    divide evenly). A `type=`, a dtype of unknown size or a 0-d array keeps
    the stubs' answer.
    """
    default = ctx.default_return_type
    parts = _ndarray_parts(ctx.type)
    viewed = _ndarray_parts(default)
    if parts is None or viewed is None or _formal_pair(ctx, "dtype") is None or _formal_pair(ctx, "type") is not None:
        return default
    dims, dtype = parts
    old, new = _dtype_kind_size(dtype), _dtype_kind_size(viewed[1])
    if old is None or new is None or old[1] == new[1] or not dims:
        return default
    last = _view_last(ctx, dims[-1], len(dims) - 1, old[1], new[1])
    if last is None:
        return default
    return _ndarray_type(ctx, [*dims[:-1], last], viewed[1])


def view_method_hook(ctx: MethodContext) -> Type:
    try:
        return _view_solve(ctx)
    except Exception:
        _swallowed(ctx, "view_method_hook")
        return ctx.default_return_type
