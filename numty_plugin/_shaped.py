"""_shaped.py — np.resize, as_strided, np.ediff1d, np.indices, np.meshgrid, the window functions,
np.fromiter and np.frombuffer with count=,
np.unravel_index, np.ravel_multi_index, np.lexsort, np.sort_complex,
np.diag_indices and np.tril_indices/triu_indices: arrays whose shape is
read from a shape or size argument, as np.zeros reads one, or from the
sizes of the inputs; np.unstack, a tuple of one array per entry of an
axis; np.shape, the tuple `.shape` gives; np.packbits and np.unpackbits,
eight bits to a byte along an axis; ndarray.view, items of another size
along the last axis; ndarray.sort and ndarray.partition, in place;
ndarray.item, ndarray.put and np.put, np.putmask and np.place; np.append,
np.insert and np.delete, an axis grown or cut by the values or indices.
The insert/delete cluster moved here from _ops.py, which was at its size
limit.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

import math

from mypy.nodes import (
    ARG_NAMED, ComplexExpr, Expression, FloatExpr, IntExpr, ListExpr, StarExpr, TupleExpr, UnaryExpr,
)
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import AnyType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarType, get_proper_type

from ._errors import NUMTY_AXIS, NUMTY_SHAPE, _past_overload_trial, _swallowed
from ._dtypes import _WEAK_DEFAULT
from ._rules import AnyDim, Known, Run, _names, _sr
from ._types import (
    NDARRAY_FULLNAME, _dim_add2, _dim_add_const, _dim_div, _dim_eq, _dim_mul_const, _dim_value, _dims_fit_intp,
    _dims_provably_ne, _dims_str, _distribute_solve, _has_unpack, _in_loop_body, _int_shape_from_arg, _int_value,
    _is_scalar_member, _mul_dims, _ndarray_parts, _ndarray_type, _rule_size, shape_attribute_hook,
)
from ._reshape import (
    _all_positionals, _all_positionals_expanded, _check_axis, _construct_dtype, _dtype_fullname, _dtype_kind_size,
    _fold_flag, _formal_pair, _int_or_none, _is_none_type, _known_rank_parts, _normalize_axis, _parse_axis_arg,
    _promote_all,
)
from ._builders import _builder_shape, _display_list_dtype, _named_dtype, _scalar_spec
from ._linalg import _dtype_base, _kind_of, _string_value
from ._reductions import _display_operand, _flatten_total_dim, _kth_in_bounds
from ._ops import _is_single_index, _search_values_dims
from ._matrix import _size_arg


def _shape_arg(ctx: FunctionContext, name: str) -> list[int | Type] | None:
    """The dims of shape argument `name`, else None.

    A negative literal size, which numpy refuses, is an error and None.
    The report goes past mypy's overload trial: the hook runs per
    overload candidate, and the report would fail each one, so mypy
    would add an `[arg-type]` error against the first.
    """
    pair = _formal_pair(ctx, name)
    if pair is None:
        return None
    dims = _builder_shape(ctx, pair[0], pair[1], ctx.default_return_type, shaped_stub=False)
    if dims is not None and any(isinstance(d, int) and d < 0 for d in dims):
        with _past_overload_trial(ctx):
            _dims_fit_intp(ctx, dims)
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


def as_strided_function_hook(ctx: FunctionContext) -> Type:
    """as_strided(x, shape=...): the given shape in x's dtype; x's shape without one.

    numpy makes the view with the shape and strides as given and checks
    neither, so the strides are not read.
    """
    try:
        x_pair = _formal_pair(ctx, "x")
        parts = None if x_pair is None else _ndarray_parts(x_pair[0])
        if parts is None:
            return ctx.default_return_type
        shape_pair = _formal_pair(ctx, "shape")
        if shape_pair is None or _is_none_type(shape_pair[0]):
            return _ndarray_type(ctx, list(parts[0]), parts[1])
        dims = _shape_arg(ctx, "shape")
        return ctx.default_return_type if dims is None else _ndarray_type(ctx, dims, parts[1])
    except Exception:
        _swallowed(ctx, "as_strided_function_hook")
        return ctx.default_return_type


# Kinds in the order numpy's same_kind rule casts them: each kind casts to
# itself and to every kind after it.
_SAME_KIND_RANK = {"b": 0, "u": 1, "i": 2, "f": 3, "c": 4}


def _ediff1d_pad(ctx: FunctionContext, name: str, kind: str | None) -> int | Type | None:
    """Entries to_begin= or to_end= adds to np.ediff1d, else None to bail.

    numpy flattens the value (a scalar is one entry) and raises when its
    dtype does not cast to `ary`'s (of kind `kind`) under the same_kind
    rule. A Python int is int64 there, so `to_begin=0` with an unsigned
    `ary` raises.
    """
    pair = _formal_pair(ctx, name)
    if pair is None or _is_none_type(pair[0]):
        return 0
    tp, expr = pair
    total: int | Type | None = 1
    flat = _display_list_dtype(ctx, expr.items) if isinstance(expr, (ListExpr, TupleExpr)) and expr.items else None
    parts = _ndarray_parts(_display_operand(ctx, pair))
    if flat is not None and isinstance(expr, (ListExpr, TupleExpr)):
        total, src = len(expr.items), _dtype_base(flat)
    elif parts is not None:
        dims = list(parts[0])
        total = dims[0] if len(dims) == 1 else _flatten_total_dim(ctx, dims, "ediff1d")
        src = _dtype_base(parts[1])
    else:
        key = _scalar_spec(tp)
        src = None if key is None else "b" if key[1] == "builtins.bool" else _kind_of(key[1])
    if total is None or kind not in _SAME_KIND_RANK or src not in _SAME_KIND_RANK:
        return None
    return total if _SAME_KIND_RANK[src] <= _SAME_KIND_RANK[kind] else None


def ediff1d_function_hook(ctx: FunctionContext) -> Type:
    """np.ediff1d(ary): ary flattened, then differenced: (size-1,) in ary's dtype.

    A literal size is clamped at 0, as for diff. to_begin= and to_end=
    add their flattened lengths (`_ediff1d_pad`). A bool `ary` (numpy
    refuses to subtract bools) keeps the stubs' answer.
    """
    pair = _formal_pair(ctx, "ary")
    parts = None if pair is None else _ndarray_parts(pair[0])
    kind = None if parts is None else _dtype_base(parts[1])
    if parts is None or kind == "b":
        return ctx.default_return_type
    dims = list(parts[0])
    total = dims[0] if len(dims) == 1 else _flatten_total_dim(ctx, dims, "ediff1d")
    if total is None:
        return ctx.default_return_type
    size = max(0, total - 1) if isinstance(total, int) else _dim_add_const(ctx, "ediff1d", 0, total, -1)
    for name in ("to_begin", "to_end"):
        pad = _ediff1d_pad(ctx, name, kind)
        if pad is None:
            return ctx.default_return_type
        if not isinstance(pad, int) or pad:
            size = _dim_add2(ctx, "ediff1d", 0, size, pad)
    return _ndarray_type(ctx, [size], parts[1])


def indices_function_hook(ctx: FunctionContext) -> Type:
    """np.indices(dimensions): (len(dimensions), *dimensions), in the stubs' dtype.

    sparse=True gives one grid per axis instead, with that axis's size on
    it and 1 elsewhere: (2, 3) gives (2, 1) and (1, 3).
    """
    try:
        sparse_pair = _formal_pair(ctx, "sparse")
        sparse = False if sparse_pair is None else _fold_flag(sparse_pair)
        dims = None if sparse is None else _shape_arg(ctx, "dimensions")
        if dims is None:
            return ctx.default_return_type
        default = get_proper_type(ctx.default_return_type)
        if sparse:
            # The stubs' element dtype, which every overload shares.
            items = default.items if isinstance(default, TupleType) else []
            if isinstance(default, Instance) and default.type.fullname == "builtins.tuple" and default.args:
                items = [default.args[0]]
            first = get_proper_type(items[0]) if items and dims else None
            if not isinstance(first, Instance) or first.type.fullname != NDARRAY_FULLNAME or len(first.args) != 2:
                return ctx.default_return_type
            grids: list[Type] = [
                _ndarray_type(ctx, [d if j == i else 1 for j, d in enumerate(dims)], first.args[1])
                for i in range(len(dims))
            ]
            return TupleType(grids, ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)]))
        if not isinstance(default, Instance) or len(default.args) != 2:
            return ctx.default_return_type
        return _ndarray_type(ctx, [len(dims), *dims], default.args[1])
    except Exception:
        _swallowed(ctx, "indices_function_hook")
        return ctx.default_return_type


def fromiter_function_hook(ctx: FunctionContext) -> Type:
    """np.fromiter / np.frombuffer with count=k: (k,), in the stubs' dtype.

    The default count=-1 reads every item, a length numty does not know,
    so it keeps the stubs' answer.
    """
    try:
        pair = _formal_pair(ctx, "count")
        size = None if pair is None else _size_arg(ctx, pair)
        default = get_proper_type(ctx.default_return_type)
        if (
            size is None
            or (isinstance(size, int) and size < 0)
            or not isinstance(default, Instance)
            or default.type.fullname != NDARRAY_FULLNAME
            or len(default.args) != 2
        ):
            return ctx.default_return_type
        return _ndarray_type(ctx, [size], default.args[1])
    except Exception:
        _swallowed(ctx, "fromiter_function_hook")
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
    A literal index outside [0, size) is an error, as numpy raises for it
    (a negative one too), reported past the trial.
    """
    try:
        default = get_proper_type(ctx.default_return_type)
        sizes = _shape_arg(ctx, "shape")
        pair = _formal_pair(ctx, "indices")
        if sizes is not None and pair is not None and all(isinstance(d, int) for d in sizes):
            total = math.prod(d for d in sizes if isinstance(d, int))
            for index in _int_shape_from_arg(*pair) or []:
                if not 0 <= index < total:
                    with _past_overload_trial(ctx):
                        ctx.api.fail(
                            f"unravel_index index {index} is out of range for shape {_dims_str(sizes)} of size {total}",
                            ctx.context,
                            code=NUMTY_AXIS,
                        )
                    return ctx.default_return_type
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


def _coordinate_refused(
    ctx: FunctionContext, sizes: list[int | Type], multi: TupleType, expr: Expression | None
) -> bool:
    """ravel_multi_index: a literal coordinate outside [0, size) of its axis, with mode="raise"; True after a report.

    numpy raises ValueError ("invalid entry in coordinates array") there,
    a negative coordinate included. Past the trial, as the count report.
    """
    mode = _formal_pair(ctx, "mode")
    if mode is not None and _string_value(mode[0]) != "raise":
        return False
    exprs = expr.items if isinstance(expr, TupleExpr) and len(expr.items) == len(multi.items) else None
    for axis, (item, size) in enumerate(zip(multi.items, sizes)):
        values = _int_shape_from_arg(item, exprs[axis] if exprs is not None else None) or []
        bad = [value for value in values if isinstance(size, int) and not 0 <= value < size]
        if bad:
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    f"ravel_multi_index index {bad[0]} is out of range for axis {axis} with size {size} "
                    f"of dims {_dims_str(sizes)}",
                    ctx.context,
                    code=NUMTY_AXIS,
                )
            return True
    return False


def ravel_multi_index_function_hook(ctx: FunctionContext) -> Type:
    """np.ravel_multi_index(multi_index, dims): the index arrays' shape, in intp.

    `multi_index` is a tuple with one integer array or scalar per entry
    of `dims`. Arrays of different shapes (numpy broadcasts them) and a
    list keep the stubs' answer. A count that does not match `dims` is an
    error, as numpy raises for it, reported past the trial (a report
    fails each of the stubs' overloads).
    """
    try:
        default = get_proper_type(ctx.default_return_type)
        sizes = _shape_arg(ctx, "dims")
        pair = _formal_pair(ctx, "multi_index")
        multi = None if pair is None else get_proper_type(pair[0])
        if sizes is not None and isinstance(multi, TupleType) and not _has_unpack(list(multi.items)):
            if len(multi.items) != len(sizes):
                with _past_overload_trial(ctx):
                    ctx.api.fail(
                        f"ravel_multi_index needs one index per dimension of dims {_dims_str(sizes)}, "
                        f"got {len(multi.items)}",
                        ctx.context,
                        code=NUMTY_SHAPE,
                    )
                return ctx.default_return_type
            if _coordinate_refused(ctx, sizes, multi, pair[1] if pair is not None else None):
                return ctx.default_return_type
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
    axis counts the keys. numpy does not broadcast the keys: shapes that
    provably differ are an error (ValueError "all keys need to be the
    same shape"), past the trial. Keys that may differ, a 1-D array of
    keys (numpy answers a scalar), complex keys and a written `axis` keep
    the stubs' answer.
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
            for other in shapes[1:]:
                if first is None or other is None or _has_unpack(first) or _has_unpack(other):
                    continue
                if len(other) != len(first) or any(map(_dims_provably_ne, other, first)):
                    with _past_overload_trial(ctx):
                        ctx.api.fail(
                            f"lexsort keys need the same shape, got {_dims_str(first)} and {_dims_str(other)}",
                            ctx.context,
                            code=NUMTY_SHAPE,
                        )
                    return ctx.default_return_type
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
    (float32 included) into complex128. A long double keeps the stubs'
    answer. A 0-d `a` is an error, as numpy raises for it, reported past
    the trial (a report fails each of the stubs' overloads).
    """
    try:
        pair = _formal_pair(ctx, "a")
        parts = None if pair is None else _ndarray_parts(pair[0])
        if parts is not None and not parts[0]:
            with _past_overload_trial(ctx):
                ctx.api.fail("sort_complex needs at least 1 dimension, got shape ()", ctx.context, code=NUMTY_SHAPE)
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

    An array of rank below 2 (the stubs refuse it) or with sizes that are
    not all one size keeps the stubs' answer; sizes that provably differ
    are an error, as numpy raises for them.
    """
    try:
        pair = _formal_pair(ctx, "arr")
        parts = None if pair is None else _ndarray_parts(pair[0])
        if parts is None or len(parts[0]) < 2 or _has_unpack(parts[0]):
            return ctx.default_return_type
        if any(_dims_provably_ne(d, parts[0][0]) for d in parts[0]):
            # Past the trial: the report failed each of the stubs' overloads.
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    f"diag_indices_from needs all dimensions of equal length, got shape {_dims_str(parts[0])}",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
            return ctx.default_return_type
        if not all(_dim_eq(d, parts[0][0]) for d in parts[0]):
            return ctx.default_return_type
        return _index_tuple(ctx, parts[0][0], len(parts[0]))
    except Exception:
        _swallowed(ctx, "diag_indices_from_function_hook")
        return ctx.default_return_type


def fill_diagonal_function_hook(ctx: FunctionContext) -> Type:
    """np.fill_diagonal(a, val, wrap=False): the stubs' None, with numpy's shape checks.

    numpy raises ValueError for an `a` of fewer than 2 dimensions, and
    for one of 3 or more whose sides are not all one length (a 2-D `a`
    may be any rectangle); both are errors, sides that provably differ
    for the second.
    """
    try:
        pair = _formal_pair(ctx, "a")
        parts = None if pair is None else _ndarray_parts(pair[0]) or _known_rank_parts(pair[0])
        if parts is None or _has_unpack(parts[0]):
            return ctx.default_return_type
        dims, message = parts[0], None
        if len(dims) < 2:
            message = "fill_diagonal needs at least 2 dimensions"
        elif len(dims) > 2 and any(_dims_provably_ne(d, dims[0]) for d in dims):
            message = "fill_diagonal needs all dimensions of equal length from 3 dimensions"
        if message is not None:
            message = f"{message}, got shape {_dims_str(dims)}"
        if message is not None:
            # Past the trial: the report failed each of the stubs' overloads.
            with _past_overload_trial(ctx):
                ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    except Exception:
        _swallowed(ctx, "fill_diagonal_function_hook")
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

    Any other known rank is an error, as numpy raises for it.
    """
    try:
        pair = _formal_pair(ctx, "arr")
        parts = None if pair is None else _ndarray_parts(pair[0])
        if parts is None or _has_unpack(parts[0]):
            return ctx.default_return_type
        if len(parts[0]) != 2:
            ctx.api.fail(
                f"{op} needs a 2-d array, got shape {_dims_str(parts[0])}", ctx.context, code=NUMTY_SHAPE
            )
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
    `x` and an axis out of range are errors, as numpy raises for them,
    reported past the trial (a report fails each of the stubs' overloads).
    """
    try:
        pairs = _all_positionals_expanded(ctx)
        parts = None if not pairs else _ndarray_parts(pairs[0][0])
        if parts is None or _has_unpack(parts[0]):
            return ctx.default_return_type
        dims, dtype = list(parts[0]), parts[1]
        if not dims:
            with _past_overload_trial(ctx):
                ctx.api.fail("unstack needs at least 1 dimension, got shape ()", ctx.context, code=NUMTY_SHAPE)
            return ctx.default_return_type
        axis_pair = _formal_pair(ctx, "axis")
        axis = 0 if axis_pair is None else _int_value(axis_pair[0])
        if axis is None:
            return ctx.default_return_type
        with _past_overload_trial(ctx):
            ax = _check_axis(ctx, "unstack axis", axis, dims)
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
    axis = _rule_size(size, {})
    if isinstance(axis, Run):
        return None
    answer = _sr.slice_length(axis, slice(None, None, 8))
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

    A count that is a size (`count=x.shape[1]`) is that size. A negative
    count past every bit is numpy's ValueError, reported past the trial.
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
        if isinstance(bits, int) and bits < 0:
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    f"{op} count {count} drops more than the {bits - count} bits it unpacks",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
            return None
        return bits
    return _dim_mul_const(ctx, op, index, size, 8)


def _bits_solve(ctx: FunctionContext, op: str) -> Type:
    """np.packbits / np.unpackbits: the size along `axis` in bytes / bits, as uint8.

    No axis flattens first, as numpy does. packbits takes integer or bool
    input and unpackbits uint8; other input, an axis that is not a
    literal, and a size the algebra cannot spell keep the stubs' answer.
    An axis out of range is reported past the trial (a report there fails
    each of the stubs' overloads).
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
        if axis is None:
            return ctx.default_return_type
        with _past_overload_trial(ctx):
            normalized = _check_axis(ctx, f"{op} axis", axis, dims)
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
    # A dtype string ("i8") is read here; the stubs give dtype[Any] for it.
    new_dtype = _named_dtype(ctx) or viewed[1]
    old, new = _dtype_kind_size(dtype), _dtype_kind_size(new_dtype)
    if old is None or new is None or (old[1] != new[1] and not dims):
        return default
    if old[1] == new[1]:
        return _ndarray_type(ctx, dims, new_dtype)
    last = _view_last(ctx, dims[-1], len(dims) - 1, old[1], new[1])
    if last is None:
        return default
    return _ndarray_type(ctx, [*dims[:-1], last], new_dtype)


def view_method_hook(ctx: MethodContext) -> Type:
    try:
        return _view_solve(ctx)
    except Exception:
        _swallowed(ctx, "view_method_hook")
        return ctx.default_return_type


def inplace_sort_method_hook(ctx: MethodContext, op: str) -> Type:
    """a.sort(axis=-1) and a.partition(kth, axis=-1): sorted in place, so None, as the stubs say.

    np.sort and np.partition report an axis out of range, the default -1
    of a 0-d array included, and a literal kth past the axis; numpy raises
    for them in place as well, so the methods report them too.
    """
    try:
        parts = _ndarray_parts(ctx.type) or _known_rank_parts(ctx.type)
        if parts is None or _has_unpack(parts[0]):
            return ctx.default_return_type
        dims = list(parts[0])
        axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
        if axis == "absent" or (isinstance(axis, list) and len(axis) == 1 and isinstance(axis[0], int)):
            if _check_axis(ctx, f"{op} axis", -1 if axis == "absent" else axis[0], dims) is None:
                return ctx.default_return_type
        if op == "partition":
            _kth_in_bounds(ctx, dims, axis, op)
        return ctx.default_return_type
    except Exception:
        _swallowed(ctx, "inplace_sort_method_hook")
        return ctx.default_return_type


def _item_indices(ctx: MethodContext) -> list[Type] | None:
    """The indices of a.item(...) in order, a lone tuple unpacked; None when unreadable."""
    if any(kind == ARG_NAMED for kinds in ctx.arg_kinds for kind in kinds):
        return None
    pairs = _all_positionals_expanded(ctx)
    if pairs is None:
        return None
    if len(pairs) == 1:
        tup = get_proper_type(pairs[0][0])
        if isinstance(tup, TupleType):
            return list(tup.items)
    return [tp for tp, _ in pairs]


def item_method_hook(ctx: MethodContext) -> Type:
    """a.item(*index): one element as a Python scalar, as the stubs say.

    numpy raises when there is no index and the size is not 1, for a
    literal flat index out of range, for a count of indices other than
    the rank, and for a literal index past its axis; each is an error.
    A lone tuple is the index, and a 1-tuple is a flat index, as in
    numpy. Past the trial: the report fails each of the stubs' overloads.
    """
    try:
        parts = _ndarray_parts(ctx.type) or _known_rank_parts(ctx.type)
        if parts is None or _has_unpack(parts[0]):
            return ctx.default_return_type
        dims = list(parts[0])
        indices = _item_indices(ctx)
        if indices is None:
            return ctx.default_return_type
        size: int | None = 1
        for dim in dims:
            size = size * dim if isinstance(dim, int) and size is not None else None
        if not indices:
            if size is not None and size != 1:
                with _past_overload_trial(ctx):
                    ctx.api.fail(
                        f"item with no index needs an array of size 1, got shape {_dims_str(dims)}",
                        ctx.context,
                        code=NUMTY_SHAPE,
                    )
        elif len(indices) == 1:
            if size is not None:
                _index_refused(ctx, "item", indices[0], dims, None, size)
        elif len(indices) != len(dims):
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    f"item needs one index per dimension of shape {_dims_str(dims)}, got {len(indices)}",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
        else:
            for axis, (index, dim) in enumerate(zip(indices, dims)):
                if _index_refused(ctx, "item", index, dims, axis, dim):
                    break
        return ctx.default_return_type
    except Exception:
        _swallowed(ctx, "item_method_hook")
        return ctx.default_return_type


def _puts_something(tp: Type, expr: Expression | None) -> bool:
    """True when put's values are provably not empty: numpy puts nothing, and checks nothing, for none."""
    if isinstance(expr, (ListExpr, TupleExpr)):
        return bool(expr.items) and not any(isinstance(item, StarExpr) for item in expr.items)
    if _is_scalar_member(tp):
        return True
    parts = _ndarray_parts(tp)
    return parts is not None and not _has_unpack(parts[0]) and all(isinstance(d, int) and d > 0 for d in parts[0])


def _slot(ctx: FunctionContext | MethodContext, index: int) -> tuple[Type, Expression | None] | None:
    """The actual bound to the formal at `index`, else None; the method's formals before `/` have no name."""
    if index >= len(ctx.arg_types) or not ctx.arg_types[index]:
        return None
    return ctx.arg_types[index][0], ctx.args[index][0] if ctx.args[index] else None


def put_hook(ctx: FunctionContext | MethodContext, array: Type, first: int) -> Type:
    """np.put(a, ind, v) and a.put(ind, v): None, as the stubs say.

    With mode="raise", the default, numpy raises for an index out of
    range of the flattened array, so a literal one is an error unless
    there are no values to put. `first` is the formal index of ind.
    """
    try:
        parts = _ndarray_parts(array) or _known_rank_parts(array)
        ind, values, mode = (_slot(ctx, first + k) for k in range(3))
        if parts is None or _has_unpack(parts[0]) or ind is None or values is None:
            return ctx.default_return_type
        if mode is not None and _string_value(mode[0]) != "raise":
            return ctx.default_return_type
        dims = list(parts[0])
        size: int | None = 1
        for dim in dims:
            size = size * dim if isinstance(dim, int) and size is not None else None
        indices = _int_shape_from_arg(*ind)
        if size is None or not indices or not _puts_something(*values):
            return ctx.default_return_type
        for index in indices:
            if _index_refused(ctx, "put", index, dims, None, size):
                break
        return ctx.default_return_type
    except Exception:
        _swallowed(ctx, "put_hook")
        return ctx.default_return_type


def put_function_hook(ctx: FunctionContext) -> Type:
    """np.put(a, ind, v, mode="raise"): see put_hook."""
    pair = _slot(ctx, 0)
    return ctx.default_return_type if pair is None else put_hook(ctx, pair[0], 1)


def put_method_hook(ctx: MethodContext) -> Type:
    """a.put(indices, values, /, mode="raise"): see put_hook."""
    return put_hook(ctx, ctx.type, 0)


def mask_size_function_hook(ctx: FunctionContext, op: str) -> Type:
    """np.putmask(a, mask, values) and np.place(arr, mask, vals): None, as the stubs say.

    numpy raises ValueError ("mask and data must be the same size") unless
    the mask has the array's size, whatever its shape; a scalar mask has
    size 1. Known sizes that differ are an error.
    """
    try:
        array, mask = _slot(ctx, 0), _formal_pair(ctx, "mask")
        parts = None if array is None else _ndarray_parts(array[0]) or _known_rank_parts(array[0])
        if parts is None or mask is None or _has_unpack(parts[0]):
            return ctx.default_return_type
        mask_parts = _ndarray_parts(mask[0])
        mask_dims = [] if _is_scalar_member(mask[0]) else None if mask_parts is None else list(mask_parts[0])
        if mask_dims is None or _has_unpack(mask_dims):
            return ctx.default_return_type
        dims = list(parts[0])
        sizes = [math.prod(d for d in ds if isinstance(d, int)) for ds in (dims, mask_dims)]
        if all(isinstance(d, int) for d in dims + mask_dims) and sizes[0] != sizes[1]:
            ctx.api.fail(
                f"{op} mask of shape {_dims_str(mask_dims)} has size {sizes[1]}, "
                f"not the array's {sizes[0]} (shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
        return ctx.default_return_type
    except Exception:
        _swallowed(ctx, "mask_size_function_hook")
        return ctx.default_return_type


def append_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) < 2:
        return ctx.default_return_type
    axis_pair = _formal_pair(ctx, "axis")
    if axis_pair is None and len(pairs) > 2:
        axis_pair = pairs[2]
    # Union arguments reach the hook one member pair at a time, every
    # member of `arr` with every member of `values`. `np.append(1 - y, y)`
    # with `y` a union has co-derived arguments, so each call gives the
    # members paired index-wise (issue 331), as other union inputs do.
    # Not in a loop body (see _in_loop_body): `out = np.append(out, row)`.
    if not _in_loop_body(ctx):
        whole = [_whole_arg_type(ctx, tp, expr) for tp, expr in pairs[:2]]
        dist = _distribute_solve(whole, lambda a, b: _append_types(ctx, a, b, axis_pair))
        if dist is not None:
            return dist
    return _append_types(ctx, pairs[0][0], pairs[1][0], axis_pair)


def _whole_arg_type(ctx: FunctionContext, tp: Type, expr: Expression | None) -> Type:
    """The type of an argument expression before mypy split its union."""
    if expr is None:
        return tp
    try:
        return ctx.api.get_expression_type(expr)
    except Exception:
        _swallowed(ctx, "_whole_arg_type")
        return tp


def _append_parts(ctx: FunctionContext, tp: Type) -> tuple[list[int | Type], Type] | None:
    """An array's (dims, dtype); a scalar is a 0-d array of its default dtype (numpy: asarray)."""
    parts = _ndarray_parts(tp)
    if parts is not None:
        return list(parts[0]), parts[1]
    spec = _scalar_spec(tp)
    dtype = None if spec is None else _construct_dtype(ctx, _WEAK_DEFAULT.get(spec[1], spec[1]))
    return None if dtype is None else ([], dtype)


def _append_types(
    ctx: FunctionContext, a: Type, b: Type, axis_pair: tuple[Type, Expression | None] | None
) -> Type:
    from numty_plugin import _fresh_unknown
    parts_a = _append_parts(ctx, a)
    parts_b = _append_parts(ctx, b)
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    dims_a, dtype_a = parts_a
    dims_b, dtype_b = parts_b
    dtype = _promote_all(ctx, [dtype_a, dtype_b])
    if dtype is None:
        return ctx.default_return_type
    axis_val = _int_or_none(axis_pair)
    if axis_val is None:
        # axis=None ravels both: one axis of size(a) + size(b).
        if _has_unpack(dims_a) or _has_unpack(dims_b):
            return _ndarray_type(ctx, [_fresh_unknown(ctx, "append", 0)], dtype)
        sizes = [_mul_dims(ctx, "append", 0, dims) for dims in (dims_a, dims_b)]
        return _ndarray_type(ctx, [_dim_add2(ctx, "append", 0, *sizes)], dtype)
    if axis_val == "bail":
        return ctx.default_return_type
    assert isinstance(axis_val, int)
    # With an axis numpy concatenates: one rank, the other axes equal.
    if len(dims_a) != len(dims_b):
        if not _has_unpack(dims_a) and not _has_unpack(dims_b):
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    f"append ranks differ: {_dims_str(dims_a)}, {_dims_str(dims_b)}", ctx.context, code=NUMTY_SHAPE
                )
        return ctx.default_return_type
    norm = _check_axis(ctx, "append axis", axis_val, dims_a)
    if norm is None:
        return ctx.default_return_type
    out = list(dims_a)
    for i, (da, db) in enumerate(zip(dims_a, dims_b)):
        if i == norm:
            continue
        if not _dim_eq(da, db):
            if isinstance(da, int) and isinstance(db, int):
                ctx.api.fail(
                    f"append dimension {i} differs: {da} vs {db} "
                    f"(shapes {_dims_str(dims_a)} vs {_dims_str(dims_b)})",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
                return ctx.default_return_type
            return ctx.default_return_type
    out[norm] = _dim_add2(ctx, "append", norm, dims_a[norm], dims_b[norm])
    return _ndarray_type(ctx, out, dtype)


def _insert_count(ctx: FunctionContext, ndim: int) -> int | Type | None:
    """Entries np.insert adds at one integer index: the first axis of the values padded to `ndim`."""
    values = _formal_pair(ctx, "values")
    vdims = None if values is None else _search_values_dims(values[0], values[1])
    if vdims is None or len(vdims) > ndim:
        return None
    return 1 if len(vdims) < ndim else vdims[0]


def _index_refused(
    ctx: FunctionContext | MethodContext,
    op: str,
    index: Type | int,
    dims: list[int | Type],
    norm: int | None,
    size: int | Type,
) -> bool:
    """Report a literal index out of range along `norm` (None: the flattened array); True after a report.

    insert may also add at `size`, the end. Past the trial: the report
    fails each of the stubs' overloads.
    """
    value = index if isinstance(index, int) else _int_value(index)
    end = size + 1 if op == "insert" and isinstance(size, int) else size
    if value is None or not isinstance(size, int) or not isinstance(end, int) or -size <= value < end:
        return False
    where = "the flattened array" if norm is None else f"axis {norm}"
    with _past_overload_trial(ctx):
        ctx.api.fail(
            f"{op} index {value} is out of range for {where} with size {size} (shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_AXIS,
        )
    return True


def insert_function_hook(ctx: FunctionContext) -> Type:
    """np.insert: one integer index adds _insert_count entries, others a fresh unknown (flattened without axis).

    A literal index past either end is an error, as numpy raises for it.
    """
    pairs = _all_positionals(ctx)
    from numty_plugin import _fresh_unknown
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    single = len(pairs) > 1 and _is_single_index(pairs[1][0])
    axis_pair = _formal_pair(ctx, "axis")
    axis_val = None if axis_pair is None else _int_or_none(axis_pair)
    if axis_val == "bail":
        return ctx.default_return_type
    if axis_val is None:
        if not single:
            return _ndarray_type(ctx, [_fresh_unknown(ctx, "insert", 0)], dtype)
        total = _mul_dims(ctx, "insert", 0, list(dims))
        if _index_refused(ctx, "insert", pairs[1][0], list(dims), None, total):
            return ctx.default_return_type
        count = _insert_count(ctx, 1)
        if count is None:
            return _ndarray_type(ctx, [_fresh_unknown(ctx, "insert", 0)], dtype)
        return _ndarray_type(ctx, [_dim_add2(ctx, "insert", 0, total, count)], dtype)
    assert isinstance(axis_val, int)
    norm = _check_axis(ctx, "insert axis", axis_val, dims)
    if norm is None or (single and _index_refused(ctx, "insert", pairs[1][0], list(dims), norm, dims[norm])):
        return ctx.default_return_type
    if single and _insert_values_refused(ctx, list(dims), norm):
        return ctx.default_return_type
    out = list(dims)
    count = _insert_count(ctx, len(dims)) if single else None
    if count is None:
        out[norm] = _fresh_unknown(ctx, "insert", norm)
    else:
        out[norm] = _dim_add2(ctx, "insert", norm, dims[norm], count)
    return _ndarray_type(ctx, out, dtype)


def _number_leaves(expr: Expression) -> bool:
    """A display whose every leaf is a number literal (`[[1.0, -2], [3, 4]]`), not a name that may be an array."""
    if isinstance(expr, (ListExpr, TupleExpr)):
        return all(_number_leaves(item) for item in expr.items)
    if isinstance(expr, UnaryExpr) and expr.op in ("-", "+"):
        return _number_leaves(expr.expr)
    return isinstance(expr, (IntExpr, FloatExpr, ComplexExpr))


def _insert_values_refused(ctx: FunctionContext, dims: list[int | Type], norm: int) -> bool:
    """np.insert at one integer index along `norm`: values that do not fit the slot; True after a report.

    numpy pads the values to the array's rank with leading 1s, moves their
    first axis (the count inserted) to `norm` and assigns them to the slot,
    so every other axis must be 1 or the array's size. Only an array or a
    display of number literals is read.
    """
    values = _formal_pair(ctx, "values")
    if values is None or (isinstance(values[1], (ListExpr, TupleExpr)) and not _number_leaves(values[1])):
        return False
    vdims = _search_values_dims(values[0], values[1])
    if vdims is None or len(vdims) > len(dims) or _has_unpack(vdims) or _has_unpack(dims):
        return False
    padded = [1] * (len(dims) - len(vdims)) + list(vdims)
    moved = padded[1 : norm + 1] + [padded[0]] + padded[norm + 1 :]
    for i, (vd, ad) in enumerate(zip(moved, dims)):
        if i != norm and isinstance(vd, int) and isinstance(ad, int) and vd not in (1, ad):
            ctx.api.fail(
                f"insert values of shape {_dims_str(vdims)} do not fit axis {i} of size {ad} "
                f"(shape {_dims_str(dims)}, inserting along axis {norm})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return True
    return False


def delete_function_hook(ctx: FunctionContext) -> Type:
    """np.delete: one entry less for a single integer index (issue 351).

    A list, slice or mask removes a data-dependent count: that axis is a
    fresh unknown. Without `axis=` the input is flattened first. A literal
    index out of range is an error, as numpy raises for it.
    """
    pairs = _all_positionals(ctx)
    from numty_plugin import _fresh_unknown
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0]) or _known_rank_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    single = len(pairs) > 1 and _is_single_index(pairs[1][0])
    axis_pair = _formal_pair(ctx, "axis")
    if axis_pair is None and len(pairs) > 2:
        axis_pair = pairs[2]
    axis_val = None if axis_pair is None else _int_or_none(axis_pair)
    if axis_val == "bail":
        return ctx.default_return_type
    if axis_val is None:
        if single:
            total = _mul_dims(ctx, "delete", 0, list(dims))
            if _index_refused(ctx, "delete", pairs[1][0], list(dims), None, total):
                return ctx.default_return_type
            return _ndarray_type(ctx, [_dim_add_const(ctx, "delete", 0, total, -1)], dtype)
        return _ndarray_type(ctx, [_fresh_unknown(ctx, "delete", 0)], dtype)
    assert isinstance(axis_val, int)
    norm = _check_axis(ctx, "delete axis", axis_val, dims)
    if norm is None or (single and _index_refused(ctx, "delete", pairs[1][0], list(dims), norm, dims[norm])):
        return ctx.default_return_type
    out = list(dims)
    if single:
        out[norm] = _dim_add_const(ctx, "delete", norm, dims[norm], -1)
    else:
        out[norm] = _fresh_unknown(ctx, "delete", norm)
    return _ndarray_type(ctx, out, dtype)


def _along_axis_dims(
    ctx: FunctionContext,
    op: str,
    dims_a: list[int | Type],
    dims_i: list[int | Type],
    axis_pair: tuple[Type, Expression | None] | None,
) -> list[int | Type] | None:
    """take_along_axis/put_along_axis: the dims the indices pick, else None (after a report, or to bail).

    axis=None flattens, so the indices must be 1-D and are the result.
    Otherwise the axis must be in range and the indices of the array's
    rank, each other axis equal or 1 on either side, as numpy raises.
    """
    axis = _parse_axis_arg(axis_pair)
    if axis is None:
        return None
    if axis in ("absent", "none"):
        if len(dims_i) != 1:
            ctx.api.fail(
                f"{op} with axis=None needs 1-d `indices`, got shape {_dims_str(dims_i)}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return None
        return dims_i
    if not isinstance(axis, list) or len(axis) != 1:
        return None
    norm = _normalize_axis(axis[0], len(dims_a))
    if norm is None:
        ctx.api.fail(
            f"{op} axis {axis[0]} is out of range for {len(dims_a)} dimensions (shape {_dims_str(dims_a)})",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return None
    if len(dims_a) != len(dims_i):
        ctx.api.fail(
            f"{op} `indices` and `arr` must have the same number "
            f"of dimensions (shapes {_dims_str(dims_a)} vs {_dims_str(dims_i)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return None
    out: list[int | Type] = []
    for d, (x, y) in enumerate(zip(dims_a, dims_i)):
        if d == norm:
            # Along the axis the result is the index's size, even when
            # that size is 1 (issue #46: the argmax(keepdims=True) ->
            # take_along_axis idiom); symbolic index dims carry through.
            out.append(y)
        elif _dim_eq(x, y):
            out.append(x)
        elif isinstance(x, int) and x == 1:
            out.append(y)
        elif isinstance(y, int) and y == 1:
            out.append(x)
        elif isinstance(x, int) and isinstance(y, int):
            ctx.api.fail(
                f"{op} shapes mismatch at axis {d}: {x} vs {y} (shapes {_dims_str(dims_a)} vs {_dims_str(dims_i)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return None
        else:
            return None
    return out


def put_along_axis_function_hook(ctx: FunctionContext) -> Type:
    """np.put_along_axis(arr, indices, values, axis): None, as the stubs say.

    numpy raises for the axis, the indices' rank and their other axes as
    take_along_axis does, so they are checked the same way.
    """
    try:
        arr, ind = _formal_pair(ctx, "arr"), _formal_pair(ctx, "indices")
        parts_a = None if arr is None else _ndarray_parts(arr[0])
        parts_i = None if ind is None else _ndarray_parts(ind[0])
        if parts_a is not None and parts_i is not None:
            _along_axis_dims(ctx, "put_along_axis", list(parts_a[0]), list(parts_i[0]), _formal_pair(ctx, "axis"))
        return ctx.default_return_type
    except Exception:
        _swallowed(ctx, "put_along_axis_function_hook")
        return ctx.default_return_type
