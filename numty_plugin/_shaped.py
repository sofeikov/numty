"""_shaped.py — np.resize, np.indices, np.meshgrid and the window functions:
arrays whose shape is read from a shape or size argument, as np.zeros reads
one, or from the sizes of the inputs.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from mypy.plugin import FunctionContext
from mypy.types import AnyType, Instance, TupleType, Type, TypeOfAny, get_proper_type

from ._errors import _swallowed
from ._types import _ndarray_parts, _ndarray_type
from ._reshape import _all_positionals_expanded, _construct_dtype, _fold_flag, _formal_pair
from ._builders import _builder_shape
from ._linalg import _string_value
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
