"""_joins.py — the index-trick joins np.r_ / np.c_ and np.block (issue 350).

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

import math

from mypy.nodes import (
    ARG_POS, CallExpr, ComplexExpr, Expression, FloatExpr, IntExpr, ListExpr, NameExpr, SliceExpr, TupleExpr,
    UnaryExpr,
)
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, LiteralType, NoneType, TupleType, Type, TypeOfAny, TypeVarType,
    get_proper_type,
)

from ._dtypes import _WEAK_DEFAULT
from ._errors import NUMTY_SHAPE, _quiet_type, _swallowed
from ._types import _dim_eq, _named_sizes_differ, _names_enabled, _ndarray_parts, _ndarray_type, INT_FULLNAME
from ._reshape import (
    _all_positionals, _construct_dtype, _dims_str, _formal_pair, _known_rank_parts, _promote_all, _scalar_key,
)
from ._builders import _builder_single_dim, _concat_merge, _default_dtype, _scalar_ret_name, _stack_promote

Item = tuple[list[int | Type], Type]


def _scalar_item_dtype(
    ctx: FunctionContext | MethodContext, tp: Type, expr: Expression | None
) -> Type | None:
    """dtype of a scalar join item: weak dtype for Python, strong for numpy."""
    if expr is not None:
        if isinstance(expr, IntExpr) and not isinstance(expr.value, bool):
            return _construct_dtype(ctx, "numpy.int64")
        if isinstance(expr, FloatExpr):
            return _construct_dtype(ctx, "numpy.float64")
        if isinstance(expr, NameExpr) and expr.name in ("True", "False"):
            return _construct_dtype(ctx, "numpy.bool")
    key = _scalar_key(tp)
    if key is not None:
        kind, name = key
        return _construct_dtype(ctx, _WEAK_DEFAULT.get(name, name) if kind == "weak" else name)
    # An int-valued TypeVar (e.g. len(x): T) is a 1-element int64 scalar,
    # like a plain-int expression (issue #230).
    proper = get_proper_type(tp)
    if isinstance(proper, TypeVarType):
        upper = get_proper_type(proper.upper_bound)
        if isinstance(upper, Instance) and upper.type.fullname == INT_FULLNAME:
            return _construct_dtype(ctx, "numpy.int64")
    name = _scalar_ret_name(tp)
    return None if name is None else _construct_dtype(ctx, name)


def _display_of_arrays(ctx: MethodContext, expr: Expression | None) -> Item | None:
    """`[a, b]` of arrays of one shape as an item: `(2, *shape)`, as `np.array` reads it."""
    if not isinstance(expr, ListExpr) or not expr.items:
        return None
    rows: list[Item] = []
    for e in expr.items:
        try:
            parts = _ndarray_parts(ctx.api.get_expression_type(e))
        except Exception:
            _swallowed(ctx, "_display_of_arrays")
            return None
        if parts is None:
            return None
        if rows and (len(parts[0]) != len(rows[0][0]) or not all(map(_dim_eq, parts[0], rows[0][0]))):
            return None
        rows.append((list(parts[0]), parts[1]))
    dtype = _promote_all(ctx, [dtype for _, dtype in rows])
    return None if dtype is None else ([len(rows), *rows[0][0]], dtype)


def _slice_item(ctx: MethodContext, tp: Type, item: SliceExpr, index: int) -> Item | None:
    """A slice in np.r_/np.c_ as numpy reads it, else None to bail.

    numpy makes `arange(start, stop, step)` of it, or `linspace(start,
    stop, num)` for a complex step of magnitude num: int64 for int parts,
    float64 with a float part or a complex step. The length is counted as
    for an mgrid slice (`_grid_axis`). A complex start or stop bails.
    """
    sl = get_proper_type(tp)
    if not isinstance(sl, Instance) or sl.type.fullname != "builtins.slice" or len(sl.args) != 3:
        return None
    kinds = [_grid_kind(a) for a in sl.args]
    if "bail" in kinds or "builtins.complex" in kinds[:2]:
        return None
    length = _grid_axis(ctx, item, kinds, index, "r_")
    inexact = any(k in ("builtins.float", "builtins.complex") for k in kinds)
    dtype = _construct_dtype(ctx, "numpy.float64" if inexact else "numpy.int64")
    if length is None or dtype is None:
        return None
    return ([max(0, length) if isinstance(length, int) else length], dtype)


def _index_trick_items(ctx: MethodContext) -> list[Item] | None:
    """Items of `np.r_[...]` / `np.c_[...]`: arrays as they are, scalars and 0-d arrays as (1,).

    A slice is the range numpy makes of it (`_slice_item`).
    """
    pairs = _all_positionals(ctx)
    if len(pairs) != 1:
        return None
    tp, expr = pairs[0]
    proper = get_proper_type(tp)
    # One item, not a tuple of them: `np.r_[x]`, `np.r_[[a, b]]` (issue 412).
    item_types = list(proper.items) if isinstance(proper, TupleType) else [tp]
    # expr should mirror the TupleType; if not, fall back to types alone.
    expr_items: list[Expression | None]
    if not isinstance(proper, TupleType):
        expr_items = [expr]
    elif isinstance(expr, TupleExpr) and len(expr.items) == len(item_types):
        expr_items = list(expr.items)
    else:
        expr_items = [None] * len(item_types)
    items: list[Item] = []
    for item_tp, item_expr in zip(item_types, expr_items):
        if isinstance(item_expr, SliceExpr):
            sliced = _slice_item(ctx, item_tp, item_expr, len(items))
            if sliced is None:
                return None
            items.append(sliced)
            continue
        rows = _display_of_arrays(ctx, item_expr)
        if rows is not None:
            items.append(rows)
            continue
        parts = _ndarray_parts(item_tp)
        if parts is not None:
            dims, dtype = parts
            # numpy reads each item with ndmin=1: a 0-d array is (1,).
            items.append((list(dims) or [1], dtype))
            continue
        scalar_dtype = _scalar_item_dtype(ctx, item_tp, item_expr)
        if scalar_dtype is None:
            return None
        items.append(([1], scalar_dtype))
    return items or None


def r_getitem_hook(ctx: MethodContext) -> Type:
    """np.r_[...]: concatenate scalars/arrays along axis 0 (issue #230).

    Minimal solver for the common cases (np.r_[0.0, x], run boundaries
    np.r_[True, x[1:] != x[:-1]]). Each item is an array (dims kept) or
    a Python/numpy scalar (1-D [1] with the weak dtype). Items promote
    like concatenate and merge along axis 0.
    """
    items = _index_trick_items(ctx)
    if items is None:
        return ctx.default_return_type
    dtype = _promote_all(ctx, [dtype for _, dtype in items])
    if dtype is None:
        dtype = _default_dtype(ctx)
    return _concat_merge(ctx, "r_", items, dtype, 0)


def c_getitem_hook(ctx: MethodContext) -> Type:
    """np.c_[...]: column_stack's promotion, joined along the last axis (issue 350).

    numpy's CClass reads each item with ndmin=2 and trans1d=0: a scalar
    is (1, 1) and a 1-D array a column (N, 1); higher ranks are kept.
    """
    items = _index_trick_items(ctx)
    if items is None:
        return ctx.default_return_type
    dtype = _promote_all(ctx, [dtype for _, dtype in items])
    if dtype is None:
        dtype = _default_dtype(ctx)
    promoted = [_stack_promote(dims, "column_stack") for dims, _ in items]
    if len({len(dims) for dims in promoted}) != 1:
        ctx.api.fail(
            "c_ ranks differ: " + ", ".join(_dims_str(dims) for dims in promoted),
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    return _concat_merge(
        ctx, "c_", [(dims, dtype) for dims in promoted], dtype, len(promoted[0]) - 1
    )


def _block_leaves(
    ctx: FunctionContext, expr: Expression, depth: int, leaves: list[tuple[int, Item]]
) -> object:
    """The nesting of a block display: a list of children, or a leaf index.

    Each leaf is recorded with its list depth. Anything but a list
    display of arrays and scalars is None (left to the stubs).
    """
    if isinstance(expr, ListExpr):
        if not expr.items:
            return None
        children = []
        for item in expr.items:
            child = _block_leaves(ctx, item, depth + 1, leaves)
            if child is None:
                return None
            children.append(child)
        return children
    if depth == 0 or isinstance(expr, TupleExpr):
        # numpy refuses a tuple in a block; a bare array is no block.
        return None
    try:
        tp = ctx.api.get_expression_type(expr)
    except Exception:
        _swallowed(ctx, "_block_leaves")
        return None
    if tp is None:
        return None
    parts = _ndarray_parts(tp) or _known_rank_parts(tp)
    if parts is not None:
        leaves.append((depth, (list(parts[0]), parts[1])))
        return len(leaves) - 1
    dtype = _scalar_item_dtype(ctx, tp, expr)
    if dtype is None:
        return None
    leaves.append((depth, ([], dtype)))
    return len(leaves) - 1


def block_function_hook(ctx: FunctionContext) -> Type:
    """np.block of a nested list display (issue 350).

    numpy promotes every item to ndim = max(list depth, largest item
    rank) by prepending 1s; the innermost lists join along the last
    axis, the lists around them along the axis before it, and so on.
    `np.block([a, b])` of matrices is hstack, `np.block([[a], [b]])`
    vstack. A ragged nesting, an empty list, a tuple or an opaque
    sequence is left to the stubs.
    """
    pairs = _all_positionals(ctx)
    if len(pairs) != 1 or pairs[0][1] is None:
        return ctx.default_return_type
    leaves: list[tuple[int, Item]] = []
    tree = _block_leaves(ctx, pairs[0][1], 0, leaves)
    if tree is None or not leaves:
        return ctx.default_return_type
    depths = {depth for depth, _ in leaves}
    if len(depths) != 1:
        return ctx.default_return_type
    list_depth = depths.pop()
    ndim = max(list_depth, *(len(dims) for _, (dims, _) in leaves))
    dtype = _promote_all(ctx, [dtype for _, (_, dtype) in leaves])
    if dtype is None:
        dtype = _default_dtype(ctx)
    promoted = [[1] * (ndim - len(dims)) + dims for _, (dims, _) in leaves]
    out_dtype: Type = dtype
    # Each join mints its own unknowns (issue 405): two block rows whose
    # heights are not known are two sizes, not one counted twice.
    merges: list[int] = []

    def join(node: object, level: int) -> list[int | Type] | None:
        if isinstance(node, int):
            return promoted[node]
        assert isinstance(node, list)
        parts: list[list[int | Type]] = []
        for child in node:
            dims = join(child, level + 1)
            if dims is None:
                return None
            parts.append(dims)
        if len(parts) == 1:
            return parts[0]
        # The outermost list (level 1) joins along axis -list_depth.
        merges.append(len(merges))
        merged = _concat_merge(
            ctx, "block", [(dims, out_dtype) for dims in parts], out_dtype, ndim - (list_depth - level + 1),
            role=f"block.{merges[-1]}",
        )
        merged_parts = _ndarray_parts(merged)
        return None if merged_parts is None else list(merged_parts[0])

    out = join(tree, 1)
    if out is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, out, dtype)


def set_op_function_hook(ctx: FunctionContext, op: str) -> Type:
    """union1d / intersect1d / setdiff1d / setxor1d of two arrays (issue 406).

    One axis whose length depends on the values, like `np.unique`. The
    dtype is the promotion of the two, and the first array's for
    `setdiff1d`. `return_indices` makes a tuple: the stubs' answer.
    """
    from numty_plugin import _fresh_unknown
    pairs = _all_positionals(ctx)
    if len(pairs) < 2 or _formal_pair(ctx, "return_indices") is not None:
        return ctx.default_return_type
    first, second = _ndarray_parts(pairs[0][0]), _ndarray_parts(pairs[1][0])
    if first is None or second is None:
        return ctx.default_return_type
    dtype = first[1] if op == "setdiff1d" else _promote_all(ctx, [first[1], second[1]])
    if dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, [_fresh_unknown(ctx, op, 0)], dtype)


def ix_function_hook(ctx: FunctionContext) -> Type:
    """np.ix_ of 1-D integer arrays: an open mesh, one array an axis (issue 412).

    `np.ix_(rows, cols)` is `((M, 1), (1, K))`, so `a[np.ix_(rows, cols)]`
    is `(M, K)`. A boolean array is replaced by the positions of its
    True entries, whose count is not known: the stubs' answer.
    """
    pairs = _all_positionals(ctx)
    items: list[Type] = []
    for i, (tp, _) in enumerate(pairs):
        parts = _ndarray_parts(tp)
        proper = get_proper_type(parts[1]) if parts is not None else None
        element = get_proper_type(proper.args[0]) if isinstance(proper, Instance) and proper.args else None
        if parts is None or len(parts[0]) != 1 or not isinstance(element, Instance):
            return ctx.default_return_type
        if not element.type.has_base("numpy.integer"):
            return ctx.default_return_type
        dims: list[int | Type] = [1] * len(pairs)
        dims[i] = parts[0][0]
        items.append(_ndarray_type(ctx, dims, parts[1]))
    if not items:
        return ctx.default_return_type
    return TupleType(items, ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.explicit)]))


# The stacking functions whose list display gets the follow-on (issue 409).
_JOIN_SIGNATURES = {
    "numpy._core.shape_base.hstack": "hstack",
    "numpy._core.shape_base.vstack": "vstack",
    "numpy._core.shape_base.stack": "stack",
    "numpy.lib._shape_base_impl.column_stack": "column_stack",
    "numpy.lib._shape_base_impl.dstack": "dstack",
}
# The axis each stacking function joins, by the items' own rank (None: no
# axis of the items is joined, they are lifted first): the axes that are
# not joined must agree (issue 409).
_JOINED_AXIS = {
    "hstack": lambda rank: 0 if rank == 1 else 1,
    "vstack": lambda rank: None if rank == 1 else 0,
    "column_stack": lambda rank: None if rank == 1 else 1,
    "dstack": lambda rank: None if rank <= 2 else 2,
    "stack": lambda rank: None,
}


def _join_names_clash(ctx: FunctionSigContext, op: str, items: list[Expression]) -> bool:
    """Whether the function hook makes the names report for a display of arrays (issue 409).

    Two different names on an axis that is not joined, with `numty-names`
    on. Items of different ranks, or one that is not an array of known
    sizes: no.
    """
    if not _names_enabled(ctx):
        return False
    dims: list[list[int | Type]] = []
    for item in items:
        part = _ndarray_parts(_quiet_type(ctx, item))
        if part is None:
            return False
        dims.append(list(part[0]))
    if len(dims) < 2 or len({len(d) for d in dims}) != 1 or not dims[0]:
        return False
    joined = _JOINED_AXIS[op](len(dims[0]))
    for axis in range(len(dims[0])):
        if axis == joined:
            continue
        sizes = [d[axis] for d in dims]
        if any(_named_sizes_differ(a, b) for i, a in enumerate(sizes) for b in sizes[i + 1 :]):
            return True
    return False


def join_signature_hook(ctx: FunctionSigContext, op: str) -> FunctionLike:
    """The sequence argument as Any when the names report will be made (issue 409).

    With three items or more in a list display, the report fails each
    overload item mypy tries, and its fallback adds an `[arg-type]` error
    about `list[object]` against the first, as for `np.dot` (issue 364).
    The report stands alone with the argument widened; every other call
    keeps the stubs' signature.
    """
    sig = ctx.default_signature
    try:
        call = ctx.context
        if not isinstance(sig, CallableType) or not isinstance(call, CallExpr) or not call.args:
            return sig
        display = call.args[0]
        if call.arg_kinds[0] != ARG_POS or not isinstance(display, (ListExpr, TupleExpr)):
            return sig
        if not _join_names_clash(ctx, op, list(display.items)):
            return sig
        return sig.copy_modified(arg_types=[AnyType(TypeOfAny.explicit)] + list(sig.arg_types[1:]))
    except Exception:
        _swallowed(ctx, "join_signature_hook")
        return sig


def _grid_number(expr: Expression | None) -> int | float | complex | None:
    """A literal number in a grid slice (`3`, `-2.5`, `5j`), else None."""
    sign = 1
    if isinstance(expr, UnaryExpr) and expr.op in ("-", "+"):
        sign, expr = (-1 if expr.op == "-" else 1), expr.expr
    if isinstance(expr, (IntExpr, FloatExpr, ComplexExpr)) and not isinstance(expr.value, bool):
        return sign * expr.value
    return None


def _grid_kind(tp: Type) -> str | None:
    """builtins name of a slice part's type (None when left out), "bail" for any other type."""
    proper = get_proper_type(tp)
    if isinstance(proper, NoneType):
        return None
    if isinstance(proper, TypeVarType):
        proper = get_proper_type(proper.upper_bound)
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    name = proper.type.fullname if isinstance(proper, Instance) else ""
    return name if name in ("builtins.int", "builtins.float", "builtins.complex") else "bail"


def _grid_axis(
    ctx: MethodContext, item: Expression, kinds: list[str | None], index: int, op: str = "mgrid"
) -> int | Type | None:
    """The length of one mgrid/ogrid slice, as numpy counts it, else None to bail.

    `kinds` are the builtin names of start, stop and step (None when left
    out). A complex step is a count of points; else the length is
    ceil((stop - start) / step). A stop held in a size (`:h`) with no
    start or step is that size; other unread lengths are a fresh unknown.
    """
    from numty_plugin import _fresh_unknown
    if not isinstance(item, SliceExpr) or item.end_index is None:
        return None
    start, stop, step = (_grid_number(e) for e in (item.begin_index, item.end_index, item.stride))
    if kinds[2] == "builtins.complex":
        return int(abs(step)) if isinstance(step, complex) else _fresh_unknown(ctx, op, index)
    start = 0 if item.begin_index is None else start
    step = 1 if item.stride is None else step
    if isinstance(start, (int, float)) and isinstance(stop, (int, float)) and isinstance(step, (int, float)):
        if step == 0:
            return None
        if isinstance(start, int) and isinstance(stop, int) and isinstance(step, int):
            return -((start - stop) // step)
        return math.ceil((stop - start) / step)
    if start == 0 and step == 1:
        try:
            size = _builder_single_dim((ctx.api.get_expression_type(item.end_index), item.end_index))
        except Exception:
            _swallowed(ctx, "_grid_axis")
            return None
        if size is not None:
            return size
    return _fresh_unknown(ctx, op, index)


def grid_getitem_hook(ctx: MethodContext, sparse: bool) -> Type:
    """np.mgrid[...] and np.ogrid[...] of slices (numpy's nd_grid).

    One slice gives a 1-D array of its length. k slices give `(k, *lens)`
    for mgrid and, for ogrid, k arrays of rank k, each with its length on
    its own axis and 1 elsewhere. A float anywhere, or a complex step,
    makes them float64, else int64. A negative length is an empty axis,
    except for mgrid of several slices, where numpy raises.
    """
    try:
        pairs = _all_positionals(ctx)
        if len(pairs) != 1:
            return ctx.default_return_type
        tp, expr = pairs[0]
        if expr is None:
            return ctx.default_return_type
        proper = get_proper_type(tp)
        slice_types = list(proper.items) if isinstance(proper, TupleType) else [tp]
        items: list[Expression] = list(expr.items) if isinstance(expr, TupleExpr) else [expr]
        if len(items) != len(slice_types):
            return ctx.default_return_type
        lengths: list[int | Type] = []
        has_float = False
        for i, (item, slice_tp) in enumerate(zip(items, slice_types)):
            sl = get_proper_type(slice_tp)
            if not isinstance(sl, Instance) or sl.type.fullname != "builtins.slice" or len(sl.args) != 3:
                return ctx.default_return_type
            kinds = [_grid_kind(a) for a in sl.args]
            if "bail" in kinds:
                return ctx.default_return_type
            has_float = has_float or any(k in ("builtins.float", "builtins.complex") for k in kinds)
            length = _grid_axis(ctx, item, kinds, i)
            if length is None or (isinstance(length, int) and length < 0 and not sparse and len(items) > 1):
                return ctx.default_return_type
            lengths.append(max(0, length) if isinstance(length, int) else length)
        dtype = _construct_dtype(ctx, "numpy.float64" if has_float else "numpy.int64")
        if dtype is None:
            return ctx.default_return_type
        if not isinstance(expr, TupleExpr):
            return _ndarray_type(ctx, lengths, dtype)
        if not sparse:
            return _ndarray_type(ctx, [len(lengths), *lengths], dtype)
        rank = len(lengths)
        arrays: list[Type] = [
            _ndarray_type(ctx, [n if j == i else 1 for j in range(rank)], dtype) for i, n in enumerate(lengths)
        ]
        return TupleType(arrays, ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.explicit)]))
    except Exception:
        _swallowed(ctx, "grid_getitem_hook")
        return ctx.default_return_type
