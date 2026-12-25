"""_joins.py — np.concatenate and np.stack, the index-trick joins np.r_ /
np.c_ and np.block (issue 350).

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from mypy.nodes import (
    ARG_POS, CallExpr, ComplexExpr, Expression, FloatExpr, IndexExpr, IntExpr, ListExpr, NameExpr, SliceExpr,
    TupleExpr, UnaryExpr,
)
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, LiteralType, NoneType, TupleType, Type, TypeOfAny, TypeVarType,
    get_proper_type,
)

from ._dtypes import _WEAK_DEFAULT, _result_type
from ._errors import NUMTY_BAIL, NUMTY_SHAPE, _quiet_type, _swallowed
from shaperules.forms import PolyForm

from ._guards import _asked, _equal_there, _site_facts
from ._memo import expression_type
from ._rules import Known, Refused, Run, Unknown, _sr
from ._repairs import _item_exprs, _message_count, _repair_note
from ._unknowns import _is_one_size_unknown, _is_same_unknown
from ._types import (
    INT_FULLNAME, _dim_add2, _dim_eq, _dim_str, _has_unpack, _mul_dims, _named_sizes_differ, _names_enabled,
    _ndarray_parts, _ndarray_type, _parts_or_unpack, _report_names, _rule_dim, _rule_size, _union_results,
)
from ._reshape import (
    _all_positionals, _check_axis, _construct_dtype, _dims_str, _dtype_fullname, _fail_axis, _formal_pair,
    _is_plain_int, _known_rank_parts, _promote_all, _scalar_key, _weak_name,
)
from ._sequences import _local_list_expr, _without_empty
from ._builders import (
    _builder_single_dim, _concat_axis, _concat_dynamic, _concat_merge, _concatenate_array, _default_dtype,
    _dynamic_sequence_element, _is_dynamic_sequence, _is_empty_sequence, _given_other_axes, _join_clash, _join_dtype,
    _ranks_differ, _scalar_ret_name, _sequence_parts, _sequence_variants, _stack_dynamic, _stack_promote,
)

Item = tuple[list[int | Type], Type]


def _scalar_item_dtype(
    ctx: FunctionContext | MethodContext, tp: Type, expr: Expression | None
) -> Type | None:
    """dtype of a scalar join item: the default one for a Python number, its own for a numpy scalar."""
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
            parts = _ndarray_parts(expression_type(ctx.api, e))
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


def _index_trick_items(ctx: MethodContext) -> tuple[list[Item], Type] | None:
    """Items of `np.r_[...]` / `np.c_[...]` and their dtype: arrays as they are, scalars and 0-d arrays as (1,).

    A slice is the range numpy makes of it (`_slice_item`). A Python
    number is weak, as in an operator: `np.r_[0.0, x]` of a float32 `x`
    is float32. A range or a list beside it is an array, so strong.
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
    weak: dict[int, str] = {}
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
        number = _weak_name(item_tp)
        if number is not None:
            weak[len(items)] = number
        items.append(([1], scalar_dtype))
    if not items:
        return None
    dtypes = [dtype for _, dtype in items]
    dtype = _weak_joined_dtype(ctx, dtypes, weak) if weak else None
    return items, dtype or _promote_all(ctx, dtypes) or _default_dtype(ctx)


def _weak_joined_dtype(ctx: MethodContext, dtypes: list[Type], weak: dict[int, str]) -> Type | None:
    """The dtype of items of which some (`weak`, index to builtins name) are Python numbers, else None."""
    specs: list[tuple[str, str]] = []
    for i, dtype in enumerate(dtypes):
        name = _dtype_fullname(dtype)
        if name is None:
            return None
        specs.append(("weak", weak[i]) if i in weak else ("strong", name))
    found = _result_type(specs)
    if found is None:
        return None
    # An array's own spelling of the dtype (`floating[_32Bit]`) is kept.
    same = (dtype for i, dtype in enumerate(dtypes) if i not in weak and specs[i][1] == found)
    return next(same, None) or _construct_dtype(ctx, found)


def r_getitem_hook(ctx: MethodContext) -> Type:
    """np.r_[...]: concatenate scalars/arrays along axis 0 (issue #230).

    Minimal solver for the common cases (np.r_[0.0, x], run boundaries
    np.r_[True, x[1:] != x[:-1]]). Each item is an array (dims kept) or
    a Python/numpy scalar (1-D [1], a Python number weak). Items merge
    along axis 0.
    """
    found = _index_trick_items(ctx)
    if found is None:
        return ctx.default_return_type
    items, dtype = found
    return _concat_merge(ctx, "r_", items, dtype, 0)


def c_getitem_hook(ctx: MethodContext) -> Type:
    """np.c_[...]: column_stack's promotion, joined along the last axis (issue 350).

    numpy's CClass reads each item with ndmin=2 and trans1d=0: a scalar
    is (1, 1) and a 1-D array a column (N, 1); higher ranks are kept.
    """
    found = _index_trick_items(ctx)
    if found is None:
        return ctx.default_return_type
    items, dtype = found
    promoted = [_stack_promote(dims, "column_stack") for dims, _ in items]
    if len({len(dims) for dims in promoted}) != 1:
        return _ranks_differ(ctx, "c_", promoted)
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
        tp = expression_type(ctx.api, expr)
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
    "numpy._core.multiarray.concatenate": "concatenate",
    "numpy.concat": "concatenate",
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


def _local_list_object(ctx: FunctionSigContext, expr: Expression) -> bool:
    """Whether `expr` is an unannotated array-list local (or slice) mypy joined to `list[object]` (issue #590)."""
    base = expr.base if isinstance(expr, IndexExpr) and isinstance(expr.index, SliceExpr) else expr
    local = _local_list_expr(ctx, base)
    if local is None:
        return False
    tp = get_proper_type(_quiet_type(ctx, expr))
    if not (isinstance(tp, Instance) and tp.type.fullname == "builtins.list" and len(tp.args) == 1):
        return False
    elem = get_proper_type(tp.args[0])
    if not (isinstance(elem, Instance) and elem.type.fullname == "builtins.object"):
        return False
    for item in local.items:
        itp = _quiet_type(ctx, item)
        if _ndarray_parts(itp) is None and _known_rank_parts(itp) is None and _parts_or_unpack(itp) is None:
            if not (isinstance(item, ListExpr) and item.items):
                return False
    return True


def join_signature_hook(ctx: FunctionSigContext, op: str) -> FunctionLike:
    """The sequence argument as Any for names reports (#409) or local `list[object]` (#590).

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
        if call.arg_kinds[0] != ARG_POS:
            return sig
        widen = (
            isinstance(display, (ListExpr, TupleExpr))
            and op in _JOINED_AXIS
            and _join_names_clash(ctx, op, list(display.items))
        ) or _local_list_object(ctx, display)
        if not widen:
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
            size = _builder_single_dim((expression_type(ctx.api, item.end_index), item.end_index))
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


def concatenate_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    variants = _sequence_variants(ctx, pairs[0][0], pairs[0][1])
    if variants is not None:
        return _union_results([_concatenate_items(ctx, pairs, items) for items in variants])
    items = _sequence_parts(ctx, pairs[0][0], pairs[0][1], runs=True)
    if items is None:
        whole = _ndarray_parts(pairs[0][0]) or _known_rank_parts(pairs[0][0])
        if whole is not None and not _has_unpack(whole[0]):
            return _concatenate_array(ctx, pairs, list(whole[0]), whole[1])
        if _is_empty_sequence(pairs[0][0], pairs[0][1]):
            ctx.api.fail(
                "concatenate needs at least one array (got an empty sequence)",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        if _is_dynamic_sequence(pairs[0][0], pairs[0][1]):
            elem = _dynamic_sequence_element(ctx, pairs[0][0], pairs[0][1])
            if elem is not None:
                return _concat_dynamic(ctx, pairs, elem)
            ctx.api.fail(
                "concatenate: the items have no known shape; "
                "annotate the items or ignore",
                ctx.context,
                code=NUMTY_BAIL,
            )
            return AnyType(TypeOfAny.from_error)
        return ctx.default_return_type
    return _with_repair_note(ctx, "concatenate", pairs, items, _concatenate_items)


def _join_run(
    ctx: FunctionContext,
    op: str,
    axis: int | str | None,
    items: list[tuple[list[int | Type], Type]],
    dtype: Type,
) -> Type:
    """np.stack, np.concatenate or np.append of items over `*Ts` (issue 411).

    The rule answers when the joined axis is outside `*Ts`: among the
    sizes after it for a negative axis, before it for a non-negative
    one. Items that hold `*Ts` beside different numbers of other axes
    differ in rank at every length of it (shaperules 0.8.1). Where an
    operand has no axes, or the axis is out of range while `*Ts` is
    short, that answer is `Unknown` and the likely reading is still the
    ranks (shaperules#250). Anything else is the stubs' answer.
    """
    from numty_plugin import _materialize_dim
    if not isinstance(axis, int) or isinstance(axis, bool):
        return ctx.default_return_type
    held: dict[object, int | Type] = {}
    shapes = [tuple(_rule_size(d, held) for d in dims) for dims, _ in items]
    answer = _asked(_sr.stack if op == "stack" else _sr.concatenate, shapes, axis)
    if isinstance(answer, Refused):
        refusal = answer.refusal
        if refusal.axis is None and (refusal.kind == "join-rank" or _other_ranks(shapes)):
            return _ranks_differ(ctx, op, [dims for dims, _ in items])
        if refusal.axis is None and refusal.kind in ("join-mismatch", "stack-mismatch"):
            ctx.api.fail(
                f"{op} dimensions differ: no sizes fit every axis at once "
                f"(shapes {', '.join(_dims_str(dims) for dims, _ in items)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        if refusal.axis is not None and len(refusal.sizes) == 2:
            x, y = (_rule_dim(size, held) for size in refusal.sizes)
            ctx.api.fail(
                f"{op} dimension {refusal.axis} differs: {_dim_str(x)} vs {_dim_str(y)}{_given_other_axes(x, y)} "
                f"(shapes {', '.join(_dims_str(dims) for dims, _ in items)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
        return ctx.default_return_type
    if (
        isinstance(answer, Unknown)
        and isinstance(answer.likely, Refused)
        and answer.likely.refusal.axis is None
        and answer.likely.refusal.kind in ("join-rank", "stack-mismatch")
    ):
        # The ranks differ at every length of *Ts. An operand with no axes, or an axis still out of
        # range, is raised first, so the answer is Unknown; the likely reading is that rank refusal.
        return _ranks_differ(ctx, op, [dims for dims, _ in items])
    if not isinstance(answer, Known):
        return ctx.default_return_type
    out: list[int | Type] = []
    for i, size in enumerate(answer.value):
        if isinstance(size, int):
            out.append(size)
        elif size in held:
            out.append(held[size])
        elif isinstance(size, PolyForm):
            out.append(_materialize_dim(ctx, op, i, size))
        else:
            return ctx.default_return_type
    return _ndarray_type(ctx, out, dtype)


def _other_ranks(shapes: Sequence[Sequence[object]]) -> bool:
    """Whether two items over `*Ts` have other numbers of axes beside it."""
    return len({(len(shape), sum(isinstance(size, Run) for size in shape)) for shape in shapes}) > 1


def _concatenate_items(
    ctx: FunctionContext,
    pairs: list[tuple[Type, Expression | None]],
    items: list[tuple[list[int | Type], Type]],
) -> Type:
    """np.concatenate of known (dims, dtype) items."""
    dtype = _join_dtype(ctx, items)
    if dtype is None:
        return ctx.default_return_type
    items = _without_empty(items)
    axis = _concat_axis(ctx, pairs)
    if isinstance(axis, int) and not isinstance(axis, bool):
        return _join_along(ctx, "concatenate", items, dtype, axis)
    if (
        axis is None
        and _surely_an_int_axis(ctx, pairs)
        and not any(_has_unpack(dims) for dims, _ in items)
        and len({len(dims) for dims, _ in items}) != 1
    ):
        # A runtime axis (`axis=k`, `k: int`): the ranks must agree
        # whatever it is (issue 581, scipy's `csd` zero-pad).
        return _ranks_differ(ctx, "concatenate", [dims for dims, _ in items])
    if axis == "none" and not any(_has_unpack(dims) for dims, _ in items):
        # Flattened size is the sum of each input's size (0-d counts as
        # 1, the empty product); symbolic sizes add/multiply exactly
        # (issue #46), never the product of every dim.
        total: int | Type = 0
        for dims, _ in items:
            total = _dim_add2(
                ctx,
                "concatenate",
                0,
                total,
                _mul_dims(ctx, "concatenate", 0, list(dims)),
            )
        return _ndarray_type(ctx, [total], dtype)
    return ctx.default_return_type


def _surely_an_int_axis(ctx: FunctionContext, pairs: list[tuple[Type, Expression | None]]) -> bool:
    """Whether the `axis` of a join is an `int` that cannot be None (issue 581).

    `axis=None` flattens, so an `int | None` axis may join any ranks.
    """
    pair = _formal_pair(ctx, "axis")
    if pair is None and len(pairs) > 1:
        pair = pairs[1]
    if pair is None:
        return False
    proper = get_proper_type(pair[0])
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    if isinstance(proper, TypeVarType):
        proper = get_proper_type(proper.upper_bound)
    return isinstance(proper, Instance) and proper.type.fullname == "builtins.int"


def _join_along(
    ctx: FunctionContext, op: str, items: list[tuple[list[int | Type], Type]], dtype: Type, axis: int
) -> Type:
    """np.concatenate of known items along `axis`, or np.append with an axis, which is one.

    One rank, every other axis one size (the rule's, `_concat_merge`);
    items over `*Ts` go to `_join_run`.
    """
    if any(_has_unpack(dims) for dims, _ in items):
        return _join_run(ctx, op, axis, items, dtype)
    if len({len(dims) for dims, _ in items}) != 1:
        return _ranks_differ(ctx, op, [dims for dims, _ in items])
    if all(list(dims) == [0] for dims, _ in items) and isinstance(_sr.concatenate([(0,)] * len(items), axis), Known):
        # torch looks at no axis when it leaves every item out.
        return _ndarray_type(ctx, [0], dtype)
    norm = _check_axis(ctx, f"{op} axis", axis, items[0][0], len(items[0][0]))
    if norm is None:
        return ctx.default_return_type
    return _concat_merge(ctx, op, items, dtype, norm)


def stack_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    variants = _sequence_variants(ctx, pairs[0][0], pairs[0][1])
    if variants is not None:
        # A union item distributes per member (issue 331).
        return _union_results([_stack_new_axis(ctx, pairs, items) for items in variants])
    items = _sequence_parts(ctx, pairs[0][0], pairs[0][1], runs=True)
    if items is None:
        if _is_empty_sequence(pairs[0][0], pairs[0][1]):
            ctx.api.fail(
                "stack needs at least one array (got an empty sequence)",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        if _is_dynamic_sequence(pairs[0][0], pairs[0][1]):
            elem = _dynamic_sequence_element(ctx, pairs[0][0], pairs[0][1])
            if elem is not None:
                return _stack_dynamic(ctx, pairs, elem)
            ctx.api.fail(
                "stack: the items have no known shape; "
                "annotate the items or ignore",
                ctx.context,
                code=NUMTY_BAIL,
            )
            return AnyType(TypeOfAny.from_error)
        return ctx.default_return_type
    return _with_repair_note(ctx, "stack", pairs, items, _stack_new_axis)


def _stack_new_axis(
    ctx: FunctionContext,
    pairs: list[tuple[Type, Expression | None]],
    items: list[tuple[list[int | Type], Type]],
) -> Type:
    """np.stack of known (dims, dtype) items."""
    dtype = _join_dtype(ctx, items)
    if dtype is None:
        return ctx.default_return_type
    if any(_has_unpack(dims) for dims, _ in items):
        return _join_run(ctx, "stack", _concat_axis(ctx, pairs), items, dtype)
    axis = _concat_axis(ctx, pairs)
    if axis is None and _surely_an_int_axis(ctx, pairs) and len({len(dims) for dims, _ in items}) != 1:
        # A runtime axis: the items must have one shape whatever it is.
        return _ranks_differ(ctx, "stack", [dims for dims, _ in items])
    if axis is None or axis == "none":
        return ctx.default_return_type
    if not isinstance(axis, int):
        return ctx.default_return_type
    first = list(items[0][0])
    facts = _site_facts()

    def same(x: int | Type, y: int | Type) -> bool:
        # One unknown minted once is one size (`np.stack(np.nonzero(m))`
        # of a `Bool[int, int]`, whose arrays share it).
        # A test can make two sizes one (`if n == m:`, issue 596).
        return (
            _dim_eq(x, y) or (_is_same_unknown(x, y) and _is_one_size_unknown(x)) or _equal_there(x, y, facts)
        )

    if len({len(dims) for dims, _ in items}) != 1:
        return _ranks_differ(ctx, "stack", [dims for dims, _ in items])
    # The rule is shaperules' `stack`: the items must all have one
    # shape. Sizes that never agree are the error, whichever items
    # hold them (issue #251: a provable difference comes before the
    # dynamic sizes of another axis). The stack axis is not in the
    # message (issue #266): it has no effect on this error.
    held: dict[object, int | Type] = {}
    shapes = [tuple(_rule_size(d, held) for d in dims) for dims, _ in items]
    answer = _asked(_sr.stack, shapes)
    if isinstance(answer, Refused):
        clash = _join_clash("stack", answer.refusal, shapes, [dims for dims, _ in items], None)
        if clash is not None:
            ctx.api.fail(clash, ctx.context, code=NUMTY_SHAPE)
            return ctx.default_return_type
    for dims, _ in items[1:]:
        if not all(same(x, y) for x, y in zip(first, dims)):
            # Same rank and no sizes that never agree: the first axis
            # the plugin cannot prove equal is the one in doubt.
            diff_at: int | None = None
            for i, (x, y) in enumerate(zip(first, dims)):
                if not same(x, y):
                    diff_at = i
                    break
            # Issue #227: plain-int (dynamic) axes never prove equal but
            # the rank is known. Mint ?U for the differing axes instead
            # of bailing to Any. Issue #259: the same for an `Any` axis.
            if diff_at is not None:
                from numty_plugin import _fresh_unknown

                def _dynamic(d: int | Type) -> bool:
                    return not isinstance(d, int) and (
                        _is_plain_int(d) or isinstance(get_proper_type(d), AnyType)
                    )

                minted = False
                for i, (x, y) in enumerate(zip(first, dims)):
                    if not _dim_eq(x, y) and (_dynamic(x) or _dynamic(y)):
                        first[i] = _fresh_unknown(ctx, "stack", i)
                        minted = True
                if minted:
                    continue
                _report_names(
                    ctx,
                    first[diff_at],
                    dims[diff_at],
                    f"stack dimension {diff_at} (shapes {_dims_str(first)} vs {_dims_str(dims)})",
                )
            return ctx.default_return_type
    ndim = len(first)
    norm = axis + ndim + 1 if axis < 0 else axis
    if not 0 <= norm <= ndim:
        _fail_axis(ctx, "stack axis", axis, first, ndim)
        return ctx.default_return_type
    out = list(first)
    out.insert(norm, len(items))
    return _ndarray_type(ctx, out, dtype)


def _with_repair_note(
    ctx: FunctionContext,
    op: str,
    pairs: list[tuple[Type, Expression | None]],
    items: list[tuple[list[int | Type], Type]],
    solve: Callable[
        [FunctionContext, list[tuple[Type, Expression | None]], list[tuple[list[int | Type], Type]]], Type
    ],
) -> Type:
    """A concatenate or a stack of known items, with the repair note under a report (see _repairs)."""
    before = _message_count(ctx)
    result = solve(ctx, pairs, items)
    axis = _concat_axis(ctx, pairs)
    if isinstance(axis, int) and not isinstance(axis, bool):
        _repair_note(ctx, op, [dims for dims, _ in items], _item_exprs(ctx), before, axis)
    return result
