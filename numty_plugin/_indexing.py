"""Indexing hooks (Phase 3, #197). Top-level imports go to earlier layers only
(tests/test_layout.py, _LAYERS); a function-local facade import is used only
for a monkeypatch seam (_LAZY_SEAMS). _fresh_unknown only via
facade lazy (never from ._unknowns import) to preserve without_typevars
patch. NUMTY/_swallowed from _errors direct.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ._errors import NUMTY_AXIS, NUMTY_BROADCAST, NUMTY_NAMES, NUMTY_SHAPE, _past_overload_trial, _swallowed
from ._types import (
    INT_FULLNAME, _differ_as, _dim_eq, _dim_str, _dims_provably_ne, _distribute_solve, _fold_int,
    _has_unpack, _int_value, _named_sizes_differ, _names_enabled, _ndarray_parts, _ndarray_type,
    _parts_or_unpack, _report_mask_names,
    _report_names, _scalar_union_members, _union_members,
)
from ._heads import (
    _index_dims_match, _index_on, _index_record_exact, _index_recorded_exceeds, _recorded_at_site, _recorded_index_on,
)
import ast

from ._returns import _module_ast
from ._casts import _report_cast
from ._index_sources import (
    _FromEnd, _is_size_bound, _product_slice, _sliced_size, _strided_count, _symbolic_slice,
    _tuple_target_value,
)
from ._unknowns import _fresh_mask_count
from ._ops import flatnonzero_function_hook
from ._shaped import _along_axis_dims
from ._broadcast_core import _inplace_never_fits
from ._bindings import (
    _assignment_lines, _bound_in_loop, _count_var_assignments, _enclosing_func, _mask_var_key, _single_rvalue,
    _value_of_rebound_name,
)
from ._types import _int_expr_dim
from ._reshape import (
    _all_positionals, _check_axis, _dims_str, _formal_pair, _is_none_type, _is_plain_int, _known_rank_parts,
    _movable_parts, _normalize_axis, _normalize_axis_0d, _parse_axis_arg, _scalar_key,
)
from ._reductions import (
    _enum_member_value, _final_slice_call, _flatten_total_dim, _fold_index_bound,
)

if TYPE_CHECKING:
    from mypy.plugin import FunctionContext
    from mypy.plugin import FunctionSigContext
    from mypy.plugin import MethodContext
    

# Runtime-only (bodies check isinstance / read arg kinds).
from mypy.nodes import (
    ARG_POS, CallExpr, EllipsisExpr, Expression, IndexExpr, IntExpr, ListExpr, NameExpr, OpExpr, SliceExpr, StarExpr,
    TupleExpr, UnaryExpr,
)
from mypy.types import (
    AnyType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarType, UnpackType, get_proper_type,
)
from ._linalg import (
    _dtype_base, _kind_of, _scalar_of_dtype, _string_value,
)
from ._types import (
    _unpack_shape,
)


def _mask_repeats(ctx: MethodContext | FunctionContext, mask_expr: Expression | None) -> bool:
    """Whether the mask variable may hold a mask per run of a loop, so its count is several sizes."""
    if not isinstance(mask_expr, NameExpr):
        return True
    try:
        use_line = getattr(mask_expr, "line", 0) or getattr(ctx.context, "line", 0) or 0
        return _bound_in_loop(_enclosing_func(ctx, use_line)[1], mask_expr.name)
    except Exception:
        _swallowed(ctx, "_mask_repeats")
        return True


def _recorded_on_lines(module: str, lines: list[int], idims: list[int | Type]) -> int | Type | None:
    """The one record, among those lines, of an array with exactly this shape."""
    found = [
        second
        for line in lines
        for first, second in _index_on.get(f"{module}@{line}", [])
        if first is not None and _index_dims_match(first, idims)
    ]
    return found[0] if len(found) == 1 else None


def _own_index_annotation(func_node: object | None, varname: str, var_line: int) -> tuple[bool, bool, object | None]:
    """(has_ann, is_index, ann) for `varname`'s own annotation.

    Reads the annotation node off the enclosing function node: a
    parameter's `type_annotation`, or the annotated assignment on the
    matching line for a local. Positions identify the annotation site,
    so two Index parameters on one `def` line resolve independently
    (issue #286). `is_index` is true only for an `Index[...]`
    application; `ann` is its node (still unanalyzed). Never raises.
    """

    try:
        if func_node is None:
            return False, False, None
        ann: object | None = None
        for arg in getattr(func_node, "arguments", []) or []:
            variable = getattr(arg, "variable", None)
            if getattr(variable, "name", None) == varname:
                ann = getattr(arg, "type_annotation", None)
                break
        else:
            from mypy.nodes import AssignmentStmt as _AssignmentStmt

            for stmt in getattr(getattr(func_node, "body", None), "body", []) or []:
                if not isinstance(stmt, _AssignmentStmt):
                    continue
                if getattr(stmt, "line", -1) != var_line:
                    continue
                for lvalue in getattr(stmt, "lvalues", []) or []:
                    if isinstance(lvalue, NameExpr) and lvalue.name == varname:
                        ann = getattr(stmt, "type_annotation", None)
                        break
                if ann is not None:
                    break
        if ann is None:
            return False, False, None
        name = getattr(ann, "name", None)
        if not isinstance(name, str):
            return True, False, None
        if name != "Index" and not name.endswith(".Index"):
            return True, False, None
        return True, True, ann
    except Exception:
        _swallowed(None, "_own_index_annotation")
        return False, False, None


def _ann_recorded_name(ann: object | None) -> int | str | None:
    """The recorded size spelled in an Index[...] annotation, else None.

    A bare name stays a string (resolved against real dims by the
    caller, which knows the scope); ints stay ints; linear forms and
    anything computed stay silent. Never raises.
    """
    try:
        if ann is None:
            return None
        args = getattr(ann, "args", ()) or ()
        if not args:
            return None
        first = args[0]
        tname = type(first).__name__
        if tname == "UnboundType":
            sub = getattr(first, "args", ()) or ()
            name = getattr(first, "name", None)
            if sub or not isinstance(name, str):
                return None
            word = name.split()
            # Bare size names match by string; anything else (dotted
            # paths, linear forms) stays silent here — the analyzed
            # record covers those when present.
            if len(word) != 1 or not word[0].isidentifier():
                return None
            return word[0]
        if isinstance(first, bool):
            return None
        if isinstance(first, int):
            return first
        if tname == "RawExpressionType":
            try:
                lit = first.literal_value()  # type: ignore[union-attr]
            except Exception:
                _swallowed(None, "_ann_recorded_name")
                return None
            if isinstance(lit, bool):
                return None
            if isinstance(lit, int):
                return lit
            if isinstance(lit, str):
                word = lit.split()
                if len(word) != 1 or not word[0].isidentifier():
                    return None
                return word[0]
            return None
        if isinstance(first, TypeVarType):
            return first
        proper = get_proper_type(first)
        if isinstance(proper, TypeVarType):
            return proper
        return None
    except Exception:
        _swallowed(None, "_ann_recorded_name")
        return None


def _selection_base(
    ctx: MethodContext | FunctionSigContext, expr: IndexExpr
) -> tuple[Expression, list[int | Type]] | None:
    """The index array a 1-d selection was taken from, with its dims, else None.

    `rows[known]`, `rows[a:b]` and `rows[order]` hold fewer positions,
    or the same ones in another order, and every one of them is a value
    of `rows`: a selection changes how many positions there are, not the
    size they are positions on (issue #305). Only a 1-d integer array
    selected by a mask, a slice or an integer array is looked through.
    """
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    index = expr.index
    if lookup is None or isinstance(index, (TupleExpr, EllipsisExpr)):
        return None
    base_tp = lookup(expr.base)
    parts = _ndarray_parts(base_tp) if base_tp is not None else None
    if parts is None or len(parts[0]) != 1 or _dtype_base(parts[1]) not in ("i", "u"):
        return None
    if not isinstance(index, SliceExpr):
        index_tp = lookup(index)
        iparts = (_ndarray_parts(index_tp) or _known_rank_parts(index_tp)) if index_tp is not None else None
        if iparts is None or len(iparts[0]) != 1 or _dtype_base(iparts[1]) not in ("b", "i", "u"):
            return None
    return expr.base, list(parts[0])


def _recorded_for_operand(
    ctx: MethodContext | FunctionSigContext,
    module: str,
    func_node: object | None,
    expr: Expression | None,
    idims: list[int | Type],
    depth: int = 0,
) -> int | Type | str | None:
    """The size an index operand's values are positions on, else None.

    Order: an Index[...] annotation on the operand's own parameter or
    local wins (name-keyed, so same-line parameters stay distinct);
    a reassigned variable bails (its record is stale: `clip`/`- 1`
    clear the positions); otherwise the producer line entries apply
    (direct calls, single-assignment stores). Anything ambiguous stays
    silent. Never raises.
    """
    try:
        if isinstance(expr, IndexExpr) and depth < 4:
            base = _selection_base(ctx, expr)
            if base is not None:
                return _recorded_for_operand(ctx, module, func_node, base[0], base[1], depth + 1)
        if not isinstance(expr, NameExpr):
            return _recorded_index_on(ctx, idims, expr)
        varname = expr.name
        if not varname or varname in ("True", "False", "None"):
            return None
        node = getattr(expr, "node", None)
        if type(node).__name__ != "Var":
            return _recorded_index_on(ctx, idims, expr)
        var_line = getattr(node, "line", 0) or 0
        use_line = getattr(expr, "line", 0) or 0
        if func_node is None:
            _, func_node = _enclosing_func(ctx, use_line or var_line)
        count, is_param = _count_var_assignments(func_node, varname)
        if is_param:
            if count >= 1:
                return None
        elif count > 1:
            return None
        has_ann, is_index, ann = _own_index_annotation(func_node, varname, var_line or use_line)
        if is_index:
            # The annotation site is unique per parameter even on one
            # shared `def` line; the analyzed record was stored there.
            # Without one (warm cache, odd spelling), the spelled name
            # still matches by string.
            if ann is not None:
                aline = getattr(ann, "line", 0) or 0
                acol = getattr(ann, "column", 0) or 0
                rec = _recorded_at_site(ctx, module, aline, acol)
                if rec is not None:
                    return rec
            return _ann_recorded_name(ann)
        if has_ann:
            # A non-Index annotation carries no record (plain I64 stays
            # silent even where a producer record shares the line).
            return None
        # The record is the assigned call's own, not that of a call
        # nested in it: `idx = np.clip(np.searchsorted(a, v), 0, n - 1)`
        # and `np.minimum(np.searchsorted(a, v), n - 1)` changed the
        # values, as a rebinding would (issue 315).
        # A tuple target pairs the name with one item of the display
        # (`r, c = a, np.arange(5)`): that item's record, not the line's.
        rvalue = _single_rvalue(func_node, varname)
        paired = _tuple_target_value(ctx, node) if rvalue is None else None
        if isinstance(paired, (NameExpr, IndexExpr)) and depth < 4:
            return _recorded_for_operand(ctx, module, func_node, paired, idims, depth + 1)
        if paired is not None and not isinstance(paired, (CallExpr, OpExpr)):
            return None
        rvalue = rvalue or paired
        if isinstance(rvalue, (CallExpr, OpExpr)):
            return _recorded_at_site(ctx, module, getattr(rvalue, "line", 0) or 0, getattr(rvalue, "column", 0) or 0)
        found = _recorded_index_on(ctx, idims, expr)
        if found is None:
            # A name assigned in several branches: the record of the
            # assignment that gave this shape, whichever line it is on.
            found = _recorded_on_lines(module, _assignment_lines(func_node, varname), idims)
        return found
    except Exception:
        _swallowed(ctx, "_recorded_for_operand")
        try:
            return _recorded_index_on(ctx, idims, expr)
        except Exception:
            _swallowed(ctx, "_recorded_for_operand")
            return None


def _mask_count_for(ctx: MethodContext, mask_expr: Expression | None, dim: int) -> Type:
    """The count dim for one boolean-mask use (issue #288).

    Same variable without rebinding shares one unknown; everything else
    mints a fresh per-site unknown as before.
    """
    from numty_plugin import _fresh_unknown

    key = _mask_var_key(ctx, mask_expr)
    if key is None:
        return _fresh_unknown(ctx, "mask", dim)
    try:
        return _fresh_mask_count(ctx, key, _mask_repeats(ctx, mask_expr))
    except Exception:
        _swallowed(ctx, "_mask_count_for")
        return _fresh_unknown(ctx, "mask", dim)


def _slice_var_count(ctx: MethodContext, expr: Expression | None, size: int | Type) -> Type | None:
    """One count per slice variable and axis size, else None (issue 333).

    `sl = slice(first, last)` takes as many items from every axis of one
    size, so `fps[sl]` and `fns[sl]` share a count, as one mask variable
    does (`_mask_count_for`). An axis of `int` or `Any` size is not one size.
    """
    if not isinstance(expr, NameExpr) or not isinstance(size, (int, TypeVarType)):
        return None
    key = _mask_var_key(ctx, expr)
    if key is None:
        return None
    try:
        return _fresh_mask_count(ctx, f"{key}@{_dim_str(size)}", _mask_repeats(ctx, expr))
    except Exception:
        _swallowed(ctx, "_slice_var_count")
        return None


def flatnonzero_mask_hook(ctx: FunctionContext) -> Type:
    """`np.flatnonzero(mask)` of a boolean mask variable has the count of that mask.

    `x[keep]` and `np.flatnonzero(keep)` hold one entry per True of
    `keep`, so they share the unknown of the variable (issue #288), and
    under the numty-names code the positions are a size of their own against
    a name. Any other argument (an expression, a non-boolean array, a
    variable bound twice) gives a fresh unknown, as before.
    """
    count: Type | None = None
    try:
        if ctx.args and ctx.args[0] and ctx.arg_types and ctx.arg_types[0]:
            expr = ctx.args[0][0]
            parts = _ndarray_parts(ctx.arg_types[0][0])
            if isinstance(expr, NameExpr) and parts is not None and _dtype_base(parts[1]) == "b":
                key = _mask_var_key(ctx, expr)
                if key is not None:
                    count = _fresh_mask_count(ctx, key, _mask_repeats(ctx, expr))
    except Exception:
        _swallowed(ctx, "flatnonzero_mask_hook")
        count = None
    return flatnonzero_function_hook(ctx, count)


def _condition_count(
    ctx: FunctionContext | MethodContext,
    op: str,
    cond: tuple[Type, Expression | None],
    cond_parts: tuple[list[int | Type], Type],
) -> Type:
    """How many entries a condition keeps.

    A boolean mask variable gives the count `arr[keep]` and
    `np.flatnonzero(keep)` have (issue #288); any other condition gives a
    fresh unknown.
    """
    from numty_plugin import _fresh_unknown
    if isinstance(cond[1], NameExpr) and _dtype_base(cond_parts[1]) == "b":
        key = _mask_var_key(ctx, cond[1])
        if key is not None:
            return _fresh_mask_count(ctx, key, _mask_repeats(ctx, cond[1]))
    return _fresh_unknown(ctx, op, 0)


def extract_function_hook(ctx: FunctionContext) -> Type:
    """`np.extract(condition, arr)`: arr's entries where condition holds, 1-D, in arr's dtype.

    numpy takes the raveled arr at the nonzero positions of the raveled
    condition, so the length is _condition_count's. A condition or arr
    that is not an array keeps the stubs' answer.
    """
    try:
        cond, arr = _formal_pair(ctx, "condition"), _formal_pair(ctx, "arr")
        cond_parts = None if cond is None else _ndarray_parts(cond[0])
        arr_parts = None if arr is None else _ndarray_parts(arr[0])
        if cond is None or cond_parts is None or arr_parts is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, [_condition_count(ctx, "extract", cond, cond_parts)], arr_parts[1])
    except Exception:
        _swallowed(ctx, "extract_function_hook")
        return ctx.default_return_type


def _bool_list_count(
    ctx: FunctionContext | MethodContext, cond: tuple[Type, Expression | None]
) -> tuple[int | Type, int | None] | None:
    """(kept count, reach) of a Python list or tuple of bools as a condition, else None.

    A display of True/False literals keeps its count of True, and reaches
    one past its last True (numpy raises when that is past the axis); a
    `list[bool]` or `tuple[bool, ...]` keeps a fresh unknown count, of
    unknown reach.
    """
    from numty_plugin import _fresh_unknown
    tp, expr = cond
    if isinstance(expr, (ListExpr, TupleExpr)) and expr.items:
        if not all(isinstance(e, NameExpr) and e.name in ("True", "False") for e in expr.items):
            return None
        flags = [isinstance(e, NameExpr) and e.name == "True" for e in expr.items]
        return sum(1 for f in flags if f), max((i + 1 for i, f in enumerate(flags) if f), default=0)
    proper = get_proper_type(tp)
    if isinstance(proper, Instance) and proper.type.fullname in ("builtins.list", "builtins.tuple") and proper.args:
        item = get_proper_type(proper.args[0])
        if isinstance(item, Instance) and item.type.fullname == "builtins.bool":
            return _fresh_unknown(ctx, "compress", 0), None
    return None


def _compress(ctx: FunctionContext | MethodContext, a: tuple[Type, Expression | None] | None) -> Type:
    """`np.compress(condition, a, axis=None)` and `a.compress(condition, axis=None)`.

    `a` comes back with `axis` cut to the entries condition keeps; the
    kept count is _condition_count's, as for np.extract, or for a Python
    list of bools `_bool_list_count`'s. Without an axis numpy works on the
    raveled `a`, so the answer is 1-D. A condition that is not 1-D, a
    literal list with a True past the axis and an axis out of range are
    errors, as numpy raises for them, reported past the trial (a report
    fails each of the stubs' overloads); an `out=` keeps the stubs' answer.
    """
    try:
        cond = _formal_pair(ctx, "condition")
        cond_parts = None if cond is None else _ndarray_parts(cond[0])
        listed = None if cond is None or cond_parts is not None else _bool_list_count(ctx, cond)
        a_parts = None if a is None else _ndarray_parts(a[0])
        out = _formal_pair(ctx, "out")
        if cond is None or a_parts is None or _has_unpack(a_parts[0]):
            return ctx.default_return_type
        if cond_parts is not None and len(cond_parts[0]) != 1 and not _has_unpack(cond_parts[0]):
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    f"compress condition must be 1-dimensional, got shape {_dims_str(cond_parts[0])}",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
            return ctx.default_return_type
        if listed is None and (cond_parts is None or len(cond_parts[0]) != 1):
            return ctx.default_return_type
        if out is not None and not _is_none_type(out[0]):
            return ctx.default_return_type
        dims = list(a_parts[0])
        axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
        if axis in ("absent", "none"):
            ax = None
        else:
            if not (isinstance(axis, list) and len(axis) == 1 and isinstance(axis[0], int)):
                return ctx.default_return_type
            with _past_overload_trial(ctx):
                ax = _check_axis(ctx, "compress axis", axis[0], dims)
            if ax is None:
                return ctx.default_return_type
        if listed is not None:
            count, reach = listed
            size = _flatten_total_dim(ctx, dims, "compress") if ax is None else dims[ax]
            if reach is not None and isinstance(size, int) and reach > size:
                where = "the flattened array" if ax is None else f"axis {ax}"
                with _past_overload_trial(ctx):
                    ctx.api.fail(
                        f"compress condition keeps index {reach - 1}, out of range for {where} with size "
                        f"{size} (shape {_dims_str(dims)})",
                        ctx.context,
                        code=NUMTY_AXIS,
                    )
                return ctx.default_return_type
        elif cond_parts is not None:
            count = _condition_count(ctx, "compress", cond, cond_parts)
        else:
            return ctx.default_return_type
        if ax is None:
            return _ndarray_type(ctx, [count], a_parts[1])
        dims[ax] = count
        return _ndarray_type(ctx, dims, a_parts[1])
    except Exception:
        _swallowed(ctx, "compress")
        return ctx.default_return_type


def compress_function_hook(ctx: FunctionContext) -> Type:
    return _compress(ctx, _formal_pair(ctx, "a"))


def compress_method_hook(ctx: MethodContext) -> Type:
    return _compress(ctx, (ctx.type, None))


def unique_values_function_hook(ctx: FunctionContext) -> Type:
    """`np.unique_values(x)`: the distinct values, `(?U,)` in x's dtype, as `np.unique(x)` gives.

    An `x` that is not an array keeps the stubs' answer.
    """
    from numty_plugin import _fresh_unknown
    pair = _formal_pair(ctx, "x")
    parts = None if pair is None else _ndarray_parts(pair[0])
    if parts is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, [_fresh_unknown(ctx, "unique_values", 0)], parts[1])


def trim_zeros_function_hook(ctx: FunctionContext) -> Type:
    """`np.trim_zeros(filt, trim="fb", axis=None)`: each trimmed axis a fresh unknown, the dtype kept.

    numpy trims every axis for `axis=None`, else the axes named. The
    stubs return `filt`'s own type, which would claim the old sizes. A
    0-d `filt`, an axis out of range or named twice keep the stubs'
    answer.
    """
    from numty_plugin import _fresh_unknown
    try:
        pair = _formal_pair(ctx, "filt")
        parts = None if pair is None else _ndarray_parts(pair[0])
        if parts is None or not parts[0]:
            return ctx.default_return_type
        dims = list(parts[0])
        axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
        if axis in ("absent", "none"):
            trimmed = list(range(len(dims)))
        elif isinstance(axis, list):
            normal = [_normalize_axis(ax, len(dims)) for ax in axis]
            if any(ax is None for ax in normal) or len(set(normal)) != len(normal):
                return ctx.default_return_type
            trimmed = [ax for ax in normal if ax is not None]
        else:
            return ctx.default_return_type
        for ax in trimmed:
            dims[ax] = _fresh_unknown(ctx, "trim_zeros", ax)
        return _ndarray_type(ctx, dims, parts[1])
    except Exception:
        _swallowed(ctx, "trim_zeros_function_hook")
        return ctx.default_return_type


def _take_indices(
    pair: tuple[Type, Expression | None],
) -> tuple[list[int | Type] | None, bool]:
    """(index dims, is_scalar) for take indices; (None, False) to bail.

    Arrays keep their dims, flat int displays spell [len], and a bare
    int selects one entry (dropping the axis).
    """
    tp, expr = pair
    parts = _parts_or_unpack(tp)
    if parts is not None:
        dims, _ = parts
        if _has_unpack(dims):
            return None, False
        return list(dims), False
    if (
        isinstance(expr, (TupleExpr, ListExpr))
        and expr.items
        and all(isinstance(e, IntExpr) for e in expr.items)
    ):
        return [len(expr.items)], False
    if _int_value(tp) is not None or (
        expr is not None and _fold_int(expr) is not None
    ):
        return [], True
    return None, False


def _take_index_values(pair: tuple[Type, Expression | None]) -> list[int] | None:
    """Literal take indices (an int or a flat int display), else None."""
    tp, expr = pair
    if isinstance(expr, (TupleExpr, ListExpr)):
        values = [_fold_int(e) for e in expr.items]
        if any(v is None for v in values):
            return None
        return [v for v in values if v is not None]
    value = _int_value(tp)
    if value is None and expr is not None:
        value = _fold_int(expr)
    return [value] if value is not None else None


def _take_in_bounds(
    ctx: FunctionContext | MethodContext,
    pair: tuple[Type, Expression | None],
    size: int | Type,
    where: str,
    dims: list[int | Type],
) -> bool:
    """take with mode='raise' (the default): literal indices must exist.

    clip/wrap remap any index, so only a literal 'raise' mode, or one
    provably absent (the callee names a mode formal left unbound), is
    checked.
    """
    if not isinstance(size, int) or "mode" not in ctx.callee_arg_names:
        return True
    mode = _formal_pair(ctx, "mode")
    if mode is not None and _string_value(mode[0]) != "raise":
        return True
    values = _take_index_values(pair)
    for value in values or []:
        if not -size <= value < size:
            ctx.api.fail(
                f"take index {value} is out of bounds for {where} "
                f"(shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return False
    return True


def _take_solve(
    ctx: FunctionContext | MethodContext,
    array: Type,
    pair: tuple[Type, Expression | None] | None,
) -> Type:
    if pair is None:
        return ctx.default_return_type
    parts = _ndarray_parts(array) or _known_rank_parts(array)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    # Issue #183: validate the axis before the indices, so a literal
    # axis out of range for a known rank fails even when the index is
    # too complex to solve (e.g. nested [[0], [0]] bails on indices).
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    if isinstance(axis, list):
        if len(axis) != 1 or not isinstance(axis[0], int):
            ctx.api.fail("np.take axis must be an integer or None", ctx.context, code=NUMTY_AXIS)
            return ctx.default_return_type
        if _normalize_axis_0d(axis[0], len(dims)) is None:
            ctx.api.fail(
                f"take axis {axis[0]} is out of range for {len(dims)} dimensions "
                f"(shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return ctx.default_return_type
    idx_dims, is_scalar = _take_indices(pair)
    if idx_dims is None:
        return ctx.default_return_type
    if axis == "absent" or axis == "none":
        # axis=None flattens: the result is exactly the index shape,
        # or a scalar for a scalar index.
        total: int | None = 1
        for d in dims:
            total = total * d if isinstance(d, int) and total is not None else None
        if total is not None and not _take_in_bounds(
            ctx, pair, total, f"the flattened size {total}", dims
        ):
            return ctx.default_return_type
        if is_scalar:
            scalar = _scalar_of_dtype(dtype)
            return scalar if scalar is not None else ctx.default_return_type
        return _ndarray_type(ctx, idx_dims, dtype)
    if axis is None:
        # Unknown axis (e.g. symbolic): cannot judge, keep the stubs.
        return ctx.default_return_type
    if not isinstance(axis, list) or len(axis) != 1 or not isinstance(axis[0], int):
        ctx.api.fail("np.take axis must be an integer or None", ctx.context, code=NUMTY_AXIS)
        return ctx.default_return_type
    norm = _normalize_axis_0d(axis[0], len(dims))
    if norm is None:
        ctx.api.fail(
            f"take axis {axis[0]} is out of range for {len(dims)} dimensions "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return ctx.default_return_type
    # 0-d arrays flatten to one element (issue #131): bounds check
    # against size 1, result shape from the empty prefix/suffix.
    size = dims[norm] if dims else 1
    # numpy skips the index check when a dim before the axis is 0:
    # there is no row to take from.
    empty_outer = any(isinstance(d, int) and d == 0 for d in dims[:norm])
    if not empty_outer and not _take_in_bounds(
        ctx, pair, size, f"axis {axis[0]} of size {size}", dims
    ):
        return ctx.default_return_type
    if is_scalar:
        out = dims[:norm] + dims[norm + 1 :]
        if not out:
            scalar = _scalar_of_dtype(dtype)
            return scalar if scalar is not None else ctx.default_return_type
        return _ndarray_type(ctx, out, dtype)
    return _ndarray_type(ctx, dims[:norm] + idx_dims + dims[norm + 1 :], dtype)


def take_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) < 2:
        return ctx.default_return_type
    return _take_solve(ctx, pairs[0][0], pairs[1])


def take_method_hook(ctx: MethodContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    return _take_solve(ctx, ctx.type, pairs[0])


def _parse_index_item(
    ctx: FunctionContext | MethodContext, tp: Type, expr: Expression | None
) -> tuple | None:
    """One index: int drops the axis, slice keeps it, None adds one.

    Integer arrays are fancy indices (their shape replaces the axis);
    0-d integer arrays act like scalars. Bool arrays are masks (an n-D
    mask consumes n axes for one data-dependent count); other dtypes
    always raise.
    """
    if _is_none_type(tp):
        return ("newaxis",)
    if isinstance(expr, EllipsisExpr):
        return ("ellipsis",)
    members = _union_members(tp)
    if members is not None:
        # An index assigned in both branches of an `if` (issue 319):
        # every member an integer array, or every member a mask, of one
        # rank. An axis the members do not agree on is unknown.
        from numty_plugin import _fresh_unknown

        parsed = [_parse_index_item(ctx, member, expr) for member in members]
        first = parsed[0]
        if (
            first is None
            or first[0] not in ("fancy", "mask")
            or any(p is None or p[0] != first[0] or len(p[1]) != len(first[1]) for p in parsed)
        ):
            return None
        dims: list[int | Type] = []
        for axis in range(len(first[1])):
            sizes = [p[1][axis] for p in parsed if p is not None]
            same = all(s is sizes[0] or _dim_eq(s, sizes[0]) for s in sizes)
            dims.append(sizes[0] if same else _fresh_unknown(ctx, "union-index", axis))
        return (first[0], dims)
    part = _ndarray_parts(tp)
    if part is None:
        # Issue #226: Bool[int] (and other plain-int shapes) bails in
        # _ndarray_parts, but the shape is known via _movable_parts.
        # Masks/fancy indices there keep the dtype instead of Any.
        movable = _movable_parts(tp)
        if movable is not None:
            kind = _dtype_base(movable[1])
            if kind is None:
                return None
            if kind in ("i", "u"):
                return ("fancy0d",) if not movable[0] else ("fancy", list(movable[0]))
            if kind == "b":
                return ("mask", list(movable[0]))
            return ("badindex",)
    if part is not None:
        kind = _dtype_base(part[1])
        if kind is None:
            return None
        if kind in ("i", "u"):
            return ("fancy0d",) if not part[0] else ("fancy", part[0])
        if kind == "b":
            # Keep the full mask shape: an n-D mask consumes n axes for
            # one data-dependent count (issue #49).
            return ("mask", list(part[0]))
        return ("badindex",)
    # Issue #231: x[[-1]] is a fancy index of length 1, not a bail.
    if isinstance(expr, (ListExpr, TupleExpr)) and expr.items:
        if all(_fold_int(e) is not None for e in expr.items):
            return ("fancy", [len(expr.items)])
    # A list of bools is a 1-D mask: a display of literals has its length
    # (its count of True is read where the mask is used), a `list[bool]`
    # an `int` one.
    if isinstance(expr, ListExpr) and _true_count(expr) is not None:
        return ("mask", [len(expr.items)])
    proper_tp = get_proper_type(tp)
    if _is_bool_list(proper_tp) and not isinstance(expr, (ListExpr, TupleExpr)):
        return ("mask", [ctx.api.named_generic_type(INT_FULLNAME, [])])
    if _is_int_list(proper_tp) and not isinstance(expr, TupleExpr):
        # A list of integers is a 1-D fancy index (issue 361): a display
        # (`x[:, [k]]`) has its length, a `list[int]` value an unknown one.
        if isinstance(expr, ListExpr):
            if expr.items and not any(isinstance(e, StarExpr) for e in expr.items):
                return ("fancy", [len(expr.items)])
        else:
            from numty_plugin import _fresh_unknown

            if _value_of_rebound_name(ctx, ctx.context):
                # `rows = x[train]; rows = x[test]`, or into a parameter:
                # a fresh `?U` each time would refuse the rebinding.
                return None
            return ("fancy", [_fresh_unknown(ctx, "list-index", getattr(expr, "column", 0))])
    if isinstance(expr, SliceExpr):
        # Unprovable bounds no longer bail the whole getitem (issue #57):
        # they become "unknown" and the consumer mints a fresh unknown
        # for that axis while keeping the sibling dims.
        return _slice_item(ctx, expr.begin_index, expr.end_index, expr.stride)
    if expr is not None:
        # `slice(...)` behind a Final name, or a local bound once to it (issue 333).
        init = _final_slice_call(ctx, expr) or _local_call(ctx, expr, "builtins.slice")
        if init is not None and all(k == ARG_POS for k in init.arg_kinds) and 1 <= len(init.args) <= 3:
            raw = (None, init.args[0], None) if len(init.args) == 1 else (*init.args, None)[:3]
            return _slice_item(ctx, *raw)
    if isinstance(proper_tp, Instance) and proper_tp.type.fullname == "builtins.slice":
        return ("slice", "unknown", "unknown", "unknown")  # any slice object keeps the axis
    if isinstance(proper_tp, Instance) and proper_tp.type.fullname == "builtins.range":
        # `u[range(M), j]` is `u[np.arange(M), j]` (issue 333).
        from numty_plugin import _fresh_unknown

        length = _range_length(ctx, expr)
        return ("fancy", [_fresh_unknown(ctx, "range", 0) if length is None else length])
    if isinstance(expr, StarExpr):
        return None
    value = _fold_int(expr) if expr is not None else None
    if value is None:
        value = _int_value(tp)
    if value is None:
        modules = getattr(ctx.api, "modules", None) or {}
        value = _enum_member_value(modules, tp)
    if isinstance(value, bool):
        return None
    if value is not None:
        return ("int", value)
    # Unknown-value integer index: consumes the axis, no bounds check.
    if isinstance(proper_tp, Instance):
        if proper_tp.type.fullname == INT_FULLNAME:
            return ("int_any",)
        # Issue #231: numpy integer scalars (np.intp, np.int64, loop vars
        # like `for t in steps` which reveal as signedinteger[_64Bit])
        # are valid indices like Python int, not Any.
        if proper_tp.type.fullname in (
            "numpy.signedinteger",
            "numpy.unsignedinteger",
            "numpy.integer",
        ):
            return ("int_any",)
        if proper_tp.type.fullname != "builtins.bool":
            key = _scalar_key(tp)
            if key is not None and key[0] == "strong" and _kind_of(key[1]) in ("i", "u"):
                return ("int_any",)
    return None


def _true_count(expr: Expression | None) -> int | None:
    """The count of True in a list display of True/False literals, else None."""
    if not isinstance(expr, ListExpr) or not expr.items:
        return None
    if not all(isinstance(e, NameExpr) and e.name in ("True", "False") for e in expr.items):
        return None
    return sum(1 for e in expr.items if isinstance(e, NameExpr) and e.name == "True")


def _is_bool_list(proper: object) -> bool:
    """A `list` of Python bools: numpy reads it as a 1-D mask."""
    if not (isinstance(proper, Instance) and proper.type.fullname == "builtins.list" and len(proper.args) == 1):
        return False
    item = get_proper_type(proper.args[0])
    return isinstance(item, Instance) and item.type.fullname == "builtins.bool"


def _is_int_list(proper: object) -> bool:
    """A `list` of Python or numpy integers (not of `bool`, a mask)."""
    if not (isinstance(proper, Instance) and proper.type.fullname == "builtins.list" and len(proper.args) == 1):
        return False
    item = get_proper_type(proper.args[0])
    if isinstance(item, LiteralType):
        item = item.fallback
    return isinstance(item, Instance) and item.type.fullname in (
        INT_FULLNAME, "numpy.signedinteger", "numpy.unsignedinteger", "numpy.integer",
    )


def _slice_item(
    ctx: FunctionContext | MethodContext, begin: Expression | None, end: Expression | None, stride: Expression | None
) -> tuple:
    """("slice", begin, end, stride): "missing", a literal, a size, or "unknown".

    A bound that is a formula over `int` variables or a size (`k - 1`,
    `X.shape[1]`) is kept as a size for `_symbolic_slice`.
    """
    out: list[object] = []
    for i, bound in enumerate((begin, end, stride)):
        value: object = _fold_index_bound(ctx, bound)
        if value is None and i < 2:
            try:
                if isinstance(bound, UnaryExpr) and bound.op == "-":
                    # `x[:-k]` counts from the end (issue 359).
                    inner = _int_expr_dim(ctx, bound.expr)
                    value = _FromEnd(inner) if isinstance(inner, Type) else None
                else:
                    value = _int_expr_dim(ctx, bound)
            except Exception:
                _swallowed(ctx, "_slice_item")
        out.append("unknown" if value is None else value)
    return ("slice", *out)


def _local_call(ctx: FunctionContext | MethodContext, expr: Expression, callee: str) -> CallExpr | None:
    """The `callee(...)` call a local is bound to once (`rows = slice(a, b)`), else None."""
    if not isinstance(expr, NameExpr):
        return None
    line = getattr(expr, "line", 0) or getattr(ctx.context, "line", 0) or 0
    rvalue = _single_rvalue(_enclosing_func(ctx, line)[1], expr.name)
    if isinstance(rvalue, CallExpr) and isinstance(rvalue.callee, NameExpr) and rvalue.callee.fullname == callee:
        return rvalue
    return None


def _range_length(ctx: FunctionContext | MethodContext, expr: Expression | None) -> int | Type | None:
    """The length of `range(k)` (inline or bound once to a local) as a size, else None."""
    if expr is None:
        return None
    call = expr if isinstance(expr, CallExpr) else _local_call(ctx, expr, "builtins.range")
    if not (isinstance(call, CallExpr) and isinstance(call.callee, NameExpr)):
        return None
    if call.callee.fullname != "builtins.range" or call.arg_kinds != [ARG_POS]:
        return None
    try:
        size = _int_expr_dim(ctx, call.args[0])
    except Exception:
        _swallowed(ctx, "_range_length")
        return None
    return max(size, 0) if isinstance(size, int) else size


def _index_pairs(
    ctx: MethodContext, pair: tuple[Type, Expression | None]
) -> list[tuple[Type, Expression | None]] | None:
    """One (type, expr) pair per index position, else None to bail."""
    tp, expr = pair
    proper = get_proper_type(tp)
    if isinstance(expr, TupleExpr) and isinstance(proper, TupleType) and len(expr.items) == len(proper.items):
        return list(zip(proper.items, expr.items))
    if isinstance(proper, TupleType) and not isinstance(expr, TupleExpr):
        # Stored tuple variable: ints and None from types, rest bails.
        return [(item, None) for item in proper.items]
    if isinstance(expr, TupleExpr) or isinstance(proper, TupleType):
        return None
    return [(tp, expr)]


def _parse_index_items(
    ctx: MethodContext, pairs: list[tuple[Type, Expression | None]]
) -> list[tuple] | None:
    """Parse each index position, else None to bail."""
    items: list[tuple] = []
    for itp, iexpr in pairs:
        item = _parse_index_item(ctx, itp, iexpr)
        if item is None:
            return None
        items.append(item)
    return items


def _consume_one(
    ctx: MethodContext,
    item: tuple,
    size: int | Type,
    axis: str,
    shape_repr: str,
    pos: int = 0,
    role: str = "slice",
) -> list[int | Type] | None:
    """Apply one parsed index item to a known dim: kept dims, or None.

    None means bail out silently, except provable errors (out-of-range
    int, zero step, bad index type), which fail inside and also yield
    None. Dropped dims contribute nothing. A slice bound the parser
    could not prove ("unknown", issue #57) mints a fresh unknown for a
    concrete axis instead of bailing the whole shape; over a symbolic
    axis only a full-range unit-stride slice keeps the dim.
    """
    from numty_plugin import _fresh_unknown
    kind = item[0]
    if kind in ("int", "int_any"):
        if kind == "int" and isinstance(size, int):
            norm = item[1] + size if item[1] < 0 else item[1]
            if not 0 <= norm < size:
                ctx.api.fail(
                    f"index {item[1]} is out of range for axis {axis} "
                    f"with size {size} (shape {shape_repr})",
                    ctx.context,
                    code=NUMTY_AXIS,
                )
        return []
    if kind == "fancy0d":
        return []
    if kind in ("fancy", "mask"):
        # Needs concrete ranks to place; with *Ts that is unknowable.
        return None
    if kind == "badindex":
        ctx.api.fail(
            "arrays used as indices must be of integer (or boolean) type",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return None
    _, begin, end, stride = item
    if _is_size_bound(begin) or _is_size_bound(end):
        return [_fresh_unknown(ctx, role, pos)]  # a symbolic bound: not followed on this path
    if isinstance(size, int):
        if "unknown" in (begin, end, stride):
            return [_fresh_unknown(ctx, role, pos)]
        bounds = tuple(None if b == "missing" else b for b in (begin, end, stride))
        try:
            return [len(range(*slice(*bounds).indices(size)))]
        except ValueError:
            ctx.api.fail("slice step is zero", ctx.context, code=NUMTY_AXIS)
            return None
    if stride == 0:
        ctx.api.fail("slice step is zero", ctx.context, code=NUMTY_AXIS)
        return None
    sliced = _sliced_size(ctx, pos, size, begin, end, stride)
    return [sliced if sliced is not None else _fresh_unknown(ctx, role, pos)]


def _consume_prefix(
    ctx: MethodContext,
    items: list[tuple],
    prefix: list[int | Type],
    shape_repr: str,
    exprs: list[Expression | None] | None = None,
) -> tuple[list[int | Type], list[int | Type]] | None:
    """Items before ... consume the known prefix; (kept, unmatched)."""
    out: list[int | Type] = []
    i = 0
    for pos, item in enumerate(items):
        if item[0] == "newaxis":
            out.append(1)
            continue
        if i >= len(prefix):
            # Reaches into *Ts: the dim is unknowable, so bail out.
            return None
        if item[0] in ("fancy", "mask"):
            # The caller admits only a lone advanced index, which stays
            # in place: a gather over the known prefix keeps *Ts and the
            # rest untouched. A k-d mask consumes k prefix axes for one
            # data-dependent count; one reaching into *Ts bails like any
            # other index.
            if item[0] == "fancy":
                out.extend(item[1])
                i += 1
                continue
            mask_dims: list[int | Type] = list(item[1])
            rank = len(mask_dims)
            if rank == 0 or i + rank > len(prefix):
                return None
            for off, (md, pd) in enumerate(zip(mask_dims, prefix[i : i + rank])):
                if _dim_eq(md, pd):
                    continue
                if isinstance(md, int) and isinstance(pd, int):
                    ctx.api.fail(
                        f"boolean index did not match indexed array along axis {i + off}; "
                        f"size of axis is {pd} but size of corresponding boolean axis is {md} "
                        f"(shape {shape_repr})",
                        ctx.context,
                        code=NUMTY_AXIS,
                    )
                    return None
                # Issue #228: symbolic lengths that are provably different
                # (N-1 vs N) must be reported like literal mismatches.
                if _dims_provably_ne(md, pd):
                    ctx.api.fail(
                        f"boolean index did not match indexed array along axis {i + off}; "
                        f"size of axis is {_dims_str([pd])} but size of corresponding "
                        f"boolean axis is {_dims_str([md])} (shape {shape_repr})",
                        ctx.context,
                        code=NUMTY_AXIS,
                    )
                    return None
                _report_names(ctx, md, pd, f"boolean index on axis {i + off} (shape {shape_repr})")
            mask_expr = exprs[pos] if exprs is not None and pos < len(exprs) else None
            out.append(_mask_count_for(ctx, mask_expr, i))
            i += rank
            continue
        frag = _consume_one(ctx, item, prefix[i], str(i), shape_repr, i, "slice")
        if frag is None:
            return None
        out.extend(frag)
        i += 1
    return out, prefix[i:]


def _consume_suffix(
    ctx: MethodContext,
    items: list[tuple],
    suffix: list[int | Type],
    shape_repr: str,
) -> tuple[list[int | Type], list[int | Type]] | None:
    """Items after ... consume the known suffix; (unmatched, kept)."""
    slot: list[list[int | Type] | None] = [None] * len(items)
    p = len(suffix) - 1
    for idx in range(len(items) - 1, -1, -1):
        item = items[idx]
        if item[0] == "newaxis":
            continue
        if p < 0:
            return None
        frag = _consume_one(
            ctx, item, suffix[p], f"-{len(suffix) - p}", shape_repr, p, "slicesuf"
        )
        if frag is None:
            return None
        slot[idx] = frag
        p -= 1
    out: list[int | Type] = []
    for idx, item in enumerate(items):
        if item[0] == "newaxis":
            out.append(1)
        else:
            frag = slot[idx]
            assert frag is not None
            out.extend(frag)
    return suffix[: p + 1], out


def _gather_after_ellipsis(
    ctx: MethodContext,
    items: list[tuple],
    prefix: list[int | Type],
    unpack: UnpackType,
    suffix: list[int | Type],
    shape_repr: str,
) -> list[int | Type] | None:
    """`c[..., ii, ii]` on `(*Ts, K, K)` is `(*Ts, K)` (issue 411), else None.

    Index arrays and integers next to one another after a leading
    ellipsis are one block of advanced indices, which numpy leaves in
    place, the arrays broadcast together. Any other spelling with
    several advanced indices is None.
    """
    from numty_plugin import _broadcast_result
    after = items[1:]
    run = [n for n, item in enumerate(after) if item[0] in ("fancy", "int", "int_any", "fancy0d")]
    if (
        not items or items[0][0] != "ellipsis" or not run or len(after) > len(suffix)
        or run != list(range(run[0], run[-1] + 1))
        or any(item[0] in ("mask", "ellipsis", "newaxis") for item in after)
    ):
        return None
    base = len(suffix) - len(after)
    frags: list[list[int | Type]] = []
    for n, item in enumerate(after):
        p = base + n
        frag = (
            list(item[1]) if item[0] == "fancy"
            else _consume_one(ctx, item, suffix[p], f"-{len(suffix) - p}", shape_repr, p, "slicesuf")
        )
        if frag is None:
            return None
        frags.append(frag)
    block: list[int | Type] = []
    for n in run:
        merged, cause = _broadcast_result(block, frags[n], ctx)
        if cause is not None or merged is None:
            return None
        block = merged
    kept = [d for frag in frags[: run[0]] for d in frag] + block + [d for frag in frags[run[-1] + 1 :] for d in frag]
    return prefix + [unpack] + suffix[:base] + kept


def _solve_getitem_unpack(
    ctx: MethodContext,
    prefix: list[int | Type],
    unpack: UnpackType,
    suffix: list[int | Type],
    dtype: Type,
    pair: tuple[Type, Expression | None],
    shape_repr: str,
) -> Type:
    """Index into a (*prefix, *Ts, *suffix) shape.

    An ellipsis aligns the index with the unknown middle; without one,
    leading items consume the known prefix (a `None` inserts 1 in
    place, exactly like the fixed-rank path) and the unknown block plus
    the suffix pass through. Anything reaching into *Ts bails out. A
    lone integer array or boolean mask on the known prefix gathers in
    place (`frames[idx]` on (total, *Ts) is (K, *Ts)); several advanced
    indices, an integer beside one, or one on the suffix bails, since
    numpy may move their block to the front.
    """
    pairs = _index_pairs(ctx, pair)
    if pairs is None:
        return ctx.default_return_type
    items = _parse_index_items(ctx, pairs)
    if items is None:
        return ctx.default_return_type
    if sum(1 for item in items if item[0] == "ellipsis") > 1:
        ctx.api.fail(
            "only one Ellipsis (...) is allowed in an index",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return ctx.default_return_type
    if any(item[0] in ("fancy", "mask") for item in items) and (
        sum(1 for item in items if item[0] in ("fancy", "mask", "int", "int_any", "fancy0d"))
        > 1
    ):
        # Beside an array index numpy treats integers as advanced indices
        # too, and a block split by a slice or ellipsis moves to the
        # front: only a lone array index, or one block of them right
        # after a leading ellipsis, has a place we can name.
        gathered = _gather_after_ellipsis(ctx, items, prefix, unpack, suffix, shape_repr)
        return ctx.default_return_type if gathered is None else _ndarray_type(ctx, gathered, dtype)
    positions = [n for n, item in enumerate(items) if item[0] == "ellipsis"]
    if not positions:
        exprs = [p[1] for p in pairs]
        leading = _consume_prefix(ctx, items, prefix, shape_repr, exprs)
        if leading is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, leading[0] + leading[1] + [unpack] + suffix, dtype)
    pos = positions[0]
    if pos == 0 and any(item[0] == "fancy" for item in items):
        gathered = _gather_after_ellipsis(ctx, items, prefix, unpack, suffix, shape_repr)
        return ctx.default_return_type if gathered is None else _ndarray_type(ctx, gathered, dtype)
    left = _consume_prefix(ctx, items[:pos], prefix, shape_repr, [p[1] for p in pairs[:pos]])
    if left is None:
        return ctx.default_return_type
    right = _consume_suffix(ctx, items[pos + 1 :], suffix, shape_repr)
    if right is None:
        return ctx.default_return_type
    out = left[0] + left[1] + [unpack] + right[0] + right[1]
    return _ndarray_type(ctx, out, dtype)


def _literal_positions_overrun(
    ctx: MethodContext, expr: Expression | None, size: int | Type, axis: int, dims: list[int | Type]
) -> bool:
    """Report a list of literal positions that leaves an axis of a known size.

    `x[..., [0, 4]]` on an axis of 4 is numpy's IndexError, as `x[..., 4]`
    is. The list may be nested; a list with anything but integer
    literals in it is not looked at.
    """
    if not isinstance(size, int) or not isinstance(expr, ListExpr):
        return False
    pending: list[Expression] = list(expr.items)
    values: list[int] = []
    while pending:
        item = pending.pop(0)
        if isinstance(item, ListExpr):
            pending.extend(item.items)
            continue
        value = None if isinstance(item, NameExpr) else _fold_int(item)
        if value is None:
            return False
        values.append(value)
    for value in values:
        if not -size <= value < size:
            ctx.api.fail(
                f"index {value} is out of range for axis {axis} with size {size} (shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return True
    return False


def _check_index_positions(
    ctx: MethodContext,
    pair: tuple[Type, Expression | None],
    size: int | Type,
    axis: int,
    dims: list[int | Type],
) -> bool:
    """A recorded positions-on size must fit the axis it indexes (issues #285, #287).

    A recorded bound provably above the axis (N+1 positions on an N
    axis) is an error; a different *named* size is a
    [numty-names] error; equal, fitting, unknown, or unrecorded
    operands stay silent. Returns True when an error was reported, so
    the caller can keep the stubs' type: like every older index error,
    a failed check yields the default rather than a solved shape, which
    also keeps a mechanical [operator] duplicate off enclosing
    expressions.
    """
    tp, expr = pair
    if _literal_positions_overrun(ctx, expr, size, axis, dims):
        return True
    members = _union_members(tp)
    if members is not None:
        # An index assigned in both branches of an `if`: each member has
        # its own record (issue 319). The first report is enough.
        for member in members:
            if _check_index_positions(ctx, (member, expr), size, axis, dims):
                return True
        return False
    parts = _ndarray_parts(tp)
    # `range(k)` holds every position below k, as `np.arange(k)` does (issue 333).
    span = _range_length(ctx, expr) if parts is None else None
    if parts is None and span is None:
        return False
    idims: list[int | Type] = parts[0] if parts is not None else [span] if span is not None else []
    if len(idims) != 1:
        return False
    try:
        tree = getattr(ctx.api, "tree", None)
        module = getattr(tree, "fullname", "") or ""
        use_line = getattr(expr, "line", 0) or getattr(ctx.context, "line", 0) or 0
        _, func_node = _enclosing_func(ctx, use_line)
        recorded = span if span is not None else _recorded_for_operand(ctx, module, func_node, expr, list(idims))
    except Exception:
        _swallowed(ctx, "_check_index_positions")
        return False
    if recorded is None:
        return False
    if isinstance(recorded, str):
        # The annotation spelled a bare size name the analyzed record
        # missed (warm cache, odd spelling): match by name. Same name
        # as the axis is fitting; a different named axis is the
        # report. Linear forms fall back to silent here; the analyzed
        # record covers them when present.
        if isinstance(size, int):
            return False
        proper_size = get_proper_type(size)
        if isinstance(proper_size, TypeVarType) and proper_size.name == recorded:
            return False
        if _names_enabled(ctx):
            if isinstance(proper_size, TypeVarType) and proper_size.name != recorded:
                ctx.api.fail(
                    f"index positions on axis {axis} (shape {_dims_str(dims)}): "
                    f"{recorded} and {_dim_str(size)} are {_differ_as(recorded, _dim_str(size))}",
                    ctx.context,
                    code=NUMTY_NAMES,
                )
                return True
        return False
    if _dim_eq(recorded, size):
        return False
    if _index_recorded_exceeds(recorded, size):
        # An error by default only when the overrun is certain: the
        # operand holds every position below the recorded size (`arange`,
        # `argsort`). `searchsorted`, `argmax`, `flatnonzero` and an
        # `Index[...]` annotation give an upper bound on the values, so
        # `a[np.searchsorted(a, v)]` is wrong only when a value is above
        # `a[-1]`, and code that clips, guards or fixes the positions in
        # place is right. That report is under the numty-names code.
        certain = span is not None or _index_record_exact(ctx, expr, recorded)
        if not certain and not _names_enabled(ctx):
            return False
        ctx.api.fail(
            f"index positions on {_dim_str(recorded)} used on axis {axis} "
            f"of size {_dim_str(size)} (shape {_dims_str(dims)})"
            + ("" if certain else ": they may run past the axis"),
            ctx.context,
            code=NUMTY_AXIS if certain else NUMTY_NAMES,
        )
        return True
    _report_names(
        ctx,
        recorded,
        size,
        f"index positions on axis {axis} (shape {_dims_str(dims)})",
    )
    try:
        return bool(_names_enabled(ctx) and _named_sizes_differ(recorded, size))
    except Exception:
        _swallowed(ctx, "_check_index_positions")
        return True


def _solve_getitem(
    ctx: MethodContext,
    dims: list[int | Type],
    dtype: Type,
    pair: tuple[Type, Expression | None],
) -> Type:
    from numty_plugin import _broadcast_result, _fresh_unknown
    pairs = _index_pairs(ctx, pair)
    if pairs is None:
        return ctx.default_return_type
    items = _parse_index_items(ctx, pairs)
    if items is None:
        return ctx.default_return_type
    if sum(1 for item in items if item[0] == "ellipsis") > 1:
        ctx.api.fail(
            "only one Ellipsis (...) is allowed in an index",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return ctx.default_return_type
    ndim = len(dims)
    # A k-d mask consumes k axes for one count (issue #49); a 0-d mask
    # adds a leading axis like newaxis.
    consuming = 0
    for item in items:
        if item[0] in ("int", "int_any", "slice", "fancy", "fancy0d"):
            consuming += 1
        elif item[0] == "mask":
            consuming += len(item[1])
    if consuming > ndim:
        ctx.api.fail(
            f"too many indices for {ndim} dimensions "
            f"(got {consuming}, shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return ctx.default_return_type

    def _is_advanced(item: tuple) -> bool:
        if item[0] in ("int", "int_any", "fancy", "fancy0d"):
            return True
        return item[0] == "mask" and len(item[1]) > 0

    has_trigger = any(
        item[0] == "fancy" or (item[0] == "mask" and len(item[1]) > 0)
        for item in items
    )
    if has_trigger and any(item[0] == "mask" and len(item[1]) == 0 for item in items):
        # 0-d mask plus another advanced index: placement is unclear.
        return ctx.default_return_type
    front = False
    first_adv = -1
    last_adv = -1
    if has_trigger:
        adv_positions = [n for n, item in enumerate(items) if _is_advanced(item)]
        first_adv, last_adv = adv_positions[0], adv_positions[-1]
        # NumPy moves the advanced block to the front whenever a slice,
        # ellipsis, newaxis (or any other non-advanced index) separates
        # two advanced indices.
        front = any(
            not _is_advanced(items[n]) for n in range(first_adv, last_adv + 1)
        )
    span = ndim - consuming
    # First pass: validate (int bounds, mask lengths, slice steps) and
    # collect kept dims plus the broadcast advanced block.
    kept_before: list[int | Type] = []
    kept_after: list[int | Type] = []
    adv_block: list[int | Type] = []
    adv_seen = False
    pos_failed = False
    dim = 0
    for n, item in enumerate(items):
        kind = item[0]
        is_adv = _is_advanced(item) if has_trigger else False
        # Kept fragments before the first advanced index stay before the
        # block in place; everything else non-advanced goes after it.
        # Under front placement the split is irrelevant (block leads).
        target = kept_after if (has_trigger and not front and adv_seen) else kept_before
        if kind == "newaxis":
            # A newaxis inside a contiguous block cannot happen (it
            # would force front); under front it stays with the kept
            # dims in order.
            (kept_after if (has_trigger and not front and adv_seen) else kept_before).append(1)
        elif kind == "ellipsis":
            target.extend(dims[dim : dim + span])
            dim += span
        elif kind in ("int", "int_any"):
            size = dims[dim]
            if kind == "int" and isinstance(size, int):
                norm = item[1] + size if item[1] < 0 else item[1]
                if not 0 <= norm < size:
                    ctx.api.fail(
                        f"index {item[1]} is out of range for axis {dim} "
                        f"with size {size} (shape {_dims_str(dims)})",
                        ctx.context,
                        code=NUMTY_AXIS,
                    )
                    return ctx.default_return_type
            dim += 1
            if has_trigger:
                adv_seen = adv_seen or is_adv
        elif kind == "fancy0d":
            dim += 1
            if has_trigger:
                adv_seen = adv_seen or is_adv
        elif kind == "fancy":
            shape: list[int | Type] = list(item[1])
            # A failed positions check still runs the remaining axes
            # (all errors are reported); the result below is error-Any
            # like every older index error, so no mechanical [operator]
            # duplicate lands on an enclosing expression (issue #148's
            # widening, applied at the source instead of the operator).
            if _check_index_positions(ctx, pairs[n], dims[dim], dim, dims):
                pos_failed = True
            if not adv_block:
                adv_block = shape
            else:
                merged, cause = _broadcast_result(adv_block, shape, ctx)
                if cause is not None:
                    ctx.api.fail(
                        f"indexing arrays could not be broadcast together: {cause}",
                        ctx.context,
                        code=NUMTY_BROADCAST,
                    )
                    return ctx.default_return_type
                if merged is None:
                    return ctx.default_return_type
                adv_block = merged
            dim += 1
            if has_trigger:
                adv_seen = True
        elif kind == "mask":
            mask_dims: list[int | Type] = list(item[1])
            if not mask_dims:
                (kept_after if (has_trigger and not front and adv_seen) else kept_before).append(1)
            else:
                k = len(mask_dims)
                if dim + k > len(dims):
                    return ctx.default_return_type
                for off, (md, pd) in enumerate(zip(mask_dims, dims[dim : dim + k])):
                    if _dim_eq(md, pd):
                        continue
                    if isinstance(md, int) and isinstance(pd, int):
                        ctx.api.fail(
                            f"boolean index did not match indexed array along axis {dim + off}; "
                            f"size of axis is {pd} but size of corresponding boolean axis is {md} "
                            f"(shape {_dims_str(dims)})",
                            ctx.context,
                            code=NUMTY_AXIS,
                        )
                        return ctx.default_return_type
                    # Issue #228: symbolic lengths that are provably
                    # different (N-1 vs N) report like literal mismatches.
                    if _dims_provably_ne(md, pd):
                        ctx.api.fail(
                            f"boolean index did not match indexed array along axis {dim + off}; "
                            f"size of axis is {_dims_str([pd])} but size of corresponding "
                            f"boolean axis is {_dims_str([md])} (shape {_dims_str(dims)})",
                            ctx.context,
                            code=NUMTY_AXIS,
                        )
                        return ctx.default_return_type
                    _report_names(ctx, md, pd, f"boolean index on axis {dim + off} (shape {_dims_str(dims)})")
                mask_expr = pairs[n][1] if n < len(pairs) else None
                listed = _true_count(mask_expr)
                unk = listed if listed is not None else _mask_count_for(ctx, mask_expr, dim)
                if not adv_block:
                    adv_block = [unk]
                else:
                    merged, cause = _broadcast_result(adv_block, [unk], ctx)
                    if cause is not None:
                        ctx.api.fail(
                            f"indexing arrays could not be broadcast together: {cause}",
                            ctx.context,
                            code=NUMTY_BROADCAST,
                        )
                        return ctx.default_return_type
                    if merged is None:
                        return ctx.default_return_type
                    adv_block = merged
                dim += k
                if has_trigger:
                    adv_seen = True
        elif kind == "badindex":
            ctx.api.fail(
                "arrays used as indices must be of integer (or boolean) type",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return ctx.default_return_type
        else:
            # Slice: an unprovable bound ("unknown", issue #57) mints a
            # fresh unknown for a concrete axis instead of bailing the
            # whole shape; over a symbolic axis only a full-range
            # unit-stride slice keeps the dim.
            _, begin, end, stride = item
            size = dims[dim]
            frag: int | Type
            symbolic = None
            if _is_size_bound(begin) or _is_size_bound(end):
                try:
                    symbolic = _symbolic_slice(ctx, dim, size, begin, end, stride)
                except Exception:
                    _swallowed(ctx, "_solve_getitem")
                begin = "unknown" if _is_size_bound(begin) else begin
                end = "unknown" if _is_size_bound(end) else end
            slice_expr = pairs[n][1] if n < len(pairs) else None
            shared = _slice_var_count(ctx, slice_expr, size)
            if stride == "unknown" and begin == end == "missing" and isinstance(slice_expr, SliceExpr):
                try:  # a step that is a size (`::f + 1`, issue 333)
                    step = _int_expr_dim(ctx, slice_expr.stride)
                    if isinstance(step, Type):
                        symbolic = _strided_count(ctx, dim, size, step)
                except Exception:
                    _swallowed(ctx, "_solve_getitem")
            if symbolic is None and isinstance(slice_expr, SliceExpr) and stride in ("missing", 1):
                try:  # bounds with a product of sizes (`k * m:(k + 1) * m`, issue 359)
                    symbolic = _product_slice(ctx, dim, slice_expr)
                except Exception:
                    _swallowed(ctx, "_solve_getitem")
            if symbolic is not None:
                frag = symbolic
            elif isinstance(size, int):
                if "unknown" in (begin, end, stride):
                    frag = _fresh_unknown(ctx, "slice", dim) if shared is None else shared
                else:
                    bounds = tuple(
                        None if b == "missing" else b for b in (begin, end, stride)
                    )
                    try:
                        frag = len(range(*slice(*bounds).indices(size)))
                    except ValueError:
                        ctx.api.fail(
                            "slice step is zero", ctx.context, code=NUMTY_AXIS
                        )
                        return ctx.default_return_type
            elif stride == 0:
                ctx.api.fail(
                    "slice step is zero", ctx.context, code=NUMTY_AXIS
                )
                return ctx.default_return_type
            else:
                # Literal bounds on an axis that is not a literal: the
                # length is shaperules' (`_sliced_size`), else unknown.
                sliced = _sliced_size(ctx, dim, size, begin, end, stride)
                if sliced is not None:
                    frag = sliced
                else:
                    frag = _fresh_unknown(ctx, "slice", dim) if shared is None else shared
            (kept_after if (has_trigger and not front and adv_seen) else kept_before).append(frag)
            dim += 1
    if not has_trigger:
        kept_before.extend(dims[dim:])
        out = kept_before
    elif front:
        out = [*adv_block, *kept_before, *kept_after, *dims[dim:]]
    else:
        out = [*kept_before, *adv_block, *kept_after, *dims[dim:]]
    if not out and not any(item[0] == "ellipsis" for item in items):
        # Every axis consumed by integers: a numpy scalar, not an array.
        # The dtype is known even when the bound is not (issue #230:
        # np.r_[x[0], x] needs the float64 scalar, not Any). With an
        # ellipsis numpy returns a 0-d array instead (`z[...]`, `m[0, 1, ...]`).
        if pos_failed:
            return AnyType(TypeOfAny.from_error)
        scalar = _scalar_of_dtype(dtype)
        return scalar if scalar is not None else ctx.default_return_type
    if pos_failed:
        return AnyType(TypeOfAny.from_error)
    return _ndarray_type(ctx, out, dtype)


def getitem_method_hook(ctx: MethodContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) != 1:
        return ctx.default_return_type
    with _past_overload_trial(ctx):
        dist = _distribute_solve([ctx.type], lambda t: _getitem_types(ctx, t, pairs[0]))
        return dist if dist is not None else _getitem_types(ctx, ctx.type, pairs[0])


def iter_method_hook(ctx: MethodContext) -> Type:
    """Iterating or unpacking an array of known rank (issue 318).

    `for row in m` and `xs, ys = points.T` go through `ndarray.__iter__`,
    which the stubs type as an iterator of rank-less arrays. The items
    of an array of rank 2 or more are arrays with the first axis
    removed. A rank-1 array gives scalars, which stay with the stubs.
    With a literal first axis, an unpacking into another number of
    names raises, and is reported.
    """
    default = ctx.default_return_type
    try:
        parts = _ndarray_parts(ctx.type) or _known_rank_parts(ctx.type)
        if parts is None or not parts[0]:
            return default
        dims, dtype = parts
        first = dims[0]
        if isinstance(first, int):
            names = _unpack_target_count(ctx)
            if names is not None and names != first:
                ctx.api.fail(
                    f"cannot unpack an array of shape {_dims_str(dims)} into {names} names: axis 0 has size {first}",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
                return default
        proper = get_proper_type(default)
        if len(dims) < 2 or not isinstance(proper, Instance) or len(proper.args) != 1:
            return default
        return proper.copy_modified(args=[_ndarray_type(ctx, list(dims[1:]), dtype)])
    except Exception:
        _swallowed(ctx, "iter_method_hook")
        return default


def _unpack_target_count(ctx: MethodContext) -> int | None:
    """The number of names `a, b, c = <this value>` unpacks into, else None (no star, plain tuple target)."""
    tree = getattr(ctx.api, "tree", None)
    mod = _module_ast(getattr(tree, "path", None) or "")
    if mod is None:
        return None
    where = (ctx.context.line, ctx.context.column)
    for node in ast.walk(mod):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if (node.value.lineno, node.value.col_offset) != where:
            continue
        target = node.targets[0]
        if isinstance(target, (ast.Tuple, ast.List)) and not any(isinstance(e, ast.Starred) for e in target.elts):
            return len(target.elts)
        return None
    return None


def setitem_method_hook(ctx: MethodContext) -> Type:
    """Shape-check `a[idx] = value` (issue #51).

    Solves the target with the read path so out-of-range, too-many and
    mask-length errors fire on writes too, then requires the value to
    broadcast one-directionally into the target. Scalars always fit;
    unpack and unknown targets bail. Returns the stub default (None) in
    every case. The value's dtype is the opt-in `[numty-cast]` check
    (issue 308), made whatever the shapes are.
    """
    pairs = _all_positionals(ctx)
    if len(pairs) != 2:
        return ctx.default_return_type
    return _check_write(ctx, ctx.type, pairs[0], pairs[1])


def ufunc_at_method_hook(ctx: MethodContext) -> Type:
    """`np.add.at(a, idx, b)` is `a[idx] += b` for shapes (issue 421).

    The one-operand form (`np.negative.at(a, idx)`) only solves the
    target, so index errors are reported.
    """
    pairs = _all_positionals(ctx)
    if len(pairs) == 2:
        _getitem_types(ctx, pairs[0][0], pairs[1])
    elif len(pairs) == 3:
        _check_write(ctx, pairs[0][0], pairs[1], pairs[2])
    return ctx.default_return_type


def _check_write(
    ctx: MethodContext,
    lhs_type: Type,
    index_pair: tuple[Type, Expression | None],
    value_pair: tuple[Type, Expression | None],
) -> Type:
    """The checks of a write of `value` into `lhs[index]`."""
    value_type = value_pair[0]
    _report_cast(ctx, lhs_type, value_type)
    # Union LHS: emit target errors per member, then bail on the value.
    if _union_members(lhs_type) is not None:
        _distribute_solve([lhs_type], lambda t: _getitem_types(ctx, t, index_pair))
        return ctx.default_return_type
    # Issue 329: a buffer with an `int` (or `Any`) axis has a known rank,
    # so the axes that are known are still compared; the `int` axis
    # itself is never an error (see `_unchecked_axis`).
    parts = _ndarray_parts(lhs_type) or _movable_parts(lhs_type)
    if parts is None:
        # Unpack or unknown LHS: still solve for target errors, no value check.
        _getitem_types(ctx, lhs_type, index_pair)
        return ctx.default_return_type
    lhs_dims, lhs_dtype = parts
    target_type = _solve_getitem(ctx, list(lhs_dims), lhs_dtype, index_pair)
    target_parts = _ndarray_parts(target_type) or _movable_parts(target_type)
    if target_parts is None:
        # Scalar target (all ints), an error already emitted, or a bail.
        # Only the scalar case needs a value check here.
        if _scalar_key(value_type) is not None:
            return ctx.default_return_type
        if _is_scalar_target(ctx, lhs_type, index_pair):
            value_parts = _ndarray_parts(value_type) or _movable_parts(value_type)
            if value_parts is None or not value_parts[0]:
                return ctx.default_return_type
            ctx.api.fail(
                f"cannot assign value of shape {_dims_str(value_parts[0])} "
                f"into scalar target (shape {_dims_str(lhs_dims)})",
                ctx.context,
                code=NUMTY_BROADCAST,
            )
        return ctx.default_return_type
    target_dims = target_parts[0]
    # Issue 354: each array member of a union value is checked, the first
    # that does not fit is the report.
    for member in _union_members(value_type) or _scalar_union_members(value_type) or [value_type]:
        if _scalar_key(member) is not None or isinstance(get_proper_type(member), AnyType):
            continue
        value_parts = _ndarray_parts(member) or _movable_parts(member)
        if value_parts is not None and not _value_fits(ctx, value_parts[0], target_dims):
            break
    return ctx.default_return_type


def copyto_function_hook(ctx: FunctionContext) -> Type:
    """np.copyto(dst, src): `src` broadcasts to `dst`, as for `dst[...] = src`.

    numpy raises when it does not. Each array member of a union `src` is
    checked, as for a write. The `where=` mask and the casting rule are
    not read.
    """
    try:
        dst, src = _formal_pair(ctx, "dst"), _formal_pair(ctx, "src")
        dst_parts = None if dst is None else _ndarray_parts(dst[0]) or _movable_parts(dst[0])
        if dst_parts is None or src is None:
            return ctx.default_return_type
        for member in _union_members(src[0]) or _scalar_union_members(src[0]) or [src[0]]:
            if _scalar_key(member) is not None or isinstance(get_proper_type(member), AnyType):
                continue
            value_parts = _ndarray_parts(member) or _movable_parts(member)
            if value_parts is not None and not _value_fits(ctx, list(value_parts[0]), list(dst_parts[0])):
                break
        return ctx.default_return_type
    except Exception:
        _swallowed(ctx, "copyto_function_hook")
        return ctx.default_return_type


def _value_fits(
    ctx: FunctionContext | MethodContext, value_dims: list[int | Type], target_dims: list[int | Type]
) -> bool:
    """Whether a value of this shape fits a write target: False after the error."""
    if len(value_dims) > len(target_dims):
        ctx.api.fail(
            f"cannot assign value of shape {_dims_str(value_dims)} "
            f"into target of shape {_dims_str(target_dims)}",
            ctx.context,
            code=NUMTY_BROADCAST,
        )
        return False
    if _inplace_never_fits(list(target_dims), list(value_dims)):
        # A named value size into a literal-1 target axis fits only when
        # the name is 1 (issue 361), as for `col += P`.
        ctx.api.fail(
            f"cannot assign value of shape {_dims_str(value_dims)} "
            f"into target of shape {_dims_str(target_dims)}",
            ctx.context,
            code=NUMTY_BROADCAST,
        )
        return False
    offset = len(target_dims) - len(value_dims)
    for t, v in zip(target_dims[offset:], value_dims):
        if _dim_eq(t, v) or _unchecked_axis(t) or _unchecked_axis(v):
            continue
        if isinstance(v, int) and v == 1:
            continue
        # The rule of a broadcast (issue 290): two literal sizes, or two
        # symbolic ones that no sizes make equal (`C-1` into `C`). Only
        # literal sizes were compared, so `out[i] = v[:-1]` was silent
        # while `out[i] + v[:-1]` was an error.
        if _dims_provably_ne(t, v):
            ctx.api.fail(
                f"cannot assign value of shape {_dims_str(value_dims)} "
                f"into target of shape {_dims_str(target_dims)}",
                ctx.context,
                code=NUMTY_BROADCAST,
            )
            return False
        # Unknown, or two names that may be equal: unprovable. The
        # other axes are still compared.
        _report_names(
            ctx, v, t, f"assignment of shape {_dims_str(value_dims)} into target of shape {_dims_str(target_dims)}"
        )
        _report_mask_names(
            ctx, v, t, f"assignment of shape {_dims_str(value_dims)} into target of shape {_dims_str(target_dims)}"
        )
    return True


def _unchecked_axis(d: int | Type) -> bool:
    """A plain `int` or `Any` size: nothing is known, so never an error (issue 329)."""
    if isinstance(d, int):
        return False
    proper = get_proper_type(d)
    return isinstance(proper, AnyType) or _is_plain_int(proper)


def _is_scalar_target(
    ctx: MethodContext, tp: Type, pair: tuple[Type, Expression | None]
) -> bool:
    """Whether the index consumes every axis (scalar target), else False.

    Only for the fixed-rank path; unpack or unknown bails as non-scalar.
    """
    parts = _ndarray_parts(tp) or _movable_parts(tp)
    if parts is None:
        return False
    dims, _ = parts
    ndim = len(dims)
    split = _index_pairs(ctx, pair)
    if split is None:
        return False
    items = _parse_index_items(ctx, split)
    if items is None:
        return False
    if any(item[0] == "ellipsis" for item in items):
        # Ellipsis keeps span dims unless it spans zero and the rest are ints.
        consuming = 0
        for item in items:
            if item[0] in ("int", "int_any", "slice", "fancy", "fancy0d"):
                consuming += 1
            elif item[0] == "mask":
                consuming += len(item[1])
        if consuming != ndim:
            return False
    else:
        consuming = 0
        for item in items:
            if item[0] in ("int", "int_any", "fancy0d"):
                consuming += 1
            elif item[0] in ("slice", "fancy", "newaxis"):
                return False
            elif item[0] == "mask":
                return False
            elif item[0] == "badindex":
                return False
            else:
                return False
        if consuming != ndim:
            return False
    return True


def _getitem_types(
    ctx: MethodContext, tp: Type, pair: tuple[Type, Expression | None]
) -> Type:
    parts = _ndarray_parts(tp)
    if parts is not None:
        dims, dtype = parts
        return _solve_getitem(ctx, dims, dtype, pair)
    # Issue #226: F64[int]/Bool[int] have plain-int dims; _ndarray_parts
    # bails but the rank is known via _movable_parts. Solve with those
    # dims (plain ints stay dynamic, masks mint unknowns) instead of Any.
    movable = _movable_parts(tp)
    if movable is not None:
        dims, dtype = movable
        return _solve_getitem(ctx, list(dims), dtype, pair)
    split = _unpack_shape(tp)
    if split is None:
        return ctx.default_return_type
    (prefix, unpack, suffix), dtype = split
    shape_repr = f"({_dims_str(prefix + [unpack] + suffix)})"
    return _solve_getitem_unpack(ctx, prefix, unpack, suffix, dtype, pair, shape_repr)


def take_along_axis_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) < 2 or len(pairs) > 3:
        return ctx.default_return_type
    part_a = _ndarray_parts(pairs[0][0])
    part_i = _ndarray_parts(pairs[1][0])
    if part_a is None or part_i is None:
        return ctx.default_return_type
    dims_a, dtype_a = part_a
    dims_i, dtype_i = part_i
    if _dtype_base(dtype_i) not in ("i", "u"):
        ctx.api.fail(
            "take_along_axis `indices` must be an integer array",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return ctx.default_return_type
    out = _along_axis_dims(ctx, "take_along_axis", list(dims_a), list(dims_i), _formal_pair(ctx, "axis"))
    return ctx.default_return_type if out is None else _ndarray_type(ctx, out, dtype_a)
