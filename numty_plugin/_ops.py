"""_ops.py — misc shape ops (flip/trace/diag/tile/repeat/pad/split/nonzero).
(Phase 5, #199). Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS). A function-local facade import is used only
for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from collections.abc import Sequence
from mypy.nodes import Expression, ListExpr, NameExpr, OpExpr, StarExpr, TupleExpr
from mypy.plugin import FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarType, UnionType, get_proper_type,
)

from ._library import LIB, is_array_class as _is_array_class
from ._unknowns import fallback_any
from ._errors import NUMTY_AXIS, NUMTY_SHAPE, _past_overload_trial, _swallowed
from ._dtypes import _DTYPE_INFO
from ._rules import Dim, Known, Refused, Run, Unknown, _sr
from shaperules import forms as _sf

from ._forms import _extreme, _form_has_unknown
from ._returns import _unpacked_into
from ._heads import _record_index_on

from ._types import (
    _builder_fold_dim_expr, _extreme_dim, _is_extreme_call,
    _dims_provably_ne, _report_mask_names, _report_names,
    _int_value, _dim_value, _dim_eq, _dim_add_const, _dim_add2, _dim_div,
    _fold_int, _ndarray_parts, _parts_or_unpack, _has_unpack, _ndarray_type, _shape_from_arg,
    _fold_dim_expr, _rule_back, _rule_size,
    _distribute_solve, _scalar_union_members, _union_members,
)
from ._bindings import _value_of_rebound_name, _value_of_rebound_target
from ._reshape import (
    _check_axis, _all_positionals, _dims_str, _dtype_kind_size, _fold_flag, _formal_pair, _is_none_type,
    _normalize_axis, _parse_axis_arg,
)
from ._linalg import _linalg_tuple, _maybe_scalar, _string_value
from ._reductions import _opaque_dim, _reduction_out_dtype
from ._matmul import _matmul_promoted
from ._reshape import (
    _construct_dtype, _is_plain_int, _known_rank_parts, _mixed_parts, _unknown_axis_parts,
)
from ._reshape import (
    _bound_args, _check_unique_axes, _int_or_none, _picture_complete, _positionals_only,
)
from ._builders import _builder_single_dim, _default_dtype, _scalar_spec


def _check_each_axis(
    ctx: FunctionContext | MethodContext, dims: list[int | Type], axes: list[int], op: str
) -> bool:
    """True when every axis is in range, else a loud error."""
    for ax in axes:
        if _check_axis(ctx, f"{op} axis", ax, dims) is None:
            return False
    return True


def _roll_shift_matches(
    ctx: FunctionContext, dims: list[int | Type], axis: list[int] | None | str
) -> bool:
    """roll: shift and axis sequences must fit each other, else a loud error.

    numpy and JAX broadcast shift against axis, so equal lengths or a
    length of one on either side pass; anything else always raises.
    torch wants one shift for each axis, and one shift alone without
    an axis, which an empty tuple of axes is too. MLX takes one int for
    every axis and leaves out the shifts past the last axis; fewer
    shifts than axes raise, but for no shift at all on one int axis.
    """
    if LIB.torch and (axis in ("absent", "none") or axis == []):
        axes = 1
    elif isinstance(axis, list):
        axes = len(axis)
    else:
        return True
    found = _hook_pair(ctx, "a", "shift", 1)
    if found is None or isinstance(found, str):
        return True
    tp, expr = found
    shift = _shape_from_arg(tp, expr)
    if shift is None or len(shift) == axes:
        return True
    if LIB.mlx:
        many = isinstance(expr, (TupleExpr, ListExpr)) or isinstance(get_proper_type(tp), TupleType)
        fits = len(shift) > axes or not many or (not shift and axes == 1)
    else:
        fits = not LIB.torch and 1 in (len(shift), axes)
    if fits:
        return True
    over = f"axis {tuple(axis)}, " if isinstance(axis, list) else ""
    ctx.api.fail(
        f"roll shift has {len(shift)} entries for {axes} axes (shift {tuple(shift)}, {over}shape {_dims_str(dims)})",
        ctx.context,
        code=NUMTY_AXIS,
    )
    return False


def _same_shape_hook(
    ctx: FunctionContext,
    op: str,
    first: str,
    axis_index: int | None,
    rank_min: int = 0,
    unique_axes: bool = False,
) -> Type:
    """Shape-preserving ops: optional axis validated, input returned.

    The returned array object is the input type itself, so overload
    candidates always agree. The axis reads from its formal, falling back
    to the positional slot when the call is positional-only. unique_axes
    rejects an axis named twice (flip); roll legitimately allows it.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    exact = _ndarray_parts(pairs[0][0])
    parts = exact or _known_rank_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    if len(dims) < rank_min:
        ctx.api.fail(
            f"{op} requires at least {rank_min} dimensions, got {len(dims)} "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    found = _bound_args(ctx, first, ("axis",), (axis_index,))
    if found is None:
        return ctx.default_return_type
    axis = _parse_axis_arg(found[0])
    if isinstance(axis, list) and not _check_each_axis(ctx, dims, axis, op):
        return ctx.default_return_type
    if (
        unique_axes
        and isinstance(axis, list)
        and not _check_unique_axes(ctx, dims, axis, op)
    ):
        return ctx.default_return_type
    if op == "roll" and not _roll_shift_matches(ctx, dims, axis):
        return ctx.default_return_type
    if axis is not None and not isinstance(axis, (list, str)):
        return ctx.default_return_type
    return pairs[0][0] if exact is not None else _ndarray_type(ctx, dims, dtype)


def flip_function_hook(ctx: FunctionContext) -> Type:
    return _same_shape_hook(ctx, "flip", first="m", axis_index=1, unique_axes=True)


def fliplr_function_hook(ctx: FunctionContext) -> Type:
    return _same_shape_hook(ctx, "fliplr", first="m", axis_index=None, rank_min=2)


def flipud_function_hook(ctx: FunctionContext) -> Type:
    return _same_shape_hook(ctx, "flipud", first="m", axis_index=None, rank_min=1)


def _rank_check_hook(
    ctx: FunctionContext | MethodContext,
    array: Type,
    op: str,
    min_rank: int | None = None,
    max_rank: int | None = None,
) -> bool:
    """True when `array` has a known rank in [min_rank, max_rank].

    Issue #183: trace/diag/diagonal/corrcoef with a known rank outside
    their supported range always raise, so they fail. Anything else
    (unknown rank, working rank) bails to the stubs.
    """
    parts = _parts_or_unpack(array)
    if parts is None:
        parts = _mixed_parts(array, partner=True)
    if parts is None:
        return True
    dims, _ = parts
    if _has_unpack(dims):
        return True
    ndim = len(dims)
    if min_rank is not None and ndim < min_rank:
        ctx.api.fail(
            f"{op} requires at least {min_rank} dimensions, got {ndim} "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return False
    if max_rank is not None and ndim > max_rank:
        ctx.api.fail(
            f"{op} requires at most {max_rank} dimensions, got {ndim} "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return False
    return True


def tril_function_hook(ctx: FunctionContext, op: str = "tril") -> Type:
    """tril/triu: the input itself; a 1-D input is repeated into (N, N) (issue 412).

    numpy builds its mask with tri(*m.shape[-2:]), so a 0-d input raises
    TypeError: an error here, past mypy's overload trial.
    """
    pairs = _all_positionals(ctx)
    parts = _ndarray_parts(pairs[0][0]) if pairs else None
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    if not dims:
        with _past_overload_trial(ctx):
            ctx.api.fail(f"{op} needs at least 1 dimension, got shape ()", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    if len(dims) >= 2:
        return pairs[0][0]
    if len(dims) == 1:
        return _ndarray_type(ctx, [dims[0], dims[0]], dtype)
    return ctx.default_return_type


def _trace_result(ctx: FunctionContext | MethodContext, array: Type) -> Type:
    """trace: the sum over axis1 and axis2 (0 and 1), in sum's dtype (issue 412).

    A matrix gives a scalar, `(A, B, N)` gives `(N,)`. A dtype or an out
    leaves the answer to the stubs.
    """
    if not _rank_check_hook(ctx, array, "trace", min_rank=2):
        return ctx.default_return_type
    parts = _ndarray_parts(array)
    if parts is None or any(_formal_pair(ctx, name) is not None for name in ("dtype", "out")):
        return ctx.default_return_type
    dims, dtype = parts
    axes: list[int | None] = []
    for name, default in (("axis1", 0), ("axis2", 1)):
        value = _int_or_none(_formal_pair(ctx, name))
        value = default if value is None else value
        axes.append(None if isinstance(value, str) else _check_axis(ctx, f"trace {name}", value, dims))
    out_dtype = _reduction_out_dtype(ctx, "sum", dtype)
    if axes[0] is not None and axes[0] == axes[1]:
        ctx.api.fail(f"trace axis1 and axis2 cannot be the same (both {axes[0]})", ctx.context, code=NUMTY_AXIS)
    if None in axes or axes[0] == axes[1] or out_dtype is None:
        return ctx.default_return_type
    return _maybe_scalar(ctx, [d for i, d in enumerate(dims) if i not in axes], out_dtype)


def trace_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    return _trace_result(ctx, pairs[0][0])


def trace_method_hook(ctx: MethodContext) -> Type:
    return _trace_result(ctx, ctx.type)


def roll_function_hook(ctx: FunctionContext) -> Type:
    return _same_shape_hook(ctx, "roll", first="a", axis_index=2)


def gradient_function_hook(ctx: FunctionContext) -> Type:
    """gradient: one resolved axis keeps the shape, else a tuple of arrays.

    axis=None (or absent) differentiates along every axis, returning a
    tuple for ndim > 1; an int or single-element tuple resolves one axis
    and keeps the shape. A tuple of axes, once they are checked to be in
    range and distinct, gives one array of the shape per axis.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        # Gradient along one axis keeps the operand's type whatever its
        # dims are, so plain `int` dims (mixed or all-int) only need a
        # rank for the axis checks.
        parts = _mixed_parts(pairs[0][0], partner=True)
    if parts is None:
        return ctx.default_return_type
    dims, _ = parts
    if not _picture_complete(ctx, "f"):
        return ctx.default_return_type
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    if axis is None:
        return ctx.default_return_type
    if isinstance(axis, str):
        axis = list(range(len(dims)))
    elif not _check_each_axis(ctx, dims, axis, "gradient") or not _check_unique_axes(ctx, dims, axis, "gradient"):
        return ctx.default_return_type
    norms = [_normalize_axis(ax, len(dims)) for ax in axis]
    if len(norms) > 1 and None in norms:
        return ctx.default_return_type
    results: list[Type] = []
    for norm in norms:
        # Past the trial: with several axes, an axis too short failed each
        # of the stubs' overloads, and mypy added an error of its own.
        with _past_overload_trial(ctx):
            result = ctx.default_return_type if norm is None else _gradient_result(ctx, pairs[0][0], dims, norm)
        if result is ctx.default_return_type:
            return result
        results.append(result)
    if len(results) == 1:
        return results[0]
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    return TupleType(results, fallback) if results else ctx.default_return_type


def _gradient_result(
    ctx: FunctionContext, operand: Type, dims: list[int | Type], axis: int
) -> Type:
    """gradient along one axis: the operand's shape, in a floating dtype.

    Central differences need two points, and edge_order=2 three, so a
    known size below that on the axis is numpy's "Shape of array too
    small" error. Integers come back float64, floats and complex keep
    their dtype, and bool is rejected by numpy (bail).
    """
    size = dims[axis]
    edge = _formal_pair(ctx, "edge_order")
    order = 1 if edge is None else _int_value(edge[0])
    needed = 3 if order == 2 else 2
    if isinstance(size, int) and size < needed:
        for_order = "" if needed == 2 else " for edge_order=2"
        ctx.api.fail(
            f"gradient needs at least {needed} elements along axis {axis}{for_order}, got {size} "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    proper = get_proper_type(operand)
    if not isinstance(proper, Instance) or len(proper.args) != 2:
        return ctx.default_return_type
    ks = _dtype_kind_size(proper.args[1])
    if ks is None:
        return ctx.default_return_type
    if ks[0] in ("f", "c"):
        return operand
    if ks[0] in ("i", "u"):
        f64 = _construct_dtype(ctx, "numpy.float64")
        if f64 is None:
            return ctx.default_return_type
        return proper.copy_modified(args=[proper.args[0], f64])
    return ctx.default_return_type


def _parse_int_pair(
    expr: Expression | None,
) -> tuple[int, int] | None:
    """A pair of ints from a 2-tuple/list display, else None."""
    if not isinstance(expr, (TupleExpr, ListExpr)) or len(expr.items) != 2:
        return None
    values = [_fold_int(e) for e in expr.items]
    if any(v is None for v in values):
        return None
    assert values[0] is not None and values[1] is not None
    return (values[0], values[1])


def rot90_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0]) or _unknown_axis_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    found = _bound_args(ctx, "m", ("k", "axes"), (1, 2), slots_first=True)
    if found is None:
        return ctx.default_return_type
    k_pair, axes_pair = found
    k = 1
    if k_pair is not None:
        folded = _int_value(k_pair[0])
        if folded is None and k_pair[1] is not None:
            folded = _fold_int(k_pair[1])
        if folded is None:
            return ctx.default_return_type
        k = folded
    ia, ib = 0, 1
    if axes_pair is not None:
        parsed = _parse_int_pair(axes_pair[1])
        if parsed is None:
            return ctx.default_return_type
        ia, ib = parsed
    for ax in (ia, ib):
        if _check_axis(ctx, "rot90 axis", ax, dims) is None:
            return ctx.default_return_type
    na = ia + len(dims) if ia < 0 else ia
    nb = ib + len(dims) if ib < 0 else ib
    if na == nb:
        # numpy checks this before looking at k, so every k raises.
        ctx.api.fail(
            f"rot90 axes must be different (got ({ia}, {ib}) on shape "
            f"{_dims_str(dims)})",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return ctx.default_return_type
    out = list(dims)
    if k % 4 in (1, 3):
        out[na], out[nb] = out[nb], out[na]
    return _ndarray_type(ctx, out, dtype)


def _convolve_solve(
    ctx: FunctionContext, op: str, a: Type, b: Type, mode: str | None
) -> Type:
    parts_a = _ndarray_parts(a)
    parts_b = _ndarray_parts(b)
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    if op == "convolve":
        # convolve flattens 0-d arrays to one element (issue #131);
        # correlate rejects them ("object of too small depth").
        if len(dims_a) == 0:
            dims_a = [1]
        if len(dims_b) == 0:
            dims_b = [1]
    if len(dims_a) != 1 or len(dims_b) != 1:
        ctx.api.fail(
            f"{op} only supports 1-dimensional arrays "
            f"(shapes {_dims_str(dims_a)} and {_dims_str(dims_b)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    for which, dim in (("first", dims_a[0]), ("second", dims_b[0])):
        if isinstance(dim, int) and dim == 0:
            ctx.api.fail(
                f"{op} {which} array argument cannot be empty "
                f"(shapes {_dims_str(dims_a)} and {_dims_str(dims_b)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
    if mode not in ("full", "valid", "same"):
        return ctx.default_return_type
    na, nb = dims_a[0], dims_b[0]
    if not isinstance(na, int) or not isinstance(nb, int):
        if mode == "full":
            size: int | Type = _dim_add_const(
                ctx, op, 0, _dim_add2(ctx, op, 0, na, nb), -1
            )
        elif mode == "same":
            size = _convolve_same_size(ctx, op, na, nb)
        else:
            size = _convolve_valid_size(ctx, op, na, nb)
        return _matmul_promoted(ctx, [size], dtype_a, dtype_b)
    if mode == "full":
        n = na + nb - 1
    elif mode == "same":
        n = max(na, nb)
    else:
        n = max(na, nb) - min(na, nb) + 1
    return _matmul_promoted(ctx, [n], dtype_a, dtype_b)


def _convolve_same_size(
    ctx: FunctionContext, op: str, na: int | Type, nb: int | Type
) -> int | Type:
    """Symbolic `same`-mode length: max(na, nb), else a fresh unknown.

    An exact match keeps the dim; two named sizes give `max(na, nb)`;
    anything with an `int` or unknown size stays honest instead of
    claiming the `full` length.
    """
    from numty_plugin import _fresh_unknown
    if _dim_eq(na, nb):
        return na
    found = _extreme_dim(ctx, "max", [na, nb])
    return found if found is not None else _fresh_unknown(ctx, op, 0)


def _convolve_valid_size(
    ctx: FunctionContext, op: str, na: int | Type, nb: int | Type
) -> int | Type:
    """Symbolic `valid`-mode length: `max(na, nb) - min(na, nb) + 1`, else a fresh unknown.

    An equal pair gives 1; a constant difference folds directly, two
    named sizes give `max(na, nb) - min(na, nb) + 1`, and anything with
    an `int` or unknown size stays honest instead of claiming `full`.
    """
    from numty_plugin import _resolve_dim, _materialize_dim, _fresh_unknown
    fa = _resolve_dim(na)
    fb = _resolve_dim(nb)
    if fa is None or fb is None:
        return _fresh_unknown(ctx, op, 0)
    gap = _sf.as_constant(_sf.sub(fa, fb))
    if gap is not None:
        return abs(gap) + 1
    if _form_has_unknown(fa) or _form_has_unknown(fb):
        return _fresh_unknown(ctx, op, 0)
    hi = _extreme("max", [fa, fb])
    lo = _extreme("min", [fa, fb])
    if hi is None or lo is None:
        return _fresh_unknown(ctx, op, 0)
    return _materialize_dim(ctx, op, 0, _sf.add(_sf.sub(hi, lo), _sf.const(1)))


def convolve_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) < 2:
        return ctx.default_return_type
    mode_pair = _formal_pair(ctx, "mode")
    mode = "full" if mode_pair is None else _string_value(mode_pair[0])
    return _convolve_solve(ctx, "convolve", pairs[0][0], pairs[1][0], mode)


def correlate_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) < 2:
        return ctx.default_return_type
    mode_pair = _formal_pair(ctx, "mode")
    mode = "valid" if mode_pair is None else _string_value(mode_pair[0])
    return _convolve_solve(ctx, "correlate", pairs[0][0], pairs[1][0], mode)


def _hook_pair(
    ctx: FunctionContext, first: str, name: str, index: int
) -> tuple[Type, Expression | None] | None | str:
    """An optional actual by formal or positional slot; "incomplete" if keywords may hide."""
    found = _bound_args(ctx, first, (name,), (index,))
    return "incomplete" if found is None else found[0]


def _tile_reps(ctx: FunctionContext, pair: tuple[Type, Expression | None]) -> list[int | Type | None] | None:
    """reps entries (None = unknown); None whole when absent, garbage or of unknown length.

    A count that is a size (a name, `a.shape[0]`, a local holding one)
    is that size, as a builder reads it (issue 418).
    """
    tp, expr = pair
    proper = get_proper_type(tp)
    stars = isinstance(expr, (TupleExpr, ListExpr)) and any(isinstance(e, StarExpr) for e in expr.items)
    if _is_none_type(tp) or stars or isinstance(proper, TupleType) and _has_unpack(proper.items):
        return None
    if expr is not None and isinstance(expr, (TupleExpr, ListExpr)):
        types: list[Type | None]
        if isinstance(proper, TupleType) and len(proper.items) == len(expr.items):
            types = list(proper.items)
        else:
            types = [None] * len(expr.items)
        out: list[int | Type | None] = []
        for i, (e, t) in enumerate(zip(expr.items, types)):
            value: int | Type | None = _fold_int(e)
            if value is None and t is not None and not _is_none_type(t):
                dim = _dim_value(t)
                value = dim if isinstance(dim, int) and not isinstance(dim, bool) else None
            if value is None:
                value = _builder_fold_dim_expr(ctx, e, i)
            out.append(value)
        return out
    if isinstance(proper, TupleType):
        out2: list[int | Type | None] = []
        for item in proper.items:
            if _is_none_type(item):
                return None
            dim = _dim_value(item)
            out2.append(dim if isinstance(dim, int) and not isinstance(dim, bool) else None)
        return out2
    value = _int_value(tp)
    if value is None and expr is not None:
        value = _fold_int(expr)
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    # A list, an array or a `tuple[int, ...]` has any number of counts.
    if not all(map(_is_single_index, proper.items if isinstance(proper, UnionType) else [tp])):
        return None
    return [_builder_fold_dim_expr(ctx, expr, 0) if expr is not None else None]


def _count_for_rule(count: int | Type | None, held: dict[object, int | Type]) -> Dim:
    """A tile repetition, repeat count or pad width as shaperules reads it.

    A literal is itself, a negative one included, a size its form (see
    `_rule_size`), and an unknown `ANY`.
    """
    if count is None:
        return _sr.ANY
    if isinstance(count, int):
        return count
    size = _rule_size(count, held)
    return _sr.ANY if isinstance(size, Run) else size


def _refused_as(answer: object, kind: str) -> bool:
    """Whether a rule refused, or likely refuses, with a refusal of this kind.

    A negative count on an axis of a named size is refused unless the
    size is 0, which it likely is not: reported (`np.tile(n, -1)`).
    """
    if isinstance(answer, Unknown):
        answer = answer.likely
    return isinstance(answer, Refused) and answer.refusal.kind == kind


def _rule_shape(
    ctx: FunctionContext | MethodContext, op: str, answer: object, held: dict[object, int | Type]
) -> list[int | Type] | None:
    """The shape a tile, repeat or pad rule answered, else None.

    A count that may be negative (`k - 1`) is likely not: the rule's
    likely reading stands, as the plugin read it before the rule took
    sizes (shaperules#95).
    """
    if isinstance(answer, Unknown):
        answer = answer.likely
    if not isinstance(answer, Known):
        return None
    return [_rule_back(ctx, op, i, size, held) for i, size in enumerate(answer.value)]


def tile_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    found = _hook_pair(ctx, "A", "reps", 1)
    if found == "incomplete" or found is None:
        return ctx.default_return_type
    assert not isinstance(found, str)
    reps = _tile_reps(ctx, found)
    if reps is None:
        return ctx.default_return_type
    # The rule is shaperules' `tile`: a negative repetition is refused
    # unless the axis it multiplies is empty.
    held: dict[object, int | Type] = {}
    answer = _sr.tile(tuple(_rule_size(d, held) for d in dims), [_count_for_rule(r, held) for r in reps])
    if _refused_as(answer, "negative-size"):
        shown = "[" + ", ".join(str(r) if isinstance(r, int) else "?" for r in reps) + "]"
        ctx.api.fail(f"tile reps must be non-negative, got {shown}", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    out = _rule_shape(ctx, "tile", answer, held)
    return ctx.default_return_type if out is None else _ndarray_type(ctx, out, dtype)


def _repeat_count(pair: tuple[Type, Expression | None] | None) -> int | str | None:
    """Scalar repeats, 'bail' for array-form/unprovable, None when absent."""
    if pair is None:
        return None
    tp, expr = pair
    if _is_none_type(tp):
        return None
    value = _int_value(tp)
    if value is None and expr is not None:
        value = _fold_int(expr)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return "bail"


def _repeat_display(
    pair: tuple[Type, Expression | None] | None,
) -> list[int | None] | None:
    """Entries of a list/tuple repeats display (None = unknown), else None."""
    if pair is None or not isinstance(pair[1], (TupleExpr, ListExpr)):
        return None
    if any(isinstance(e, StarExpr) for e in pair[1].items):
        return None
    return [_fold_int(e) for e in pair[1].items]


def _repeat_display_size(
    ctx: FunctionContext | MethodContext,
    dims: list[int | Type],
    axis: int | None,
    entries: list[int | None],
) -> int | str | None:
    """New size for a multi-entry repeats display; 'bail', or None on error.

    numpy broadcasts the counts against the repeated axis (or the
    flattened array for axis=None), so a display of more than one entry
    needs exactly one per element. Known non-negative counts add up to
    the new size.
    """
    target: int | Type
    if axis is None:
        total = 1
        for d in dims:
            if not isinstance(d, int):
                return "bail"
            total *= d
        target, where = total, f"the flattened size {total}"
    else:
        norm = _normalize_axis(axis, len(dims))
        if norm is None:
            # The hook's axis range check reports this.
            return "bail"
        target, where = dims[norm], f"axis {axis} of size {dims[norm]}"
    if not isinstance(target, int):
        return "bail"
    if len(entries) != target:
        ctx.api.fail(
            f"repeat repeats has {len(entries)} entries for {where} "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return None
    counts = [e for e in entries if e is not None and e >= 0]
    return sum(counts) if len(counts) == len(entries) else "bail"


def _repeat_size_count(
    ctx: FunctionContext | MethodContext, repeats: tuple[Type, Expression | None] | None, index: int
) -> int | Type | None | str:
    """A count that is not a literal: a size, None for an unknown, "array" for counts per element.

    An array of counts gives the sum of its values, which no shape can
    say. A scalar count that is a size (`k: K`, `x.shape[1]`) multiplies
    the sizes it repeats, as tile's reps do.
    """
    try:
        parts = _ndarray_parts(repeats[0]) if repeats is not None else None
        if parts is not None and parts[0]:
            return "array"
        if parts is None and repeats is not None and repeats[1] is not None:
            count = _builder_fold_dim_expr(ctx, repeats[1], index)
            if count is not None and not isinstance(count, int) and not _is_plain_int(count):
                return count
    except Exception:
        _swallowed(ctx, "_repeat_size_count")
    return None


def _repeat_solve(
    ctx: FunctionContext | MethodContext,
    dims: list[int | Type],
    dtype: Type,
    repeats: tuple[Type, Expression | None],
    axis: int | None,
) -> Type:
    """np.repeat and ndarray.repeat of an array of known shape (issues #58, #62).

    The rule is shaperules' `repeat`: a negative count is refused unless
    the axis it repeats is empty, and a count that is a size multiplies
    the sizes it repeats. A display of several counts needs one per
    element and adds up to the new size.
    """
    from numty_plugin import _fresh_unknown
    count = _repeat_count(repeats)
    if count is None:
        return ctx.default_return_type
    held: dict[object, int | Type] = {}
    shape = tuple(_rule_size(d, held) for d in dims)
    if isinstance(count, int) and count < 0 and _refused_as(_sr.repeat(shape, count, axis), "negative-size"):
        ctx.api.fail(f"repeat repeats must be non-negative, got {count}", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    # A multi-entry display fixes the new size outright (or proves the
    # call raises); a single entry broadcasts and stays unknown below.
    size: int | str = "bail"
    entries = _repeat_display(repeats)
    if entries is not None and len(entries) != 1:
        checked = _repeat_display_size(ctx, dims, axis, entries)
        if checked is None:
            return ctx.default_return_type
        size = checked
    target = 0
    if axis is not None:
        found = _check_axis(ctx, "repeat axis", axis, dims, zero_d=True)
        if found is None:
            return ctx.default_return_type
        target = found
    if isinstance(size, int):
        out = [size] if axis is None or not dims else [size if i == target else d for i, d in enumerate(dims)]
        return _ndarray_type(ctx, out, dtype)
    by = count if isinstance(count, int) else _repeat_size_count(ctx, repeats, target)
    if by == "array":
        # Counts per element: a plain `int`, a size that is not followed,
        # so a declared name takes it at a `return` or an annotated local
        # (`per_entry: F64[N] = np.repeat(peak, lengths)`, issue #289).
        unknown: int | Type = ctx.api.named_generic_type("builtins.int", [])
    elif by is None:
        unknown = _fresh_unknown(ctx, "repeat", target)
    else:
        assert not isinstance(by, str)
        solved = _rule_shape(ctx, "repeat", _sr.repeat(shape, _count_for_rule(by, held), axis), held)
        if solved is not None:
            return _ndarray_type(ctx, solved, dtype)
        unknown = _fresh_unknown(ctx, "repeat", target)
    out = [unknown] if axis is None or not dims else [unknown if i == target else d for i, d in enumerate(dims)]
    return _ndarray_type(ctx, out, dtype)


def _repeat_to_length(
    ctx: FunctionContext | MethodContext,
    dims: list[int | Type],
    dtype: Type,
    repeats: tuple[Type, Expression | None],
    axis: int | None,
    total: tuple[Type, Expression | None],
) -> Type:
    """`jnp.repeat(x, n, total_repeat_length=k)`: `k` entries along the axis, whatever the counts add up to.

    JAX cuts the repeated values off at `k`, or repeats the last one. An
    axis of size 0 has none to repeat and stays 0. A `k` that cannot be
    read leaves the size unknown.
    """
    from numty_plugin import _fresh_unknown
    target = 0
    if axis is not None:
        found = _check_axis(ctx, "repeat axis", axis, dims, zero_d=True)
        if found is None:
            return ctx.default_return_type
        target = found
    entries = _repeat_display(repeats)
    if entries is not None and len(entries) != 1 and _repeat_display_size(ctx, dims, axis, entries) is None:
        return ctx.default_return_type
    size: int | Type | None = _builder_single_dim(total)
    if size is None and total[1] is not None:
        size = _builder_fold_dim_expr(ctx, total[1], target)
    if dims and 0 in (dims if axis is None else [dims[target]]):
        size = 0
    if isinstance(size, int) and size < 0:
        return ctx.default_return_type
    if size is None or _is_plain_int(size):
        size = _fresh_unknown(ctx, "repeat", target)
    out = [size] if axis is None or not dims else [size if i == target else d for i, d in enumerate(dims)]
    return _ndarray_type(ctx, out, dtype)


def _repeated(
    ctx: FunctionContext | MethodContext,
    dims: list[int | Type],
    dtype: Type,
    repeats: tuple[Type, Expression | None],
    axis: int | None,
) -> Type:
    """The repeat of an array, to the length JAX is told where `total_repeat_length` is given."""
    total = _formal_pair(ctx, "total_repeat_length")
    if total is not None and not _is_none_type(total[0]):
        return _repeat_to_length(ctx, dims, dtype, repeats, axis, total)
    return _repeat_solve(ctx, dims, dtype, repeats, axis)


def repeat_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    found_repeats = _hook_pair(ctx, "a", "repeats", 1)
    found_axis = _hook_pair(ctx, "a", "axis", 2)
    if found_repeats == "incomplete" or found_axis == "incomplete":
        return ctx.default_return_type
    assert not isinstance(found_repeats, str) and not isinstance(found_axis, str)
    axis: int | None = None
    if found_axis is not None:
        parsed = _parse_axis_arg(found_axis)
        if parsed is None:
            return ctx.default_return_type
        if isinstance(parsed, str):
            axis = None
        elif len(parsed) == 1:
            axis = parsed[0]
        else:
            return ctx.default_return_type
    if found_repeats is None:
        return ctx.default_return_type
    return _repeated(ctx, dims, dtype, found_repeats, axis)


def repeat_method_hook(ctx: MethodContext) -> Type:
    """ndarray.repeat twin of np.repeat (issue #58).

    Self is the array; repeats/axis come from formals or positionals.
    Only the common scalar-repeats path solves precisely (like the
    function hook); displays and dynamic counts use the same helpers,
    anything else bails to the stubs.
    """
    parts = _ndarray_parts(ctx.type)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    repeats_pair = _formal_pair(ctx, "repeats")
    axis_pair = _formal_pair(ctx, "axis")
    pairs = _all_positionals(ctx)
    if repeats_pair is None:
        # repeats is positional-only (def repeat(self, repeats, /, ...)):
        # callee_arg_names holds None there, so the formal lookup misses
        # even though the positional is visible. Fall back to it.
        repeats_pair = pairs[0] if pairs else None
    if repeats_pair is None:
        return ctx.default_return_type
    if axis_pair is None and _positionals_only(ctx):
        axis_pair = pairs[1] if len(pairs) > 1 else None
    axis: int | None = None
    if axis_pair is not None:
        parsed = _parse_axis_arg(axis_pair)
        if parsed is None:
            return ctx.default_return_type
        if isinstance(parsed, str):
            axis = None
        elif len(parsed) == 1:
            axis = parsed[0]
        else:
            return ctx.default_return_type
    return _repeated(ctx, dims, dtype, repeats_pair, axis)


def _pad_side(
    ctx: FunctionContext, expr: Expression, tp: Type | None, index: int = 0
) -> int | Type | None | str:
    """A pad width side: int, a size or formula (`k: K`, `x.shape[1] + 1`), None when unknown, 'bad' when garbage."""
    value = _fold_int(expr)
    if value is not None:
        return value
    if isinstance(expr, (OpExpr, NameExpr)) or _is_extreme_call(expr):
        try:
            folded = _builder_fold_dim_expr(ctx, expr, index)
            if isinstance(folded, (int, TypeVarType)):
                return folded
        except Exception:
            _swallowed(ctx, "_pad_side")
    if tp is None:
        lookup = getattr(ctx.api, "lookup_type_or_none", None)
        tp = lookup(expr) if lookup is not None else None
    if tp is None or _is_none_type(tp):
        return "bad"
    return _pad_side_fallback_single(tp)


def _pad_widths(
    ctx: FunctionContext, pair: tuple[Type, Expression | None] | None, ndim: int
) -> list[tuple[int | Type | None, int | Type | None]] | str | None:
    """Per-axis (before, after) pad widths (None = unknown side).

    Returns "mismatch" when the entry count fits neither one axis nor all
    of them, "unread" for one plain `int` on every side, None to bail.
    """
    if pair is None:
        return None
    tp, expr = pair
    if _is_none_type(tp):
        return None

    def entry(e: Expression, t: Type | None, index: int) -> tuple[int | Type | None, int | Type | None] | str:
        if isinstance(e, (TupleExpr, ListExpr)) and len(e.items) == 2:
            proper = get_proper_type(t) if t is not None else None
            subs: list[Type | None]
            if isinstance(proper, TupleType) and len(proper.items) == 2:
                subs = list(proper.items)
            else:
                subs = [None, None]
            before = _pad_side(ctx, e.items[0], subs[0], index * 2)
            after = _pad_side(ctx, e.items[1], subs[1], index * 2 + 1)
            if isinstance(before, str) or isinstance(after, str):
                return "bad"
            return (before, after)
        single = _pad_side(ctx, e, t, index * 2)
        if isinstance(single, str):
            return "bad"
        return (single, single)

    def collect(
        raw: list[tuple[int | Type | None, int | Type | None] | str],
    ) -> list[tuple[int | Type | None, int | Type | None]] | str | None:
        good: list[tuple[int | Type | None, int | Type | None]] = []
        for item in raw:
            if item == "bad":
                return None
            assert not isinstance(item, str)
            good.append(item)
        if len(good) == 1:
            return good * ndim
        if len(good) != ndim:
            return "mismatch"
        return good

    if expr is not None and isinstance(expr, (TupleExpr, ListExpr)):
        proper = get_proper_type(tp)
        types: list[Type | None]
        if isinstance(proper, TupleType) and len(proper.items) == len(expr.items):
            types = list(proper.items)
        else:
            types = [None] * len(expr.items)
        if len(expr.items) == 2 and not any(
            isinstance(e, (TupleExpr, ListExpr)) for e in expr.items
        ):
            # The pair's own type reads an `int` side (issue 351).
            return collect([entry(expr, tp, 0)])
        return collect([entry(e, t, i) for i, (e, t) in enumerate(zip(expr.items, types))])
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        nested = [
            isinstance(get_proper_type(item), TupleType) for item in proper.items
        ]
        if len(proper.items) == 2 and not any(nested):
            return collect([_pad_side_fallback(proper)])
        return collect([_pad_side_fallback(item) for item in proper.items])
    value = _int_value(tp)
    if value is None and expr is not None:
        value = _fold_int(expr)
    if isinstance(value, int) and not isinstance(value, bool):
        return [(value, value)] * ndim
    if expr is not None and (isinstance(expr, (OpExpr, NameExpr)) or _is_extreme_call(expr)):
        try:
            folded = _builder_fold_dim_expr(ctx, expr, 0)
            if isinstance(folded, (int, TypeVarType)):
                return [(folded, folded)] * ndim
        except Exception:
            _swallowed(ctx, "_pad_widths")
    side = _pad_side_fallback_single(tp)
    if side is None:
        return "unread"
    return None if isinstance(side, str) else [(side, side)] * ndim


def _pad_side_fallback(tp: Type) -> tuple[int | Type | None, int | Type | None] | str:
    """A pad width entry from its type only."""
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType) and len(proper.items) == 2:
        before = _pad_side_fallback_single(proper.items[0])
        after = _pad_side_fallback_single(proper.items[1])
        if isinstance(before, str) or isinstance(after, str):
            return "bad"
        return (before, after)
    single = _pad_side_fallback_single(tp)
    if isinstance(single, str):
        return "bad"
    return (single, single)


def _pad_side_fallback_single(tp: Type) -> int | Type | None | str:
    """A side from its type: an int, a size TypeVar, None for a plain `int`, else 'bad'."""
    if _is_none_type(tp):
        return "bad"
    dim = _dim_value(tp)
    if dim is not None:
        return dim
    proper = get_proper_type(tp)
    if (
        isinstance(proper, Instance) and proper.type.fullname == "builtins.int"
    ) or isinstance(proper, TypeVarType):
        return None
    return "bad"


def pad_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0]) or _unknown_axis_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    found = _hook_pair(ctx, "array", "pad_width", 1)
    if found == "incomplete" or found is None:
        return ctx.default_return_type
    assert not isinstance(found, str)
    widths = _pad_widths(ctx, found, len(dims))
    if widths is None:
        return ctx.default_return_type
    if widths == "unread":
        unread = AnyType(TypeOfAny.explicit)
        return _ndarray_type(ctx, [d if _opaque_dim(d) else unread for d in dims], dtype)
    if widths == "mismatch":
        ctx.api.fail(
            f"pad pad_width entries do not match {len(dims)} dimensions "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    assert isinstance(widths, list)
    if not widths:
        # 0-d array: no axes to pad; shaperules' gate refuses an empty tuple `()`.
        return _ndarray_type(ctx, [], dtype)
    # The rule is shaperules' `pad`: each axis grows by its two widths, a
    # width that is a size included, and a negative width is refused.
    held: dict[object, int | Type] = {}
    answer = _sr.pad(
        tuple(_rule_size(d, held) for d in dims),
        tuple((_count_for_rule(before, held), _count_for_rule(after, held)) for before, after in widths),
    )
    negative = next((pair for pair in widths if any(isinstance(w, int) and w < 0 for w in pair)), None)
    if negative is not None and _refused_as(answer, "pad-width"):
        ctx.api.fail(
            f"pad pad_width entries must be non-negative, got ({negative[0]}, {negative[1]})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    if isinstance(answer, Refused):
        return ctx.default_return_type
    solved = _rule_shape(ctx, "pad", answer, held)
    if solved is None:
        return ctx.default_return_type
    # A dynamic size padded stays dynamic, an unknown one unknown; the
    # literal sizes beside it are padded in place (issue #187).
    return _ndarray_type(ctx, [d if _opaque_dim(d) else size for d, size in zip(dims, solved)], dtype)


def _split_point_size(ctx: FunctionContext) -> Type:
    """The split axis of each piece of a split at indices: `int` (issue 421).

    Split points (a list or tuple of literals, or a 1-D index array)
    give pieces of different sizes, so one unknown shared by every piece
    would take `a + b` of two pieces as equal sizes.
    """
    return ctx.api.named_generic_type("builtins.int", [])


def split_function_hook(ctx: FunctionContext, op: str = "split") -> Type:
    """np.split, and vsplit/hsplit/dsplit: split along axis 0, 1 (0 for 1-D) and 2, from rank 2, 1 and 3."""
    pairs = _all_positionals(ctx)
    from numty_plugin import _fresh_unknown
    if not pairs:
        return ctx.default_return_type
    # JAX splits a vector with `vsplit`, where numpy and torch want two axes.
    need = {"vsplit": 1 if LIB.jax else 2, "hsplit": 1, "dsplit": 3}.get(op, 0)
    known = _ndarray_parts(pairs[0][0]) or _known_rank_parts(pairs[0][0])
    if known is not None and not _has_unpack(known[0]) and len(known[0]) < need:
        # numpy raises ValueError ("vsplit only works on arrays of 2 or more dimensions").
        with _past_overload_trial(ctx):
            ctx.api.fail(
                f"{op} needs at least {need} dimension{'s' if need > 1 else ''}, got shape {_dims_str(list(known[0]))}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None or len(parts[0]) < need:
        return ctx.default_return_type
    dims, dtype = parts
    found_axis = None if op != "split" else _hook_pair(ctx, "ary", "axis", 2)
    found_sections = _hook_pair(ctx, "ary", "indices_or_sections", 1)
    if found_axis == "incomplete" or found_sections == "incomplete":
        return ctx.default_return_type
    assert not isinstance(found_axis, str) and not isinstance(found_sections, str)
    axis = {"vsplit": 0, "hsplit": int(len(dims) > 1), "dsplit": 2}.get(op, 0)
    if found_axis is not None:
        folded = _int_or_none(found_axis)
        if folded == "bail" or folded is None:
            return ctx.default_return_type
        assert isinstance(folded, int)
        axis = folded
    target = _check_axis(ctx, f"{op} axis", axis, dims)
    if target is None:
        return ctx.default_return_type
    out = list(dims)
    if found_sections is None:
        return ctx.default_return_type
    sections = _int_or_none(found_sections)
    if isinstance(sections, int):
        if sections < 1:
            ctx.api.fail(
                f"{op} sections must be positive, got {sections}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        dim = out[target]
        if isinstance(dim, int):
            if dim % sections != 0:
                ctx.api.fail(
                    f"{op} cannot divide axis {target} of size {dim} into "
                    f"{sections} equal sections (shape {_dims_str(dims)})",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
                return ctx.default_return_type
            out[target] = dim // sections
        else:
            out[target] = _dim_div(ctx, op, target, dim, sections, 0)
    elif sections == "bail":
        seq = _fft_seq_arg(found_sections)
        if seq == "bail" or isinstance(seq, str):
            proper = get_proper_type(found_sections[0])
            index_array = _ndarray_parts(found_sections[0]) or _known_rank_parts(found_sections[0])
            if (
                isinstance(proper, Instance)
                and proper.type.fullname == "builtins.int"
            ) or isinstance(proper, TypeVarType):
                out[target] = _fresh_unknown(ctx, op, target)
            elif index_array is not None and len(index_array[0]) == 1:
                # A 1-D array of split points, like a list of them (issue 283).
                out[target] = _split_point_size(ctx)
            else:
                return ctx.default_return_type
        else:
            out[target] = _split_point_size(ctx)
    else:
        return ctx.default_return_type
    element = _ndarray_type(ctx, out, dtype)
    return ctx.api.named_generic_type("builtins.list", [element])


def _array_split_size(ctx: FunctionContext, axis: int, size: int | Type, sections: int, part: int) -> int | Type:
    """The size of one part of an array_split: `(size + sections - 1 - part) // sections`.

    The first `size % sections` parts have one entry more than the rest:
    5 in 2 parts is 3 and 2, and N in 2 parts is `(N+1)//2` and `N//2`.
    """
    longer = _dim_add_const(ctx, "array_split", axis, size, sections - 1 - part)
    return _dim_div(ctx, "array_split", axis, longer, sections, 0)


def array_split_function_hook(ctx: FunctionContext) -> Type:
    """array_split: like split, but unequal division is allowed.

    The parts can differ in size. Unpacked into as many names as there
    are parts (`a, b = np.array_split(x, 2)`), each has its own size, and
    a concatenate of them all adds up to the whole axis again. Kept as a
    list, the parts share one item type, so the split axis is `int` as
    for a split at indices (issue 421), unless they all have one size.

    Issue #183: array_split with a literal axis out of range for a known
    rank always raises, so it must fail whatever the sizes are.
    Otherwise bail to the stubs, preserving current silence on working
    code.
    """
    from numty_plugin import _resolve_dim
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    found_axis = _hook_pair(ctx, "ary", "axis", 2)
    found_sections = _hook_pair(ctx, "ary", "indices_or_sections", 1)
    if found_axis == "incomplete" or found_sections == "incomplete":
        return ctx.default_return_type
    assert not isinstance(found_axis, str) and not isinstance(found_sections, str)
    axis = 0
    if found_axis is not None:
        folded = _int_or_none(found_axis)
        if folded == "bail" or folded is None:
            return ctx.default_return_type
        assert isinstance(folded, int)
        axis = folded
    target = _check_axis(ctx, "array_split axis", axis, dims)
    if target is None:
        return ctx.default_return_type
    out = list(dims)
    if found_sections is None:
        return ctx.default_return_type
    sections = _int_or_none(found_sections)
    if isinstance(sections, int):
        if sections < 1:
            ctx.api.fail(
                f"array_split sections must be positive, got {sections}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        if _resolve_dim(dims[target]) is None:
            out[target] = _split_point_size(ctx)
        elif _unpacked_into(ctx) == sections:
            sizes = [_array_split_size(ctx, target, dims[target], sections, i) for i in range(sections)]
            pieces: list[Type] = [
                _ndarray_type(ctx, [*dims[:target], size, *dims[target + 1:]], dtype) for size in sizes
            ]
            return TupleType(
                pieces, ctx.api.named_generic_type("builtins.tuple", [fallback_any()])
            )
        else:
            # A list has one item type: a size when the longest part and
            # the shortest are one size, else `int`.
            longest = _array_split_size(ctx, target, dims[target], sections, 0)
            shortest = _array_split_size(ctx, target, dims[target], sections, sections - 1)
            out[target] = longest if _dim_eq(longest, shortest) else _split_point_size(ctx)
    elif sections == "bail":
        seq = _fft_seq_arg(found_sections)
        if seq == "bail" or isinstance(seq, str):
            proper = get_proper_type(found_sections[0])
            index_array = _ndarray_parts(found_sections[0]) or _known_rank_parts(found_sections[0])
            if (
                isinstance(proper, Instance)
                and proper.type.fullname == "builtins.int"
            ) or isinstance(proper, TypeVarType):
                out[target] = _split_point_size(ctx)
            elif index_array is not None and len(index_array[0]) == 1:
                out[target] = _split_point_size(ctx)
            else:
                return ctx.default_return_type
        else:
            out[target] = _split_point_size(ctx)
    else:
        return ctx.default_return_type
    element = _ndarray_type(ctx, out, dtype)
    return ctx.api.named_generic_type("builtins.list", [element])


def _select_index_elem(
    ctx: FunctionContext | MethodContext, op: str, index: int, count: Type | None = None
) -> Type | None:
    """A 1-d int64 ?U index array (of `count` entries when given), else None to bail."""
    from numty_plugin import _fresh_unknown
    dtype = _construct_dtype(ctx, "numpy.int64")
    if dtype is None:
        return None
    return _ndarray_type(ctx, [count if count is not None else _fresh_unknown(ctx, op, index)], dtype)


def _record_flat_positions(
    ctx: FunctionContext | MethodContext, result_elem: Type, axis_size: int | Type
) -> None:
    """Record positions-on for one 1-d integer result (issue #285).

    flatnonzero/nonzero members hold positions on one input axis; the
    result's own ?U dim keys the record, so unrelated arrays never match.
    """
    if not isinstance(axis_size, (int, TypeVarType)):
        return
    parts = _ndarray_parts(result_elem)
    if parts is None:
        return
    dims, _ = parts
    if len(dims) != 1:
        return
    _record_index_on(ctx, dims, axis_size)


def _record_searchsorted(
    ctx: FunctionContext | MethodContext,
    sorted_parts: tuple[list[int | Type], Type] | None,
    values_dims: Sequence[int | Type],
) -> None:
    """Record positions-on for a searchsorted result (issue #287).

    np.searchsorted(a, v) holds positions on len(a) + 1, so indexing an
    axis of size len(a) with them is provably wrong; an axis spelled
    len(a)+1 stays clean.
    """
    if sorted_parts is None or _has_unpack(sorted_parts[0]):
        return
    sorted_dims = sorted_parts[0]
    if len(sorted_dims) != 1 or len(values_dims) != 1:
        return
    if not all(isinstance(d, (int, TypeVarType)) for d in values_dims):
        return
    size = sorted_dims[0]
    if isinstance(size, int):
        if size < 0:
            return
        recorded: int | Type = size + 1
    elif isinstance(size, TypeVarType):
        from numty_plugin import _materialize_dim, _resolve_dim
        try:
            form = _resolve_dim(size)
        except Exception:
            _swallowed(ctx, "_record_searchsorted")
            return
        if form is None or _form_has_unknown(form):
            return
        try:
            recorded = _materialize_dim(ctx, "searchsorted", 0, _sf.add(form, _sf.const(1)))
        except Exception:
            _swallowed(ctx, "_record_searchsorted")
            return
        if not isinstance(recorded, (int, TypeVarType)):
            return
    else:
        return
    _record_index_on(ctx, values_dims, recorded)


def _nonzero_like(ctx: FunctionContext | MethodContext, op: str, arg: Type) -> Type:
    """Tuple of 1-d int ?U arrays, one per dim; 0-d fails loudly.

    Only the rank is read, so an `int` or `Any` axis is fine (issue 362):
    a call result `Bool[int]` is checked under each overload with its
    own context, and the stubs' answers differ by rank, which mypy
    erased to `Any`. There the arrays share one unknown, which numpy
    guarantees (`np.stack(np.nonzero(m))` is `(2, ?U)`), and no
    positions are recorded: no axis has a size to hold them on.
    """
    parts = _ndarray_parts(arg)
    shared: Type | None = None
    if parts is None:
        parts = _known_rank_parts(arg)
        if parts is None:
            return ctx.default_return_type
        from numty_plugin import _fresh_unknown
        shared = _fresh_unknown(ctx, op, 0)
    dims, _ = parts
    if not dims:
        ctx.api.fail(
            f"{op} on 0d arrays is not allowed (use atleast_1d first)",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    elems: list[Type] = []
    for i in range(len(dims)):
        elem = _select_index_elem(ctx, op, i, shared)
        if elem is None:
            return ctx.default_return_type
        if shared is None:
            _record_flat_positions(ctx, elem, dims[i])
        elems.append(elem)
    return _linalg_tuple(ctx, elems)


def nonzero_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    return _nonzero_like(ctx, "nonzero", pairs[0][0])


def nonzero_method_hook(ctx: MethodContext) -> Type:
    return _nonzero_like(ctx, "nonzero", ctx.type)


def count_nonzero_function_hook(ctx: FunctionContext) -> Type:
    """count_nonzero with a literal axis in range for a known rank (issues #183, #330).

    Axis 0/-1 on a 0-d array is allowed, as in reductions. Without an
    axis, the count stays with the stubs.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, _ = parts
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    if not isinstance(axis, list):  # unreadable, absent or None
        return ctx.default_return_type
    for ax in axis:
        if _check_axis(ctx, "count_nonzero axis", ax, dims, zero_d=True) is None:
            return ctx.default_return_type
    return _count_nonzero_axis(ctx, dims, axis)


def _count_nonzero_axis(ctx: FunctionContext, dims: list[int | Type], axis: list[int]) -> Type:
    """count_nonzero(a, axis=...): the reduced shape in intp (issue #330).

    Like a.sum(axis=...): the named axes go, or stay as 1 with
    keepdims=True. Repeated axes raise. A full reduction (numpy answers
    an intp scalar) and a 0-d input stay with the stubs.
    """
    if not dims or not _check_unique_axes(ctx, dims, axis, "count_nonzero"):
        return ctx.default_return_type
    keep_pair = _formal_pair(ctx, "keepdims")
    keepdims = False if keep_pair is None else _fold_flag(keep_pair)
    if keepdims is None:
        return ctx.default_return_type
    drop = {_normalize_axis(ax, len(dims)) for ax in axis}
    out = [1 if i in drop else d for i, d in enumerate(dims)] if keepdims else [
        d for i, d in enumerate(dims) if i not in drop
    ]
    dtype = _construct_dtype(ctx, "numpy.int64")
    if not out or dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, out, dtype)


def bincount_function_hook(ctx: FunctionContext) -> Type:
    """`np.bincount(x, weights=w)`: one weight per entry of `x` (issue 317).

    numpy raises "The weights and list don't have the same length", with
    no broadcasting. Provably different sizes are an error; two
    different names, or a selection count against a name, are reported
    under the numty-names code. An `x` or `weights` of a known rank
    other than 1 and a negative literal `minlength` are errors, as numpy
    raises for them. The result keeps the stubs' type. The reports go
    past mypy's trial of the two overloads (`_past_overload_trial`).
    """
    with _past_overload_trial(ctx):
        _bincount_reports(ctx)
    return ctx.default_return_type


def _bincount_reports(ctx: FunctionContext) -> None:
    try:
        pairs = _all_positionals(ctx)
        found = _formal_pair(ctx, "weights")
        if not pairs:
            return
        weights = found is not None and not _is_none_type(found[0])
        for name, tp in [("x", pairs[0][0])] + ([("weights", found[0])] if found is not None and weights else []):
            dims = _ndarray_parts(tp)
            if dims is not None and len(dims[0]) != 1 and not _has_unpack(dims[0]):
                ctx.api.fail(
                    f"bincount {name} must be 1-dimensional, got shape {_dims_str(dims[0])}",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
                return
        length = _formal_pair(ctx, "minlength")
        least = _int_value(length[0]) if length is not None else None
        if least is not None and least < 0:
            ctx.api.fail(f"bincount minlength must be non-negative, got {least}", ctx.context, code=NUMTY_SHAPE)
        if found is None or not weights:
            return
        xs, ws = _ndarray_parts(pairs[0][0]), _ndarray_parts(found[0])
        if xs is None or ws is None or len(xs[0]) != 1 or len(ws[0]) != 1:
            return
        a, b = xs[0][0], ws[0][0]
        differ = (a != b) if isinstance(a, int) and isinstance(b, int) else _dims_provably_ne(a, b)
        if differ:
            ctx.api.fail(
                f"bincount weights must have the length of x: {_dims_str([b])} vs {_dims_str([a])}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
        elif not _dim_eq(a, b):
            _report_names(ctx, a, b, "bincount x and weights")
            _report_mask_names(ctx, a, b, "bincount x and weights")
    except Exception:
        _swallowed(ctx, "bincount_function_hook")


def flatnonzero_function_hook(ctx: FunctionContext, count: Type | None = None) -> Type:
    """`count`: the size to give the result (the count of a mask variable, see `_indexing`)."""
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, _ = parts
    elem = _select_index_elem(ctx, "flatnonzero", 0, count)
    if elem is None:
        return ctx.default_return_type
    if len(dims) == 1:
        _record_flat_positions(ctx, elem, dims[0])
    return elem


def argwhere_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    from numty_plugin import _fresh_unknown
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, _ = parts
    dtype = _construct_dtype(ctx, "numpy.int64")
    if dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, [_fresh_unknown(ctx, "argwhere", 0), len(dims)], dtype)


def unique_function_hook(ctx: FunctionContext) -> Type:
    """np.unique: (?U,) values of the flattened input, or ?U along axis.

    With return_index/return_inverse/return_counts (literal flags) the
    result is the tuple numpy returns, in that order (issue #330). The
    index and counts arrays have one int64 entry per unique value, so
    they share the values' ?U; the inverse maps every input element
    back, so it has the input's shape (its axis length with axis=).
    """
    pairs = _all_positionals(ctx)
    from numty_plugin import _fresh_unknown
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    if not _picture_complete(ctx, "ar"):
        return ctx.default_return_type
    extras: list[str] = []
    for name, index in (
        ("return_index", 1),
        ("return_inverse", 2),
        ("return_counts", 3),
    ):
        found = _hook_pair(ctx, "ar", name, index)
        if found == "incomplete":
            return ctx.default_return_type
        assert not isinstance(found, str)
        if found is None:
            continue
        flag = _fold_flag(found)
        if flag is None:
            return ctx.default_return_type
        if flag:
            extras.append(name)
    found_axis = _hook_pair(ctx, "ar", "axis", 4)
    if found_axis == "incomplete":
        return ctx.default_return_type
    assert not isinstance(found_axis, str)
    folded = _int_or_none(found_axis)
    if folded == "bail":
        return ctx.default_return_type
    if folded is None:
        count = _fresh_unknown(ctx, "unique", 0)
        values = _ndarray_type(ctx, [count], dtype)
        return _unique_tuple(ctx, values, count, dims, extras)
    assert isinstance(folded, int)
    target = _check_axis(ctx, "unique axis", folded, dims)
    if target is None:
        return ctx.default_return_type
    out = list(dims)
    count = _fresh_unknown(ctx, "unique", target)
    out[target] = count
    values = _ndarray_type(ctx, out, dtype)
    return _unique_tuple(ctx, values, count, [dims[target]], extras)


def _unique_tuple(
    ctx: FunctionContext, values: Type, count: Type, inverse: list[int | Type], extras: list[str]
) -> Type:
    """The values alone, or numpy's tuple with the requested int64 extras."""
    if not extras:
        return values
    intp = _construct_dtype(ctx, "numpy.int64")
    if intp is None:
        return ctx.default_return_type
    items = [values]
    for name in extras:
        items.append(_ndarray_type(ctx, inverse if name == "return_inverse" else [count], intp))
    return _linalg_tuple(ctx, items)


def isin_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, _ = parts
    dtype = _construct_dtype(ctx, "numpy.bool")
    if dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, list(dims), dtype)


def _search_values_dims(
    tp: Type | None, expr: Expression | None
) -> list[int | Type] | None:
    """Shape of searchsorted values: [] scalar, dims otherwise, None to bail.

    A display is read item by item, each from its expression and its type
    (the display's item type): an item that is an array adds its axes, as
    numpy builds one array from `[r, r]`.
    """
    if expr is not None and isinstance(expr, (TupleExpr, ListExpr)):
        if not expr.items:
            return [0]
        subs: list[list[int | Type]] = []
        for item, item_tp in zip(expr.items, _display_item_types(tp, len(expr.items))):
            if isinstance(item, StarExpr):
                return None
            sub = _search_values_dims(item_tp, item)
            if sub is None:
                return None
            subs.append(sub)
        if any(sub != subs[0] for sub in subs[1:]):
            return None
        return [len(expr.items), *subs[0]]
    if tp is None:
        return None
    # The result has the shape of the values as it stands, so a size
    # that is `int` or `Any` is kept too (issue 270).
    parts = _ndarray_parts(tp) or _known_rank_parts(tp)
    if parts is not None:
        return list(parts[0])
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance):
        return None
    if proper.type.fullname in (
        "builtins.int",
        "builtins.float",
        "builtins.complex",
        "builtins.bool",
    ):
        return []
    if proper.type.fullname in _DTYPE_INFO:
        return []
    return None


def _display_item_types(tp: Type | None, count: int) -> list[Type | None]:
    """The type of each of a display's `count` items: a tuple's own, a list's item type, else None."""
    proper = None if tp is None else get_proper_type(tp)
    if isinstance(proper, TupleType) and len(proper.items) == count:
        return list(proper.items)
    if isinstance(proper, Instance) and len(proper.args) == 1:
        return [proper.args[0]] * count
    return [None] * count


def searchsorted_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) < 2:
        return ctx.default_return_type
    return _searchsorted_types(ctx, pairs[0][0], pairs[1])


def searchsorted_method_hook(ctx: MethodContext) -> Type:
    """`a.searchsorted(v)`: the same answer as `np.searchsorted(a, v)`."""
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    return _searchsorted_types(ctx, ctx.type, pairs[0])


def _searchsorted_types(
    ctx: FunctionContext | MethodContext, sorted_tp: Type, values: tuple[Type, Expression | None]
) -> Type:
    # numpy only searches a 1-D array ("object too deep for desired
    # array" otherwise): a known other rank is an error, not a shape.
    sorted_parts = _ndarray_parts(sorted_tp)
    if sorted_parts is not None and not _has_unpack(sorted_parts[0]):
        if len(sorted_parts[0]) != 1:
            ctx.api.fail(
                "searchsorted needs a 1-D sorted array, got "
                f"{len(sorted_parts[0])} dimensions (shape {_dims_str(sorted_parts[0])})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
    values_dims = _search_values_dims(values[0], values[1])
    if values_dims is None:
        return ctx.default_return_type
    dtype = _construct_dtype(ctx, "numpy.int64")
    if dtype is None:
        return ctx.default_return_type
    _record_searchsorted(ctx, sorted_parts, values_dims)
    # A scalar or 0-d `v` gives one position, a numpy scalar as numpy has it.
    return _maybe_scalar(ctx, list(values_dims), dtype)


def sliding_window_view_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    ndim = len(dims)
    found_w = _hook_pair(ctx, "x", "window_shape", 1)
    found_ax = _hook_pair(ctx, "x", "axis", 2)
    if found_w == "incomplete" or found_ax == "incomplete":
        return ctx.default_return_type
    assert not isinstance(found_w, str) and not isinstance(found_ax, str)
    if found_w is None:
        return ctx.default_return_type
    window = _int_or_none(found_w)
    widths: list[int | Type] | None = None
    if isinstance(window, int):
        widths = [window]
        scalar_window = True
    elif window == "bail" and _is_single_index(found_w[0]):
        # A size window (`w.shape[0]`, `n + 1`) is that size on the
        # window axis, an `int` one `int` (issue 351).
        size = _fold_dim_expr(ctx, found_w[1], 0) if found_w[1] is not None else None
        if size is None:
            size = _dim_value(found_w[0])
        widths = [ctx.api.named_generic_type("builtins.int", []) if size is None else size]
        scalar_window = True
    elif window == "bail":
        seq = _fft_seq_arg(found_w)
        if not isinstance(seq, list):
            return ctx.default_return_type
        items: list[int | Type] = []
        for entry in seq:
            if not isinstance(entry, int):
                return ctx.default_return_type
            items.append(entry)
        widths = items
        scalar_window = False
    else:
        return ctx.default_return_type
    axes: list[int] | None = None
    if found_ax is not None and not _is_none_type(found_ax[0]):
        axis_val = _int_or_none(found_ax)
        if isinstance(axis_val, int):
            axes = [axis_val]
        elif axis_val == "bail":
            seq = _fft_seq_arg(found_ax)
            if not isinstance(seq, list):
                return ctx.default_return_type
            axis_items: list[int] = []
            for entry in seq:
                if not isinstance(entry, int):
                    return ctx.default_return_type
                axis_items.append(entry)
            axes = axis_items
        else:
            axes = None
    if axes is None:
        # A scalar window reads as one entry, which only fits 1-d input;
        # anything else must spell every dimension.
        if len(widths) != ndim:
            ctx.api.fail(
                "sliding_window_view with axis=None must provide window_shape "
                f"for all {ndim} dimensions (shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        eff = list(range(ndim))
    else:
        eff = []
        for ax in axes:
            target = _check_axis(ctx, "sliding_window_view axis", ax, dims, ndim)
            if target is None:
                return ctx.default_return_type
            eff.append(target)
        if len(set(eff)) != len(eff):
            return ctx.default_return_type
        if scalar_window:
            widths = widths * len(eff)
        elif len(widths) != len(eff):
            ctx.api.fail(
                "sliding_window_view must provide matching length window_shape "
                f"and axis (got {len(widths)} window entries for {len(eff)} axes)",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return ctx.default_return_type
    out = list(dims)
    for ax, wval in zip(eff, widths):
        if not isinstance(wval, int):
            # The shortened axis is `int`: code pads the input to a size
            # of its own name first (`n_padded`, which is `n + w - 1`), and
            # `n_padded - w + 1` would not be `n` (scipy's convolve1d).
            out[ax] = ctx.api.named_generic_type("builtins.int", [])
            continue
        if wval < 0:
            ctx.api.fail(
                "sliding_window_view `window_shape` cannot contain "
                f"negative values (got {wval})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        d = out[ax]
        if isinstance(d, int) and wval > d:
            ctx.api.fail(
                "sliding_window_view window shape cannot be larger than "
                f"input array shape (window {wval} over dim {d} of shape "
                f"{_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        out[ax] = _dim_add_const(ctx, "sliding_window_view", ax, d, 1 - wval)
    out.extend(widths)
    return _ndarray_type(ctx, out, dtype)


def _atleast_lift(ctx: FunctionContext, tp: Type, rank: int) -> Type:
    """One array lifted to at least `rank` dimensions, as `np.atleast_<rank>d` does.

    A Python or NumPy scalar is `rank` ones (issue 581): `atleast_2d(c)`
    of `c: float` is `(1, 1)`, in the numpy scalar's dtype, else in the
    stubs' (a value typed `float` may hold an int, issue 360).
    """
    parts = _ndarray_parts(tp)
    if parts is None:
        spec = _scalar_spec(tp)
        if spec is None:
            return ctx.default_return_type
        dtype = _construct_dtype(ctx, spec[1]) if spec[0] == "strong" else None
        return _ndarray_type(ctx, [1] * rank, dtype if dtype is not None else _default_dtype(ctx))
    dims, dtype = parts
    if len(dims) >= rank:
        return _ndarray_type(ctx, list(dims), dtype)
    out: list[int | Type]
    if rank == 1:
        out = [1]
    elif rank == 2:
        out = [1, 1] if not dims else [1, *dims]
    elif not dims:
        out = [1, 1, 1]
    elif len(dims) == 1:
        out = [1, dims[0], 1]
    else:
        # rank == 3 with 2-D input: numpy appends the new axis.
        out = [*dims, 1]
    return _ndarray_type(ctx, out, dtype)


def _is_array_member(member: Type) -> bool:
    """Whether a union member is an array (not a number)."""
    proper = get_proper_type(member)
    return isinstance(proper, Instance) and _is_array_class(proper.type.fullname)


def atleast_function_hook(ctx: FunctionContext, rank: int) -> Type:
    """np.atleast_1d/2d/3d of one array operand.

    A union with a scalar member is lifted per member (issue 581):
    `atleast_2d` of `F64[3] | float` is `(1, 3) | (1, 1)`. As the value
    of a name bound elsewhere too (a parameter lifted in place, `z =
    np.atleast_2d(z)`) or of an attribute set again, it keeps the stubs'
    answer: the declared union refuses the lifted members, and mypy
    types a local from its first binding.

    A union of arrays keeps the stubs' answer (issue 354), also with a
    scalar member next to two or more array members. A test on
    `.ndim` narrows a union now, but code that lifts one (`num =
    np.atleast_2d(b)` with `b: F64[N] | F64[R, N]`) relies on tests
    numty does not read: the lifted union assigned before the test, an
    ordering test (`if z.ndim > 1:`), or `(n, 1)` against a declared
    `(n, n_inputs)` that holds because `n_inputs` is 1 for 1-D input
    (scipy.signal's lti_conversion and ltisys in the bench).
    """
    pairs = _all_positionals(ctx)
    if len(pairs) != 1:
        # Multi-arg form returns a tuple the stubs own.
        return ctx.default_return_type
    tp = pairs[0][0]
    if _union_members(tp) is not None:
        return ctx.default_return_type
    members = _scalar_union_members(tp)
    if members is not None:
        if _value_of_rebound_name(ctx, ctx.context) or _value_of_rebound_target(ctx, ctx.context):
            return ctx.default_return_type
        if sum(1 for member in members if _is_array_member(member)) > 1:
            # Two array members with a scalar (`F64[N, K] | F64[N] |
            # float`, scipy's ltisys) are issue 354's union of arrays.
            return ctx.default_return_type
        dist = _distribute_solve([tp], lambda member: _atleast_lift(ctx, member, rank))
        if dist is not None:
            return dist
    return _atleast_lift(ctx, tp, rank)


def _fft_seq_entry(expr: Expression, tp: Type | None) -> int | None | str:
    """An s/axes entry: int, None for keep, 'bad' when unprovable."""
    value = _fold_int(expr)
    if value is not None:
        return value
    if tp is not None and _is_none_type(tp):
        return None
    if isinstance(expr, NameExpr) and expr.name == "None":
        return None
    return "bad"


def _fft_seq_arg(
    pair: tuple[Type, Expression | None] | None,
) -> list[int | None] | None | str:
    """An s/axes argument: None absent, parsed list, 'scalar', or 'bail'."""
    if pair is None:
        return None
    tp, expr = pair
    if _is_none_type(tp):
        return None
    if expr is not None and isinstance(expr, (TupleExpr, ListExpr)):
        proper = get_proper_type(tp)
        types: list[Type | None]
        if isinstance(proper, TupleType) and len(proper.items) == len(expr.items):
            types = list(proper.items)
        else:
            types = [None] * len(expr.items)
        out: list[int | None] = []
        for e, t in zip(expr.items, types):
            entry = _fft_seq_entry(e, t)
            if isinstance(entry, str):
                return "bail"
            out.append(entry)
        return out
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        out2: list[int | None] = []
        for item in proper.items:
            if _is_none_type(item):
                out2.append(None)
                continue
            value = _dim_value(item)
            if not isinstance(value, int) or isinstance(value, bool):
                return "bail"
            out2.append(value)
        return out2
    if _int_value(tp) is not None:
        return "scalar"
    return "bail"


def _is_single_index(tp: Type) -> bool:
    """An integer scalar (`int`, a numpy integer, an int-bound size), not a bool."""
    key = _scalar_spec(tp)
    if key is not None:
        return key == ("weak", "builtins.int") or (
            key[0] == "strong" and _DTYPE_INFO.get(key[1], ("", 0))[0] in ("i", "u")
        )
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType):
        return isinstance(proper.value, int) and not isinstance(proper.value, bool)
    return isinstance(proper, TypeVarType) and _dim_value(proper) is not None
