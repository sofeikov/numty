"""_ops.py — misc shape ops (flip/trace/diag/tile/repeat/pad/split/nonzero).
(Phase 5, #199). Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS). A function-local facade import is used only
for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from collections.abc import Sequence
from mypy.nodes import Expression, ListExpr, StarExpr, TupleExpr
from mypy.plugin import FunctionContext, MethodContext
from mypy.types import AnyType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarType, get_proper_type

from ._errors import NUMTY_AXIS, NUMTY_SHAPE, _swallowed
from ._dtypes import _DTYPE_INFO, _WEAK_DEFAULT
from ._forms import _LinForm, _form_has_unknown, _lin_add
from ._heads import _record_index_on

from ._types import (
    _builder_fold_dim_expr,
    _dims_provably_ne, _report_mask_names, _report_names,
    _int_value, _dim_value, _dim_eq, _dim_add_const, _dim_add2, _dim_mul_const, _dim_div, _mul_dims,
    _fold_int, _ndarray_parts, _parts_or_unpack, _has_unpack, _ndarray_type, _shape_from_arg,
    _distribute_solve, _in_loop_body, _fold_dim_expr,
)
from ._reshape import (
    _check_axis, _all_positionals, _dims_str, _dtype_kind_size, _fold_flag, _formal_pair, _is_none_type,
    _normalize_axis, _parse_axis_arg,
)
from ._linalg import (
    _linalg_tuple, _maybe_scalar,
)
from ._reductions import _reduction_out_dtype
from ._matmul import (
    _matmul_promoted,
)
from ._reshape import (
    _construct_dtype, _is_plain_int, _known_rank_parts, _mixed_parts,
)
from ._reshape import (
    _bound_args, _check_unique_axes, _int_or_none, _picture_complete, _positionals_only, _promote_all,
)
from ._builders import _scalar_spec
from ._linalg import (
    _string_value,
)
from mypy.nodes import (
    NameExpr,
)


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
    """roll: shift and axis sequences must broadcast, else a loud error.

    numpy broadcasts shift against axis, so equal lengths or a length of
    one on either side pass; anything else always raises.
    """
    if not isinstance(axis, list):
        return True
    found = _hook_pair(ctx, "a", "shift", 1)
    if found is None or isinstance(found, str):
        return True
    tp, expr = found
    shift = _shape_from_arg(tp, expr)
    if shift is None or len(shift) == len(axis) or 1 in (len(shift), len(axis)):
        return True
    ctx.api.fail(
        f"roll shift has {len(shift)} entries for {len(axis)} axes "
        f"(shift {tuple(shift)}, axis {tuple(axis)}, shape {_dims_str(dims)})",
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
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, _ = parts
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
    return pairs[0][0]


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


def tril_function_hook(ctx: FunctionContext) -> Type:
    """tril/triu: the input itself; a 1-D input is repeated into (N, N) (issue 412)."""
    pairs = _all_positionals(ctx)
    parts = _ndarray_parts(pairs[0][0]) if pairs else None
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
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
    sizes = [None if n is None else dims[n] for n in norms]
    if len(norms) > 1 and any(size is None or (isinstance(size, int) and size < 2) for size in sizes):
        return ctx.default_return_type  # a report would fail each overload: one axis reports alone
    results: list[Type] = []
    for norm in norms:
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

    Central differences need two points, so a known size below 2 on
    the axis is numpy's "Shape of array too small" error. Integers
    come back float64, floats and complex keep their dtype, and bool
    is rejected by numpy (bail).
    """
    size = dims[axis]
    if isinstance(size, int) and size < 2:
        ctx.api.fail(
            f"gradient needs at least 2 elements along axis {axis}, got {size} "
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
    parts = _ndarray_parts(pairs[0][0])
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

    The order of two symbolic lengths is unprovable in general; only an
    exact match keeps the dim, everything else stays honest instead of
    claiming the `full` length.
    """
    from numty_plugin import _fresh_unknown
    if _dim_eq(na, nb):
        return na
    return _fresh_unknown(ctx, op, 0)


def _convolve_valid_size(
    ctx: FunctionContext, op: str, na: int | Type, nb: int | Type
) -> int | Type:
    """Symbolic `valid`-mode length: |na - nb| + 1, else a fresh unknown.

    An equal pair gives 1; a constant difference folds exactly, anything
    whose sign is unprovable stays honest instead of claiming `full`.
    """
    from numty_plugin import _resolve_dim, _fresh_unknown
    fa = _resolve_dim(na)
    fb = _resolve_dim(nb)
    if fa is None or fb is None:
        return _fresh_unknown(ctx, op, 0)
    if not isinstance(fa, _LinForm) or not isinstance(fb, _LinForm):
        return _fresh_unknown(ctx, op, 0)
    coeffs: dict[str, int] = {}
    for name, coeff in fa.coeffs:
        coeffs[name] = coeffs.get(name, 0) + coeff
    for name, coeff in fb.coeffs:
        coeffs[name] = coeffs.get(name, 0) - coeff
    const = fa.const - fb.const
    coeffs = {name: coeff for name, coeff in coeffs.items() if coeff}
    if not coeffs:
        return abs(const) + 1
    return _fresh_unknown(ctx, op, 0)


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
    """reps entries (None = unknown); None whole when absent or garbage.

    A count that is a size (a name, `a.shape[0]`, a local holding one)
    is that size, as a builder reads it (issue 418).
    """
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
    proper = get_proper_type(tp)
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
    return [_builder_fold_dim_expr(ctx, expr, 0) if expr is not None else None]


def tile_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    from numty_plugin import _fresh_unknown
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
    shown = "[" + ", ".join(str(r) if isinstance(r, int) else "?" for r in reps) + "]"
    if any(isinstance(r, int) and r < 0 for r in reps):
        ctx.api.fail(f"tile reps must be non-negative, got {shown}", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    if len(reps) > len(dims):
        eff = [1] * (len(reps) - len(dims)) + list(dims)
    else:
        eff = list(dims)
        reps = [1] * (len(eff) - len(reps)) + reps
    out: list[int | Type] = []
    for i, (d, r) in enumerate(zip(eff, reps)):
        if isinstance(r, int):
            out.append(_dim_mul_const(ctx, "tile", i, d, r))
        elif r is not None:
            out.append(_mul_dims(ctx, "tile", i, [d, r]))
        else:
            out.append(_fresh_unknown(ctx, "tile", i))
    return _ndarray_type(ctx, out, dtype)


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


def _repeat_unknown(
    ctx: FunctionContext | MethodContext,
    repeats: tuple[Type, Expression | None] | None,
    index: int,
    scaled: list[int | Type],
) -> int | Type:
    """The size along the repeated axis when the count is not a literal.

    An array of counts gives the sum of its values, which no shape can
    say: a plain `int`, a size that is not followed, so a declared name
    takes it at a `return` or an annotated local (`per_entry: F64[N] =
    np.repeat(peak, lengths)`, issue #289). A scalar count that is a size
    (`k: K`, `x.shape[1]`) multiplies the sizes it repeats (`scaled`), as
    tile's reps do; any other scalar count is one unknown multiple.
    """
    from numty_plugin import _fresh_unknown
    try:
        parts = _ndarray_parts(repeats[0]) if repeats is not None else None
        if parts is not None and parts[0]:
            return ctx.api.named_generic_type("builtins.int", [])
        if parts is None and repeats is not None and repeats[1] is not None:
            count = _builder_fold_dim_expr(ctx, repeats[1], index)
            if count is not None and not isinstance(count, int) and not _is_plain_int(count):
                return _mul_dims(ctx, "repeat", index, [*scaled, count])
    except Exception:
        _swallowed(ctx, "_repeat_unknown")
    return _fresh_unknown(ctx, "repeat", index)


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
    count = _repeat_count(found_repeats)
    if count is None:
        return ctx.default_return_type
    if isinstance(count, int) and count < 0:
        ctx.api.fail(
            f"repeat repeats must be non-negative, got {count}",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    # A multi-entry display fixes the new size outright (or proves the
    # call raises); a single entry broadcasts and stays unknown below.
    size: int | str = "bail"
    entries = _repeat_display(found_repeats)
    if entries is not None and len(entries) != 1:
        checked = _repeat_display_size(ctx, dims, axis, entries)
        if checked is None:
            return ctx.default_return_type
        size = checked
    if axis is None:
        if isinstance(size, int):
            return _ndarray_type(ctx, [size], dtype)
        if isinstance(count, int):
            return _ndarray_type(
                ctx, [_mul_dims(ctx, "repeat", 0, [*dims, count])], dtype
            )
        return _ndarray_type(ctx, [_repeat_unknown(ctx, found_repeats, 0, dims)], dtype)
    target = _check_axis(ctx, "repeat axis", axis, dims, zero_d=True)
    if target is None:
        return ctx.default_return_type
    if not dims:
        # A 0-d input with axis 0/-1 repeats the scalar (issue #62).
        if isinstance(count, int):
            return _ndarray_type(ctx, [count], dtype)
        return _ndarray_type(ctx, [_repeat_unknown(ctx, found_repeats, 0, dims)], dtype)
    out = list(dims)
    if isinstance(size, int):
        out[target] = size
    elif isinstance(count, int):
        out[target] = _dim_mul_const(ctx, "repeat", target, out[target], count)
    else:
        out[target] = _repeat_unknown(ctx, found_repeats, target, [out[target]])
    return _ndarray_type(ctx, out, dtype)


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
    count = _repeat_count(repeats_pair)
    if count is None:
        return ctx.default_return_type
    if isinstance(count, int) and count < 0:
        ctx.api.fail(
            f"repeat repeats must be non-negative, got {count}",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    size: int | str = "bail"
    entries = _repeat_display(repeats_pair)
    if entries is not None and len(entries) != 1:
        checked = _repeat_display_size(ctx, dims, axis, entries)
        if checked is None:
            return ctx.default_return_type
        size = checked
    if axis is None:
        if isinstance(size, int):
            return _ndarray_type(ctx, [size], dtype)
        if isinstance(count, int):
            return _ndarray_type(
                ctx, [_mul_dims(ctx, "repeat", 0, [*dims, count])], dtype
            )
        return _ndarray_type(ctx, [_repeat_unknown(ctx, repeats_pair, 0, dims)], dtype)
    target = _check_axis(ctx, "repeat axis", axis, dims, zero_d=True)
    if target is None:
        return ctx.default_return_type
    if not dims:
        # A 0-d input with axis 0/-1 repeats the scalar (issue #62).
        if isinstance(count, int):
            return _ndarray_type(ctx, [count], dtype)
        return _ndarray_type(ctx, [_repeat_unknown(ctx, repeats_pair, 0, dims)], dtype)
    out = list(dims)
    if isinstance(size, int):
        out[target] = size
    elif isinstance(count, int):
        out[target] = _dim_mul_const(ctx, "repeat", target, out[target], count)
    else:
        out[target] = _repeat_unknown(ctx, repeats_pair, target, [out[target]])
    return _ndarray_type(ctx, out, dtype)


def _pad_side(expr: Expression, tp: Type | None) -> int | Type | None | str:
    """A pad width side: int, a size (`k: K`, `x.shape[1]`), None when unknown, 'bad' when garbage."""
    value = _fold_int(expr)
    if value is not None:
        return value
    if tp is None or _is_none_type(tp):
        return "bad"
    return _pad_side_fallback_single(tp)


def _pad_widths(
    pair: tuple[Type, Expression | None] | None, ndim: int
) -> list[tuple[int | Type | None, int | Type | None]] | str | None:
    """Per-axis (before, after) pad widths (None = unknown side).

    Returns "mismatch" when the entry count fits neither one axis nor all
    of them, None to bail.
    """
    if pair is None:
        return None
    tp, expr = pair
    if _is_none_type(tp):
        return None

    def entry(e: Expression, t: Type | None) -> tuple[int | Type | None, int | Type | None] | str:
        if isinstance(e, (TupleExpr, ListExpr)) and len(e.items) == 2:
            proper = get_proper_type(t) if t is not None else None
            subs: list[Type | None]
            if isinstance(proper, TupleType) and len(proper.items) == 2:
                subs = list(proper.items)
            else:
                subs = [None, None]
            before = _pad_side(e.items[0], subs[0])
            after = _pad_side(e.items[1], subs[1])
            if isinstance(before, str) or isinstance(after, str):
                return "bad"
            return (before, after)
        single = _pad_side(e, t)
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
            return collect([entry(expr, tp)])
        return collect([entry(e, t) for e, t in zip(expr.items, types)])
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
    dim = _dim_value(tp)
    return None if dim is None else [(dim, dim)] * ndim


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
    from numty_plugin import _fresh_unknown
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    found = _hook_pair(ctx, "array", "pad_width", 1)
    if found == "incomplete" or found is None:
        return ctx.default_return_type
    assert not isinstance(found, str)
    widths = _pad_widths(found, len(dims))
    if widths is None:
        return ctx.default_return_type
    if widths == "mismatch":
        ctx.api.fail(
            f"pad pad_width entries do not match {len(dims)} dimensions "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    assert isinstance(widths, list)
    out: list[int | Type] = []
    for i, (d, (before, after)) in enumerate(zip(dims, widths)):
        if isinstance(before, int) and before < 0 or isinstance(after, int) and after < 0:
            ctx.api.fail(
                "pad pad_width entries must be non-negative, "
                f"got ({before}, {after})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        if isinstance(before, int) and isinstance(after, int):
            out.append(_dim_add_const(ctx, "pad", i, d, before + after))
        elif before is not None and after is not None:
            # A width that is a size adds, as a concatenation does.
            out.append(_dim_add2(ctx, "pad", i, _dim_add2(ctx, "pad", i, d, before), after))
        else:
            out.append(_fresh_unknown(ctx, "pad", i))
    return _ndarray_type(ctx, out, dtype)


def split_function_hook(ctx: FunctionContext, op: str = "split") -> Type:
    """np.split, and vsplit/hsplit/dsplit: split along axis 0, 1 (0 for 1-D) and 2, from rank 2, 1 and 3."""
    pairs = _all_positionals(ctx)
    from numty_plugin import _fresh_unknown
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None or len(parts[0]) < {"vsplit": 2, "hsplit": 1, "dsplit": 3}.get(op, 0):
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
                # A 1-D array of split points, like a list of them
                # (issue 283): each piece has an unknown size on the axis.
                out[target] = _fresh_unknown(ctx, op, target)
            else:
                return ctx.default_return_type
        else:
            out[target] = _fresh_unknown(ctx, op, target)
    else:
        return ctx.default_return_type
    element = _ndarray_type(ctx, out, dtype)
    return ctx.api.named_generic_type("builtins.list", [element])


def array_split_function_hook(ctx: FunctionContext) -> Type:
    """array_split: like split, but unequal division is allowed.

    Issue #183: array_split with a literal axis out of range for a known
    rank always raises, so it must fail even though the section sizes
    are unknowable (unequal sections mint an unknown). Otherwise bail
    to the stubs, preserving current silence on working code.
    """
    from numty_plugin import _fresh_unknown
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
        # Unequal division is allowed, so the section length is
        # unknowable even for literal dims: mint an unknown.
        out[target] = _fresh_unknown(ctx, "array_split", target)
    elif sections == "bail":
        seq = _fft_seq_arg(found_sections)
        if seq == "bail" or isinstance(seq, str):
            proper = get_proper_type(found_sections[0])
            index_array = _ndarray_parts(found_sections[0]) or _known_rank_parts(found_sections[0])
            if (
                isinstance(proper, Instance)
                and proper.type.fullname == "builtins.int"
            ) or isinstance(proper, TypeVarType):
                out[target] = _fresh_unknown(ctx, "array_split", target)
            elif index_array is not None and len(index_array[0]) == 1:
                out[target] = _fresh_unknown(ctx, "array_split", target)
            else:
                return ctx.default_return_type
        else:
            out[target] = _fresh_unknown(ctx, "array_split", target)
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
        if not isinstance(form, _LinForm) or _form_has_unknown(form):
            return
        try:
            recorded = _materialize_dim(ctx, "searchsorted", 0, _lin_add(form, _LinForm((), 1)))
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
    under the numty-names code. The result keeps the stubs' type.
    """
    try:
        pairs = _all_positionals(ctx)
        found = _formal_pair(ctx, "weights")
        if not pairs or found is None or _is_none_type(found[0]):
            return ctx.default_return_type
        xs, ws = _ndarray_parts(pairs[0][0]), _ndarray_parts(found[0])
        if xs is None or ws is None or len(xs[0]) != 1 or len(ws[0]) != 1:
            return ctx.default_return_type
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
    return ctx.default_return_type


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
    """Shape of searchsorted values: [] scalar, dims otherwise, None to bail."""
    if expr is not None and isinstance(expr, (TupleExpr, ListExpr)):
        if not expr.items:
            return [0]
        subs: list[list[int | Type]] = []
        for item in expr.items:
            if isinstance(item, StarExpr):
                return None
            if isinstance(item, (TupleExpr, ListExpr)):
                sub = _search_values_dims(None, item)
            else:
                sub = []
            if sub is None:
                return None
            subs.append(sub)
        if any(sub != subs[0] for sub in subs[1:]):
            return None
        return [len(expr.items), *subs[0]]
    if tp is None:
        # Only the nested-literal recursion passes None, and that
        # case returns above.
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


def histogram_function_hook(ctx: FunctionContext) -> Type:
    """`np.histogram(a, bins)`: `(counts, edges)` with one edge more than counts (issue 283).

    `bins` is a count (10 when left out), a 1-D array of edges or a
    display of them. The counts are int64 (numpy's `intp`), or unknown
    with `weights=` or `density=`, which make them floats. The edges of
    an array of edges have its dtype. For a count they have the dtype of
    `a` when that is a float and float64 when it is an integer or a
    bool. The answer does not depend on the overload candidate.
    """
    from numty_plugin import _fresh_unknown

    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    any_dtype = ctx.api.named_generic_type("numpy.dtype", [AnyType(TypeOfAny.special_form)])
    pair = _formal_pair(ctx, "bins")
    edges: int | Type | None
    edges_dtype: Type | None = None
    count: int | None = 10
    if pair is not None:
        count = _fold_int(pair[1]) if pair[1] is not None else None
        if count is None:
            count = _int_value(pair[0])
    if count is not None:
        if count < 1:
            return ctx.default_return_type
        edges = count + 1
    else:
        assert pair is not None
        proper = get_proper_type(pair[0])
        parts = _ndarray_parts(pair[0])
        if isinstance(proper, Instance) and proper.type.fullname == "builtins.int":
            edges = None
        elif isinstance(proper, TypeVarType):
            edges = _dim_add_const(ctx, "histogram", 1, proper, 1)  # a count that is a size
        elif isinstance(pair[1], (ListExpr, TupleExpr)) and pair[1].items:
            if any(isinstance(item, (ListExpr, TupleExpr, StarExpr)) for item in pair[1].items):
                return ctx.default_return_type
            edges, edges_dtype = len(pair[1].items), any_dtype
        elif parts is not None and len(parts[0]) == 1:
            edges, edges_dtype = parts[0][0], parts[1]
        else:
            return ctx.default_return_type
    if edges_dtype is None:
        # A count of bins: the edges are computed from the data.
        data = _ndarray_parts(pairs[0][0]) or _known_rank_parts(pairs[0][0])
        ks = _dtype_kind_size(data[1]) if data is not None else None
        if ks is not None and ks[0] == "f":
            assert data is not None
            edges_dtype = data[1]
        elif ks is not None and ks[0] in ("b", "i", "u"):
            edges_dtype = _construct_dtype(ctx, "numpy.float64")
        if edges_dtype is None:
            edges_dtype = any_dtype
    if edges is None:
        n_counts: int | Type = _fresh_unknown(ctx, "histogram", 0)
        n_edges: int | Type = _fresh_unknown(ctx, "histogram", 1)
    elif isinstance(edges, int):
        n_counts, n_edges = edges - 1, edges
    else:
        n_counts, n_edges = _dim_add_const(ctx, "histogram", 0, edges, -1), edges
    counts_dtype: Type | None = None
    if all((found := _formal_pair(ctx, name)) is None or _is_none_type(found[0]) for name in ("weights", "density")):
        counts_dtype = _construct_dtype(ctx, "numpy.int64")
    if counts_dtype is None:
        counts_dtype = any_dtype
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.explicit)])
    return TupleType(
        [_ndarray_type(ctx, [n_counts], counts_dtype), _ndarray_type(ctx, [n_edges], edges_dtype)], fallback
    )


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
    """One array lifted to at least `rank` dimensions, as `np.atleast_<rank>d` does."""
    parts = _ndarray_parts(tp)
    if parts is None:
        return ctx.default_return_type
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


def atleast_function_hook(ctx: FunctionContext, rank: int) -> Type:
    """np.atleast_1d/2d/3d of one array operand.

    A union of arrays keeps the stubs' answer: code that lifts one
    (`num = np.atleast_2d(b)` with `b: F64[N] | F64[R, N]`) narrows on
    `.ndim` afterwards, which numty does not follow (issue 354).
    """
    pairs = _all_positionals(ctx)
    if len(pairs) != 1:
        # Multi-arg form returns a tuple the stubs own.
        return ctx.default_return_type
    return _atleast_lift(ctx, pairs[0][0], rank)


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


def insert_function_hook(ctx: FunctionContext) -> Type:
    """np.insert: one integer index adds _insert_count entries, others a fresh unknown (flattened without axis)."""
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
        count = _insert_count(ctx, 1) if single else None
        if count is None:
            return _ndarray_type(ctx, [_fresh_unknown(ctx, "insert", 0)], dtype)
        total = _mul_dims(ctx, "insert", 0, list(dims))
        return _ndarray_type(ctx, [_dim_add2(ctx, "insert", 0, total, count)], dtype)
    assert isinstance(axis_val, int)
    norm = _check_axis(ctx, "insert axis", axis_val, dims)
    if norm is None:
        return ctx.default_return_type
    out = list(dims)
    count = _insert_count(ctx, len(dims)) if single else None
    if count is None:
        out[norm] = _fresh_unknown(ctx, "insert", norm)
    else:
        out[norm] = _dim_add2(ctx, "insert", norm, dims[norm], count)
    return _ndarray_type(ctx, out, dtype)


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


def delete_function_hook(ctx: FunctionContext) -> Type:
    """np.delete: one entry less for a single integer index (issue 351).

    A list, slice or mask removes a data-dependent count: that axis is a
    fresh unknown. Without `axis=` the input is flattened first.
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
            return _ndarray_type(ctx, [_dim_add_const(ctx, "delete", 0, total, -1)], dtype)
        return _ndarray_type(ctx, [_fresh_unknown(ctx, "delete", 0)], dtype)
    assert isinstance(axis_val, int)
    norm = _check_axis(ctx, "delete axis", axis_val, dims)
    if norm is None:
        return ctx.default_return_type
    out = list(dims)
    if single:
        out[norm] = _dim_add_const(ctx, "delete", norm, dims[norm], -1)
    else:
        out[norm] = _fresh_unknown(ctx, "delete", norm)
    return _ndarray_type(ctx, out, dtype)
