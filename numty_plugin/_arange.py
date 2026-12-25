"""_arange.py — np.arange: sizes from literal and symbolic bounds (split out
of _builders.py, which reached the 2000-line limit with issue #298).
Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from mypy.nodes import Expression, FloatExpr, OpExpr, UnaryExpr
from mypy.plugin import FunctionContext
from mypy.types import Type, TypeVarType

from ._errors import NUMTY_SHAPE, _swallowed
from ._heads import _record_index_on
from shaperules import forms as _sf

from ._forms import _form_has_unknown
from ._dtypes import _DTYPE_INFO, _WEAK_DEFAULT, _promote_many, _promote_weak
from ._types import (
    _builder_dim_add_const, _builder_fold_dim_expr, _dim_eq, _dim_value, _is_extreme_call, _int_expr_dim, _int_value,
    _ndarray_parts, _ndarray_type,
)
from ._reshape import _all_positionals, _construct_dtype, _dtype_fullname, _fold_flag, _formal_pair, _normalize_axis
from ._builders import (
    _builder_single_dim, _default_dtype, _explicit_dtype, _fold_single, _named_dtype, _scalar_spec,
    linspace_function_hook,
)


def _arange_symbolic(
    pairs: list[tuple[Type, Expression | None]],
) -> list[int | TypeVarType] | None:
    """arange(N) / arange(0, N) / arange(0, N, 1): N elements, else None."""
    if len(pairs) == 1:
        start: int | None = 0
        stop_tp = pairs[0][0]
        step: int | None = 1
    elif len(pairs) in (2, 3):
        start = _fold_single(pairs[0])
        stop_tp = pairs[1][0]
        step = _fold_single(pairs[2]) if len(pairs) == 3 else 1
    else:
        return None
    if start != 0 or step != 1:
        return None
    stop = _dim_value(stop_tp)
    if not isinstance(stop, TypeVarType):
        return None
    return [stop]


def _arange_stop(
    ctx: FunctionContext, pair: tuple[Type, Expression | None]
) -> int | TypeVarType | None:
    """The stop of an arange as a size: a name, or arithmetic over sizes.

    `m`, `len(a)`, `m + 1`, `len(a) + 1`, `2 * m` (issue #298), `max(m, n)`
    (issue 582): the builders fold the same expressions for a size argument.
    """
    tp, expr = pair
    if isinstance(expr, OpExpr) or _is_extreme_call(expr):
        try:
            folded = _builder_fold_dim_expr(ctx, expr, 0)
        except Exception:
            _swallowed(None, "_arange_stop")
            return None
        return folded if isinstance(folded, (int, TypeVarType)) else None
    stop = _dim_value(tp)
    return stop if isinstance(stop, TypeVarType) else None


def _arange_int_bounds(
    ctx: FunctionContext, start: Expression | None, stop: Expression | None
) -> int | Type | None:
    """The size of `arange(start, stop)` with a start that is an `int` expression.

    `stop - start`, as the slice `x[start:stop]` is (issue 359):
    `arange(ws, we)` is `?we-?ws` and `arange(i, len(y))` is `N-?i`. An
    `int` variable is an unknown, nothing is proved from it, and a
    formula over it is compared only under the numty-names code. Where
    the variable cancels, the count is a number for every value of it:
    `arange(i, i + 3)` is 3 and `arange(i + 3, i)` is 0. Bounds over
    names alone (`arange(n, m)`) are not answered: a name is never
    assumed larger than another.
    """
    from numty_plugin import _materialize_dim, _resolve_dim

    lo, hi = _int_expr_dim(ctx, start), _int_expr_dim(ctx, stop)
    if lo is None or hi is None:
        return None
    lo_form, hi_form = _resolve_dim(lo), _resolve_dim(hi)
    if lo_form is None or hi_form is None:
        return None
    form = _sf.sub(hi_form, lo_form)
    value = _sf.as_constant(form)
    if value is not None:
        return max(value, 0)
    if not _form_has_unknown(form):
        return None
    return _materialize_dim(ctx, "arange", 0, form)


def _arange_symbolic_kw(
    ctx: FunctionContext,
    ordered: list[tuple[Type, Expression | None] | None],
) -> tuple[list[int | Type], int | Type | None] | None:
    """Symbolic arange through keyword-resolved start/stop/step.

    `arange(stop=N)`, `arange(0, stop=N)`, `arange(start=0, stop=N,
    step=1)`: N elements. A literal start gives `stop - start` elements
    (`arange(1, m + 1)` is M, `arange(1, m + 2)` is M+1, issue #298), as
    a slice `x[1:]` gives N-1. A start that is an `int` expression is
    read by `_arange_int_bounds`. Anything else (a non-one step, an
    unresolvable stop) stays with the stubs.

    Returns the dims and the size the values are positions on: the stop
    for a start of 0, None otherwise.
    """
    if len(ordered) != 3:
        return None
    start_p, stop_p, step_p = ordered
    if stop_p is None:
        return None
    if step_p is not None and _fold_single(step_p) != 1:
        return None
    start = 0 if start_p is None else _fold_single(start_p)
    if start is None:
        assert start_p is not None
        try:
            count = _arange_int_bounds(ctx, start_p[1], stop_p[1])
        except Exception:
            _swallowed(None, "_arange_int_bounds")
            return None
        return None if count is None else ([count], None)
    stop = _arange_stop(ctx, stop_p)
    if stop is None:
        return None
    if start == 0:
        return [stop], stop
    try:
        size = _builder_dim_add_const(ctx, stop, -start)
    except Exception:
        _swallowed(None, "_arange_symbolic_kw")
        return None
    if isinstance(size, int) and size < 0:
        size = 0
    return [size], None


def _record_arange(
    ctx: FunctionContext, stop: int | Type | None, result_dims: Sequence[int | Type]
) -> None:
    """Record positions-on for a 0-based arange result (issue #285).

    `arange(n)` (and `arange(0, n[, 1])`) holds 0..n-1, positions on n.
    A non-positive step, an unknown stop, or a negative literal stop is
    ignored: the values are not bounded above by the stop then.
    """
    if stop is None or len(result_dims) != 1:
        return
    if isinstance(stop, int) and stop < 0:
        return
    if not isinstance(stop, (int, TypeVarType)):
        return
    _record_index_on(ctx, result_dims, stop, exact=True)


def _number_literal(pair: tuple[Type, Expression | None] | None) -> int | float | None:
    """An arange bound written as a number: an int as _fold_single reads it, or a float literal."""
    if pair is None:
        return None
    expr = pair[1]
    sign = 1
    if isinstance(expr, UnaryExpr) and expr.op in ("-", "+"):
        sign, expr = (-1 if expr.op == "-" else 1), expr.expr
    if isinstance(expr, FloatExpr):
        return sign * expr.value
    return _fold_single(pair)


def _arange_float(
    ctx: FunctionContext, ordered: list[tuple[Type, Expression | None] | None]
) -> Type | None:
    """arange with a float literal bound: float64, as numpy makes it.

    The stubs give `float64 | Any`, since a `float` may be an int at
    runtime; a float literal cannot. With every bound a number literal
    the length is numpy's `ceil((stop - start) / step)`, computed in the
    same double arithmetic, else `int`; a zero step is an error, as in
    the int path. A dtype= keeps its own reading.
    """
    values = [_number_literal(p) for p in ordered]
    if not any(isinstance(v, float) for v in values):
        return None
    start, stop, step = (0 if values[0] is None and ordered[0] is None else values[0]), values[1], (
        1 if values[2] is None and ordered[2] is None else values[2]
    )
    if step == 0:
        ctx.api.fail("arange step is zero", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    size: int | Type = ctx.api.named_generic_type("builtins.int", [])
    if start is not None and stop is not None and step is not None:
        size = max(0, math.ceil((stop - start) / step))
    dtype = _named_dtype(ctx) if _explicit_dtype(ctx) else _construct_dtype(ctx, "numpy.float64")
    return None if dtype is None else _ndarray_type(ctx, [size], dtype)


def arange_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) > 3:
        return ctx.default_return_type
    # start/stop/step may arrive as keywords (issue #46: `stop=`/`step=`
    # used to be silently ignored). The stubs name the first positional
    # `start_or_stop`, and it is positional-only (shows up as `None` in
    # `callee_arg_names`), so take it from call order: with an explicit
    # `stop` a leading positional is the start, otherwise a lone
    # positional is the stop (`arange(10)`, `arange(10, step=2)`).
    step_p = _formal_pair(ctx, "step")
    stop_p = _formal_pair(ctx, "stop")
    # `start=` by name too: JAX and MLX declare it so. NumPy takes it, but its stubs refuse it.
    first_pos = pairs[0] if pairs else _formal_pair(ctx, "start")
    if first_pos is None and stop_p is None and step_p is None:
        ordered: list[tuple[Type, Expression | None] | None] = list(pairs)
        by_name = False
    else:
        if stop_p is not None:
            start_p = first_pos
        else:
            start_p, stop_p = None, first_pos
        ordered = [start_p, stop_p, step_p]
        by_name = True
    if len(ordered) not in (1, 2, 3):
        return ctx.default_return_type
    if by_name:
        # A name resolved through the formals already accounts for how
        # mypy bound positionals; a missing stop is an invalid call.
        if ordered[1] is None:
            return ctx.default_return_type
        floated = _arange_float(ctx, ordered)
        if floated is not None:
            return floated
        start_v = 0 if ordered[0] is None else _fold_single(ordered[0])
        stop_v = _fold_single(ordered[1])
        step_v = 1 if ordered[2] is None else _fold_single(ordered[2])
        if start_v is not None and stop_v is not None and step_v is not None:
            try:
                dims = [len(range(start_v, stop_v, step_v))]
            except ValueError:
                ctx.api.fail("arange step is zero", ctx.context, code=NUMTY_SHAPE)
                return ctx.default_return_type
            _record_arange(ctx, stop_v if step_v > 0 else None, dims)
        else:
            symbolic = _arange_symbolic_kw(ctx, ordered)
            if symbolic is None:
                return ctx.default_return_type
            dims, positions_on = symbolic
            _record_arange(ctx, positions_on, dims)
    if _explicit_dtype(ctx):
        named = _named_dtype(ctx)
        if named is None:
            return ctx.default_return_type
        explicit_dtype: Type | None = named
    else:
        explicit_dtype = None
    if explicit_dtype is not None:
        return _ndarray_type(ctx, dims, explicit_dtype)
    return _ndarray_type(ctx, dims, _default_dtype(ctx, [pair[0] for pair in ordered if pair is not None]))


def _linspace_ends(ctx: FunctionContext) -> list[tuple[list[int | Type], str, str]] | None:
    """(dims, "weak"/"strong", dtype name) of linspace's start and stop, else None."""
    pairs = _all_positionals(ctx)
    ends: list[tuple[list[int | Type], str, str]] = []
    for formal, index in (("start", 0), ("stop", 1)):
        pair = _formal_pair(ctx, formal) or (pairs[index] if len(pairs) > index else None)
        if pair is None:
            return None
        parts = _ndarray_parts(pair[0])
        spec = _scalar_spec(pair[0]) if parts is None else None
        name = _dtype_fullname(parts[1]) if parts is not None else None if spec is None else spec[1]
        if name is None:
            return None
        ends.append(([] if parts is None else list(parts[0]), "weak" if spec and spec[0] == "weak" else "strong", name))
    return ends


def _space_dtype_name(ctx: FunctionContext, ends: list[tuple[list[int | Type], str, str]], name: str) -> str | None:
    """The dtype name of linspace, logspace or geomspace, before a dtype= argument.

    linspace takes start and stop together, a Python scalar weakly, and
    makes an integer or bool result float64. logspace raises a base to
    that; a Python-number base counts weakly, an array base bails.
    geomspace makes both ends arrays and promotes them with float64.
    """
    if name == "geomspace":
        return _promote_many([_WEAK_DEFAULT.get(n, n) for _, _, n in ends] + ["numpy.float64"])
    strong = [n for _, strength, n in ends if strength == "strong"]
    found = _promote_many(strong or [_WEAK_DEFAULT.get(n, n) for _, _, n in ends])
    for _, strength, weak in ends:
        if strong and strength == "weak" and found is not None:
            found = _promote_weak(weak, found)
    if found is None or _DTYPE_INFO.get(found, ("", 0))[0] not in ("f", "c", "b", "i", "u"):
        return None
    found = "numpy.float64" if _DTYPE_INFO[found][0] in ("b", "i", "u") else found
    base = _formal_pair(ctx, "base") if name == "logspace" else None
    spec = None if base is None else _scalar_spec(base[0])
    if base is not None and spec is None:
        return None
    if spec is not None:
        found = _promote_weak(spec[1], found) if spec[0] == "weak" else _promote_many([found, spec[1]])
    return found


def linspace_hook(ctx: FunctionContext, name: str = "linspace") -> Type:
    """np.linspace, logspace, geomspace with an array or numpy-scalar endpoint: (num, *shape), num at `axis`.

    The dtype is _space_dtype_name's. Two arrays of shapes that are not
    one shape, and retstep=True, keep the stubs' answer. Python-scalar
    endpoints (and base) are linspace_function_hook's.
    """
    try:
        ends = _linspace_ends(ctx)
        base = _formal_pair(ctx, "base") if name == "logspace" else None
        weak_base = base is None or (_scalar_spec(base[0]) or ("",))[0] == "weak"
        if ends is not None and weak_base and all(strength == "weak" for _, strength, _ in ends):
            return linspace_function_hook(ctx, name=name)
        retstep = _formal_pair(ctx, "retstep")
        if ends is None or (retstep is not None and _fold_flag(retstep) is not False):
            return ctx.default_return_type
        shapes = [dims for dims, _, _ in ends if dims]
        if len(shapes) == 2 and (len(shapes[0]) != len(shapes[1]) or not all(map(_dim_eq, *shapes))):
            return ctx.default_return_type
        shape = shapes[0] if shapes else []
        found = _space_dtype_name(ctx, ends, name)
        if found is None:
            return ctx.default_return_type
        dtype = _named_dtype(ctx) if _explicit_dtype(ctx) else _construct_dtype(ctx, found)
        pairs = _all_positionals(ctx)
        num_pair = _formal_pair(ctx, "num") or (pairs[2] if len(pairs) > 2 else None)
        num = 50 if num_pair is None else _builder_single_dim(num_pair)
        axis_pair = _formal_pair(ctx, "axis")
        axis = 0 if axis_pair is None else _int_value(axis_pair[0])
        if dtype is None or num is None or (isinstance(num, int) and num < 0) or axis is None:
            return ctx.default_return_type
        position = _normalize_axis(axis, len(shape) + 1)
        if position is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, [*shape[:position], num, *shape[position:]], dtype)
    except Exception:
        _swallowed(ctx, "linspace_hook")
        return ctx.default_return_type
