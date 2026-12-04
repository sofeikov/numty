"""_poly.py — np.polyval, np.polyfit, np.polyder, np.polyint, np.polyadd and
np.polysub: evaluating, fitting, differentiating, integrating, adding and
subtracting polynomials; and numpy.polynomial's series evaluators
(polyval, chebval, legval, lagval, hermval, hermeval).

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from mypy.nodes import CallExpr, Expression, ListExpr, MemberExpr, NameExpr, TupleExpr
from mypy.plugin import FunctionContext, MethodContext
from mypy.types import Type

from ._errors import NUMTY_BROADCAST, NUMTY_SHAPE, _past_overload_trial, _swallowed
from ._dtypes import _WEAK_DEFAULT
from ._types import (
    _dim_add_const, _dim_eq, _dims_provably_ne, _has_unpack, _int_value, _ndarray_parts, _ndarray_type,
    _report_names,
)
from ._reshape import (
    _construct_dtype, _dims_str, _fold_flag, _formal_pair, _is_none_type, _is_plain_int, _known_rank_parts,
)
from ._builders import _display_list_dtype, _scalar_spec
from ._linalg import _dtype_base, _linalg_tuple, _maybe_scalar, _string_value
from ._reductions import _display_operand, _promoted_result_type
from ._broadcast_core import _array_dtype
from ._matrix import _size_arg


def _polyval_operand(
    ctx: FunctionContext, pair: tuple[Type, Expression | None] | None, display: bool
) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of polyval's `p` or `x` as numpy's asarray makes it.

    A Python scalar has its default dtype; with `display`, a flat list or
    tuple of Python numbers is `(len,)` in int64 or float64.
    """
    if pair is None:
        return None
    parts = _ndarray_parts(pair[0])
    if parts is not None:
        return list(parts[0]), parts[1]
    if display and isinstance(pair[1], (ListExpr, TupleExpr)) and pair[1].items:
        dtype = _display_list_dtype(ctx, pair[1].items)
        return None if dtype is None else ([len(pair[1].items)], dtype)
    spec = None if display else _scalar_spec(pair[0])
    dtype = None if spec is None else _construct_dtype(ctx, _WEAK_DEFAULT.get(spec[1], spec[1]))
    return None if dtype is None else ([], dtype)


def polyval_function_hook(ctx: FunctionContext) -> Type:
    """np.polyval(p, x): the shape of `x` in promote_types(p.dtype, x.dtype).

    numpy makes `p` an array, so a list of numbers counts at full
    strength, and evaluates it at every point of `x`. A scalar or 0-d `x`
    gives a numpy scalar. A `p` of another rank keeps the stubs' answer.
    """
    try:
        p_parts = _polyval_operand(ctx, _formal_pair(ctx, "p"), True)
        x_parts = _polyval_operand(ctx, _formal_pair(ctx, "x"), False)
        if p_parts is None or x_parts is None or len(p_parts[0]) != 1:
            return ctx.default_return_type
        dtype = _promoted_result_type(ctx, p_parts[1], x_parts[1])
        if dtype is None:
            return ctx.default_return_type
        return _maybe_scalar(ctx, x_parts[0], dtype)
    except Exception:
        _swallowed(ctx, "polyval_function_hook")
        return ctx.default_return_type


_SERIES_VAL = frozenset({"polyval", "chebval", "legval", "lagval", "hermval", "hermeval"})


def series_val_method_hook(ctx: MethodContext) -> Type:
    """numpy.polynomial's `*val(x, c)`: `c.shape[1:] + x.shape`.

    polyval, chebval, legval, lagval, hermval and hermeval share one stub
    type, and numpy evaluates them alike: `c` becomes an array of at least
    one dimension, float64 when it is bool or integer, and with
    tensor=True (the default) every column of `c` is evaluated at every
    point of `x`. The dtype is the promotion of that `c` with `x`'s; a 0-d
    `x` and a 1-D `c` give a numpy scalar. An `x` that is not an array
    and tensor=False with a `c` of more than one dimension keep the stubs'
    answer. An empty `c` is an error, as numpy raises for it, reported
    past the trial (a report fails each of the stubs' overloads).
    """
    try:
        x_pair, c_pair = _formal_pair(ctx, "x"), _formal_pair(ctx, "c")
        x_parts = None if x_pair is None else _ndarray_parts(x_pair[0])
        c_parts: tuple[list[int | Type], Type] | None = None
        if c_pair is not None and isinstance(c_pair[1], (ListExpr, TupleExpr)) and c_pair[1].items:
            flat = _display_list_dtype(ctx, c_pair[1].items)
            c_parts = None if flat is None else ([len(c_pair[1].items)], flat)
        if c_pair is not None and c_parts is None:
            parts = _ndarray_parts(_display_operand(ctx, c_pair))
            c_parts = None if parts is None else (list(parts[0]) or [1], parts[1])
        if c_parts is not None and _dim_eq(c_parts[0][0], 0) and not _has_unpack(c_parts[0]):
            callee = ctx.context.callee if isinstance(ctx.context, CallExpr) else None
            name = callee.name if isinstance(callee, (NameExpr, MemberExpr)) else ""
            op = name if name in _SERIES_VAL else "the series evaluator"
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    f"{op} needs at least one coefficient, got c of shape {_dims_str(c_parts[0])}",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
            return ctx.default_return_type
        if x_parts is None or c_parts is None or _dim_eq(c_parts[0][0], 0):
            return ctx.default_return_type
        rest = c_parts[0][1:]
        tensor = _formal_pair(ctx, "tensor")
        if rest and tensor is not None and _fold_flag(tensor) is not True:
            return ctx.default_return_type
        whole = _dtype_base(c_parts[1]) in ("b", "i", "u")
        c_dtype = _construct_dtype(ctx, "numpy.float64") if whole else c_parts[1]
        dtype = None if c_dtype is None else _promoted_result_type(ctx, c_dtype, x_parts[1])
        if dtype is None:
            return ctx.default_return_type
        return _maybe_scalar(ctx, [*rest, *x_parts[0]], dtype)
    except Exception:
        _swallowed(ctx, "series_val_method_hook")
        return ctx.default_return_type


def _polyfit_refused(ctx: FunctionContext) -> bool:
    """Report an `x` and `y` numpy's polyfit refuses; True after a report."""
    x, y = _formal_pair(ctx, "x"), _formal_pair(ctx, "y")
    x_parts = None if x is None else _ndarray_parts(x[0])
    y_parts = None if y is None else _ndarray_parts(y[0])
    message = None
    if x_parts is not None and not _has_unpack(x_parts[0]):
        if len(x_parts[0]) != 1:
            message = f"polyfit expects a 1-D x, got shape {_dims_str(x_parts[0])}"
        elif x_parts[0][0] == 0:
            message = "polyfit expects a non-empty x, got shape (0,)"
    if message is None and y_parts is not None and not _has_unpack(y_parts[0]) and len(y_parts[0]) not in (1, 2):
        message = f"polyfit expects a 1-D or 2-D y, got shape {_dims_str(y_parts[0])}"
    deg = _formal_pair(ctx, "deg")
    order = None if deg is None else _int_value(deg[0])
    if message is None and order is not None and order < 0:
        message = f"polyfit deg must be at least 0, got {order}"
    if message is None and x_parts is not None and y_parts is not None and x_parts[0] and y_parts[0]:
        if len(x_parts[0]) == 1 and not _has_unpack(y_parts[0]):
            a, b = x_parts[0][0], y_parts[0][0]
            where = f"(shapes {_dims_str(x_parts[0])} vs {_dims_str(y_parts[0])})"
            if not _dim_eq(a, b):
                if (isinstance(a, int) and isinstance(b, int)) or _dims_provably_ne(a, b):
                    message = f"polyfit x and y must have the same length {where}"
                else:
                    with _past_overload_trial(ctx):
                        _report_names(ctx, a, b, f"polyfit x and y {where}")
    if message is None:
        return False
    # Past the trial: with cov= or full=, the report failed each of the
    # stubs' overloads, and mypy added an error of its own.
    with _past_overload_trial(ctx):
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    return True


def polyfit_function_hook(ctx: FunctionContext) -> Type:
    """np.polyfit(x, y, deg): (deg+1,) float64 coefficients, (deg+1, K) for an (M, K) y.

    deg is read like eye's N; a plain `int` deg gives an `int` size. The
    dtype comes from the data, not the overload candidate: mypy keeps a
    hook's answer across ambiguous candidates only when they all agree.
    cov=True or "unscaled" adds the coefficients' covariance, (deg+1,
    deg+1) and then y's columns. Complex data, a full= that is not a
    literal False (a five-item tuple) and a cov= that is not a literal
    keep the stubs' answer. An `x` that is not 1-D or is empty, a `y`
    that is not 1-D or 2-D, a literal deg below 0, and an `x` and `y` of
    lengths that differ are errors, as numpy raises for them.
    """
    try:
        if _polyfit_refused(ctx):
            return ctx.default_return_type
        full = _formal_pair(ctx, "full")
        if full is not None and _fold_flag(full) is not False:
            return ctx.default_return_type
        cov_pair = _formal_pair(ctx, "cov")
        cov = False if cov_pair is None else _fold_flag(cov_pair)
        if cov is None and cov_pair is not None and _string_value(cov_pair[0]) == "unscaled":
            cov = True
        if cov is None:
            return ctx.default_return_type
        x, y, deg = _formal_pair(ctx, "x"), _formal_pair(ctx, "y"), _formal_pair(ctx, "deg")
        x_parts = None if x is None else _ndarray_parts(x[0])
        y_parts = None if y is None else _ndarray_parts(y[0])
        size = None if deg is None else _size_arg(ctx, deg)
        dtype = _construct_dtype(ctx, "numpy.float64")
        if y_parts is None or size is None or dtype is None:
            return ctx.default_return_type
        if any(_dtype_base(parts[1]) not in ("b", "i", "u", "f") for parts in (x_parts, y_parts) if parts is not None):
            return ctx.default_return_type
        if len(y_parts[0]) not in (1, 2) or (isinstance(size, int) and size < 0):
            return ctx.default_return_type
        if isinstance(size, int):
            rows: int | Type = size + 1
        else:
            rows = size if _is_plain_int(size) else _dim_add_const(ctx, "polyfit", 0, size, 1)
        coefficients = _ndarray_type(ctx, [rows, *y_parts[0][1:]], dtype)
        if not cov:
            return coefficients
        return _linalg_tuple(ctx, [coefficients, _ndarray_type(ctx, [rows, rows, *y_parts[0][1:]], dtype)])
    except Exception:
        _swallowed(ctx, "polyfit_function_hook")
        return ctx.default_return_type


def _polynomial_order(ctx: FunctionContext, scalar: str) -> tuple[int | Type, Type, int] | None:
    """np.polyder / np.polyint: the coefficient count, the result dtype and m.

    The dtype is promote_types(p.dtype, `scalar`), what numpy multiplies
    or divides the coefficients by; m=0 gives p back. None unless p is a
    1-D numeric array and m a literal int of at least 0 (numpy raises
    below 0).
    """
    p, m = _formal_pair(ctx, "p"), _formal_pair(ctx, "m")
    parts = None if p is None else _ndarray_parts(p[0])
    order = 1 if m is None else _int_value(m[0])
    if parts is None or len(parts[0]) != 1 or order is None or order < 0:
        return None
    if _dtype_base(parts[1]) not in ("b", "i", "u", "f", "c"):
        return None
    if order == 0:
        return parts[0][0], parts[1], 0
    by = _construct_dtype(ctx, scalar)
    dtype = None if by is None else _promoted_result_type(ctx, parts[1], by)
    return None if dtype is None else (parts[0][0], dtype, order)


def _negative_order(ctx: FunctionContext, op: str) -> bool:
    """Report a literal m below 0, which numpy refuses for any p; True after a report."""
    m = _formal_pair(ctx, "m")
    order = None if m is None else _int_value(m[0])
    if order is None or order >= 0:
        return False
    # Past the trial: the report failed each of the stubs' overloads.
    with _past_overload_trial(ctx):
        ctx.api.fail(f"{op} order m must be at least 0, got {order}", ctx.context, code=NUMTY_SHAPE)
    return True


def _polyder_runs(shape: list[int], order: int) -> bool:
    """Whether np.polyder runs on a p of this literal shape to order m.

    Each step multiplies p[:-1] by the powers arange(len(p) - 1, 0, -1),
    which broadcast against p's last axis, before it looks at m; a 0-d p
    has no len.
    """
    while shape:
        n = max(shape[0] - 1, 0)
        last = shape[-1] if len(shape) > 1 else n
        if last not in (n, 1) and n != 1:
            return False
        if order == 0:
            return True
        shape = [n, *shape[1:-1], n if last == 1 else last] if len(shape) > 1 else [n]
        order -= 1
    return False


def _rank_refused(ctx: FunctionContext, op: str) -> bool:
    """Report a p of a rank other than 1 that numpy refuses; True after a report.

    np.polyint calls len(p) and joins p / its powers to the 1-D constants
    for any m of at least 1: a 0-d p raises TypeError and another rank
    ValueError (a `k` may hold rows, so only a missing or None `k` is
    read). np.polyder raises for a 0-d p at any m, and for another rank
    of literal dims when the powers do not broadcast against p's last
    axis on the way to m (see `_polyder_runs`).
    """
    p, m = _formal_pair(ctx, "p"), _formal_pair(ctx, "m")
    parts = None if p is None else _ndarray_parts(p[0]) or _known_rank_parts(p[0])
    if parts is None or len(parts[0]) == 1 or _has_unpack(parts[0]):
        return False
    dims, order = parts[0], 1 if m is None else _int_value(m[0])
    if op == "polyint":
        k = _formal_pair(ctx, "k")
        refused = order is not None and order >= 1 and (not dims or k is None or _is_none_type(k[0]))
    elif not dims:
        refused = True
    else:
        literal = [d for d in dims if isinstance(d, int)]
        refused = order is not None and len(literal) == len(dims) and not _polyder_runs(literal, order)
    if refused:
        # Past the trial: the report failed each of the stubs' overloads.
        with _past_overload_trial(ctx):
            ctx.api.fail(f"{op} needs a 1-D p, got shape {_dims_str(dims)}", ctx.context, code=NUMTY_SHAPE)
    return refused


def _shifted_count(ctx: FunctionContext, op: str, size: int | Type, by: int) -> int | Type:
    """size + by coefficients, never fewer than none; a plain `int` size stays `int`."""
    if isinstance(size, int):
        return max(0, size + by)
    return size if _is_plain_int(size) else _dim_add_const(ctx, op, 0, size, by)


def polyder_function_hook(ctx: FunctionContext) -> Type:
    """np.polyder(p, m=1): m coefficients fewer, (0,) once m reaches their count.

    The coefficients are multiplied by int64 powers: bool and int give
    int64, float32 gives float64. A list p, another rank, and an m that
    is not a literal int keep the stubs' answer; a literal m below 0 is an
    error, as numpy raises for it, and so is a p of another rank that
    numpy refuses (`_rank_refused`).
    """
    try:
        if _negative_order(ctx, "polyder") or _rank_refused(ctx, "polyder"):
            return ctx.default_return_type
        read = _polynomial_order(ctx, "numpy.int64")
        if read is None:
            return ctx.default_return_type
        size, dtype, order = read
        return _ndarray_type(ctx, [_shifted_count(ctx, "polyder", size, -order)], dtype)
    except Exception:
        _swallowed(ctx, "polyder_function_hook")
        return ctx.default_return_type


def polyint_function_hook(ctx: FunctionContext) -> Type:
    """np.polyint(p, m=1, k=None): m coefficients more, the integration constants.

    The coefficients are divided by int64 powers and the constants are
    float64: real input gives float64, complex complex128. A given `k`,
    a list p, another rank, and an m that is not a literal int keep the
    stubs' answer; a literal m below 0 is an error, as numpy raises for it,
    and so is a p of another rank that numpy refuses (`_rank_refused`).
    """
    try:
        if _negative_order(ctx, "polyint") or _rank_refused(ctx, "polyint"):
            return ctx.default_return_type
        k = _formal_pair(ctx, "k")
        read = None if k is not None and not _is_none_type(k[0]) else _polynomial_order(ctx, "numpy.float64")
        if read is None:
            return ctx.default_return_type
        size, dtype, order = read
        return _ndarray_type(ctx, [_shifted_count(ctx, "polyint", size, order)], dtype)
    except Exception:
        _swallowed(ctx, "polyint_function_hook")
        return ctx.default_return_type


def polyadd_function_hook(ctx: FunctionContext, op: str) -> Type:
    """np.polyadd(a1, a2) and np.polysub: as many coefficients as the longer, in the promoted dtype.

    numpy pads the shorter with leading zeros. Two literal counts give
    the larger and one size on both sides gives itself; two others (N
    and K, or 1 and N, which may be 0) keep the stubs' answer, as do a
    list and another rank. polysub of two bool arrays is an error, as `-`
    of two bools is (numpy raises), reported past the trial (a report
    fails each of the stubs' overloads).
    """
    try:
        pairs = (_formal_pair(ctx, "a1"), _formal_pair(ctx, "a2"))
        parts = [None if pair is None else _ndarray_parts(pair[0]) for pair in pairs]
        dtypes = [None if pair is None else _array_dtype(pair[0]) for pair in pairs]
        if op == "polysub" and all(d is not None and _dtype_base(d) == "b" for d in dtypes):
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    "polysub of two bool arrays: numpy boolean subtract, the `-` operator, is not supported",
                    ctx.context,
                    code=NUMTY_BROADCAST,
                )
            return ctx.default_return_type
        if parts[0] is None or parts[1] is None or len(parts[0][0]) != 1 or len(parts[1][0]) != 1:
            return ctx.default_return_type
        (n,), (m,) = parts[0][0], parts[1][0]
        if isinstance(n, int) and isinstance(m, int):
            size: int | Type = max(n, m)
        elif _dim_eq(n, m):
            size = n
        else:
            return ctx.default_return_type
        dtype = _promoted_result_type(ctx, parts[0][1], parts[1][1])
        return ctx.default_return_type if dtype is None else _ndarray_type(ctx, [size], dtype)
    except Exception:
        _swallowed(ctx, "polyadd_function_hook")
        return ctx.default_return_type
