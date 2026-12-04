"""_poly.py — np.polyval, np.polyfit, np.polyder, np.polyint, np.polyadd and
np.polysub: evaluating, fitting, differentiating, integrating, adding and
subtracting polynomials.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from mypy.nodes import Expression, ListExpr, TupleExpr
from mypy.plugin import FunctionContext
from mypy.types import Type

from ._errors import _swallowed
from ._dtypes import _WEAK_DEFAULT
from ._types import _dim_add_const, _dim_eq, _int_value, _ndarray_parts, _ndarray_type
from ._reshape import _construct_dtype, _fold_flag, _formal_pair, _is_none_type, _is_plain_int
from ._builders import _display_list_dtype, _scalar_spec
from ._linalg import _dtype_base, _maybe_scalar
from ._reductions import _promoted_result_type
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


def polyfit_function_hook(ctx: FunctionContext) -> Type:
    """np.polyfit(x, y, deg): (deg+1,) float64 coefficients, (deg+1, K) for an (M, K) y.

    deg is read like eye's N; a plain `int` deg gives an `int` size. The
    dtype comes from the data, not the overload candidate: mypy keeps a
    hook's answer across ambiguous candidates only when they all agree.
    Complex data, a full= or cov= that is not a literal False (they
    return tuples), a literal deg below 0 (numpy raises) and a y of
    another rank keep the stubs' answer.
    """
    try:
        for flag in ("full", "cov"):
            pair = _formal_pair(ctx, flag)
            if pair is not None and _fold_flag(pair) is not False:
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
        return _ndarray_type(ctx, [rows, *y_parts[0][1:]], dtype)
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


def _shifted_count(ctx: FunctionContext, op: str, size: int | Type, by: int) -> int | Type:
    """size + by coefficients, never fewer than none; a plain `int` size stays `int`."""
    if isinstance(size, int):
        return max(0, size + by)
    return size if _is_plain_int(size) else _dim_add_const(ctx, op, 0, size, by)


def polyder_function_hook(ctx: FunctionContext) -> Type:
    """np.polyder(p, m=1): m coefficients fewer, (0,) once m reaches their count.

    The coefficients are multiplied by int64 powers: bool and int give
    int64, float32 gives float64. A list p, another rank, and an m that
    is not a literal int of at least 0 keep the stubs' answer.
    """
    try:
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
    a list p, another rank, and an m that is not a literal int of at
    least 0 keep the stubs' answer.
    """
    try:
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
    list, another rank, and polysub of two bool arrays (numpy raises).
    """
    try:
        pairs = (_formal_pair(ctx, "a1"), _formal_pair(ctx, "a2"))
        parts = [None if pair is None else _ndarray_parts(pair[0]) for pair in pairs]
        if parts[0] is None or parts[1] is None or len(parts[0][0]) != 1 or len(parts[1][0]) != 1:
            return ctx.default_return_type
        (n,), (m,) = parts[0][0], parts[1][0]
        if op == "polysub" and _dtype_base(parts[0][1]) == "b" and _dtype_base(parts[1][1]) == "b":
            return ctx.default_return_type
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
