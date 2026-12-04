"""_poly.py — np.polyval and np.polyfit: evaluating and fitting polynomials.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from mypy.plugin import FunctionContext
from mypy.types import Type

from ._errors import _swallowed
from ._types import _dim_add_const, _ndarray_parts, _ndarray_type
from ._reshape import _construct_dtype, _fold_flag, _formal_pair, _is_plain_int
from ._linalg import _dtype_base
from ._reductions import _promoted_result_type
from ._matrix import _size_arg


def polyval_function_hook(ctx: FunctionContext) -> Type:
    """np.polyval(p, x): the shape of `x` in promote_types(p.dtype, x.dtype).

    A 1-D coefficient array is evaluated at every point of `x`. A list
    or other-rank `p`, and a scalar or 0-d `x`, keep the stubs' answer.
    """
    try:
        p, x = _formal_pair(ctx, "p"), _formal_pair(ctx, "x")
        p_parts = None if p is None else _ndarray_parts(p[0])
        x_parts = None if x is None else _ndarray_parts(x[0])
        if p_parts is None or x_parts is None or len(p_parts[0]) != 1 or not x_parts[0]:
            return ctx.default_return_type
        dtype = _promoted_result_type(ctx, p_parts[1], x_parts[1])
        if dtype is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, list(x_parts[0]), dtype)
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
