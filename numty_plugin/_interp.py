"""_interp.py — np.interp (issue 406), np.digitize and np.piecewise, answers
shaped like the query points `x`; np.histogram_bin_edges; np.trapezoid,
which integrates sampled values along an axis; np.unwrap, which keeps the
samples' shape; np.histogram2d and np.histogramdd, one axis per count of bins.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from mypy.nodes import Expression
from mypy.plugin import FunctionContext
from mypy.types import AnyType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarType, get_proper_type

from ._errors import NUMTY_SHAPE
from ._types import _dim_add_const, _dim_eq, _dims_provably_ne, _int_value, _ndarray_parts, _ndarray_type, _report_names
from ._reshape import (
    _construct_dtype, _dims_str, _dtype_fullname, _formal_pair, _is_none_type, _normalize_axis, _parse_axis_arg,
    _scalar_key,
)
from ._linalg import _dtype_base, _kind_of, _maybe_scalar, _scalar_of_dtype
from ._reductions import _promoted_result_type
from ._ops import histogram_function_hook
from ._broadcast import _display_types

_NUMERIC = ("b", "i", "u", "f", "c")


def _real(ctx: FunctionContext, name: str) -> list[int | Type] | None:
    """The sizes of a real array argument, None for anything else."""
    pair = _formal_pair(ctx, name)
    parts = _ndarray_parts(pair[0]) if pair is not None else None
    if parts is None:
        return None
    dtype_name = _dtype_fullname(parts[1])
    if dtype_name is None or _kind_of(dtype_name) not in ("b", "i", "u", "f"):
        return None
    return list(parts[0])


def interp_function_hook(ctx: FunctionContext) -> Type:
    """np.interp(x, xp, fp): the shape of `x` in float64, a float64 for a scalar `x`.

    `xp` and `fp` are the sample points and their values: two 1-D arrays
    of one length. Two literal lengths that differ are an error, two
    different names the names report. A complex `fp` gives a complex
    result: the stubs' answer.
    """
    xp, fp = _real(ctx, "xp"), _real(ctx, "fp")
    if xp is None or fp is None or len(xp) != 1 or len(fp) != 1:
        return ctx.default_return_type
    a, b = xp[0], fp[0]
    if not _dim_eq(a, b):
        if (isinstance(a, int) and isinstance(b, int)) or _dims_provably_ne(a, b):
            ctx.api.fail(
                f"interp xp and fp must have the same length (shapes {_dims_str(xp)} vs {_dims_str(fp)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        _report_names(ctx, a, b, f"interp xp and fp (shapes {_dims_str(xp)} vs {_dims_str(fp)})")
    f64 = _construct_dtype(ctx, "numpy.float64")
    x_pair = _formal_pair(ctx, "x")
    if f64 is None or x_pair is None:
        return ctx.default_return_type
    if _scalar_key(x_pair[0]) is not None:
        scalar = _scalar_of_dtype(f64)
        return scalar if scalar is not None else ctx.default_return_type
    x = _real(ctx, "x")
    if x is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, x, f64)


def digitize_function_hook(ctx: FunctionContext) -> Type:
    """np.digitize(x, bins): the shape of a real array `x`, in int64 (numpy's intp).

    A scalar, list or 0-d `x`, a complex `x` and `bins` of a known rank
    other than 1 (numpy raises for both) keep the stubs' answer.
    """
    dims = _real(ctx, "x")
    bins = _formal_pair(ctx, "bins")
    bins_parts = None if bins is None else _ndarray_parts(bins[0])
    dtype = _construct_dtype(ctx, "numpy.int64")
    if not dims or dtype is None or (bins_parts is not None and len(bins_parts[0]) != 1):
        return ctx.default_return_type
    return _ndarray_type(ctx, dims, dtype)


def piecewise_function_hook(ctx: FunctionContext) -> Type:
    """np.piecewise(x, condlist, funclist): x's shape and dtype.

    numpy fills zeros_like(x), so what the functions return is cast to
    x's dtype. An `x` that is not an array keeps the stubs' answer.
    """
    pair = _formal_pair(ctx, "x")
    parts = None if pair is None else _ndarray_parts(pair[0])
    if parts is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, list(parts[0]), parts[1])


def histogram_bin_edges_function_hook(ctx: FunctionContext) -> Type:
    """np.histogram_bin_edges(a, bins): np.histogram's edges, read the same way.

    A count of bins gives one edge more, in a's float dtype (float64 for
    integer or bool data); an array of edges keeps its own length and
    dtype. A string `bins` ("auto", "fd", ...) keeps the stubs' answer.
    """
    answer = get_proper_type(histogram_function_hook(ctx))
    if isinstance(answer, TupleType) and len(answer.items) == 2:
        return answer.items[1]
    return ctx.default_return_type


def _python_number(pair: tuple[Type, Expression | None]) -> bool:
    """Whether an argument is a Python int or float, which numpy promotes weakly."""
    proper = get_proper_type(pair[0])
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    return isinstance(proper, Instance) and proper.type.fullname in ("builtins.int", "builtins.float")


def trapezoid_function_hook(ctx: FunctionContext) -> Type:
    """np.trapezoid(y, x=None, dx=1.0, axis=-1): y's shape without `axis`.

    A float or complex `y` keeps its dtype. An integer or bool one gives
    float64, since numpy halves each pair's sum. An array `x` joins the
    promotion, when it is 1-D with y's length along `axis` or has y's
    shape. A 1-D `y` gives a scalar. These keep the stubs' answer: a 0-d
    `y`, any other `x`, a `dx` that is not a Python int or float (a numpy
    scalar promotes strongly), and an axis out of range (numpy raises).
    """
    y = _formal_pair(ctx, "y")
    parts = None if y is None else _ndarray_parts(y[0])
    if parts is None or not parts[0] or _dtype_base(parts[1]) not in _NUMERIC:
        return ctx.default_return_type
    dims, dtype = list(parts[0]), parts[1]
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    if axis == "absent":
        ax: int | None = len(dims) - 1
    elif isinstance(axis, list) and len(axis) == 1:
        ax = _normalize_axis(axis[0], len(dims))
    else:
        ax = None
    dx = _formal_pair(ctx, "dx")
    if ax is None or (dx is not None and not _python_number(dx)):
        return ctx.default_return_type
    x = _formal_pair(ctx, "x")
    if x is not None and not _is_none_type(x[0]):
        x_parts = _ndarray_parts(x[0])
        if x_parts is None or _dtype_base(x_parts[1]) not in _NUMERIC:
            return ctx.default_return_type
        x_dims = list(x_parts[0])
        along = len(x_dims) == 1 and _dim_eq(x_dims[0], dims[ax])
        same = len(x_dims) == len(dims) and all(_dim_eq(a, b) for a, b in zip(x_dims, dims))
        promoted = _promoted_result_type(ctx, x_parts[1], dtype) if along or same else None
        if promoted is None:
            return ctx.default_return_type
        dtype = promoted
    if _dtype_base(dtype) in ("b", "i", "u"):
        f64 = _construct_dtype(ctx, "numpy.float64")
        if f64 is None:
            return ctx.default_return_type
        dtype = f64
    return _maybe_scalar(ctx, dims[:ax] + dims[ax + 1 :], dtype)


def _python_float(pair: tuple[Type, Expression | None]) -> bool:
    """Whether an argument is a Python float, such as np.pi."""
    proper = get_proper_type(pair[0])
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    return isinstance(proper, Instance) and proper.type.fullname == "builtins.float"


def unwrap_function_hook(ctx: FunctionContext) -> Type:
    """np.unwrap(p, discont=None, axis=-1, period=2*pi): p's shape.

    numpy computes in result_type(diff(p), period). With a Python float
    period, the default included, float16, float32 and float64 keep their
    dtype and integer or bool `p` gives float64. These keep the stubs'
    answer: any other period (an int one keeps integer dtypes, a numpy
    scalar promotes strongly), a complex or long double `p`, a 0-d `p`
    and an axis out of range (numpy raises for the last three).
    """
    pair = _formal_pair(ctx, "p")
    parts = None if pair is None else _ndarray_parts(pair[0])
    period = _formal_pair(ctx, "period")
    if parts is None or not parts[0] or (period is not None and not _python_float(period)):
        return ctx.default_return_type
    dims, dtype = list(parts[0]), parts[1]
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    if axis != "absent" and not (
        isinstance(axis, list) and len(axis) == 1 and _normalize_axis(axis[0], len(dims)) is not None
    ):
        return ctx.default_return_type
    name = _dtype_fullname(dtype)
    if name in ("numpy.float16", "numpy.float32", "numpy.float64"):
        return _ndarray_type(ctx, dims, dtype)
    if name is None or _kind_of(name) not in ("b", "i", "u"):
        return ctx.default_return_type
    f64 = _construct_dtype(ctx, "numpy.float64")
    return ctx.default_return_type if f64 is None else _ndarray_type(ctx, dims, f64)


def _bin_count(tp: Type) -> int | Type | None:
    """A count of bins: a positive literal int or a size, else None."""
    value = _int_value(tp)
    if value is not None:
        return value if value >= 1 else None
    proper = get_proper_type(tp)
    return proper if isinstance(proper, TypeVarType) else None


def histogram2d_function_hook(ctx: FunctionContext) -> Type:
    """np.histogram2d(x, y, bins=10): `(H, xedges, yedges)`.

    H is float64, one axis per count of bins, and each edges array has one
    entry more than its count. numpy computes the edges from x and y
    stacked, so they have the promoted dtype of x and y when that is a
    float, and float64 when both are integer or bool. `bins` is one count
    for both axes or a display of two; a count is a positive literal or a
    size. Arrays of edges, complex data, and x and y of different lengths
    (numpy raises) keep the stubs' answer.
    """
    x, y = _formal_pair(ctx, "x"), _formal_pair(ctx, "y")
    x_parts = None if x is None else _ndarray_parts(x[0])
    y_parts = None if y is None else _ndarray_parts(y[0])
    if x_parts is None or y_parts is None or len(x_parts[0]) != 1 or len(y_parts[0]) != 1:
        return ctx.default_return_type
    if _dims_provably_ne(x_parts[0][0], y_parts[0][0]):
        return ctx.default_return_type
    dtype = _promoted_result_type(ctx, x_parts[1], y_parts[1])
    base = None if dtype is None else _dtype_base(dtype)
    if base in ("b", "i", "u"):
        dtype = _construct_dtype(ctx, "numpy.float64")
    elif base != "f":
        return ctx.default_return_type
    counts: list[int | Type | None] = [10, 10]
    bins = _formal_pair(ctx, "bins")
    if bins is not None:
        items = _display_types(ctx, "bins")
        counts = [_bin_count(tp) for tp in items] if items is not None else [_bin_count(bins[0])] * 2
    float64 = _construct_dtype(ctx, "numpy.float64")
    if dtype is None or float64 is None or len(counts) != 2:
        return ctx.default_return_type
    sizes = [count for count in counts if count is not None]
    if len(sizes) != 2:
        return ctx.default_return_type
    edges = [_ndarray_type(ctx, [_dim_add_const(ctx, "histogram2d", i + 1, n, 1)], dtype) for i, n in enumerate(sizes)]
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.explicit)])
    return TupleType([_ndarray_type(ctx, sizes, float64), *edges], fallback)


# A literal sample dimension above this keeps the stubs' answer for
# np.histogramdd rather than a type with that many axes.
_HISTOGRAMDD_AXES = 32


def _edges_dtype(ctx: FunctionContext, dtypes: list[Type]) -> Type | None:
    """The histogram edges' dtype: the samples' promoted float dtype, float64 for integer or bool."""
    dtype: Type | None = dtypes[0]
    for other in dtypes[1:]:
        dtype = None if dtype is None else _promoted_result_type(ctx, dtype, other)
    base = None if dtype is None else _dtype_base(dtype)
    if base in ("b", "i", "u"):
        return _construct_dtype(ctx, "numpy.float64")
    return dtype if base == "f" else None


def histogramdd_function_hook(ctx: FunctionContext) -> Type:
    """np.histogramdd(sample, bins=10): `(H, edges)`, H with one axis per sample dimension.

    The samples are an (N, D) array with a literal D, a 1-D array (D is
    1) or a display of D 1-D arrays. H is float64 with one axis per count
    of bins, and `bins` is one count for every axis or a display of D (a
    count is a positive literal or a size). The edges are a list, so its
    item has one length only when every count is the same (`int`
    otherwise), in the samples' float dtype as for histogram2d. Arrays of
    edges, complex data and a D that is not a literal keep the stubs'
    answer.
    """
    pair = _formal_pair(ctx, "sample")
    if pair is None:
        return ctx.default_return_type
    items = _display_types(ctx, "sample")
    if items is not None:
        columns = [_ndarray_parts(tp) for tp in items]
        ranks = {None if parts is None else len(parts[0]) for parts in columns}
        if not items or ranks != {1}:
            return ctx.default_return_type
        rank = len(items)
        dtypes = [parts[1] for parts in columns if parts is not None]
    else:
        parts = _ndarray_parts(pair[0])
        if parts is None or len(parts[0]) not in (1, 2):
            return ctx.default_return_type
        width = 1 if len(parts[0]) == 1 else parts[0][1]
        if not isinstance(width, int) or not 1 <= width <= _HISTOGRAMDD_AXES:
            return ctx.default_return_type
        rank, dtypes = width, [parts[1]]
    dtype = _edges_dtype(ctx, dtypes)
    counts: list[int | Type | None] = [10] * rank
    bins = _formal_pair(ctx, "bins")
    if bins is not None:
        bin_items = _display_types(ctx, "bins")
        counts = [_bin_count(tp) for tp in bin_items] if bin_items is not None else [_bin_count(bins[0])] * rank
    float64 = _construct_dtype(ctx, "numpy.float64")
    sizes = [count for count in counts if count is not None]
    if dtype is None or float64 is None or len(sizes) != rank or len(counts) != rank:
        return ctx.default_return_type
    if all(_dim_eq(size, sizes[0]) for size in sizes):
        edge: int | Type = _dim_add_const(ctx, "histogramdd", 1, sizes[0], 1)
    else:
        edge = ctx.api.named_generic_type("builtins.int", [])
    edges = ctx.api.named_generic_type("builtins.list", [_ndarray_type(ctx, [edge], dtype)])
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.explicit)])
    return TupleType([_ndarray_type(ctx, sizes, float64), edges], fallback)
