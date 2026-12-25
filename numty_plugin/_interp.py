"""_interp.py — np.interp (issue 406), np.digitize and np.piecewise, answers
shaped like the query points `x`; np.histogram and np.histogram_bin_edges;
np.trapezoid,
which integrates sampled values along an axis; np.unwrap, which keeps the
samples' shape; np.histogram2d and np.histogramdd, one axis per count of bins.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from mypy.nodes import Expression, ListExpr, StarExpr, TupleExpr
from mypy.plugin import FunctionContext
from mypy.types import AnyType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarType, get_proper_type

from ._dtypes import _integers_as_float
from ._errors import NUMTY_SHAPE, _past_overload_trial, _whole_arg_type
from ._types import (
    _dim_add_const, _dim_eq, _dim_str, _dims_provably_ne, _distribute_solve, _fold_int, _has_unpack, _int_value,
    _ndarray_parts, _ndarray_type, _report_names,
)
from ._reshape import (
    _all_positionals, _check_axis, _construct_dtype, _dims_str, _dtype_fullname, _dtype_kind_size, _formal_pair,
    _is_none_type, _known_rank_parts, _parse_axis_arg, _scalar_key,
)
from ._linalg import _dtype_base, _kind_of, _maybe_scalar, _scalar_of_dtype
from ._reductions import _promoted_result_type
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


def _interp_x_nonempty(tp: Type) -> bool:
    """Whether np.interp's `x` provably holds a value: a scalar, or an array of literal sides above 0.

    numpy returns an empty answer for an empty `x` before it looks at
    the sample points, so only a nonempty `x` meets an empty `xp`.
    """
    if _scalar_key(tp) is not None:
        return True
    parts = _ndarray_parts(tp)
    return parts is not None and all(isinstance(d, int) and d > 0 for d in parts[0])


def interp_function_hook(ctx: FunctionContext) -> Type:
    """np.interp(x, xp, fp): the shape of `x` in float64, a float64 for a scalar `x`.

    `xp` and `fp` are the sample points and their values: two 1-D arrays
    of one length. Two literal lengths that differ are an error, two
    different names the names report, and either of a rank other than 1
    an error; so is an empty `xp` for an `x` that holds a value
    (`_interp_x_nonempty`). A complex `fp` gives a complex result: the
    stubs' answer.
    """
    xp, fp = _real(ctx, "xp"), _real(ctx, "fp")
    for name, dims in (("xp", xp), ("fp", fp)):
        if dims is not None and len(dims) != 1 and not _has_unpack(dims):
            # numpy raises "object too deep" (or "too small depth" for 0-d).
            ctx.api.fail(
                f"interp {name} must be 1-dimensional, got shape {_dims_str(dims)}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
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
    x_pair = _formal_pair(ctx, "x")
    if a == 0 and x_pair is not None and _interp_x_nonempty(x_pair[0]):
        ctx.api.fail("interp needs at least one sample point, got xp of shape (0,)", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    f64 = _construct_dtype(ctx, "numpy.float64")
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

    A scalar, list or 0-d `x` and a complex `x` (numpy raises) keep the
    stubs' answer. `bins` of a known rank other than 1 is an error: numpy
    raises for it whatever `x` is.
    """
    dims = _real(ctx, "x")
    bins = _formal_pair(ctx, "bins")
    bins_parts = None if bins is None else _ndarray_parts(bins[0])
    if bins_parts is not None and len(bins_parts[0]) != 1:
        if not _has_unpack(bins_parts[0]):
            ctx.api.fail(
                f"digitize bins must be 1-dimensional, got shape {_dims_str(bins_parts[0])}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
        return ctx.default_return_type
    dtype = _construct_dtype(ctx, "numpy.int64")
    if not dims or dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, dims, dtype)


def _condition_count(ctx: FunctionContext, conds: tuple[Type, Expression | None], x_rank: int) -> int | None:
    """How many conditions numpy reads from piecewise's condlist, else None.

    numpy counts the entries when the first is a list or an array (a
    display of arrays, or an array of rank 2 or more by its first axis);
    otherwise, for an `x` of rank 1 or more, the whole is one condition.
    """
    tp, expr = conds
    if isinstance(expr, (ListExpr, TupleExpr)):
        if not expr.items or any(isinstance(item, (StarExpr, ListExpr, TupleExpr)) for item in expr.items):
            return None
        types = _display_types(ctx, "condlist")
        if types is None or len(types) != len(expr.items):
            return None
        if all(_ndarray_parts(item) is not None for item in types):
            return len(expr.items)
        scalar = all(isinstance(get_proper_type(item), Instance) and _scalar_key(item) is not None for item in types)
        return 1 if scalar and x_rank else None
    parts = _ndarray_parts(tp)
    if parts is None or not parts[0] or not x_rank:
        return None
    first = parts[0][0]
    return 1 if len(parts[0]) == 1 else first if isinstance(first, int) else None


def piecewise_function_hook(ctx: FunctionContext) -> Type:
    """np.piecewise(x, condlist, funclist): x's shape and dtype.

    numpy fills zeros_like(x), so what the functions return is cast to
    x's dtype. An `x` that is not an array keeps the stubs' answer. A
    display of k array conditions needs k functions, or k + 1 with the
    last for "otherwise": numpy raises ValueError for any other count of
    a funclist display, reported past the trial.
    """
    pair = _formal_pair(ctx, "x")
    conds, funcs = _formal_pair(ctx, "condlist"), _formal_pair(ctx, "funclist")
    x_known = None if pair is None else _ndarray_parts(pair[0]) or _known_rank_parts(pair[0])
    k = None if conds is None or x_known is None else _condition_count(ctx, conds, len(x_known[0]))
    funcs_expr = None if funcs is None else funcs[1]
    if k is not None and isinstance(funcs_expr, (ListExpr, TupleExpr)):
        m = len(funcs_expr.items)
        if not any(isinstance(item, StarExpr) for item in funcs_expr.items) and m not in (k, k + 1):
            with _past_overload_trial(ctx):
                ctx.api.fail(
                    f"piecewise with {k} condition(s) needs {k} or {k + 1} functions, got {m}",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
            return ctx.default_return_type
    parts = None if pair is None else _ndarray_parts(pair[0])
    if parts is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, list(parts[0]), parts[1])


def histogram_function_hook(ctx: FunctionContext, op: str = "histogram") -> Type:
    """`np.histogram(a, bins)`, its reports made past mypy's overload trial.

    The stubs have twenty overloads, by the dtypes of `a` and `weights`:
    a report inside one trial failed it, and mypy added an `[arg-type]`
    error against another (`_past_overload_trial`).
    """
    with _past_overload_trial(ctx):
        return _histogram(ctx, op)


def _weights_refused(ctx: FunctionContext, op: str, a: Type) -> bool:
    """Report `weights` of another shape than `a`, which numpy refuses; True after a report.

    numpy compares the two shapes as they are, without broadcasting, and
    raises ValueError ("weights should have the same shape as a.") when
    they differ: another rank, or a side that provably differs.
    """
    pair = _formal_pair(ctx, "weights")
    w = None if pair is None or _is_none_type(pair[0]) else _ndarray_parts(pair[0]) or _known_rank_parts(pair[0])
    parts = _ndarray_parts(a) or _known_rank_parts(a)
    if w is None or parts is None or _has_unpack(w[0]) or _has_unpack(parts[0]):
        return False
    if len(w[0]) == len(parts[0]) and not any(_dims_provably_ne(x, y) for x, y in zip(w[0], parts[0])):
        return False
    shapes = f"{_dims_str(w[0])} and {_dims_str(parts[0])}"
    ctx.api.fail(f"{op} weights must have the same shape as a, got {shapes}", ctx.context, code=NUMTY_SHAPE)
    return True


def _histogram(ctx: FunctionContext, op: str) -> Type:
    """`np.histogram(a, bins)`: `(counts, edges)` with one edge more than counts (issue 283).

    `bins` is a count (10 when left out), a 1-D array of edges or a
    display of them. The counts are int64 (numpy's `intp`), or unknown
    with `weights=` or `density=`, which make them floats. The edges of
    an array of edges have its dtype. For a count they have the dtype of
    `a` when that is a float and float64 when it is an integer or a
    bool. The answer does not depend on the overload candidate. A count
    below 1, edges of a known rank other than 1 and `weights` of another
    shape than `a` are errors, as numpy raises for them; no edges give no
    counts.
    """
    from numty_plugin import _fresh_unknown

    pairs = _all_positionals(ctx)
    if not pairs or _weights_refused(ctx, op, pairs[0][0]):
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
            ctx.api.fail(f"{op} bins must be positive, got {count}", ctx.context, code=NUMTY_SHAPE)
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
            if any(isinstance(item, (ListExpr, TupleExpr)) for item in pair[1].items):
                ctx.api.fail(f"{op} bins must be 1-dimensional, got a nested display", ctx.context, code=NUMTY_SHAPE)
                return ctx.default_return_type
            if any(isinstance(item, StarExpr) for item in pair[1].items):
                return ctx.default_return_type
            edges, edges_dtype = len(pair[1].items), any_dtype
        elif parts is not None and len(parts[0]) == 1:
            edges, edges_dtype = parts[0][0], parts[1]
        else:
            if parts is not None and len(parts[0]) > 1 and not _has_unpack(parts[0]):
                ctx.api.fail(
                    f"{op} bins must be 1-dimensional, got shape {_dims_str(parts[0])}", ctx.context, code=NUMTY_SHAPE
                )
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
        n_counts, n_edges = max(edges - 1, 0), edges
    else:
        n_counts, n_edges = _dim_add_const(ctx, "histogram", 0, edges, -1), edges
    counts_dtype: Type | None = None
    if all((found := _formal_pair(ctx, name)) is None or _is_none_type(found[0]) for name in ("weights", "density")):
        counts_dtype = _construct_dtype(ctx, "numpy.int64")
    if counts_dtype is None:
        counts_dtype = any_dtype
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    return TupleType(
        [_ndarray_type(ctx, [n_counts], counts_dtype), _ndarray_type(ctx, [n_edges], edges_dtype)], fallback
    )


def histogram_bin_edges_function_hook(ctx: FunctionContext) -> Type:
    """np.histogram_bin_edges(a, bins): np.histogram's edges, read the same way.

    A count of bins gives one edge more, in a's float dtype (float64 for
    integer or bool data); an array of edges keeps its own length and
    dtype. A string `bins` ("auto", "fd", ...) keeps the stubs' answer.
    """
    answer = get_proper_type(histogram_function_hook(ctx, "histogram_bin_edges"))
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
    shape. A 1-D `y` gives a scalar. These keep the stubs' answer: any
    other `x` and a `dx` that is not a Python int or float (a numpy scalar
    promotes strongly). An axis out of range, the default -1 of a 0-d `y`
    included, is an error, as numpy raises for it, reported past the
    trial (a report fails each of the stubs' overloads). The members of
    two unions pair index-wise.
    """
    y, x = _formal_pair(ctx, "y"), _formal_pair(ctx, "x")
    if y is None:
        return ctx.default_return_type
    if x is None:
        return _trapezoid_types(ctx, y[0], None)
    whole = [_whole_arg_type(ctx, *y), _whole_arg_type(ctx, *x)]
    dist = _distribute_solve(whole, lambda ys, xs: _trapezoid_types(ctx, ys, xs))
    return dist if dist is not None else _trapezoid_types(ctx, y[0], x[0])


def _trapezoid_types(ctx: FunctionContext, y: Type, x: Type | None) -> Type:
    """np.trapezoid for one type of `y` and of `x`."""
    parts = _ndarray_parts(y)
    if parts is None or _has_unpack(parts[0]) or _dtype_base(parts[1]) not in _NUMERIC:
        return ctx.default_return_type
    dims, dtype = list(parts[0]), parts[1]
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    ax: int | None = None
    if axis == "absent" or (isinstance(axis, list) and len(axis) == 1 and isinstance(axis[0], int)):
        with _past_overload_trial(ctx):
            ax = _check_axis(ctx, "trapezoid axis", -1 if axis == "absent" else axis[0], dims)
    dx = _formal_pair(ctx, "dx")
    if ax is None or (dx is not None and not _python_number(dx)):
        return ctx.default_return_type
    if x is not None and not _is_none_type(x):
        x_parts = _ndarray_parts(x)
        if x_parts is None or _dtype_base(x_parts[1]) not in _NUMERIC:
            return ctx.default_return_type
        x_dims = list(x_parts[0])
        if _trapezoid_x_refused(ctx, dims, ax, x_dims):
            return ctx.default_return_type
        along = len(x_dims) == 1 and _dim_eq(x_dims[0], dims[ax])
        same = len(x_dims) == len(dims) and all(_dim_eq(a, b) for a, b in zip(x_dims, dims))
        promoted = _promoted_result_type(ctx, x_parts[1], dtype) if along or same else None
        if promoted is None:
            return ctx.default_return_type
        dtype = promoted
    if _dtype_base(dtype) in ("b", "i", "u"):
        made = _integers_as_float(_dtype_fullname(dtype))
        floats = None if made is None else _construct_dtype(ctx, made)
        if floats is None:
            return ctx.default_return_type
        dtype = floats
    return _maybe_scalar(ctx, dims[:ax] + dims[ax + 1 :], dtype)


def _trapezoid_x_refused(ctx: FunctionContext, dims: list[int | Type], ax: int, x_dims: list[int | Type]) -> bool:
    """np.trapezoid: an `x` whose spacings do not broadcast with y's pairs; True after a report.

    numpy takes the spacings along the axis (a 1-D x is laid along it,
    one shorter than x; another x of y's rank is differenced along it)
    and multiplies them by y's pairs, one shorter than y along the axis.
    Two known sizes that are neither equal nor 1 raise ValueError. An x
    of another rank is left alone. Past the trial.
    """
    if _has_unpack(x_dims) or (len(x_dims) != 1 and len(x_dims) != len(dims)):
        return False
    spaced: list[int | Type] = [1] * len(dims) if len(x_dims) == 1 else list(x_dims)
    if len(x_dims) == 1:
        spaced[ax] = x_dims[0]
    for i, (a, b) in enumerate(zip(spaced, dims)):
        if not isinstance(a, int) or not isinstance(b, int):
            continue
        a, b = (max(a - 1, 0), max(b - 1, 0)) if i == ax else (a, b)
        if a != b and 1 not in (a, b):
            shapes = f"trapezoid x of shape {_dims_str(x_dims)} does not fit y of shape {_dims_str(dims)}"
            where = f"along axis {ax}: {a} spacing(s) against {b} pair(s)" if i == ax else f"at axis {i}: {a} vs {b}"
            with _past_overload_trial(ctx):
                ctx.api.fail(f"{shapes} {where}", ctx.context, code=NUMTY_SHAPE)
            return True
    return False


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
    scalar promotes strongly) and a complex or long double `p`. A 0-d `p`
    and an axis out of range are errors, as numpy raises for them,
    reported past the trial (a report fails each of the stubs' overloads).
    """
    pair = _formal_pair(ctx, "p")
    parts = None if pair is None else _ndarray_parts(pair[0])
    if parts is None or _has_unpack(parts[0]):
        return ctx.default_return_type
    dims, dtype = list(parts[0]), parts[1]
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    if not dims:
        with _past_overload_trial(ctx):
            ctx.api.fail("unwrap needs at least 1 dimension, got shape ()", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    if isinstance(axis, list) and len(axis) == 1 and isinstance(axis[0], int):
        with _past_overload_trial(ctx):
            if _check_axis(ctx, "unwrap axis", axis[0], dims) is None:
                return ctx.default_return_type
    elif axis != "absent":
        return ctx.default_return_type
    period = _formal_pair(ctx, "period")
    if period is not None and not _python_float(period):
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


def _bins_refused(ctx: FunctionContext, op: str) -> bool:
    """Report a literal count of bins below 1, which numpy refuses; True after a report.

    `bins` is one count for every axis or a display of one per axis.
    Past the trial: the report fails each of the stubs' overloads.
    """
    bins = _formal_pair(ctx, "bins")
    items = None if bins is None else _display_types(ctx, "bins")
    named = [("bins", bins[0])] if bins is not None and items is None else []
    for label, tp in named or [(f"bins[{i}]", tp) for i, tp in enumerate(items or [])]:
        value = _int_value(tp)
        if value is not None and value < 1:
            with _past_overload_trial(ctx):
                ctx.api.fail(f"{op} {label} must be positive, got {value}", ctx.context, code=NUMTY_SHAPE)
            return True
    return False


def _sample_rank_refused(ctx: FunctionContext, op: str) -> bool:
    """Report samples of a rank numpy refuses for np.histogram2d / np.histogramdd; True after a report.

    histogram2d calls len(x) and len(y) and stacks them into an (N, 2)
    sample, so an x or y that is not 1-D raises TypeError (0-d) or
    ValueError. histogramdd unpacks the shape of an array sample as
    (N, D) after making a 0-d or 1-D one 2-D, so 3 or more dimensions
    raise ValueError; a display of arrays is stacked and transposed, so
    an array of 2 or more dimensions in it does too.
    """
    message = None
    if op == "histogram2d":
        for name in ("x", "y"):
            pair = _formal_pair(ctx, name)
            parts = None if pair is None else _ndarray_parts(pair[0]) or _known_rank_parts(pair[0])
            if parts is not None and len(parts[0]) != 1 and not _has_unpack(parts[0]):
                message = f"histogram2d needs a 1-D {name}, got shape {_dims_str(parts[0])}"
                break
    else:
        pair = _formal_pair(ctx, "sample")
        items = _display_types(ctx, "sample")
        for i, tp in enumerate([] if pair is None else [pair[0]] if items is None else items):
            parts = _ndarray_parts(tp) or _known_rank_parts(tp)
            if parts is None or _has_unpack(parts[0]):
                continue
            shape = _dims_str(parts[0])
            if items is None and len(parts[0]) > 2:
                message = f"histogramdd needs a sample of at most 2 dimensions, got shape {shape}"
            elif items is not None and len(parts[0]) > 1:
                message = f"histogramdd needs sample arrays of at most 1 dimension, got shape {shape} for array {i}"
            if message is not None:
                break
    if message is None:
        return False
    # Past the trial: the report failed each of the stubs' overloads.
    with _past_overload_trial(ctx):
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    return True


def histogram2d_function_hook(ctx: FunctionContext) -> Type:
    """np.histogram2d(x, y, bins=10): `(H, xedges, yedges)`.

    H is float64, one axis per count of bins, and each edges array has one
    entry more than its count. numpy computes the edges from x and y
    stacked, so they have the promoted dtype of x and y when that is a
    float, and float64 when both are integer or bool. `bins` is one count
    for both axes or a display of two; a count is a positive literal or a
    size. Arrays of edges and complex data keep the stubs' answer; x and
    y of different lengths, an x or y that is not 1-D, and a literal
    count below 1 are errors, as numpy raises for them.
    """
    if _bins_refused(ctx, "histogram2d") or _sample_rank_refused(ctx, "histogram2d"):
        return ctx.default_return_type
    x, y = _formal_pair(ctx, "x"), _formal_pair(ctx, "y")
    x_parts = None if x is None else _ndarray_parts(x[0])
    y_parts = None if y is None else _ndarray_parts(y[0])
    if x_parts is None or y_parts is None or len(x_parts[0]) != 1 or len(y_parts[0]) != 1:
        return ctx.default_return_type
    if _dims_provably_ne(x_parts[0][0], y_parts[0][0]):
        # Past the trial: the report failed each of the stubs' overloads.
        with _past_overload_trial(ctx):
            ctx.api.fail(
                f"histogram2d x and y must have the same length, got {_dim_str(x_parts[0][0])} "
                f"and {_dim_str(y_parts[0][0])}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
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
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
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
    answer; a literal count below 1 and samples of a rank numpy refuses
    (`_sample_rank_refused`) are errors, as numpy raises for them.
    """
    pair = _formal_pair(ctx, "sample")
    if pair is None or _bins_refused(ctx, "histogramdd") or _sample_rank_refused(ctx, "histogramdd"):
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
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    return TupleType([_ndarray_type(ctx, sizes, float64), edges], fallback)
