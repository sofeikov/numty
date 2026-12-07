"""_random.py — numpy.random: Generator and RandomState samplers (normal,
integers, choice, permutation, permuted, the sized and vector samplers)
and the legacy np.random.rand / randn.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS). A function-local facade import is used only for a monkeypatch
seam (_LAZY_SEAMS).
"""
from __future__ import annotations

import math

from mypy.nodes import ListExpr, StarExpr, TupleExpr
from mypy.plugin import FunctionContext, MethodContext
from mypy.types import Instance, Type, TypeVarType, UnionType, get_proper_type

from ._bindings import _value_of_rebound_name, _value_of_rebound_target
from ._errors import NUMTY_BROADCAST, NUMTY_SHAPE, _past_overload_trial
from ._types import (
    _dim_eq, _dim_str, _dim_value, _dims_provably_ne, _fold_int, _has_unpack, _int_value, _ndarray_parts,
    _ndarray_type, _report_names,
)
from ._reshape import (
    _all_positionals, _all_positionals_expanded, _check_axis, _construct_dtype, _dims_str, _dtype_fullname,
    _fold_flag, _formal_pair, _is_none_type, _is_plain_int, _known_rank_parts, _parse_axis_arg, _scalar_key,
)
from ._builders import _builder_shape, _dims_fit_intp, _explicit_dtype, _named_dtype
from ._linalg import _kind_of
from ._reductions import _display_operand


# random_sample is RandomState.random (np.random.sample and ranf name it too).
RNG_FLOAT_OPS = frozenset({"normal", "random", "random_sample", "standard_normal", "uniform"})
# Samplers whose result is `size` in float64 once a size is given: the
# parameters only have to broadcast to it (issue 412).
RNG_SIZED_FLOAT_OPS = frozenset({
    "beta", "chisquare", "exponential", "f", "gamma", "gumbel", "laplace", "logistic", "lognormal",
    "noncentral_chisquare", "pareto", "power", "rayleigh", "standard_cauchy", "standard_exponential",
    "standard_gamma", "standard_t", "triangular", "vonmises", "wald", "weibull",
})
# Integer samplers: `size` once a size is given, in the stubs' dtype
# (int64 for Generator, the platform long for RandomState).
RNG_SIZED_INT_OPS = frozenset({
    "binomial", "geometric", "hypergeometric", "logseries", "negative_binomial", "poisson", "randint", "zipf",
})
# Samplers of one vector a draw: the vector argument, and the dtype.
RNG_VECTOR_OPS = {
    "dirichlet": ("alpha", "numpy.float64"),
    "multinomial": ("pvals", "numpy.int64"),
    "multivariate_normal": ("mean", "numpy.float64"),
}
RNG_METHODS = (
    RNG_FLOAT_OPS | RNG_SIZED_FLOAT_OPS | RNG_SIZED_INT_OPS | set(RNG_VECTOR_OPS)
    | {"integers", "choice", "permutation", "permuted", "shuffle"}
)


def _parse_size_arg(ctx: FunctionContext | MethodContext) -> list[int | Type] | str | None:
    """A sampler's size=: 'absent'/'none' as _parse_axis_arg, else builder dims.

    A plain `int` member next to a size is an `int` axis, as np.zeros
    reads it: `size=(m, t)` with `t: int` is `(M, int)` (issue 412).
    `_int_size_left` says when such a size gives None, the stubs'
    answer.
    """
    pair = _formal_pair(ctx, "size")
    if pair is None:
        return "absent"
    if _is_none_type(pair[0]):
        return "none"
    dims = _builder_shape(ctx, *pair, ctx.default_return_type, shaped_stub=False)
    if dims is not None and not _dims_fit_intp(ctx, dims):
        return None
    if dims is not None and _int_size_left(ctx, dims):
        return None
    return dims


def _int_size_left(ctx: FunctionContext | MethodContext, dims: list[int | Type]) -> bool:
    """Whether a size with a plain `int` member is left to the stubs (`tuple[Any, ...]`).

    It is when every member is a plain `int` (`size=t`), and when the
    call is the whole value of a name, attribute or global bound
    elsewhere too: mypy types a name from its first binding, so `x =
    rng.standard_normal((n, 3, 4))` then `x = rng.standard_normal((n, d,
    4))` with `d: int` would refuse the second, an `int` where the first
    has `Literal[3]`. np.array keeps the stubs' answer there the same
    way (issue 360).
    """
    if not any(_is_plain_int(d) for d in dims):
        return False
    if all(_is_plain_int(d) for d in dims):
        return True
    return _value_of_rebound_name(ctx, ctx.context) or _value_of_rebound_target(ctx, ctx.context)


def _on_generator(ctx: FunctionContext | MethodContext) -> bool:
    """Whether the sampler is a numpy.random.Generator method (else RandomState or its module functions)."""
    receiver = get_proper_type(ctx.type) if isinstance(ctx, MethodContext) else None
    return isinstance(receiver, Instance) and receiver.type.fullname == "numpy.random._generator.Generator"


def _vector_refused(ctx: FunctionContext | MethodContext, op: str, formal: str, tp: Type) -> bool:
    """Report a vector argument of a rank numpy refuses; True after a report.

    multivariate_normal's mean and dirichlet's alpha must be 1-D, and so
    must RandomState's multinomial pvals. Generator's multinomial takes
    pvals of 1 or more dimensions, its leading axes broadcast, with a
    last axis above 0.
    """
    parts = _ndarray_parts(tp) or _known_rank_parts(tp)
    if parts is None or _has_unpack(parts[0]):
        return False
    dims, message = parts[0], None
    if op == "multinomial" and _on_generator(ctx):
        if not dims:
            message = "multinomial pvals must have at least 1 dimension, got shape ()"
        elif dims[-1] == 0:
            message = f"multinomial pvals must have a last axis above 0, got shape {_dims_str(dims)}"
    elif len(dims) != 1:
        message = f"{op} {formal} must be 1-D, got shape {_dims_str(dims)}"
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    return message is not None


def _rng_vector_draws(ctx: FunctionContext | MethodContext, op: str) -> Type:
    """dirichlet / multinomial / multivariate_normal: `(*size, N)` (issue 412).

    `N` is the length of the vector argument; no size is one draw,
    `(N,)`. The covariance of `multivariate_normal` is `(N, N)`: sizes
    that cannot be equal are an error, two different names the names
    report. A vector of a rank numpy refuses is an error
    (`_vector_refused`).
    """
    formal, dtype_name = RNG_VECTOR_OPS[op]
    pair = _formal_pair(ctx, formal)
    vector = _ndarray_parts(pair[0]) if pair is not None else None
    size = _parse_size_arg(ctx)
    dtype = _construct_dtype(ctx, dtype_name)
    if pair is not None and _vector_refused(ctx, op, formal, pair[0]):
        return ctx.default_return_type
    if vector is None or len(vector[0]) != 1 or size is None or dtype is None:
        return ctx.default_return_type
    n = vector[0][0]
    if op == "multivariate_normal":
        cov_pair = _formal_pair(ctx, "cov")
        cov = _ndarray_parts(cov_pair[0]) if cov_pair is not None else None
        if cov is None or len(cov[0]) != 2:
            return ctx.default_return_type
        for d in cov[0]:
            if _dim_eq(d, n):
                continue
            where = f"multivariate_normal mean and cov (shapes {_dims_str(vector[0])} vs {_dims_str(cov[0])})"
            if (isinstance(d, int) and isinstance(n, int)) or _dims_provably_ne(d, n):
                ctx.api.fail(f"{where}: cov must be ({_dim_str(n)}, {_dim_str(n)})", ctx.context, code=NUMTY_SHAPE)
                return ctx.default_return_type
            _report_names(ctx, n, d, where)
    return _ndarray_type(ctx, [*(size if isinstance(size, list) else []), n], dtype)


def _stub_array_dtype(tp: Type) -> Type | None:
    """The dtype of the stubs' answer when it is one ndarray, else None."""
    proper = get_proper_type(tp)
    if isinstance(proper, Instance) and proper.type.fullname == "numpy.ndarray" and len(proper.args) == 2:
        return proper.args[1]
    return None


# Formals of a sampler that are not parameters of its distribution.
_RNG_NON_PARAMS = frozenset({"size", "dtype", "out", "method"})


def _rng_param_shape(ctx: FunctionContext | MethodContext, op: str) -> list[int | Type] | None:
    """The broadcast shape of a sampler's array parameters, for a call with no size=.

    numpy draws one value per element of that shape (`rng.normal(mu, 1.0)`
    with `mu: F64[K]` is `(K,)`). None when no parameter is an array (one
    draw: the stubs' scalar), when one is neither an array nor a scalar
    (a list), or when the shapes cannot broadcast (after the error).
    """
    from numty_plugin import _broadcast_result

    shape: list[int | Type] | None = None
    for name, types in zip(ctx.callee_arg_names, ctx.arg_types):
        if name in _RNG_NON_PARAMS or not types:
            continue
        if len(types) != 1:
            return None
        parts = _ndarray_parts(types[0])
        if parts is None:
            if _scalar_key(types[0]) is None:
                return None
            continue
        if shape is None:
            shape = list(parts[0])
            continue
        out, cause = _broadcast_result(shape, list(parts[0]), ctx)
        if cause is not None:
            ctx.api.fail(f"{op} parameters cannot broadcast: {cause}", ctx.context, code=NUMTY_BROADCAST)
            return None
        if out is None:
            return None
        shape = out
    return shape


def _rng_unsized(ctx: FunctionContext | MethodContext, op: str, dtype: Type | None) -> Type:
    """A sampler called with no size=: the parameters' broadcast shape in `dtype`."""
    shape = _rng_param_shape(ctx, op)
    if shape is None or dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, shape, dtype)


def _rng_int_dtype(ctx: FunctionContext | MethodContext) -> Type | None:
    """An integer sampler's dtype with no size=: the array member of the stubs' answer.

    `Generator`'s stubs give `Any` there: its draws are int64.
    """
    proper = get_proper_type(ctx.default_return_type)
    members = proper.items if isinstance(proper, UnionType) else [proper]
    for member in members:
        dtype = _stub_array_dtype(member)
        if dtype is not None:
            return dtype
    receiver = get_proper_type(ctx.type) if isinstance(ctx, MethodContext) else None
    if isinstance(receiver, Instance) and receiver.type.fullname == "numpy.random._generator.Generator":
        return _construct_dtype(ctx, "numpy.int64")
    return None


def _choice_population(ctx: FunctionContext | MethodContext) -> tuple[int, str] | None:
    """choice's population and how `a` gives it: a literal int, a flat display, or a literal side.

    An array `a` is sampled along `axis` (0 when absent); RandomState
    takes a 1-D `a` only, so another rank is left to its own error.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return None
    tp, expr = pairs[0]
    value = _fold_int(expr) if expr is not None else None
    value = _int_value(tp) if value is None else value
    if value is not None:
        return value, "int"
    if isinstance(expr, (ListExpr, TupleExpr)):
        flat = not any(isinstance(item, (ListExpr, TupleExpr, StarExpr)) for item in expr.items)
        return (len(expr.items), "an empty display") if flat else None
    parts = _ndarray_parts(tp)
    if parts is None or not parts[0] or _has_unpack(parts[0]):
        return None
    dims = parts[0]
    generator = _on_generator(ctx)
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    ax = 0 if axis == "absent" else axis[0] if isinstance(axis, list) and len(axis) == 1 else None
    if (not generator and len(dims) != 1) or not isinstance(ax, int) or not -len(dims) <= ax < len(dims):
        return None
    side = dims[ax % len(dims)]
    return (side, f"shape {_dims_str(dims)} along axis {ax % len(dims)}") if isinstance(side, int) else None


def _choice_refused(ctx: FunctionContext | MethodContext) -> bool:
    """Report a choice numpy refuses for its population; True after a report.

    numpy raises ValueError for an int `a` below 1 or an empty `a`
    unless no samples are taken, and, with replace=False, for more
    samples than the population (`_choice_population`). The samples are
    1 without a size, else the product of a literal size.
    """
    size = _parse_size_arg(ctx)
    found = _choice_population(ctx)
    if size is None or found is None or (isinstance(size, list) and not all(isinstance(d, int) for d in size)):
        return False
    samples = math.prod(d for d in size if isinstance(d, int)) if isinstance(size, list) else 1
    population, given = found
    message = None
    if population <= 0 and samples != 0:
        what = "a positive a" if given == "int" else "a nonempty a"
        got = population if given == "int" else given
        message = f"choice needs {what} unless no samples are taken, got {got}"
    elif _fold_flag(_formal_pair(ctx, "replace")) is False and samples > population:
        message = f"choice cannot take {samples} samples from a population of {population} without replacement"
    if message is None:
        return False
    # Past the trial: the report failed each of the stubs' overloads.
    with _past_overload_trial(ctx):
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    return True


def rng_method_hook(ctx: FunctionContext | MethodContext, op: str) -> Type:
    if op in RNG_VECTOR_OPS:
        return _rng_vector_draws(ctx, op)
    if op in RNG_SIZED_FLOAT_OPS:
        size = _parse_size_arg(ctx)
        dtype = _construct_dtype(ctx, "numpy.float64")
        # A dtype= (float32 for the standard ones) is the stubs' to answer.
        if dtype is None or _explicit_dtype(ctx):
            return ctx.default_return_type
        if isinstance(size, str):
            return _rng_unsized(ctx, op, dtype)
        if size is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, size, dtype)
    if op in RNG_SIZED_INT_OPS:
        size = _parse_size_arg(ctx)
        if isinstance(size, str):
            return _rng_unsized(ctx, op, _rng_int_dtype(ctx))
        # randint's stubs answer `ndarray | Any` for a size=: the array member.
        dtype = _rng_int_dtype(ctx)
        if size is None or dtype is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, size, dtype)
    if op in RNG_FLOAT_OPS:
        size = _parse_size_arg(ctx)
        if isinstance(size, str) and op in ("normal", "uniform"):
            return _rng_unsized(ctx, op, _construct_dtype(ctx, "numpy.float64"))
        if not isinstance(size, list):
            return ctx.default_return_type
        # random/standard_normal take dtype= (float32/float64); normal and
        # uniform have no dtype parameter and stay float64 (issue #61).
        if op in ("random", "standard_normal"):
            named = _named_dtype(ctx)
            if named is not None:
                name = _dtype_fullname(named)
                if name not in ("numpy.float32", "numpy.float64"):
                    return ctx.default_return_type
                return _ndarray_type(ctx, size, named)
        dtype = _construct_dtype(ctx, "numpy.float64")
        if dtype is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, size, dtype)
    if op == "integers":
        size = _parse_size_arg(ctx)
        if not isinstance(size, list):
            return ctx.default_return_type
        # A dtype= is an integer or bool dtype (numpy raises for others).
        explicit = _explicit_dtype(ctx)
        dtype = _named_dtype(ctx) if explicit else _construct_dtype(ctx, "numpy.int64")
        if dtype is None or (explicit and _kind_of(_dtype_fullname(dtype) or "") not in ("i", "u", "b")):
            return ctx.default_return_type
        return _ndarray_type(ctx, size, dtype)
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    first_tp, first_expr = pairs[0]
    if op == "choice":
        if _choice_refused(ctx):
            return ctx.default_return_type
        size = _parse_size_arg(ctx)
        if size is None:
            return ctx.default_return_type
        if isinstance(size, str):
            # size=None (or omitted) means a single sample.
            size = []
        if any(not isinstance(d, (int, TypeVarType)) and not _is_plain_int(d) for d in size):
            return ctx.default_return_type
        value = _fold_int(first_expr) if first_expr is not None else None
        if value is None:
            value = _int_value(first_tp)
        if value is not None:
            dtype = _construct_dtype(ctx, "numpy.int64")
            if dtype is None:
                return ctx.default_return_type
            return _ndarray_type(ctx, size, dtype)
        parts = _ndarray_parts(first_tp)
        if parts is None:
            return ctx.default_return_type
        dims, dtype = parts
        axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
        if axis is None or axis == "none":
            return ctx.default_return_type
        if axis == "absent":
            k = 0
        else:
            if len(axis) != 1 or not isinstance(axis[0], int):
                return ctx.default_return_type
            norm = _check_axis(ctx, "choice axis", axis[0], dims)
            if norm is None:
                return ctx.default_return_type
            k = norm
        return _ndarray_type(ctx, dims[:k] + size + dims[k + 1 :], dtype)
    if op == "permutation":
        value = _fold_int(first_expr) if first_expr is not None else None
        if value is None:
            value = _int_value(first_tp)
        parts = _ndarray_parts(first_tp)
        # A scalar count that is a size (`n: N`, `x.shape[0]`) is read the way
        # np.zeros reads one; a plain `int` stays with the stubs. A list or
        # tuple is permuted, not read as a count.
        scalar = get_proper_type(first_tp)
        scalar_count = isinstance(scalar, TypeVarType) or (
            isinstance(scalar, Instance) and scalar.type.fullname == "builtins.int"
        )
        count = [value] if value is not None else None if not scalar_count else _builder_shape(
            ctx, first_tp, first_expr, ctx.default_return_type, shaped_stub=False
        )
        if count is not None and len(count) == 1 and not _is_plain_int(count[0]):
            dtype = _construct_dtype(ctx, "numpy.int64")
            if dtype is None:
                return ctx.default_return_type
            return _ndarray_type(ctx, count, dtype)
        if parts is None:
            return ctx.default_return_type
        dims, dtype = parts
        if not dims:
            ctx.api.fail(
                "permutation requires an int or at least 1 dimension, got shape ()",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        return _ndarray_type(ctx, dims, dtype)
    if op == "permuted":
        return _rng_permuted(ctx, _display_operand(ctx, pairs[0]))
    if op == "shuffle":
        _rng_shuffle_refused(ctx, pairs[0][0])
    return ctx.default_return_type


def _rng_permuted(ctx: FunctionContext | MethodContext, x: Type) -> Type:
    """rng.permuted(x, axis=None): x's shape and dtype, shuffled along `axis`.

    A 0-d `x` and an axis out of range are errors, as numpy raises for
    them. With `out=` the stubs' answer (out's type) stands.
    """
    out = _formal_pair(ctx, "out")
    parts = _ndarray_parts(x)
    if parts is None or (out is not None and not _is_none_type(out[0])):
        return ctx.default_return_type
    dims, dtype = parts
    if _has_unpack(dims):
        return ctx.default_return_type
    if not dims:
        ctx.api.fail("permuted requires at least 1 dimension, got shape ()", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
    if axis is None:
        return ctx.default_return_type
    if isinstance(axis, list):
        if len(axis) != 1 or not isinstance(axis[0], int):
            return ctx.default_return_type
        if _check_axis(ctx, "permuted axis", axis[0], dims) is None:
            return ctx.default_return_type
    return _ndarray_type(ctx, dims, dtype)


def _rng_shuffle_refused(ctx: FunctionContext | MethodContext, x: Type) -> None:
    """rng.shuffle(x, axis=0) and RandomState's shuffle(x): the stubs' None, with numpy's checks.

    numpy calls len(x), so a 0-d `x` raises TypeError; Generator's `axis`
    out of range raises AxisError. Both are errors, past mypy's overload
    trial.
    """
    parts = _ndarray_parts(x) or _known_rank_parts(x)
    if parts is None or _has_unpack(parts[0]):
        return
    dims = parts[0]
    # Past the trial: the report failed each of the stubs' overloads.
    with _past_overload_trial(ctx):
        if not dims:
            ctx.api.fail("shuffle requires at least 1 dimension, got shape ()", ctx.context, code=NUMTY_SHAPE)
            return
        axis = _parse_axis_arg(_formal_pair(ctx, "axis"))
        if isinstance(axis, list) and len(axis) == 1 and isinstance(axis[0], int):
            _check_axis(ctx, "shuffle axis", axis[0], dims)


def legacy_rand_hook(ctx: FunctionContext | MethodContext) -> Type:
    """np.random.rand/randn(*dims): shape is the dims, float64 (issue #58).

    No args is a scalar (stubs own it). Each positional is a size as
    np.zeros reads one (a negative int is an error): an int, a size TypeVar, a `.shape`
    entry (hmmlearn's `rand(n_components, n_features)`), or one item of a
    starred shape (`randn(*x.shape)`). A plain `int` is an `int` axis
    next to a size, as for a sampler's size= (_parse_size_arg,
    _int_size_left).
    """
    pairs = _all_positionals_expanded(ctx)
    if not pairs:
        return ctx.default_return_type
    dims: list[int | Type] = []
    for tp, expr in pairs:
        value = _fold_int(expr) if expr is not None else None
        if value is None:
            value = _int_value(tp)
        if value is not None:
            dims.append(value)
            continue
        if expr is None:
            # An item of a starred shape (`*x.shape`): its type is the size.
            size = _dim_value(tp)
            if not isinstance(size, TypeVarType):
                return ctx.default_return_type
            dims.append(size)
            continue
        one = _builder_shape(ctx, tp, expr, ctx.default_return_type, shaped_stub=False)
        if one is None or len(one) != 1:
            return ctx.default_return_type
        dims.append(one[0])
    if not _dims_fit_intp(ctx, dims) or _int_size_left(ctx, dims):
        return ctx.default_return_type
    dtype = _construct_dtype(ctx, "numpy.float64")
    if dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, dims, dtype)
