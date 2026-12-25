"""_matrix.py — square-matrix builders and readers on symbolic shapes:
eye/identity, diag/diagflat/diagonal (and linalg.diagonal/trace), outer, cov and
corrcoef (issue #330), linalg.multi_dot and linalg.tensorinv. Top-level
imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS). A function-local facade import is used only for a monkeypatch
seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from mypy.nodes import ARG_NAMED, ARG_POS, CallExpr, Expression, ListExpr, StarExpr, TupleExpr
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext
from mypy.types import AnyType, CallableType, FunctionLike, Instance, Type, TypeOfAny, TypeVarType, get_proper_type

from ._errors import NUMTY_AXIS, NUMTY_SHAPE, _past_overload_trial, _swallowed
from ._memo import expression_type
from ._types import (
    _dim_add2, _dim_add_const, _dim_eq, _distribute_solve, _has_unpack, _int_value, _ndarray_parts, _ndarray_type,
)
from ._reshape import (
    _check_axis,
    _all_positionals, _construct_dtype, _dims_str, _dtype_fullname, _dtype_kind_size, _fold_flag, _formal_pair,
    _int_or_none,
    _is_none_type, _known_rank_parts, _picture_complete,
)
from ._builders import _builder_shape, _explicit_dtype, _fold_single, _named_dtype, _unknown_dtype
from ._matmul import (
    _matmul_names_report, _matmul_promoted, _matmul_result, _promoted_scalar, _report_contracted, _two_arrays,
)
from ._matmul import outer_function_hook as _outer_literal_hook
from ._linalg import _maybe_scalar, _same_kind_out
from ._reductions import _flatten_total_dim, _promoted_result_type, _reduction_out_dtype
from ._ops import _hook_pair, _rank_check_hook


def _size_arg(
    ctx: FunctionContext, pair: tuple[Type, Expression | None]
) -> int | Type | None:
    """One builder size (eye's N or M, identity's n), else None to bail.

    A literal folds to an int; otherwise the size is read like a 1-d
    builder shape: a size TypeVar (`X.shape[1]`), arithmetic over sizes
    (`k + 1`), or a plain `int` that stays `int`.
    """
    value = _fold_single(pair)
    if value is not None:
        return value
    tp, expr = pair
    if isinstance(expr, (TupleExpr, ListExpr, StarExpr)):
        return None
    dims = _builder_shape(ctx, tp, expr, ctx.default_return_type, shaped_stub=False)
    if dims is None or len(dims) != 1:
        return None
    return dims[0]


def _first_size(ctx: FunctionContext, formal: str) -> int | Type | None:
    """The first size of eye or identity, by position or by name, else None to bail."""
    pairs = _all_positionals(ctx)
    pair = pairs[0] if pairs else _formal_pair(ctx, formal)
    return None if pair is None else _size_arg(ctx, pair)


def _builder_dtype(ctx: FunctionContext) -> Type | None:
    """eye/identity dtype: the named dtype=, else the stubs' own, else float64.

    A dtype= the plugin cannot name (`x.dtype`) is still resolved by the
    stubs; only their shape is lost on a symbolic size, so their dtype
    is reused.
    """
    if not _explicit_dtype(ctx):
        return _construct_dtype(ctx, "numpy.float64")
    named = _named_dtype(ctx) or _unknown_dtype(ctx)
    if named is not None:
        return named
    default = get_proper_type(ctx.default_return_type)
    if isinstance(default, Instance) and len(default.args) == 2:
        if _dtype_kind_size(default.args[1]) is not None:
            return default.args[1]
    return None


def _square_builder(ctx: FunctionContext, op: str, n: int | Type, m: int | Type) -> Type:
    if (isinstance(n, int) and n < 0) or (isinstance(m, int) and m < 0):
        ctx.api.fail(
            f"{op} dimensions must be non-negative, got {_dims_str([n, m])}",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    dtype = _builder_dtype(ctx)
    if dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, [n, m], dtype)


def eye_function_hook(ctx: FunctionContext) -> Type:
    """np.eye(N, M=None, k=0): (N, M), or (N, N) without M; k never resizes.

    N and M may be literals, size TypeVars or arithmetic over sizes, so
    `np.eye(X.shape[1])` is (d, d) and `np.eye(k + 1)` is (d+1, d+1).
    """
    n = _first_size(ctx, "N")
    if n is None:
        return ctx.default_return_type
    m_pair = _formal_pair(ctx, "M")
    if m_pair is None or _is_none_type(m_pair[0]):
        m: int | Type | None = n
    else:
        m = _size_arg(ctx, m_pair)
    if m is None:
        return ctx.default_return_type
    return _square_builder(ctx, "eye", n, m)


def identity_function_hook(ctx: FunctionContext) -> Type:
    """np.identity(n): (n, n), with eye's size rules (issue #58, #330)."""
    n = _first_size(ctx, "n")
    if n is None:
        return ctx.default_return_type
    return _square_builder(ctx, "identity", n, n)


def _offset(ctx: FunctionContext | MethodContext, name: str, index: int) -> int | None:
    """A literal diagonal offset (k= / offset=), 0 when absent, else None."""
    if isinstance(ctx, FunctionContext):
        found = _hook_pair(ctx, "v" if name == "k" else "a", name, index)
        if isinstance(found, str):
            return None
    else:
        found = _formal_pair(ctx, name)
    value = _int_or_none(found)
    if value is None:
        return 0
    return value if isinstance(value, int) else None


def _diagonal_length(
    ctx: FunctionContext | MethodContext, op: str, n: int | Type, m: int | Type, k: int
) -> int | Type:
    """Length of the k-th diagonal of an (n, m) matrix.

    Literal sizes give numpy's exact count (0 when the offset leaves
    the matrix). A square (n, n) main diagonal is n. Anything else
    (non-square symbolic sizes, an offset on a symbolic size) is
    min(...) clamped at 0, which the dim algebra cannot spell: a fresh
    unknown.
    """
    from numty_plugin import _fresh_unknown
    if isinstance(n, int) and isinstance(m, int):
        rows, cols = (n, m - k) if k >= 0 else (n + k, m)
        return max(0, min(rows, cols))
    if k == 0 and _dim_eq(n, m):
        return n
    return _fresh_unknown(ctx, op, 0)


def _diag_solve(ctx: FunctionContext, array: Type) -> Type:
    parts = _ndarray_parts(array)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    k = _offset(ctx, "k", 1)
    if k is None:
        return ctx.default_return_type
    if len(dims) == 1:
        # A vector becomes the k-th diagonal of a square (n+|k|, n+|k|).
        size = dims[0] if k == 0 else _dim_add_const(ctx, "diag", 0, dims[0], abs(k))
        return _ndarray_type(ctx, [size, size], dtype)
    if len(dims) == 2:
        return _ndarray_type(ctx, [_diagonal_length(ctx, "diag", dims[0], dims[1], k)], dtype)
    return ctx.default_return_type


def diag_function_hook(ctx: FunctionContext) -> Type:
    """np.diag: 1-d (n,) -> (n, n); 2-d (n, m) -> its k-th diagonal.

    Other known ranks always raise (issue #183).
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    try:
        # A union (`F64[N] | F64[N, N]`) is answered per member (issue 414).
        dist = _distribute_solve([pairs[0][0]], lambda t: _diag_member(ctx, t))
        return dist if dist is not None else _diag_member(ctx, pairs[0][0])
    except Exception:
        _swallowed(ctx, "diag_function_hook")
        return ctx.default_return_type


def diagflat_function_hook(ctx: FunctionContext) -> Type:
    """np.diagflat(v, k=0): v flattened onto the k-th diagonal of a square.

    (N, K) gives (N*K, N*K) and k=2 adds 2 to both sizes, in v's dtype.
    A list and a non-literal k keep the stubs' answer.
    """
    try:
        pairs = _all_positionals(ctx)
        parts = _ndarray_parts(pairs[0][0]) if pairs else None
        k = _offset(ctx, "k", 1)
        total = None if parts is None or k is None else _flatten_total_dim(ctx, list(parts[0]), "diagflat")
        if parts is None or k is None or total is None:
            return ctx.default_return_type
        size = total if k == 0 else _dim_add_const(ctx, "diagflat", 0, total, abs(k))
        return _ndarray_type(ctx, [size, size], parts[1])
    except Exception:
        _swallowed(ctx, "diagflat_function_hook")
        return ctx.default_return_type


def _diag_member(ctx: FunctionContext, array: Type) -> Type:
    """np.diag of one array type: the rank check, then the solve."""
    if not _rank_check_hook(ctx, array, "diag", min_rank=1, max_rank=2):
        return ctx.default_return_type
    return _diag_solve(ctx, array)


def _diagonal_solve(ctx: FunctionContext | MethodContext, array: Type, first: int) -> Type:
    """diagonal: drop axis1/axis2 and append the diagonal's length.

    `first` is the positional index of offset (1 for np.diagonal(a, ...),
    0 for a.diagonal(...)). Out-of-range or equal axes always raise.
    """
    parts = _ndarray_parts(array)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    if len(dims) < 2:
        return ctx.default_return_type
    if isinstance(ctx, FunctionContext) and not _picture_complete(ctx, "a"):
        return ctx.default_return_type
    k = _offset(ctx, "offset", first)
    if k is None:
        return ctx.default_return_type
    axes: list[int] = []
    for name, index, default in (("axis1", first + 1, 0), ("axis2", first + 2, 1)):
        found = (
            _hook_pair(ctx, "a", name, index) if isinstance(ctx, FunctionContext) else _formal_pair(ctx, name)
        )
        if isinstance(found, str):
            return ctx.default_return_type
        value = _int_or_none(found)
        if value is None:
            value = default
        if not isinstance(value, int):
            return ctx.default_return_type
        norm = _check_axis(ctx, f"diagonal {name}", value, dims)
        if norm is None:
            return ctx.default_return_type
        axes.append(norm)
    if axes[0] == axes[1]:
        ctx.api.fail(
            f"diagonal axis1 and axis2 cannot be the same (both {axes[0]})",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return ctx.default_return_type
    length = _diagonal_length(ctx, "diagonal", dims[axes[0]], dims[axes[1]], k)
    rest = [d for i, d in enumerate(dims) if i not in axes]
    return _ndarray_type(ctx, [*rest, length], dtype)


def diagonal_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    # Past the trial: the stubs overload np.diagonal by rank, and the
    # report failed each item, so mypy added an [arg-type] on top.
    with _past_overload_trial(ctx):
        if not _rank_check_hook(ctx, pairs[0][0], "diagonal", min_rank=2):
            return ctx.default_return_type
    try:
        return _diagonal_solve(ctx, pairs[0][0], 1)
    except Exception:
        _swallowed(ctx, "diagonal_function_hook")
        return ctx.default_return_type


def diagonal_method_hook(ctx: MethodContext) -> Type:
    if not _rank_check_hook(ctx, ctx.type, "diagonal", min_rank=2):
        return ctx.default_return_type
    try:
        return _diagonal_solve(ctx, ctx.type, 0)
    except Exception:
        _swallowed(ctx, "diagonal_method_hook")
        return ctx.default_return_type


def _outer_size(ctx: FunctionContext, dims: list[int | Type], index: int) -> int | Type | None:
    """np.outer ravels each operand: a vector keeps its size, else the product."""
    if len(dims) == 1:
        return dims[0]
    return _flatten_total_dim(ctx, dims, "outer")


def outer_function_hook(ctx: FunctionContext) -> Type:
    """np.outer(a, b): (a.size, b.size), each operand raveled.

    Literal shapes keep their solver (_matmul); symbolic ones give
    (n, m) for vectors and the size product for higher ranks.
    """
    pair = _two_arrays(ctx)
    if pair is None:
        return ctx.default_return_type
    parts_a, parts_b = _ndarray_parts(pair[0]), _ndarray_parts(pair[1])
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    if all(isinstance(d, int) for d in [*dims_a, *dims_b]):
        return _outer_literal_hook(ctx)
    size_a = _outer_size(ctx, dims_a, 0)
    size_b = _outer_size(ctx, dims_b, 1)
    if size_a is None or size_b is None:
        return ctx.default_return_type
    return _matmul_promoted(ctx, [size_a, size_b], dtype_a, dtype_b)


def linalg_outer_function_hook(ctx: FunctionContext) -> Type:
    """np.linalg.outer(x1, x2): (n, m) for two vectors, as np.outer gives.

    numpy raises for any other rank (np.outer ravels instead), so those
    keep the stubs' answer.
    """
    pair = _two_arrays(ctx)
    parts = None if pair is None else (_ndarray_parts(pair[0]), _ndarray_parts(pair[1]))
    if parts is None or parts[0] is None or parts[1] is None or len(parts[0][0]) != 1 or len(parts[1][0]) != 1:
        return ctx.default_return_type
    return outer_function_hook(ctx)


Operand = tuple[list[int | Type], Type]


def _multi_dot_operands(ctx: FunctionContext | FunctionSigContext) -> list[Operand] | None:
    """The (dims, dtype) of each array of np.linalg.multi_dot([...]), None to leave the call to the stubs.

    `arrays` must be a list or tuple display of two arrays or more,
    the first and the last 1-D or 2-D and the rest 2-D, as numpy asks
    (with two arrays it calls np.dot, which takes any rank: those keep
    the stubs' answer). `out=` keeps the stubs' answer too.
    """
    call = ctx.context
    if not isinstance(call, CallExpr) or len(call.args) != 1 or call.arg_names[0] not in (None, "arrays"):
        return None
    display = call.args[0]
    if call.arg_kinds[0] not in (ARG_POS, ARG_NAMED) or not isinstance(display, (ListExpr, TupleExpr)):
        return None
    if len(display.items) < 2 or any(isinstance(item, StarExpr) for item in display.items):
        return None
    operands: list[Operand] = []
    for item in display.items:
        with ctx.api.msg.filter_errors():
            parts = _ndarray_parts(expression_type(ctx.api, item))
        if parts is None:
            return None
        operands.append((list(parts[0]), parts[1]))
    ends = (len(operands[0][0]), len(operands[-1][0]))
    if any(rank not in (1, 2) for rank in ends) or any(len(dims) != 2 for dims, _ in operands[1:-1]):
        return None
    return operands


def _multi_dot_chain(
    ctx: FunctionContext | FunctionSigContext, operands: list[Operand]
) -> tuple[list[int | Type] | None, str | None, list[tuple[int | Type, int | Type, str]]]:
    """matmul folded over the arrays, a 1-D first array a row and a 1-D last one a column.

    Returns the product's dims (None to bail), the message of a provable
    mismatch, and the contracted pairs of different names, each the
    `[numty-names]` report that `@` makes. The order numpy multiplies
    in changes neither.
    """
    dims = operands[0][0]
    named: list[tuple[int | Type, int | Type, str]] = []
    for index in range(1, len(operands)):
        right = operands[index][0]
        where = f"(arrays[{index - 1}] and arrays[{index}])"
        if _matmul_names_report(ctx, dims, right):
            named.append((dims[-1], right[0], f"multi_dot inner dimensions {where}"))
        product, message = _matmul_result(dims, right, None)
        if message is not None:
            return None, f"multi_dot{message.removeprefix('matmul')} {where}", named
        if product is None:
            return None, None, named
        dims = product
    return dims, None, named


def _multi_dot_refused(ctx: FunctionContext) -> str | None:
    """What numpy refuses in a display of multi_dot arrays, else None.

    Fewer than two arrays raise ValueError. From three, the first and the
    last must be 1-D or 2-D and the rest 2-D (LinAlgError); two go to
    np.dot, which takes any rank.
    """
    call = ctx.context
    if not isinstance(call, CallExpr) or len(call.args) != 1 or call.arg_names[0] not in (None, "arrays"):
        return None
    display = call.args[0]
    if call.arg_kinds[0] not in (ARG_POS, ARG_NAMED) or not isinstance(display, (ListExpr, TupleExpr)):
        return None
    if any(isinstance(item, StarExpr) for item in display.items):
        return None
    if len(display.items) < 2:
        return f"multi_dot needs at least two arrays, got {len(display.items)}"
    if len(display.items) == 2:
        return None
    last = len(display.items) - 1
    for i, item in enumerate(display.items):
        with ctx.api.msg.filter_errors():
            parts = _ndarray_parts(expression_type(ctx.api, item)) or _known_rank_parts(
                expression_type(ctx.api, item)
            )
        if parts is None or _has_unpack(parts[0]):
            continue
        ranks = (1, 2) if i in (0, last) else (2,)
        if len(parts[0]) not in ranks:
            where = "first and last arrays 1-D or 2-D" if i in (0, last) else "arrays between the ends 2-D"
            return f"multi_dot needs the {where}, got shape {_dims_str(list(parts[0]))} for array {i}"
    return None


def multi_dot_function_hook(ctx: FunctionContext) -> Type:
    """np.linalg.multi_dot(arrays): the product of the chain, in the promoted dtype.

    (n, k) @ (k, m) @ (m, p) is (n, p); a 1-D first array drops the
    row axis, a 1-D last one the column axis, and both give a scalar.
    A count or a rank numpy refuses is an error, past the trial.
    """
    try:
        refused = _multi_dot_refused(ctx)
        if refused is not None:
            with _past_overload_trial(ctx):
                ctx.api.fail(refused, ctx.context, code=NUMTY_SHAPE)
            return ctx.default_return_type
        operands = _multi_dot_operands(ctx)
        if operands is None:
            return ctx.default_return_type
        dims, message, named = _multi_dot_chain(ctx, operands)
        for x, y, where in named:
            _report_contracted(ctx, x, y, where)
        if message is not None:
            ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
            return ctx.default_return_type
        if dims is None:
            return ctx.default_return_type
        dtype = operands[0][1]
        for _, other in operands[1:]:
            parts = _ndarray_parts(_matmul_promoted(ctx, [], dtype, other))
            if parts is None:
                return ctx.default_return_type
            dtype = parts[1]
        return _ndarray_type(ctx, dims, dtype) if dims else _promoted_scalar(ctx, dtype, dtype)
    except Exception:
        _swallowed(ctx, "multi_dot_function_hook")
        return ctx.default_return_type


def multi_dot_signature_hook(ctx: FunctionSigContext) -> FunctionLike:
    """np.linalg.multi_dot: `arrays` widened to Any where the function hook makes a report.

    The report fails each overload mypy tries, and its fallback would
    add an `[arg-type]` error against the first one, as for np.dot
    (issue 364). Every other call keeps the stubs' signature.
    """
    sig = ctx.default_signature
    try:
        operands = None if not isinstance(sig, CallableType) else _multi_dot_operands(ctx)
        if not isinstance(sig, CallableType) or operands is None:
            return sig
        _, message, named = _multi_dot_chain(ctx, operands)
        if message is None and not named:
            return sig
        arg_types = zip(sig.arg_names, sig.arg_types)
        return sig.copy_modified(
            arg_types=[AnyType(TypeOfAny.explicit) if name == "arrays" else tp for name, tp in arg_types]
        )
    except Exception:
        _swallowed(ctx, "multi_dot_signature_hook")
        return sig


def linalg_tensorinv_function_hook(ctx: FunctionContext) -> Type:
    """np.linalg.tensorinv(a, ind=2): a.shape[ind:] + a.shape[:ind], in inv's dtype.

    numpy inverts `a` as a (prod(a.shape[:ind]), prod(a.shape[ind:]))
    matrix, so the two products must be equal: two that are not shown
    to be, an `ind` that is not a literal int from 1 to a's rank minus 1,
    and float16 (which linalg refuses) keep the stubs' answer.
    """
    try:
        pairs = _all_positionals(ctx)
        parts = _ndarray_parts(pairs[0][0]) if pairs else None
        ind_pair = _formal_pair(ctx, "ind")
        ind = 2 if ind_pair is None else _int_value(ind_pair[0])
        if parts is None or ind is None or not 0 < ind < len(parts[0]):
            return ctx.default_return_type
        dims, dtype = list(parts[0]), parts[1]
        rows = _flatten_total_dim(ctx, dims[:ind], "tensorinv")
        cols = _flatten_total_dim(ctx, dims[ind:], "tensorinv")
        out = None if _dtype_fullname(dtype) == "numpy.float16" else _same_kind_out(ctx, dtype)
        if rows is None or cols is None or not _dim_eq(rows, cols) or out is None:
            return ctx.default_return_type
        return _ndarray_type(ctx, dims[ind:] + dims[:ind], out)
    except Exception:
        _swallowed(ctx, "linalg_tensorinv_function_hook")
        return ctx.default_return_type


def vander_function_hook(ctx: FunctionContext) -> Type:
    """np.vander(x, N=None): (len(x), N), N defaulting to len(x).

    numpy fills an array of promote_types(x.dtype, int), so bool and
    int32 give int64 and float32 gives float64. N is read like eye's N;
    a negative literal N always raises, and so does an x that is not 1-D.
    """
    x_pair = _formal_pair(ctx, "x")
    known = None if x_pair is None else _ndarray_parts(x_pair[0]) or _known_rank_parts(x_pair[0])
    if known is not None and not _has_unpack(known[0]) and len(known[0]) != 1:
        with _past_overload_trial(ctx):
            ctx.api.fail(f"vander needs a 1-D x, got shape {_dims_str(list(known[0]))}", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    parts = None if x_pair is None else _ndarray_parts(x_pair[0])
    if parts is None or len(parts[0]) != 1:
        return ctx.default_return_type
    try:
        n_pair = _formal_pair(ctx, "N")
        cols = parts[0][0] if n_pair is None or _is_none_type(n_pair[0]) else _size_arg(ctx, n_pair)
        int64 = _construct_dtype(ctx, "numpy.int64")
        dtype = None if int64 is None else _promoted_result_type(ctx, parts[1], int64)
        if cols is None or dtype is None:
            return ctx.default_return_type
        if isinstance(cols, int) and cols < 0:
            ctx.api.fail(f"vander N must be non-negative, got {cols}", ctx.context, code=NUMTY_SHAPE)
            return ctx.default_return_type
        return _ndarray_type(ctx, [parts[0][0], cols], dtype)
    except Exception:
        _swallowed(ctx, "vander_function_hook")
        return ctx.default_return_type


def _cov_dtype(ctx: FunctionContext, dtype: Type) -> Type | None:
    """np.cov computes in result_type(m, float64): complex stays complex128."""
    if _explicit_dtype(ctx):
        return _named_dtype(ctx)
    ks = _dtype_kind_size(dtype)
    if ks is None:
        return None
    kind, size = ks
    if kind in ("b", "i", "u") or (kind == "f" and size <= 8):
        return _construct_dtype(ctx, "numpy.float64")
    if kind == "c" and size <= 16:
        return _construct_dtype(ctx, "numpy.complex128")
    return None


def _cov_parts(ctx: FunctionContext, first: str, op: str) -> tuple[list[int | Type], Type] | None:
    """np.cov's and np.corrcoef's (dims, dtype): rows are variables, so
    (d, n) -> (d, d); rowvar=False reads columns, so (n, d) -> (d, d).

    A vector is one variable: (), and numpy squeezes the result, so a
    literal single variable is () as well. A `y=` adds its variables,
    read the same way, after m's: `np.cov(v, w)` of two vectors is
    (2, 2), in the dtype of both. A non-literal rowvar, a `y` numty does
    not track, and ranks above 2 (which raise) are None, left to the
    stubs or the rank check.
    """
    pairs = _all_positionals(ctx)
    if not pairs or not _rank_check_hook(ctx, pairs[0][0], op, max_rank=2):
        return None
    if not _picture_complete(ctx, first):
        return None
    y_pair = _hook_pair(ctx, first, "y", 1)
    if isinstance(y_pair, str):
        return None
    y_parts = None if y_pair is None or _is_none_type(y_pair[0]) else _ndarray_parts(y_pair[0])
    if y_pair is not None and not _is_none_type(y_pair[0]) and (y_parts is None or len(y_parts[0]) > 2):
        return None
    rowvar_pair = _hook_pair(ctx, first, "rowvar", 2)
    if isinstance(rowvar_pair, str):
        return None
    rowvar = True if rowvar_pair is None else _fold_flag(rowvar_pair)
    parts = None if rowvar is None else _ndarray_parts(pairs[0][0])
    if parts is None:
        return None
    dims, dtype = parts
    if y_parts is not None:
        dtype = _promoted_result_type(ctx, dtype, y_parts[1])
    out_dtype = None if dtype is None else _cov_dtype(ctx, dtype)
    if out_dtype is None or isinstance(get_proper_type(out_dtype), AnyType):
        return None
    size = 1 if len(dims) < 2 else dims[0] if rowvar else dims[1]
    if y_parts is not None and size != 0:
        # numpy returns (0, 0) for an m of no variables before reading y,
        # and does not transpose a y of one row: one variable.
        y_dims = y_parts[0]
        one = len(y_dims) < 2 or (not rowvar and isinstance(y_dims[0], int) and y_dims[0] == 1)
        size = _dim_add2(ctx, op, 0, size, 1 if one else y_dims[0] if rowvar else y_dims[1])
    elif isinstance(size, int) and size == 1:
        return [], out_dtype
    if not isinstance(size, (int, TypeVarType)):
        return None
    return [size, size], out_dtype


def cov_function_hook(ctx: FunctionContext) -> Type:
    """np.cov(m): (d, d) for d variables, () for one (`_cov_parts`)."""
    try:
        parts = _cov_parts(ctx, "m", "cov")
        return ctx.default_return_type if parts is None else _ndarray_type(ctx, *parts)
    except Exception:
        _swallowed(ctx, "cov_function_hook")
        return ctx.default_return_type


def corrcoef_function_hook(ctx: FunctionContext) -> Type:
    """np.corrcoef(x): np.cov's (d, d); one variable is a numpy scalar.

    numpy divides the 0-d covariance by itself there, which gives a
    scalar, not a 0-d array (`_cov_parts`).
    """
    try:
        parts = _cov_parts(ctx, "x", "corrcoef")
        return ctx.default_return_type if parts is None else _maybe_scalar(ctx, *parts)
    except Exception:
        _swallowed(ctx, "corrcoef_function_hook")
        return ctx.default_return_type


def _last_two_axes(ctx: FunctionContext, op: str) -> tuple[list[int | Type], Type, int] | None:
    """The sizes, dtype and literal `offset` of linalg.diagonal/trace's `x`, else None.

    Rank below 2 (numpy raises) is reported past mypy's overload trial,
    which the report failed (`_past_overload_trial`). An offset that is
    not a literal int is None.
    """
    pairs = _all_positionals(ctx)
    parts = _ndarray_parts(pairs[0][0]) if pairs else None
    offset = _int_or_none(_formal_pair(ctx, "offset"))
    if parts is not None and len(parts[0]) < 2:
        with _past_overload_trial(ctx):
            _rank_check_hook(ctx, pairs[0][0], f"linalg.{op}", min_rank=2)
        return None
    if parts is None or len(parts[0]) < 2 or isinstance(offset, (str, bool)):
        return None
    return list(parts[0]), parts[1], offset or 0


def linalg_diagonal_function_hook(ctx: FunctionContext) -> Type:
    """np.linalg.diagonal(x, offset=0): the diagonals of the last two axes.

    The batch axes stay and the diagonal's length follows them, as for
    np.diagonal(x, offset, axis1=-2, axis2=-1).
    """
    try:
        found = _last_two_axes(ctx, "diagonal")
        if found is None:
            return ctx.default_return_type
        dims, dtype, k = found
        return _ndarray_type(ctx, [*dims[:-2], _diagonal_length(ctx, "diagonal", dims[-2], dims[-1], k)], dtype)
    except Exception:
        _swallowed(ctx, "linalg_diagonal_function_hook")
        return ctx.default_return_type


def linalg_trace_function_hook(ctx: FunctionContext) -> Type:
    """np.linalg.trace(x, offset=0): one sum per matrix of the last two axes.

    The batch axes stay (a scalar for one matrix), in sum's dtype. A
    `dtype=` keeps the stubs' answer.
    """
    try:
        found = _last_two_axes(ctx, "trace")
        dtype_pair = _formal_pair(ctx, "dtype")
        if found is None or (dtype_pair is not None and not _is_none_type(dtype_pair[0])):
            return ctx.default_return_type
        dims, dtype, _ = found
        out = _reduction_out_dtype(ctx, "sum", dtype)
        return ctx.default_return_type if out is None else _maybe_scalar(ctx, dims[:-2], out)
    except Exception:
        _swallowed(ctx, "linalg_trace_function_hook")
        return ctx.default_return_type
