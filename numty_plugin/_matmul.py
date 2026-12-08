"""_matmul.py — matmul/dot/tensordot. (Phase 5, #199). Top-level imports go to
earlier layers only (order in tests/test_layout.py, _LAYERS). A function-
local facade import is used only for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

from mypy.nodes import ARG_POS, CallExpr, Expression, ListExpr, MemberExpr, NameExpr, OpExpr, TupleExpr, Var
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext, MethodSigContext
from mypy.types import (
    AnyType, CallableType, FunctionLike, Type, TypeOfAny, TypeVarType, UnionType, UnpackType, get_proper_type,
)

from ._errors import NUMTY_AXIS, NUMTY_SHAPE, _quiet_type, _swallowed
from ._forms import _form_has_unknown, _forms_provably_ne, _is_unknown_fullname
from ._unknowns import _is_one_size_unknown, _is_same_unknown
from ._exprs import _expr_str

from ._types import (
    _int_value, _dim_eq, _dims_provably_ne, _dim_str, _reshape_total_form, _fold_int,
    _ndarray_parts, _has_unpack, _ndarray_type, _mul_dims,
)
from ._reshape import (
    _fail_axis, _all_positionals, _dims_str, _dtype_fullname, _formal_pair, _promote_dtypes, _scalar_key,
)
from ._builders import (
    _has_mixed_operand,
)
from ._reductions import (
    _promoted_result_type,
)
from ._reshape import (
    _construct_dtype, _is_plain_int, _known_rank_parts, _mixed_parts,
)
from ._linalg import (
    _scalar_of_dtype,
)
from ._types import (
    _mask_counts_differ, _named_sizes_differ, _names_enabled, _report_mask_names, _report_names,
    _parts_or_unpack, _split_flat, _union_members, _union_results, _unknown_offset, _unpack_shape,
)
from ._broadcast_core import (
    _broadcast_clash, _report_run_doubts, _settle_broadcast, _solve_broadcast,
)
from ._repairs import _message_count, _operand_exprs, _repair_note
from ._rules import Doubt, Known, Refused, _sr
from ._types import _rule_dim, _rule_size, _same_own_size
from ._reshape import (
    _mixed_result,
)

def _matmul_inner(x: int | Type, y: int | Type) -> tuple[bool, str | None]:
    """(match, error) for inner dims: match on equality, error when both
    ints differ or linear forms are provably unequal (N vs N-1 from
    np.diff, N vs N+2 from pad, issue #32), and (False, None) to bail
    on anything unprovable. A plain `int` (dynamic) dim is assumed to
    match: it never reaches the output, and unknown is not an error."""
    if _dim_eq(x, y) or _is_plain_int(x) or _is_plain_int(y):
        return True, None
    if isinstance(x, int) and isinstance(y, int):
        return False, f"matmul inner dimensions disagree: {x} vs {y}"
    if _dims_provably_ne(x, y):
        return False, f"matmul inner dimensions disagree: {_dim_str(x)} vs {_dim_str(y)}"
    return False, None


def _contracted_pair(
    a: list[int | Type], b: list[int | Type]
) -> tuple[int | Type, int | Type] | None:
    """The (left, right) dims a matmul contracts, None for a 0-d operand or a `*Ts` in their place."""
    if not a or not b:
        return None
    pair = a[-1], (b[0] if len(b) == 1 else b[-2])
    return None if any(isinstance(d, UnpackType) for d in pair) else pair


def _contraction_parts(
    left: Type, right: Type
) -> tuple[tuple[list[int | Type], Type] | None, tuple[list[int | Type], Type] | None]:
    """`_operand_parts`, with a `*Ts` shape read as itself (issue 411)."""
    parts_a, parts_b = _operand_parts(left, right)
    return parts_a or _parts_or_unpack(left), parts_b or _parts_or_unpack(right)


def _names_contracted(x: int | Type, y: int | Type) -> bool:
    """Whether a contracted pair is a `[numty-names]` report (issue 326).

    Two different names (`H` against `K`, a forgotten `.T`), a selection
    count against a name, or one unknown against itself plus a constant:
    the pairs a broadcast reports under the same code.
    """
    return _named_sizes_differ(x, y) or _mask_counts_differ(x, y) or _unknown_offset(x, y) != 0


def _report_contracted(
    ctx: FunctionContext | MethodContext | None, x: int | Type, y: int | Type, where: str
) -> None:
    """The report for an unprovable contracted pair (issue 326).

    Like the broadcast's: nothing with `numty-names` off, where the
    pair stays unprovable and the result keeps the outer dims.
    """
    if ctx is None or _union_operand(ctx):
        return
    _report_names(ctx, x, y, where)
    _report_mask_names(ctx, x, y, where)


def _union_operand(ctx: FunctionContext | MethodContext | FunctionSigContext | MethodSigContext) -> bool:
    """Whether an operand of the contraction being checked is a union of arrays.

    mypy then checks each pair of members with errors held back, and an
    error in one makes the whole result Any, silently: the report
    is not made there (issue 326), and the result is kept.
    """
    call = ctx.context
    if isinstance(call, OpExpr):
        exprs: list[Expression] = [call.left, call.right]
    elif isinstance(call, CallExpr):
        exprs = list(call.args)
        if isinstance(call.callee, MemberExpr):
            exprs.append(call.callee.expr)  # `a.dot(b)`: the receiver too
    else:
        return False
    try:
        for e in exprs:
            if _union_members(_quiet_type(ctx, e)) is not None:
                return True
            # In mypy's per-member check of a call the argument reads as
            # the member; the variable still holds the union.
            node = e.node if isinstance(e, NameExpr) else None
            if isinstance(node, Var) and node.type is not None and _union_members(node.type) is not None:
                return True
        return False
    except Exception:
        _swallowed(ctx, "_union_operand")
        return True


def _matmul_names_report(
    ctx: FunctionContext | MethodContext | MethodSigContext | FunctionSigContext,
    a: list[int | Type],
    b: list[int | Type],
) -> bool:
    """Whether `_matmul_result` makes the report for these shapes.

    For the `@` signature hook and np.linalg.matmul's: the hook's error
    must not also fail mypy's overload check (an `[operator]` or
    `[arg-type]` duplicate).
    """
    pair = _contracted_pair(a, b)
    if pair is None or not _names_enabled(ctx) or _is_same_unknown(*pair) or _union_operand(ctx):
        return False
    matched, message = _matmul_inner(*pair)
    return not matched and message is None and _names_contracted(*pair)


def _matmul_result(
    a: list[int | Type],
    b: list[int | Type],
    ctx: FunctionContext | MethodContext | None = None,
) -> tuple[list[int | Type] | None, str | None]:
    """Output dims on success; (None, None) to bail; (None, msg) on error.

    An unprovable inner pair (N vs M, ?U vs ?U') is not a clash and the
    output dims do not depend on it (issue #56), so the outer dims are
    still returned instead of bailing the whole result to Any. Two
    different names there are the `[numty-names]` report (issue
    326), as in a broadcast; the outer dims are the result's own either
    way, the contracted size never reaches it. The one exception is the
    same ?U on both sides (issue #63): one mask site serves every
    comprehension element, so equality would falsely prove (3, 3) —
    bail instead, unless the site ran once (issue 352: `q @ r` of one
    `np.linalg.qr`).
    """
    pair = _contracted_pair(a, b)
    if pair is None:
        return None, None
    for dims in (a, b):
        split = _split_flat(dims)
        if split is not None and len(split[2]) < 2:
            # Over `*Ts` the operand is a stack of matrices only when its
            # last two axes come after it.
            return None, None
    x, y = pair
    if _is_same_unknown(x, y) and not _is_one_size_unknown(x):
        return None, None
    # The rule is shaperules' `matmul`: a vector is a row on the left and
    # a column on the right, the inner sizes must be equal with no
    # stretching, the axes before the last two broadcast.
    held: dict[object, int | Type] = {}
    left = [_rule_size(d, held) for d in a]
    right = [_rule_size(d, held) for d in b]
    inner = 0 if len(b) == 1 else len(b) - 2
    if _is_plain_int(x) or _is_plain_int(y):
        # A plain `int` (dynamic) inner size is assumed to match: it
        # never reaches the output, and unknown is not an error.
        right[inner] = left[-1]
    batch_a, batch_b = a[:-2], b[:-2]
    for back in range(1, min(len(batch_a), len(batch_b)) + 1):
        if isinstance(batch_a[-back], UnpackType) or isinstance(batch_b[-back], UnpackType):
            break
        if _same_own_size(batch_a[-back], batch_b[-back]):
            right[len(batch_b) - back] = left[len(batch_a) - back]
    answer = _sr.matmul(tuple(left), tuple(right))
    if isinstance(answer, Known):
        return [_rule_dim(size, held) for size in answer.value], None
    if isinstance(answer, Refused):
        refusal = answer.refusal
        if refusal.kind == "matmul-core":
            return None, f"matmul inner dimensions disagree: {_dim_str(x)} vs {_dim_str(y)}"
        if refusal.kind == "matmul-batch" and refusal.axis is not None:
            cause = _broadcast_clash(batch_a, batch_b, -refusal.axis - 1)
            return None, _matmul_batch_clash(batch_a, batch_b, cause)
        if refusal.kind == "matmul-batch":
            # Two stacks over one `*Ts` that disagree before it.
            sx, sy = (_rule_dim(size, held) for size in refusal.sizes)
            cause = f"broadcast shapes disagree before the batch axes: {_dim_str(sx)} vs {_dim_str(sy)}"
            return None, _matmul_batch_clash(batch_a, batch_b, cause)
        return None, None
    if answer.partial is None:
        # Stacks over `*Ts` met at other axes: no rank for the result.
        if ctx is not None:
            batch_doubts = [doubt for doubt in answer.doubts if doubt.kind != "matmul-core"]
            listing = f"{_dims_str(batch_a)} vs {_dims_str(batch_b)}"
            _report_run_doubts(ctx, batch_doubts, [batch_a, batch_b], held, listing)
        return None, None
    if any(doubt.kind == "matmul-core" for doubt in answer.doubts):
        _report_contracted(
            ctx, x, y, f"matmul inner dimensions (shapes {_dims_str(a)} vs {_dims_str(b)})"
        )
    # The result is the broadcast of the leading axes, then the row
    # count and the column count that are not a vector's.
    tail = int(len(a) > 1) + int(len(b) > 1)
    lead = answer.partial[: len(answer.partial) - tail]
    batch, cause = _settle_broadcast(ctx, lead, batch_a, batch_b, held)
    if cause is not None:
        return None, _matmul_batch_clash(batch_a, batch_b, cause)
    if batch is None:
        return None, None
    return [*batch, *(_rule_dim(size, held) for size in answer.partial[len(lead):])], None


def _matmul_batch_clash(batch_a: list[int | Type], batch_b: list[int | Type], cause: str) -> str:
    return f"matmul batch dimensions disagree: {_dims_str(batch_a)} vs {_dims_str(batch_b)} ({cause})"


def _matmul_promoted(
    ctx: FunctionContext | MethodContext,
    dims: list[int | Type],
    dtype_a: Type,
    dtype_b: Type,
) -> Type:
    """Result array for matmul output dims with promoted dtypes."""
    from ._broadcast_core import _fallback_dtype

    name = _promote_dtypes(dtype_a, dtype_b)
    if name is None:
        # Trial-invariant keep-dims (issue #217): derive the dtype from
        # the operand kinds (issue #248), not the trial-varying stub.
        return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [dtype_a, dtype_b]))
    if name == _dtype_fullname(dtype_a):
        return _ndarray_type(ctx, dims, dtype_a)
    if name == _dtype_fullname(dtype_b):
        return _ndarray_type(ctx, dims, dtype_b)
    dtype = _construct_dtype(ctx, name)
    if dtype is None:
        return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [dtype_a, dtype_b]))
    return _ndarray_type(ctx, dims, dtype)


def _operand_parts(
    left: Type, right: Type
) -> tuple[tuple[list[int | Type], Type] | None, tuple[list[int | Type], Type] | None]:
    """Both operands' (dims, dtype) for a contraction (matmul, dot).

    With a mixed operand ((n, 3) from np.zeros((n, 3))), plain `int`
    dims ride along as types (_mixed_parts) so the literal dims that
    reach the output stay: (n, 3) @ (3, 3) is (int, 3), not the stubs'
    (int, int). Pass the result through _mixed_result.
    """
    parts_a = _ndarray_parts(left)
    parts_b = _ndarray_parts(right)
    if parts_a is None or parts_b is None:
        if _has_mixed_operand(left, right):
            return _mixed_parts(left, partner=True), _mixed_parts(right, partner=True)
        # A plain `int` dim next to named ones, (N, int) @ (int, H)
        # (issue 333): the int dims match anything, the outer dims stay.
        mixed_a = parts_a or _mixed_parts(left, partner=True)
        mixed_b = parts_b or _mixed_parts(right, partner=True)
        if mixed_a is not None and mixed_b is not None:
            return mixed_a, mixed_b
    return parts_a, parts_b


def _solve_matmul(ctx: FunctionContext | MethodContext, left: Type, right: Type) -> Type:
    union = _solve_union_contraction(ctx, left, right, partial(_solve_matmul, ctx), "matmul")
    if union is not None:
        return union
    parts_a, parts_b = _operand_parts(left, right)
    if parts_a is not None and parts_b is not None:
        (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
        before = _message_count(ctx)
        dims, message = _matmul_result(dims_a, dims_b, ctx)
        if message is not None:
            ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
        _repair_note(ctx, "matmul", [dims_a, dims_b], _operand_exprs(ctx), before)
        if message is not None:
            return ctx.default_return_type
        if dims is None:
            return ctx.default_return_type
        if not dims:
            # 1-D @ 1-D is a scalar, like dot/inner/vdot (issue #62).
            return _promoted_scalar(ctx, dtype_a, dtype_b)
        return _mixed_result(_matmul_promoted(ctx, dims, dtype_a, dtype_b), left, right)
    parts_a, parts_b = _contraction_parts(left, right)
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    before = _message_count(ctx)
    dims, message = _matmul_result(dims_a, dims_b, ctx)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    _repair_note(ctx, "matmul", [dims_a, dims_b], _operand_exprs(ctx), before)
    if message is not None or dims is None:
        return ctx.default_return_type
    return _matmul_promoted(ctx, dims, dtype_a, dtype_b)


# The core ranks of each operand: a vector is (n), a matrix (m, n).
_VEC_GUFUNCS = {"vecdot": (1, 1), "matvec": (2, 1), "vecmat": (1, 2)}


def _solve_vec_gufunc(ctx: FunctionContext | MethodContext, op: str, left: Type, right: Type) -> Type:
    """np.vecdot, np.matvec and np.vecmat: matmul with each vector made a row or a column.

    vecdot `(n),(n)->()` is a row times a column, matvec `(m,n),(n)->(m)`
    a matrix times a column and vecmat `(n),(n,m)->(m)` a row times a
    matrix. The stacks before the core axes broadcast as matmul's do,
    the axes the vectors gained are dropped, and the dtype is matmul's.
    A core size that differs, or stacks that do not broadcast, is
    matmul's error under the gufunc's name, and so is an operand below
    its core rank, as numpy raises for it. A union operand and a
    TypeVarTuple shape keep the stubs' answer.
    """
    parts_a, parts_b = _ndarray_parts(left), _ndarray_parts(right)
    if parts_a is None or parts_b is None or _has_unpack(parts_a[0]) or _has_unpack(parts_b[0]):
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    rank_a, rank_b = _VEC_GUFUNCS[op]
    for i, (dims, rank) in enumerate(((dims_a, rank_a), (dims_b, rank_b))):
        if len(dims) < rank:
            ctx.api.fail(
                f"{op} operand {i} needs at least {rank} dimension{'s' if rank > 1 else ''}, "
                f"got shape {_dims_str(dims)}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
    row = list(dims_a) if rank_a == 2 else [*dims_a[:-1], 1, dims_a[-1]]
    column = list(dims_b) if rank_b == 2 else [*dims_b[:-1], dims_b[-1], 1]
    dims, message = _matmul_result(row, column, None)
    if message is not None:
        ctx.api.fail(message.replace("matmul", op, 1), ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    if dims is None:
        return ctx.default_return_type
    if op == "vecdot":
        dims = dims[:-2]
    elif op == "matvec":
        dims = dims[:-1]
    else:
        dims = [*dims[:-2], dims[-1]]
    if not dims:
        return _promoted_scalar(ctx, dtype_a, dtype_b)
    return _matmul_promoted(ctx, dims, dtype_a, dtype_b)


def _positional_actuals(ctx: FunctionContext | MethodContext, n: int) -> list[Type] | None:
    """The last n positional actuals (method self excluded), else None."""
    actual = [kind for group in ctx.arg_kinds for kind in group]
    if actual != [ARG_POS] * n or len(ctx.arg_types) < n:
        return None
    groups = ctx.arg_types[-n:]
    if any(not group for group in groups):
        return None
    return [group[0] for group in groups]


def _matmul_has_dims(ctx: FunctionContext | MethodContext, operands: list[Type]) -> bool:
    """matmul rejects 0-d operands (scalars, shape-() arrays) outright.

    Only matmul itself: dot treats a 0-d operand as multiplication.
    """
    for i, tp in enumerate(operands):
        parts = _ndarray_parts(tp)
        key = _scalar_key(tp)
        if parts is not None and not parts[0]:
            what = "a 0-d array"
        elif key is not None:
            what = f"a scalar {key[1].rsplit('.', 1)[-1]}"
        else:
            continue
        ctx.api.fail(
            f"matmul operand {i} has no dimensions ({what}); "
            "matmul needs arrays with at least 1 dimension",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return False
    return True


def matmul_hook(ctx: FunctionContext) -> Type:
    args = _positional_actuals(ctx, 2)
    if args is None:
        return ctx.default_return_type
    if not _matmul_has_dims(ctx, args):
        return ctx.default_return_type
    return _solve_matmul(ctx, args[0], args[1])


def _two_arrays(ctx: FunctionContext) -> tuple[Type, Type] | None:
    """Two array actuals, formal-mapped when possible, raw otherwise.

    Under overload fallback mypy replays the hook against an erased
    callee whose formal mapping can be unusual; the actuals are still
    ours, so read them raw as a last resort. Errors recorded here must
    survive: the filtered candidate passes discard them.
    """
    args = _positional_actuals(ctx, 2)
    if args is not None:
        return args[0], args[1]
    raw: list[Type] = []
    for kinds, types in zip(ctx.arg_kinds, ctx.arg_types):
        for kind, tp in zip(kinds, types):
            if kind == ARG_POS:
                raw.append(tp)
    if len(raw) < 2:
        return None
    return raw[0], raw[1]


def _contract_pair(op: str, x: int | Type, y: int | Type) -> tuple[bool, str | None]:
    """(match, error) for one contracted dim pair of an operand over `*Ts`.

    shaperules' products do not take a run of axes yet (shaperules#80), so for such an
    operand the pair a dot contracts is compared here: match on
    equality, error when both ints differ or linear forms are provably
    unequal (N+1 vs N, issue #139), and (False, None) on anything
    unprovable (N vs M, ?U vs ?U'). Mirrors _matmul_inner with an
    op-specific message.
    """
    if _dim_eq(x, y) or _is_plain_int(x) or _is_plain_int(y):
        return True, None
    if isinstance(x, int) and isinstance(y, int):
        return False, f"{op} contracted dimensions disagree: {x} vs {y}"
    if _dims_provably_ne(x, y):
        return False, f"{op} contracted dimensions disagree: {_dim_str(x)} vs {_dim_str(y)}"
    return False, None


# The kinds of shaperules' refusals and doubts that are about the sizes a
# product sums: two that never agree, or two it could not decide.
_SUMMED = frozenset({"dot-core", "inner-core", "tensordot-size"})


def _product_result(
    op: str,
    a: list[int | Type],
    b: list[int | Type],
    ctx: FunctionContext | MethodContext,
    *settings: object,
) -> tuple[list[int | Type] | None, str | None]:
    """Output dims of np.dot, np.inner or np.tensordot by shaperules' rule of the same name.

    Output dims on success; (None, None) to bail; (None, msg) on error.
    Sizes go in as `_rule_size` writes them, so the rule proves what the
    plugin's own algebra proves. A summed pair it proves unequal (2 vs
    3, N+1 vs N) is the error. A pair it cannot decide leaves the result
    to the stubs, with the `[numty-names]` report for two different
    names (issue 326); a plain `int` (dynamic) size there is assumed to
    match, as in matmul: it never reaches the output.

    Args:
        op: "dot", "inner" or "tensordot", the rule's name and the
            message's.
        a: The left operand's dims, with no `*Ts` among them.
        b: The right operand's dims, the same.
        ctx: The call, for the report.
        settings: The rule's other arguments: tensordot's axes.
    """
    held: dict[object, int | Type] = {}
    left = tuple(_rule_size(d, held) for d in a)
    right = tuple(_rule_size(d, held) for d in b)
    answer = getattr(_sr, op)(left, right, *settings)
    if isinstance(answer, Known):
        return [_rule_dim(size, held) for size in answer.value], None
    if isinstance(answer, Refused):
        refusal = answer.refusal
        if refusal.kind not in _SUMMED:
            return None, None
        x, y = (_rule_dim(size, held) for size in refusal.sizes)
        return None, f"{op} contracted dimensions disagree: {_dim_str(x)} vs {_dim_str(y)}"
    undecided = False
    for doubt in answer.doubts:
        x, y = (_rule_dim(size, held) for size in doubt.sizes)
        if _is_plain_int(x) or _is_plain_int(y):
            continue
        undecided = True
        if doubt.kind in _SUMMED and not _is_same_unknown(x, y):
            where = f"{op} contracted dimensions (shapes {_dims_str(a)} vs {_dims_str(b)})"
            _report_contracted(ctx, x, y, where)
    if undecided or answer.partial is None or any(isinstance(size, Doubt) for size in answer.partial):
        return None, None
    return [_rule_dim(size, held) for size in answer.partial], None


def _promoted_scalar(
    ctx: FunctionContext | MethodContext, dtype_a: Type, dtype_b: Type
) -> Type:
    """Scalar of the promoted dtype, else the default return."""
    promoted = _promoted_result_type(ctx, dtype_a, dtype_b)
    if promoted is None:
        return ctx.default_return_type
    scalar = _scalar_of_dtype(promoted)
    if scalar is None:
        return ctx.default_return_type
    return scalar


def _contraction_members(tp: Type) -> list[Type] | None:
    """The members of a union operand of a contraction, else None (issue 352).

    Any union that holds an array: `F64[2, 3] | F64[3]`, `F64[3, 4] | float`.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, UnionType):
        return None
    items = list(proper.items)
    if not any(_ndarray_parts(item) is not None or _unpack_shape(item) is not None for item in items):
        return None
    return items


def _contraction_clash(left: Type, right: Type, op: str) -> str | None:
    """The message of a provable mismatch of `matmul(left, right)` or `dot(left, right)`, else None.

    A dry run: no error is reported and no unknown is made. For dot,
    scalars and 0-d operands multiply, and an operand of rank above 2
    has no batch: only the contracted pair can clash.
    """
    parts_a, parts_b = _contraction_parts(left, right)
    if parts_a is None or parts_b is None:
        return None
    dims_a, dims_b = list(parts_a[0]), list(parts_b[0])
    if op == "dot" and (not dims_a or not dims_b):
        return None
    if op == "dot" and (max(len(dims_a), len(dims_b)) > 2 or _has_unpack(dims_a) or _has_unpack(dims_b)):
        pair = _contracted_pair(dims_a, dims_b)
        return None if pair is None else _contract_pair("dot", *pair)[1]
    return _matmul_result(dims_a, dims_b, None)[1]


def _union_contraction_verdict(left: Type, right: Type, op: str) -> str | None:
    """One message when a member of the left operand fits no member of the right (issue 352).

    The rule of `@` (issue #265): the members of two unions can be
    paired, so a member is an error only when it fits none. Without a
    union, the message of the one pair.
    """
    members_b = _contraction_members(right) or [right]
    for member in _contraction_members(left) or [left]:
        messages = [_contraction_clash(member, other, op) for other in members_b]
        if all(message is not None for message in messages):
            return messages[0]
    return None


def _solve_union_contraction(
    ctx: FunctionContext | MethodContext,
    left: Type,
    right: Type,
    solve: Callable[[Type, Type], Type],
    op: str,
) -> Type | None:
    """np.dot / np.matmul with a union operand: check and solve per member (issue 352).

    mypy first solves each member alone and, when one of them fails,
    calls the hook once more with the whole union, where the stubs give
    Any. A member that fits no member of the other operand is the
    report, as for `@`; otherwise the result is the union of the
    results of the pairs that fit. None when no operand is a union.
    """
    members_a = _contraction_members(left)
    members_b = _contraction_members(right)
    if members_a is None and members_b is None:
        return None
    # Two unions pair every member with every member, as `@` does: two
    # parameters vary apart. A scalar member's pairs stay open (Any), so
    # `dot(B, u)` with `B: F64[X, U] | float` and `u: F64[U, 1] | float`
    # is `(X, 1) | Any`.
    message = _union_contraction_verdict(left, right, op)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    results = [
        _member_solve(solve, a, b)
        for a in members_a or [left]
        for b in members_b or [right]
        if _contraction_clash(a, b, op) is None
    ]
    return _union_results(results) if results else ctx.default_return_type


def _member_solve(solve: Callable[[Type, Type], Type], a: Type, b: Type) -> Type:
    """One pair of members of a union contraction; a scalar member's product stays open."""
    if _scalar_key(a) is not None or _scalar_key(b) is not None:
        return AnyType(TypeOfAny.special_form)
    return solve(a, b)


def _scalar_member_trial(ctx: FunctionContext | MethodContext) -> bool:
    """Whether a scalar operand is mypy's trial of one member of a union operand.

    mypy solves `np.dot(B, u)` with `u: F64[N, 1] | float` once per
    member, and the scalar member gives `B`'s own shape: a union
    member the code never meant as a shape (issue 352).
    """
    call = ctx.context
    if not isinstance(call, CallExpr):
        return False
    exprs = list(call.args) + ([call.callee.expr] if isinstance(call.callee, MemberExpr) else [])
    try:
        return any(_contraction_members(_quiet_type(ctx, e)) is not None for e in exprs)
    except Exception:
        _swallowed(ctx, "_scalar_member_trial")
        return False


def _solve_dot(ctx: FunctionContext | MethodContext, left: Type, right: Type) -> Type:
    """np.dot and ndarray.dot on (left, right)."""
    union = _solve_union_contraction(ctx, left, right, partial(_solve_dot, ctx), "dot")
    if union is not None:
        return union
    parts_a, parts_b = _operand_parts(left, right)
    if parts_a is None or parts_b is None:
        if _scalar_key(left) is not None or _scalar_key(right) is not None:
            if _scalar_member_trial(ctx):
                # The scalar member of `F64[N, 1] | float` (`u=0`): its
                # product is left open, the array member is checked.
                return AnyType(TypeOfAny.special_form)
            # A Python or numpy scalar operand: dot is multiplication (issue 352).
            return _solve_broadcast(ctx, left, right)
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    if not dims_a or not dims_b:
        # 0-d operand: dot is broadcast multiplication (issue #41).
        return _solve_broadcast(ctx, left, right)
    if max(len(dims_a), len(dims_b)) <= 2 and len(dims_a) + len(dims_b) > 2:
        # A matrix and a matrix or vector is exactly matmul: reuse its solver.
        return _solve_matmul(ctx, left, right)
    out, message = _product_result("dot", dims_a, dims_b, ctx)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    if out is None:
        return ctx.default_return_type
    if not out:
        # Vector inner product is a scalar (the stubs agree).
        return _promoted_scalar(ctx, dtype_a, dtype_b)
    return _mixed_result(_matmul_promoted(ctx, out, dtype_a, dtype_b), left, right)


def dot_function_hook(ctx: FunctionContext) -> Type:
    pair = _two_arrays(ctx)
    if pair is None:
        return ctx.default_return_type
    return _solve_dot(ctx, pair[0], pair[1])


def _contraction_names_report(op: str, left: Type, right: Type) -> bool:
    """Whether np.dot / np.inner contract two different names (issue 326).

    The pair the function hook reads: for dot a's last axis against b's
    only axis (1-D) or second to last, for inner both last axes. Proofs
    and plain `int` dims are not reports.
    """
    parts_a, parts_b = _operand_parts(left, right) if op == "dot" else (_ndarray_parts(left), _ndarray_parts(right))
    if parts_a is None or parts_b is None or not parts_a[0] or not parts_b[0]:
        return False
    pair = _contracted_pair(parts_a[0], parts_b[0]) if op == "dot" else (parts_a[0][-1], parts_b[0][-1])
    if pair is None or _is_same_unknown(*pair):
        return False
    matched, message = _matmul_inner(*pair)
    return not matched and message is None and _names_contracted(*pair)


def _matmul_reports(ctx: FunctionSigContext, left: Type, right: Type) -> bool:
    """Whether matmul_hook reports for these operands.

    That is a 0-d operand, a provable clash (of a union member, issue
    352), or two different names contracted.
    """
    for tp in (left, right):
        parts = _ndarray_parts(tp)
        if (parts is not None and not parts[0]) or _scalar_key(tp) is not None:
            return True
    if _union_contraction_verdict(left, right, "matmul") is not None:
        return True
    parts_a, parts_b = _operand_parts(left, right)
    return parts_a is not None and parts_b is not None and _matmul_names_report(ctx, parts_a[0], parts_b[0])


def _contraction_signature(ctx: FunctionSigContext, op: str) -> FunctionLike:
    """np.dot / np.inner / np.linalg.matmul: Any formals where the function hook makes a report.

    The report fails each overload mypy tries, and its fallback then adds
    an `[arg-type]` error against the first one (issues 326, 364): a
    names report, and for dot a provable mismatch, of the operands or of
    a member of a union operand (issue 352). Every other call keeps the
    stubs' signature.
    """
    sig = ctx.default_signature
    try:
        call = ctx.context
        if not isinstance(sig, CallableType):
            return sig
        if not isinstance(call, CallExpr) or call.arg_kinds[:2] != [ARG_POS, ARG_POS]:
            return sig
        with ctx.api.msg.filter_errors() as watcher:
            left = ctx.api.get_expression_type(call.args[0])
            right = ctx.api.get_expression_type(call.args[1])
        widened = sig.copy_modified(arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types])
        if watcher.has_new_errors():
            # An operand reports (a nested `np.dot` that does not fit): it
            # fails each overload as well (issue 364). mypy reports it
            # when it checks the arguments.
            return widened
        if op == "dot" and _union_contraction_verdict(left, right, op) is not None:
            return widened
        if op == "matmul":
            return widened if _matmul_reports(ctx, left, right) else sig
        if not _names_enabled(ctx) or _union_operand(ctx):
            return sig
        if not _contraction_names_report(op, left, right):
            return sig
        return widened
    except Exception:
        _swallowed(ctx, "_contraction_signature")
        return sig


def contraction_signature_hook(fullname: str) -> Callable[[FunctionSigContext], FunctionLike] | None:
    """The signature hook of np.dot, np.inner (issue 326) and np.linalg.matmul, None for any other name."""
    op = {
        "numpy._core.multiarray.dot": "dot",
        "numpy._core.multiarray.inner": "inner",
        "numpy.linalg._linalg.matmul": "matmul",
    }.get(fullname)
    return None if op is None else partial(_contraction_signature, op=op)


def dot_method_hook(ctx: MethodContext) -> Type:
    """ndarray.dot twin of np.dot: same solver on (self, arg) (issue #58)."""
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    return _solve_dot(ctx, ctx.type, pairs[0][0])


def matmul_method_hook(ctx: MethodContext) -> Type:
    """ndarray.__matmul__ twin of np.matmul: same solver on (self, arg).

    Issue #140: `@` used to fall through to numpy's default checking,
    so wrong shapes passed silently and right shapes dissolved to Any.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    left, right = ctx.type, pairs[0][0]
    if not _matmul_has_dims(ctx, [left, right]):
        return ctx.default_return_type
    return _solve_matmul(ctx, left, right)


def rmatmul_method_hook(ctx: MethodContext) -> Type:
    """ndarray.__rmatmul__: reflected operands, same solver (issue #140)."""
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    left, right = pairs[0][0], ctx.type
    if not _matmul_has_dims(ctx, [left, right]):
        return ctx.default_return_type
    return _solve_matmul(ctx, left, right)


def imatmul_method_hook(ctx: MethodContext) -> Type:
    """ndarray.__imatmul__: check like matmul, keep the stubs' return.

    A legal `a @= b` computes into `a`, so the result shape equals the
    target's; like the other in-place hooks this keeps the default
    return and only adds the [numty-shape] error (issue #140).
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    left, right = ctx.type, pairs[0][0]
    if not _matmul_has_dims(ctx, [left, right]):
        return ctx.default_return_type
    _solve_matmul(ctx, left, right)
    return ctx.default_return_type


def inner_function_hook(ctx: FunctionContext) -> Type:
    pair = _two_arrays(ctx)
    if pair is None:
        return ctx.default_return_type
    parts_a = _ndarray_parts(pair[0])
    parts_b = _ndarray_parts(pair[1])
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    if not dims_a or not dims_b:
        # 0-d operand: inner is broadcast multiplication (issue #41).
        return _solve_broadcast(ctx, pair[0], pair[1])
    out, message = _product_result("inner", dims_a, dims_b, ctx)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    if out is None:
        return ctx.default_return_type
    if not out:
        return _promoted_scalar(ctx, dtype_a, dtype_b)
    return _matmul_promoted(ctx, out, dtype_a, dtype_b)


def _total_size(dims: list[int | Type]) -> int | None:
    """Product of concrete dims, else None (unspellable, not an error)."""
    total = 1
    for d in dims:
        if not isinstance(d, int) or isinstance(d, bool):
            return None
        total *= d
    return total


def outer_function_hook(ctx: FunctionContext) -> Type:
    pair = _two_arrays(ctx)
    if pair is None:
        return ctx.default_return_type
    parts_a = _ndarray_parts(pair[0])
    parts_b = _ndarray_parts(pair[1])
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    total_a = _total_size(dims_a)
    total_b = _total_size(dims_b)
    if total_a is None or total_b is None:
        return ctx.default_return_type
    return _matmul_promoted(ctx, [total_a, total_b], dtype_a, dtype_b)


def kron_function_hook(ctx: FunctionContext) -> Type:
    """np.kron: right-aligned dim products, dtype result_type (issue #58).

    (2, 3) kron (4, 5) is (8, 15): shorter inputs pad with 1s on the
    left, each output dim is the product of the aligned pair. A
    symbolic pair is the monomial (`(a, a)` kron `(b, b)` is `(a*b,
    a*b)`), and a pair with an `int` size an unknown: the rank is kept
    either way (issue 351).
    """
    pair = _two_arrays(ctx)
    if pair is None:
        return ctx.default_return_type
    parts_a = _ndarray_parts(pair[0]) or _known_rank_parts(pair[0])
    parts_b = _ndarray_parts(pair[1]) or _known_rank_parts(pair[1])
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    if _has_unpack(dims_a) or _has_unpack(dims_b):
        return ctx.default_return_type
    width = max(len(dims_a), len(dims_b))
    left = [1] * (width - len(dims_a)) + list(dims_a)
    right = [1] * (width - len(dims_b)) + list(dims_b)
    out: list[int | Type] = []
    for index, (x, y) in enumerate(zip(left, right)):
        if isinstance(x, bool) or isinstance(y, bool):
            return ctx.default_return_type
        if isinstance(x, int) and isinstance(y, int):
            out.append(x * y)
        else:
            out.append(_mul_dims(ctx, "kron", index, [x, y]))
    dtype = _promoted_result_type(ctx, dtype_a, dtype_b)
    if dtype is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, out, dtype)


def vdot_function_hook(ctx: FunctionContext) -> Type:
    pair = _two_arrays(ctx)
    from numty_plugin import _resolve_dim
    if pair is None:
        return ctx.default_return_type
    parts_a = _ndarray_parts(pair[0])
    parts_b = _ndarray_parts(pair[1])
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    (dims_a, _), (dims_b, _) = parts_a, parts_b
    total_a = _total_size(dims_a)
    total_b = _total_size(dims_b)
    if total_a is not None and total_b is not None and total_a != total_b:
        ctx.api.fail(
            f"vdot operands have different sizes: {total_a} vs {total_b}",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    form_a = _reshape_total_form(dims_a)
    form_b = _reshape_total_form(dims_b)
    if _forms_provably_ne(form_a, form_b):
        assert form_a is not None and form_b is not None
        ctx.api.fail(
            f"vdot operands have different sizes: {_expr_str(form_a)} vs {_expr_str(form_b)}",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    # Unknown (?U) totals never prove equal, not even to themselves
    # (issue #63): bail instead of claiming a scalar.
    for form in (form_a, form_b):
        if form is not None and _form_has_unknown(form):
            return ctx.default_return_type
    for d in (*dims_a, *dims_b):
        if isinstance(d, TypeVarType) and _is_unknown_fullname(d.fullname):
            return ctx.default_return_type
        f = _resolve_dim(d)
        if f is not None and _form_has_unknown(f):
            return ctx.default_return_type
    return _promoted_scalar(ctx, parts_a[1], parts_b[1])


def _tensordot_axes(
    pair: tuple[Type, Expression | None] | None,
) -> int | tuple[list[int], list[int]] | None:
    """int k, or a pair of axis lists; None when unparseable.

    Mirrors numpy: an int contracts the last k of a with the first k
    of b; otherwise a pair of axis lists, each entry an int or a list
    of ints.
    """
    if pair is None:
        return 2  # numpy's default
    tp, expr = pair
    k = _int_value(tp)
    if k is None and expr is not None:
        k = _fold_int(expr)
    if k is not None:
        return k
    if not isinstance(expr, (TupleExpr, ListExpr)) or len(expr.items) != 2:
        return None
    sides: list[list[int]] = []
    for item in expr.items:
        if isinstance(item, (TupleExpr, ListExpr)):
            values = [_fold_int(e) for e in item.items]
            if any(v is None for v in values):
                return None
            sides.append([v for v in values if v is not None])
        else:
            v = _fold_int(item)
            if v is None:
                return None
            sides.append([v])
    return (sides[0], sides[1])


def _name_bound_twice(pairs: list[tuple[int | Type, int | Type]]) -> tuple[str, int, int] | None:
    """A name the contracted pairs set to two different literals, else None.

    tensordot contracts each pair by equality, with no broadcasting, so
    `N` against 2 on one pair and against 3 on another never fits.
    Returns the name and the two literals.
    """
    bound: dict[str, int] = {}
    for x, y in pairs:
        for name, size in ((x, y), (y, x)):
            if not isinstance(size, int) or not isinstance(name, TypeVarType):
                continue
            if _is_unknown_fullname(name.fullname):
                continue
            first = bound.setdefault(name.fullname, size)
            if first != size:
                return _dim_str(name), first, size
    return None


def tensordot_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) < 2:
        raw: list[tuple[Type, Expression | None]] = []
        for kinds, types, exprs in zip(ctx.arg_kinds, ctx.arg_types, ctx.args):
            for kind, tp, expr in zip(kinds, types, exprs):
                if kind == ARG_POS:
                    raw.append((tp, expr))
        pairs = raw
    if len(pairs) < 2:
        return ctx.default_return_type
    parts_a = _ndarray_parts(pairs[0][0])
    parts_b = _ndarray_parts(pairs[1][0])
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    form = _tensordot_axes(_formal_pair(ctx, "axes"))
    if form is None:
        return ctx.default_return_type
    if isinstance(form, int):
        if form < 0:
            return ctx.default_return_type
        if form > len(dims_a) or form > len(dims_b):
            ctx.api.fail(
                f"tensordot axes {form} contracts more axes than the operands "
                f"have (shapes {_dims_str(dims_a)} vs {_dims_str(dims_b)})",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return ctx.default_return_type
        contract = list(zip(range(len(dims_a) - form, len(dims_a)), range(form)))
    else:
        axes_a, axes_b = form
        if len(axes_a) != len(axes_b):
            ctx.api.fail(
                f"tensordot axes have different lengths: {len(axes_a)} vs "
                f"{len(axes_b)}",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return ctx.default_return_type
        contract = []
        seen_a: set[int] = set()
        seen_b: set[int] = set()
        for ia, ib in zip(axes_a, axes_b):
            na = ia + len(dims_a) if ia < 0 else ia
            nb = ib + len(dims_b) if ib < 0 else ib
            if not 0 <= na < len(dims_a):
                _fail_axis(ctx, "tensordot axis", ia, dims_a)
                return ctx.default_return_type
            if not 0 <= nb < len(dims_b):
                _fail_axis(ctx, "tensordot axis", ib, dims_b)
                return ctx.default_return_type
            if na in seen_a or nb in seen_b:
                bad = ia if na in seen_a else ib
                ctx.api.fail(
                    f"tensordot has duplicate axis {bad} in {tuple(axes_a + axes_b)} "
                    f"(shapes {_dims_str(dims_a)} vs {_dims_str(dims_b)})",
                    ctx.context,
                    code=NUMTY_AXIS,
                )
                return ctx.default_return_type
            seen_a.add(na)
            seen_b.add(nb)
            contract.append((na, nb))
    # Every pair is looked at: a pair that cannot be decided (`N` against
    # 3) leaves the result to the stubs, but a later pair that never fits
    # (2 against 3) is still an error.
    out, message = _product_result("tensordot", dims_a, dims_b, ctx, form)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    if out is None:
        # shaperules leaves `N` against 2 on one pair and 3 on another
        # undecided (shaperules#79); it never fits.
        twice = _name_bound_twice([(dims_a[i], dims_b[j]) for i, j in contract])
        if twice is not None:
            name, first, second = twice
            ctx.api.fail(
                f"tensordot contracted dimensions disagree: {name} would be both {first} and {second} "
                f"(shapes {_dims_str(dims_a)} vs {_dims_str(dims_b)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
        return ctx.default_return_type
    return _matmul_promoted(ctx, out, dtype_a, dtype_b)

