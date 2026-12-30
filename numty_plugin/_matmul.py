"""_matmul.py — matmul/dot/tensordot. (Phase 5, #199). Top-level imports go to
earlier layers only (order in tests/test_layout.py, _LAYERS). A function-
local facade import is used only for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from mypy.nodes import ARG_POS, CallExpr, Expression, ListExpr, MemberExpr, NameExpr, OpExpr, TupleExpr, Var
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext, MethodSigContext
from mypy.types import (
    AnyType, CallableType, FunctionLike, Type, TypeOfAny, TypeVarType, UnionType, UnpackType, get_proper_type,
)

from shaperules.cases import compare

from ._errors import NUMTY_AXIS, NUMTY_SHAPE, _quiet_type, _split_types, _swallowed
from ._forms import _form_has_unknown, _forms_provably_ne, _is_unknown_fullname
from ._memo import expression_type
from ._unknowns import _is_one_size_unknown, _is_same_unknown
from ._exprs import _expr_str

from ._types import (
    _int_value, _dim_eq, _dims_provably_ne, _dim_str, _reshape_total_form, _fold_int,
    _ndarray_parts, _has_unpack, _ndarray_type, _mul_dims,
)
from ._reshape import (
    _all_positionals, _dims_str, _dtype_fullname, _formal_pair, _promote_dtypes, _scalar_key,
)
from ._builders import (
    _given_test, _has_mixed_operand,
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
from ._guards import _any_below_zero, _asked, _site_facts
from ._joint import _broadcast_conflict, _summed_conflict
from ._sources import _one_source
from ._rules import AnyDim, Dim, Doubt, Known, Outcome, Refusal, Refused, Run, Shape, Unknown, _sr
from ._types import _rule_dim, _rule_size, _same_own_size
from ._reshape import (
    _mixed_result,
)

if TYPE_CHECKING:
    from mypy.checker import TypeChecker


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


def _partly_known_clash(left: Type, right: Type) -> str | None:
    """The report for two inner sizes that are known, where another axis is not (`Any`): `(?, 3) @ (4,)`."""
    parts_a = _parts_or_unpack(left) or _known_rank_parts(left)
    parts_b = _parts_or_unpack(right) or _known_rank_parts(right)
    pair = _contracted_pair(parts_a[0], parts_b[0]) if parts_a is not None and parts_b is not None else None
    known = pair is not None and isinstance(pair[0], int) and isinstance(pair[1], int)
    return _matmul_inner(*pair)[1] if pair is not None and known else None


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
    # `(*Ts, K) @ (K,)` and `(*Ts, K) @ (K, M)`: each vector of the left
    # operand is a row, or the one vector where `*Ts` is empty, so the
    # answer is `(*Ts,)` or `(*Ts, M)` at every length (issue 595).
    split_a, split_b = _split_flat(a), _split_flat(b)
    rows = split_a is not None and len(split_a[2]) == 1 and split_b is None and len(b) <= 2
    for split in (split_a, split_b):
        if split is not None and len(split[2]) < 2 and not rows:
            # Over `*Ts` any other operand is a stack of matrices only
            # when its last two axes come after it.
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
    batch_a, batch_b = a[:-1] if rows else a[:-2], b[:-2]
    for back in range(1, min(len(batch_a), len(batch_b)) + 1):
        if isinstance(batch_a[-back], UnpackType) or isinstance(batch_b[-back], UnpackType):
            break
        if _same_own_size(batch_a[-back], batch_b[-back]):
            right[len(batch_b) - back] = left[len(batch_a) - back]
    answer = _asked(_sr.matmul, tuple(left), tuple(right))
    if isinstance(answer, Known):
        return [_rule_dim(size, held) for size in answer.value], None
    if isinstance(answer, Refused):
        refusal = answer.refusal
        if refusal.kind == "matmul-core":
            return None, f"matmul inner dimensions disagree: {_dim_str(x)} vs {_dim_str(y)}{_given_test(x, y)}"
        if refusal.kind == "matmul-batch" and refusal.axis is not None:
            cause = _broadcast_clash(batch_a, batch_b, -refusal.axis - 1)
            return None, _matmul_batch_clash(batch_a, batch_b, cause)
        if refusal.kind == "matmul-batch" and not refusal.sizes:
            lead = left[: len(batch_a)], right[: len(batch_b)]
            return None, _matmul_batch_clash(batch_a, batch_b, _batch_conflict(batch_a, batch_b, lead))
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
        never = _batch_never_fits(_sr.matmul, left, right, left[-1], right[inner], answer)
        if never is not None:
            lead = left[: len(batch_a)], right[: len(batch_b)]
            return None, _matmul_batch_clash(batch_a, batch_b, _given_inner(batch_a, batch_b, never, lead, x, y))
        _report_contracted(
            ctx, x, y, f"matmul inner dimensions (shapes {_dims_str(a)} vs {_dims_str(b)})"
        )
    # The result is the broadcast of the leading axes, then the row
    # count and the column count that are not a vector's. The rows of
    # `(*Ts, K)` are the leading axes themselves.
    tail = int(len(a) > 1 and not rows) + int(len(b) > 1)
    lead = answer.partial[: len(answer.partial) - tail]
    batch, cause = _settle_broadcast(ctx, lead, batch_a, batch_b, held)
    if cause is not None:
        return None, _matmul_batch_clash(batch_a, batch_b, cause)
    if batch is None:
        return None, None
    return [*batch, *(_rule_dim(size, held) for size in answer.partial[len(lead):])], None


def _batch_never_fits(
    rule: Callable[..., Outcome[Shape]],
    left: Sequence[Dim | Run],
    right: Sequence[Dim | Run],
    x: Dim | Run,
    y: Dim | Run,
    answer: Unknown[Shape],
) -> Refusal | None:
    """Why the stacks of a product never broadcast once its inner sizes `x` and `y` are equal (issue 595).

    `(N, 2, N) @ (3, 4, 5)`: the inner sizes make N 4, and a stack of 4
    does not go with one of 3, so no N runs. Each pair alone fits some
    N, and the rule answers `Unknown` with the refusal as its likely
    reading. A likely reading is no proof: it takes no size to be 1, and
    `(M, M, 2, N) @ (3, 5, 4, 6)` runs at M = 1. So the rule is asked
    again with the inner sizes equal as a fact, which only a refusal at
    every size answers with `Refused`.
    """
    if all(doubt.kind.endswith("-core") for doubt in answer.doubts):
        return None
    if isinstance(x, (Run, AnyDim)) or isinstance(y, (Run, AnyDim)):
        return None
    # None where the pair is no plain fact about one name (`N*N` and 4).
    try:
        facts = compare(x, "==", y).as_facts(_site_facts())
    except ValueError:
        # The tests around the call rule the pair out.
        return None
    # Nor where a formula may be below 0: that size is 0, and the pair was read as it is written.
    if facts is None or _any_below_zero((x, y, *left, *right), facts):
        return None
    stated = rule(tuple(left), tuple(right), facts=facts)
    return stated.refusal if isinstance(stated, Refused) and stated.refusal.kind.endswith("-batch") else None


def _batch_conflict(
    batch_a: list[int | Type], batch_b: list[int | Type], asked: tuple[Sequence[Any], Sequence[Any]]
) -> str:
    """The cause of a stack mismatch that no single axis has."""
    return f"broadcast shapes disagree: {_broadcast_conflict(_sr.broadcast, (batch_a, batch_b), asked)}"


def _given_inner(
    batch_a: list[int | Type], batch_b: list[int | Type], refusal: Refusal,
    asked: tuple[Sequence[Any], Sequence[Any]], x: int | Type, y: int | Type,
) -> str:
    """The cause of a stack mismatch that the inner sizes `x` and `y` settle.

    `asked` is the two stacks as the rule takes them. Where they never
    broadcast whatever `x` is, the inner sizes are not the cause.
    """
    if refusal.axis is None and isinstance(_asked(_sr.broadcast, *map(tuple, asked)), Refused):
        return _batch_conflict(batch_a, batch_b, asked)
    place = "" if refusal.axis is None else (
        f"broadcast shapes disagree at trailing axis {-refusal.axis - 1}: "
        f"{_dim_str(batch_a[refusal.axis])} vs {_dim_str(batch_b[refusal.axis])} "
    )
    return f"{place}given the inner dimensions {_dim_str(x)} and {_dim_str(y)} are equal"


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
        clash = _partly_known_clash(left, right)
        if clash is not None:
            ctx.api.fail(clash, ctx.context, code=NUMTY_SHAPE)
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
    its core rank, as numpy raises for it. vecdot over a TypeVarTuple
    shape is shaperules' vecdot, which takes it as a run of axes; a
    union operand, and matvec or vecmat over one, keep the stubs' answer.
    """
    parts_a, parts_b = _parts_or_unpack(left), _parts_or_unpack(right)
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    if _has_unpack(parts_a[0]) or _has_unpack(parts_b[0]):
        if op != "vecdot":
            return ctx.default_return_type
        return _product_solution(ctx, op, parts_a, parts_b)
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


# The kinds of shaperules' refusals and doubts that are about the sizes a
# product sums: two that never agree, or two it could not decide.
_SUMMED = frozenset({"dot-core", "inner-core", "vecdot-core", "tensordot-size"})
# The kinds of its refusals that are about the axes named: an axis out of
# range, a repeated one, two lists of different lengths.
_AXES = frozenset({"axis-out-of-range", "tensordot-axes"})
# The most axes shaperules accepts in one shape.
_MAX_NDIM = 32


def _fail_product_axes(
    ctx: FunctionContext | MethodContext,
    refusal: Refusal,
    a: list[int | Type],
    b: list[int | Type],
    *settings: object,
) -> None:
    """Report the axes a product refused, in the rule's words with the shapes.

    One integer `axes` larger than a rank is out of range by the rule's
    reading (the last `axes` axes of the first operand); it is said as
    the count it is.
    """
    shapes = f"(shapes {_dims_str(a)} vs {_dims_str(b)})"
    count = settings[0] if settings else None
    if isinstance(count, int) and refusal.kind == "axis-out-of-range":
        message = f"tensordot axes {count} contracts more axes than the operands have {shapes}"
    else:
        message = f"{refusal.message} {shapes}"
    ctx.api.fail(message, ctx.context, code=NUMTY_AXIS)


def _never_in_range(a: list[int | Type], b: list[int | Type], axes: Any) -> Refusal | None:
    """The refusal of a tensordot axis that is out of range whatever the sizes are, else None.

    `(M, 4)` with `(N,)` and 2 axes sums M with N first. The rule leaves
    it open which error NumPy raises: the sizes differ, or axis 1 is not
    there. One of the two is raised at every size. So the rule is asked
    again with every size the same, where only the axes are left to
    refuse, and with a `*Ts` as long as an array can be.
    """
    alike = [
        tuple(
            size
            for d in dims
            for size in (("n",) * max(0, _MAX_NDIM - (len(dims) - 1)) if isinstance(d, UnpackType) else ("n",))
        )
        for dims in (a, b)
    ]
    if any(len(shape) > _MAX_NDIM for shape in alike):
        return None
    answer = _sr.tensordot(*alike, axes)
    if isinstance(answer, Refused) and answer.refusal.kind == "axis-out-of-range":
        return answer.refusal
    return None


def _product_result(
    op: str,
    a: list[int | Type],
    b: list[int | Type],
    ctx: FunctionContext | MethodContext | None,
    *settings: object,
) -> tuple[list[int | Type] | None, str | None]:
    """Output dims of np.dot, np.inner, np.vecdot or np.tensordot by shaperules' rule of the same name.

    Output dims on success; (None, None) to bail; (None, msg) on error.
    Sizes go in as `_rule_size` writes them, a `*Ts` as its run of axes,
    so the rule proves what the plugin's own algebra proves. A summed
    pair it proves unequal (2 vs 3, N+1 vs N, `N` against 2 once another
    pair makes it 3) is the error. A pair it cannot decide leaves the
    result to the stubs, with the `[numty-names]` report for two
    different names (issue 326); a plain `int` (dynamic) size there is
    assumed to match, as in matmul: it never reaches the output.

    Args:
        op: "dot", "inner", "vecdot" or "tensordot", the rule's name and
            the message's.
        a: The left operand's dims.
        b: The right operand's dims.
        ctx: The call, for the report; None for a dry run.
        settings: The rule's other arguments: tensordot's axes.
    """
    held: dict[object, int | Type] = {}
    left = tuple(_rule_size(d, held) for d in a)
    right = tuple(_rule_size(d, held) for d in b)
    answer = _asked(getattr(_sr, op), left, right, *settings)
    if isinstance(answer, Known):
        return [_rule_dim(size, held) for size in answer.value], None
    if isinstance(answer, Refused):
        refusal = answer.refusal
        if refusal.kind in _AXES and ctx is not None:
            _fail_product_axes(ctx, refusal, a, b, *settings)
        if refusal.kind not in _SUMMED:
            return None, None
        if op == "tensordot" and not refusal.sizes:
            cause = _summed_conflict(_sr.tensordot, (a, b), (left, right), *settings)
            return None, f"tensordot contracted dimensions disagree: {cause} (shapes {_dims_str(a)} vs {_dims_str(b)})"
        x, y = (_rule_dim(size, held) for size in refusal.sizes or (left[-1], right[-1]))
        # vecdot's words are matmul's, as `_solve_vec_gufunc` gives them.
        summed = "inner" if op == "vecdot" else "contracted"
        message = f"{op} {summed} dimensions disagree: {_dim_str(x)} vs {_dim_str(y)}"
        if not (isinstance(x, int) and isinstance(y, int)) and not _dims_provably_ne(x, y):
            # The other summed pairs fixed a name (shaperules#79).
            why = _given_test(x, y) or " given the other summed sizes"
            message += f"{why} (shapes {_dims_str(a)} vs {_dims_str(b)})"
        return None, message
    if op == "tensordot" and ctx is not None:
        absent = _never_in_range(a, b, *settings)
        if absent is not None:
            _fail_product_axes(ctx, absent, a, b, *settings)
            return None, None
    core = next((doubt.sizes for doubt in answer.doubts if doubt.kind == "vecdot-core"), ())
    if len(core) == 2:
        # vecdot alone sums one pair and broadcasts the rest, as matmul does.
        never = _batch_never_fits(getattr(_sr, op), left, right, core[0], core[1], answer)
        if never is not None:
            x, y = (_rule_dim(size, held) for size in core)
            cause = _given_inner(a[:-1], b[:-1], never, (left[:-1], right[:-1]), x, y)
            return None, _matmul_batch_clash(a[:-1], b[:-1], cause).replace("matmul", op, 1)
    undecided = False
    for doubt in answer.doubts:
        sizes = [_rule_dim(size, held) for size in doubt.sizes]
        if len(sizes) != 2 or any(isinstance(size, UnpackType) for size in sizes):
            undecided = True
            continue
        x, y = sizes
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
        return _product_result("dot", dims_a, dims_b, None)[1]
    return _matmul_result(dims_a, dims_b, None)[1]


def _contraction_places(
    ctx: FunctionContext | MethodContext | FunctionSigContext, left: Type, right: Type
) -> list[tuple[Type, Type]] | None:
    """The pairs of members of two union operands made of one variable, which never vary apart, else None."""
    members_a, members_b = _contraction_members(left), _contraction_members(right)
    exprs = _operand_exprs(ctx)
    if members_a is None or members_b is None or exprs is None or len(members_a) != len(members_b):
        return None
    return list(zip(members_a, members_b)) if _one_source(ctx, exprs, len(members_a)) else None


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
    # parameters vary apart. For dot a scalar member multiplies (issue
    # 581): `dot(B, u)` with `B: F64[5, 2]` and `u: F64[2, 1] | float` is
    # `(5, 1) | (5, 2)`, so filterpy's `x + dot(B, u)` with the default
    # `u=0` is checked against `x`. For matmul, which refuses a scalar,
    # that member's pairs stay open (Any).
    places = _contraction_places(ctx, left, right)
    if places is not None:
        return _union_results([_member_solve(solve, a, b, op) for a, b in places])
    message = _union_contraction_verdict(left, right, op)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    results = [
        _member_solve(solve, a, b, op)
        for a in members_a or [left]
        for b in members_b or [right]
        if _contraction_clash(a, b, op) is None
    ]
    return _union_results(results) if results else ctx.default_return_type


def _member_solve(solve: Callable[[Type, Type], Type], a: Type, b: Type, op: str) -> Type:
    """One pair of members of a union contraction.

    For dot a scalar member multiplies, as a scalar operand does; for
    matmul, which refuses a scalar, its product stays open.
    """
    if op != "dot" and (_scalar_key(a) is not None or _scalar_key(b) is not None):
        return AnyType(TypeOfAny.special_form)
    return solve(a, b)


def _solve_dot(ctx: FunctionContext | MethodContext, left: Type, right: Type) -> Type:
    """np.dot and ndarray.dot on (left, right)."""
    union = _solve_union_contraction(ctx, left, right, partial(_solve_dot, ctx), "dot")
    if union is not None:
        return union
    parts_a, parts_b = _operand_parts(left, right)
    if parts_a is None or parts_b is None:
        runs = _contraction_parts(left, right)
        if runs[0] is not None and runs[1] is not None:
            # A `*Ts` operand: shaperules' dot takes it as a run of axes.
            return _product_solution(ctx, "dot", runs[0], runs[1])
        if _scalar_key(left) is not None or _scalar_key(right) is not None:
            # A Python or numpy scalar operand: dot is multiplication (issue
            # 352), also mypy's trial of the scalar member of a union
            # operand (`u: F64[N, 1] | float`, issue 581).
            return _solve_broadcast(ctx, left, right)
        return ctx.default_return_type
    dims_a, dims_b = parts_a[0], parts_b[0]
    if not dims_a or not dims_b:
        # 0-d operand: dot is broadcast multiplication (issue #41).
        return _solve_broadcast(ctx, left, right)
    if max(len(dims_a), len(dims_b)) <= 2 and len(dims_a) + len(dims_b) > 2:
        # A matrix and a matrix or vector is exactly matmul: reuse its solver.
        return _solve_matmul(ctx, left, right)
    return _product_solution(ctx, "dot", parts_a, parts_b, mixed=(left, right))


def _product_solution(
    ctx: FunctionContext | MethodContext,
    op: str,
    parts_a: tuple[list[int | Type], Type],
    parts_b: tuple[list[int | Type], Type],
    *settings: object,
    mixed: tuple[Type, ...] = (),
) -> Type:
    """The result of np.dot, np.inner, np.vecdot or np.tensordot by `_product_result`, the error reported.

    `mixed` are the operands when they may be mixed (`_operand_parts`),
    for `_mixed_result`.
    """
    (dims_a, dtype_a), (dims_b, dtype_b) = parts_a, parts_b
    out, message = _product_result(op, dims_a, dims_b, ctx, *settings)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    if out is None:
        return ctx.default_return_type
    if not out and op != "tensordot":
        # A product of vectors is a scalar (the stubs agree); tensordot's is a 0-d array.
        return _promoted_scalar(ctx, dtype_a, dtype_b)
    return _mixed_result(_matmul_promoted(ctx, out, dtype_a, dtype_b), *mixed)


# In the place of the expression in the keys of mypy's cache.
_DOT, _CONTRACTION = object(), object()


def _answers(ctx: FunctionContext | FunctionSigContext) -> dict[Any, Any]:
    """Where an answer for the operands of a call is kept, as `_unions._shape_clash` keeps one.

    Nowhere while mypy tries one member of a union operand.
    """
    return {} if _split_types(ctx) else cast("TypeChecker", ctx.api).expr_checker.expr_cache


def dot_function_hook(ctx: FunctionContext) -> Type:
    """np.dot, solved once for the overloads mypy tries: a nested call is tried for each one of the calls around it.

    An answer with a report is not kept, since the report is a part of
    it, nor is the overload's own type.
    """
    pair = _two_arrays(ctx)
    if pair is None:
        return ctx.default_return_type
    kept = _answers(ctx)
    key = (_DOT, *pair, ctx.context)
    if key not in kept:
        with cast("TypeChecker", ctx.api).msg.filter_errors(filter_errors=False) as watcher:
            solved = _solve_dot(ctx, *pair)
        if solved is ctx.default_return_type or watcher.has_new_errors():
            return solved
        kept[key] = solved
    result: Type = kept[key]
    return result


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
    if _partly_known_clash(left, right) is not None or _union_contraction_verdict(left, right, "matmul") is not None:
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
            left = expression_type(ctx.api, call.args[0])
            right = expression_type(ctx.api, call.args[1])
        # An operand reports (a nested `np.dot` that does not fit): it
        # fails each overload as well (issue 364). mypy reports it
        # when it checks the arguments.
        reports = watcher.has_new_errors()
        if not reports:
            # Asked for each overload, and for each one of the calls around this one.
            kept = _answers(ctx)
            key = (_CONTRACTION, op, left, right, call)
            if key not in kept:
                kept[key] = _contraction_reports(ctx, op, left, right)
            reports = kept[key]
        return sig.copy_modified(arg_types=[AnyType(TypeOfAny.explicit) for _ in sig.arg_types]) if reports else sig
    except Exception:
        _swallowed(ctx, "_contraction_signature")
        return sig


def _contraction_reports(ctx: FunctionSigContext, op: str, left: Type, right: Type) -> bool:
    """Whether the function hook makes a report for these operands."""
    if op == "matmul":
        return _matmul_reports(ctx, left, right)
    places = _contraction_places(ctx, left, right) or []
    if op == "dot" and (
        _union_contraction_verdict(left, right, op) is not None
        or any(_contraction_clash(a, b, op) is not None for a, b in places)
    ):
        return True
    return _names_enabled(ctx) and not _union_operand(ctx) and _contraction_names_report(op, left, right)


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
    target's, and one that provably differs is reported; like the other
    in-place hooks this keeps the default return and only adds the
    [numty-shape] error (issue #140).
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    left, right = ctx.type, pairs[0][0]
    if not _matmul_has_dims(ctx, [left, right]):
        return ctx.default_return_type
    result, target = _ndarray_parts(_solve_matmul(ctx, left, right)), _ndarray_parts(left)
    if result is not None and target is not None and not any(isinstance(d, UnpackType) for d in result[0] + target[0]):
        if len(result[0]) != len(target[0]) or any(
            isinstance(d, int) and isinstance(t, int) and d != t for d, t in zip(result[0], target[0])
        ):
            ctx.api.fail(
                f"in-place result {_dims_str(result[0])} does not fit target {_dims_str(target[0])}",
                ctx.context, code=NUMTY_SHAPE,
            )
    return ctx.default_return_type


def inner_function_hook(ctx: FunctionContext) -> Type:
    pair = _two_arrays(ctx)
    if pair is None:
        return ctx.default_return_type
    parts_a = _parts_or_unpack(pair[0])
    parts_b = _parts_or_unpack(pair[1])
    if parts_a is None or parts_b is None:
        return ctx.default_return_type
    if not parts_a[0] or not parts_b[0]:
        # 0-d operand: inner is broadcast multiplication (issue #41).
        return _solve_broadcast(ctx, pair[0], pair[1])
    return _product_solution(ctx, "inner", parts_a, parts_b)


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
    form = _tensordot_axes(_formal_pair(ctx, "axes"))
    if form is None:
        return ctx.default_return_type
    parts_a = _parts_or_unpack(pairs[0][0])
    parts_b = _parts_or_unpack(pairs[1][0])
    if parts_a is None or parts_b is None:
        # An operand with an `int` size (`F64[int]`): its rank is known, so the axes can be checked.
        ranked_a = parts_a or _known_rank_parts(pairs[0][0])
        ranked_b = parts_b or _known_rank_parts(pairs[1][0])
        if ranked_a is not None and ranked_b is not None:
            absent = _never_in_range(ranked_a[0], ranked_b[0], form)
            if absent is not None:
                _fail_product_axes(ctx, absent, ranked_a[0], ranked_b[0], form)
        return ctx.default_return_type
    # The axes (out of range, named twice, lists of different lengths)
    # are the rule's to check, as the sizes they pair are.
    # Every pair is looked at: a pair that cannot be decided (`N` against
    # 3) leaves the result to the stubs, but a later pair that never fits
    # (2 against 3, or `N` against 3 once another pair makes it 2) is
    # still an error.
    return _product_solution(ctx, "tensordot", parts_a, parts_b, form)
