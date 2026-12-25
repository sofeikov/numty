"""_unions.py — operators with a union of arrays as an operand (#252, #256,
#261-#265). Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS). A function-local facade import is used only
for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from collections.abc import Callable

from mypy.nodes import ComparisonExpr, Expression, OpExpr
from mypy.plugin import FunctionContext, MethodContext, MethodSigContext
from mypy.subtypes import is_same_type
from mypy.types import AnyType, TupleType, Type, get_proper_type

from ._errors import (
    NUMTY_BROADCAST, NUMTY_SHAPE, _object_expr, _quiet_type, _split_types, _swallowed, _whole_arg_type,
    _whole_type,
)
from ._bindings import _same_operand
from ._types import (
    _has_unpack, _is_scalar_member, _mask_pair_in, _named_pair_in, _parts_or_unpack, _scalar_union_members,
    _union_members, _union_results,
)
from ._sources import _one_source
from ._reshape import _movable_parts
from ._matmul import _contraction_parts, _matmul_result
from ._broadcast import _inplace_check
from ._index_sources import _augmented_target


_AnyContext = FunctionContext | MethodContext | MethodSigContext

# Operator symbol for each reflected method that mypy calls on the right
# operand: `a - b` is `b.__rsub__(a)`, `a < b` is `b.__gt__(a)`.
_REFLECTED_BROADCAST = {
    "__radd__": ("+",), "__rsub__": ("-",), "__rmul__": ("*",), "__rtruediv__": ("/",),
    "__rfloordiv__": ("//",), "__rmod__": ("%",), "__rpow__": ("**",), "__rand__": ("&",),
    "__ror__": ("|",), "__rxor__": ("^",), "__rlshift__": ("<<",), "__rrshift__": (">>",),
    "__eq__": ("==",), "__ne__": ("!=",), "__gt__": ("<",), "__ge__": ("<=",),
    "__lt__": (">",), "__le__": (">=",),
    # Not a broadcast: the matmul rule decides the mismatch (issue #261).
    "__rmatmul__": ("@",),
}

# Methods of numpy.ndarray that mypy calls for one pair of members when an
# operand of an operator is a union of arrays (issue #265).
_UNION_PAIR_METHODS = frozenset(_REFLECTED_BROADCAST) | frozenset({
    "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__", "__pow__",
    "__and__", "__or__", "__xor__", "__lshift__", "__rshift__", "__matmul__",
})


def _reflected_name(fullname: str) -> str | None:
    """The reflected operator method in a name such as "__rsub__ of ndarray".

    mypy gives a call on a union this name: the method and the class
    that defines it. `__eq__` and `__ne__` are defined in
    `_ArrayOrScalarCommon` in the numpy stubs (issue #255).
    """
    method, sep, owner = fullname.partition(" of ")
    if sep and owner in ("ndarray", "_ArrayOrScalarCommon") and method in _REFLECTED_BROADCAST:
        return method
    return None


# In the place of the expression in the keys of mypy's cache.
_CLASH = object()


def _shape_clash(ctx: _AnyContext, left: Type, right: Type, matmul: bool) -> str | None:
    """The message of a provable shape mismatch of `left <op> right`, else None.

    A dry run: no error is reported and no unknown is made. Shapes with
    `Unpack[Ts]` are read too (issue #264).

    mypy asks for each pair of members many times over in a chain of
    operators. An answer is kept as `_memo` keeps one: in mypy's cache,
    which mypy empties after each statement. The place is a part of the
    question: the tests that hold there can decide the answer.
    """
    kept = getattr(getattr(ctx.api, "expr_checker", None), "expr_cache", None)
    if not isinstance(kept, dict):
        return _find_shape_clash(left, right, matmul)
    key = (_CLASH, left, right, matmul, ctx.context)
    if key not in kept:
        kept[key] = _find_shape_clash(left, right, matmul)
    message: str | None = kept[key]
    return message


def _find_shape_clash(left: Type, right: Type, matmul: bool) -> str | None:
    from numty_plugin import _broadcast_result
    if matmul:
        parts_a, parts_b = _contraction_parts(left, right)
        if parts_a is None or parts_b is None:
            return None
        return _matmul_result(list(parts_a[0]), list(parts_b[0]), None)[1]
    a = _parts_or_unpack(left) or _movable_parts(left)
    b = _parts_or_unpack(right) or _movable_parts(right)
    if a is None or b is None:
        return None
    return _broadcast_result(list(a[0]), list(b[0]), None)[1]


def _array_union(tp: Type) -> list[Type] | None:
    """The members of a union of arrays, or of arrays with numbers or `Any`, else None."""
    return _union_members(tp) or _scalar_union_members(tp)


def _members_or_self(tp: Type) -> list[Type]:
    return _array_union(tp) or [tp]


def _union_verdict(ctx: _AnyContext, left: Type, right: Type, matmul: bool) -> str | None:
    """One message for `left <op> right` when a union of arrays cannot fit.

    Issue #265. The operation is an error when a member of the left
    operand fits no member of the right operand. The message is for the
    first such member, with the first member of the right operand. A
    member that fits one member of the other operand is not an error:
    the members of two unions can be paired.
    """
    for member in _members_or_self(left):
        messages = [_shape_clash(ctx, member, other, matmul) for other in _members_or_self(right)]
        if all(message is not None for message in messages):
            return messages[0]
    for other in _members_or_self(right):
        messages = [_shape_clash(ctx, member, other, matmul) for member in _members_or_self(left)]
        if all(message is not None for message in messages):
            return messages[0]
    return None


def _operator_operands(
    ctx: FunctionContext | MethodContext,
    symbols: tuple[str, ...] | None,
    one: Type,
    other: Type | None = None,
) -> tuple[Type, Type] | None:
    """(left type, right type) of the operator pair that `ctx` checks.

    The context is the whole expression. A chained comparison has
    several pairs (issue #262): the pair is the one that has a union of
    arrays as an operand, and `one` (and `other`) among the members of
    its operands. None when no pair or more than one distinct pair fits.
    """
    call = ctx.context
    pairs: list[tuple[str, Expression, Expression]] = []
    if isinstance(call, OpExpr):
        pairs = [(call.op, call.left, call.right)]
    elif isinstance(call, ComparisonExpr):
        pairs = [
            (op, call.operands[i], call.operands[i + 1]) for i, op in enumerate(call.operators)
        ]
    found: list[tuple[Type, Type]] = []
    for op, left_expr, right_expr in pairs:
        if symbols is not None and op not in symbols:
            continue
        left = _quiet_type(ctx, left_expr)
        right = _quiet_type(ctx, right_expr)
        if other is None and _array_union(right) is None:
            # The reflected call (no `other`) is on a union on the right, one
            # with numbers or `Any` among its members too (issue 354).
            continue
        if other is not None and _union_members(right) is None and _union_members(left) is None:
            continue
        # A member, or the whole operand: mypy also calls the forward method
        # of a left member with the whole union on the right.
        sides = ([*_members_or_self(left), left], [*_members_or_self(right), right])

        def within(tp: Type, members: list[Type]) -> bool:
            return any(is_same_type(tp, member) for member in members)

        if other is None:
            fits = within(one, sides[0])
        else:
            fits = (within(one, sides[0]) and within(other, sides[1])) or (
                within(one, sides[1]) and within(other, sides[0])
            )
        if fits and not any(
            is_same_type(left, seen[0]) and is_same_type(right, seen[1]) for seen in found
        ):
            found.append((left, right))
    return found[0] if len(found) == 1 else None


def _union_fail(ctx: FunctionContext | MethodContext, message: str, name: str) -> None:
    if name in ("__matmul__", "__rmatmul__"):
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
        return
    if name in ("__truediv__", "__rtruediv__"):
        # The message of the true-division hook: one line, not two.
        message = f"true_divide shapes disagree: {message}"
    ctx.api.fail(message, ctx.context, code=NUMTY_BROADCAST)


def _paired_member(ctx: MethodContext) -> Type | None:
    """The member of `u` that pairs with `ctx.type` in `u <op> u`, else None (issue 354).

    mypy calls the method of each member of the left operand with the
    whole union on the right. Both sides are one value, so its members
    pair index-wise, as in `np.add(u, u)`: the cross pairs never occur,
    and `(A,) + (B,)` must not be the `[numty-names]` report.
    """
    call = ctx.context
    if not isinstance(call, OpExpr) or not _same_operand(call.left, call.right):
        return None
    union = _quiet_type(ctx, call.left)
    members = _union_members(union)
    if members is None or not is_same_type(ctx.arg_types[0][0], union):
        return None
    for member in members:
        if is_same_type(member, ctx.type):
            return member
    return None


def _names_clash(ctx: _AnyContext, left: Type, right: Type, matmul: bool) -> bool:
    """Whether `left <op> right` pairs two sizes that differ: a `[numty-names]` report, or a mismatch by default.

    Not where a shape is not known.
    """
    if matmul:
        parts_a, parts_b = _contraction_parts(left, right)
    else:
        parts_a = _parts_or_unpack(left) or _movable_parts(left)
        parts_b = _parts_or_unpack(right) or _movable_parts(right)
    if parts_a is None or parts_b is None:
        return False
    a, b = list(parts_a[0]), list(parts_b[0])
    if matmul:
        if not a or not b:
            return True
        inner = (a.pop(), b.pop(-2 if len(b) > 1 else -1))
        a, b = [*a[:-1], inner[0]], [*b[:-1], inner[1]]
    return _shape_clash(ctx, left, right, matmul) is not None or _named_pair_in(a, b) or _mask_pair_in(a, b)


def _operator_sides(call: object) -> tuple[Expression, Expression] | None:
    """The two operand expressions of an operator, None for a chained comparison."""
    if isinstance(call, OpExpr):
        return call.left, call.right
    if isinstance(call, ComparisonExpr) and len(call.operands) == 2:
        return call.operands[0], call.operands[1]
    return None


def _index_partner(
    ctx: FunctionContext | MethodContext, member: Type, own: Type, other: Type, matmul: bool
) -> Type | None:
    """The member of the right union `other` in the place `member` has in the left one, `own`.

    None when the two unions do not pair place by place.

    They do when both operands are made of one variable. Else, `if skip:
    x = x[ok]; y = y[ok]` makes both unions in one branch, so `(N, D)`
    never meets `(K,)`, as in `np.multiply(x, y)`. mypy asks for each
    pair. Only where a cross pair would be a names report and the pairs
    of one place are none: a mismatch in the pair of any place is
    reported as before.
    """
    mine, theirs = _array_union(own), _array_union(other)
    if mine is None or theirs is None or len(mine) != len(theirs):
        return None
    sides = _operator_sides(ctx.context)
    if sides is None or not _one_source(ctx, sides, len(mine)):
        if _union_members(own) is None or _union_members(other) is None:
            return None
        if any(_names_clash(ctx, one, two, matmul) for one, two in zip(mine, theirs)):
            return None
        pairs = [(one, two) for i, one in enumerate(mine) for j, two in enumerate(theirs) if i != j]
        if not any(_names_clash(ctx, one, two, matmul) for one, two in pairs):
            return None
    return next((two for one, two in zip(mine, theirs) if is_same_type(one, member)), None)


def _holds_array_union(tp: Type) -> bool:
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        return any(_union_members(item) is not None for item in proper.items)
    return _union_members(proper) is not None


def _at_place(tp: Type, place: int, width: int) -> Type:
    """The member of a union of `width` arrays in one place, in the items of a tuple too; any other type as it is."""
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        return proper.copy_modified(items=[_at_place(item, place, width) for item in proper.items])
    members = _union_members(proper)
    return tp if members is None or len(members) != width else members[place]


def paired_members_hook(ctx: FunctionContext | MethodContext, hook: Callable[..., Type]) -> Type:
    """A numpy call whose operands are made of one union variable: their members pair place by place.

    mypy calls the hook of a method once for each member of the object,
    with the whole unions as arguments, and it splits the unions given to
    an overloaded function into every combination. `np.dot(y[:, None],
    y[None, :])` and `A[np.arange(len(A)), A.argmax(axis=1)]` never see
    two members of one variable.
    """
    try:
        arg_types = _paired_arg_types(ctx)
    except Exception:
        _swallowed(ctx, "paired_members_hook")
        arg_types = None
    return hook(ctx if arg_types is None else ctx._replace(arg_types=arg_types))


def _paired_arg_types(ctx: FunctionContext | MethodContext) -> list[list[Type]] | None:
    """The argument types at the place of the member mypy has picked, None where they do not pair."""
    args = [(tp, expr) for types, exprs in zip(ctx.arg_types, ctx.args) for tp, expr in zip(types, exprs)]
    split = _split_types(ctx)
    if not any(expr in split or _holds_array_union(tp) for tp, expr in args):
        return None
    unions = [(tp, whole, expr) for tp, expr in args if _holds_array_union(whole := _whole_arg_type(ctx, tp, expr))]
    owner = _object_expr(ctx)
    if isinstance(ctx, MethodContext) and owner is not None:
        unions.insert(0, (ctx.type, _whole_type(ctx, owner), owner))
    # The first operand that mypy has split says which place this is.
    picked, whole, _ = next((u for u in unions if _union_members(u[1]) and _union_members(u[0]) is None), (None,) * 3)
    members = None if picked is None or whole is None else _union_members(whole)
    if picked is None or members is None:
        return None
    exprs = [expr for _, whole, expr in unions if _holds_array_union(whole)]
    places = [place for place, member in enumerate(members) if is_same_type(member, picked)]
    if len(exprs) < 2 or len(places) != 1 or not _one_source(ctx, exprs, len(members)):
        return None

    def paired(tp: Type, expr: Expression) -> Type:
        out = _at_place(_whole_arg_type(ctx, tp, expr), places[0], len(members))
        return tp if _union_members(out) is not None else out

    return [[paired(tp, expr) for tp, expr in zip(types, exprs)] for types, exprs in zip(ctx.arg_types, ctx.args)]


def _augmented_verdict(ctx: FunctionContext | MethodContext, target: Type, value: Type) -> Type | None:
    """`v <op>= w` on a union `v`, for its member `target` (issue 354).

    mypy checks it as `v = v <op> w`, one member of `v` at a time, and
    then assigns the result to `v`. In place, a member of `v` keeps its
    shape whenever one member of `w` fits it: `v = np.zeros(u.shape[0])`
    and `v += u.sum(axis=0)` pair the members of one `u`, and a cross
    pair must not add a member `v` does not hold. When every member of
    `w` provably does not fit, the in-place message is the report.
    `target` is the result either way; None when this is no such
    statement or a member cannot be read.
    """
    call = ctx.context
    if not isinstance(call, OpExpr) or not _augmented_target(ctx, call):
        return None
    members = _union_members(_quiet_type(ctx, call.left))
    lhs = _parts_or_unpack(target)
    if members is None or lhs is None or _has_unpack(lhs[0]):
        return None
    if not any(is_same_type(target, member) for member in members):
        return None
    first: str | None = None
    unread = False
    for member in _members_or_self(value):
        part = _parts_or_unpack(member)
        if part is None or _has_unpack(part[0]):
            unread = True
            continue
        checked, message = _inplace_check(list(lhs[0]), list(part[0]), None)
        if checked and message is None:
            return target
        if message is None:
            unread = True
        first = first or message
    if unread or first is None:
        return None
    ctx.api.fail(first, ctx.context, code=NUMTY_BROADCAST)
    return target


def _union_pair_hook(
    ctx: MethodContext, hook: Callable[[MethodContext], Type], name: str
) -> Type:
    """One error for an operator on a union of arrays (issue #265).

    With a union operand mypy calls the method hook for each pair of
    members, and each pair that does not fit gave its own error. When
    the operation is an error (see _union_verdict), each call reports
    the same message, and mypy shows it once.
    """
    try:
        if ctx.arg_types and len(ctx.arg_types[0]) == 1:
            if name != "__matmul__":
                augmented = _augmented_verdict(ctx, ctx.type, ctx.arg_types[0][0])
                if augmented is not None:
                    return augmented
            paired = _paired_member(ctx)
            if paired is not None:
                return hook(ctx._replace(arg_types=[[paired], *ctx.arg_types[1:]]))
            operands = _operator_operands(ctx, None, ctx.type, ctx.arg_types[0][0])
            if operands is not None:
                message = _union_verdict(ctx, operands[0], operands[1], "matmul" in name)
                if message is not None:
                    _union_fail(ctx, message, name)
                    return ctx.default_return_type
                partner = _index_partner(ctx, ctx.type, *operands, "matmul" in name)
                if partner is not None:
                    return hook(ctx._replace(arg_types=[[partner], *ctx.arg_types[1:]]))
    except Exception:
        _swallowed(ctx, "_union_pair_hook")
    return hook(ctx)


def _union_reflected_hook(
    ctx: FunctionContext | MethodContext,
    name: str,
    solve: Callable[[MethodContext], Type] | None = None,
) -> Type:
    """An operator whose right operand is an array union: check and solve.

    Issue #252. For `a - u` with `u` a union of arrays, mypy calls the
    reflected method on the union first (`u.__rsub__(a)`), because the
    union covers the type of `a` at runtime. A call on a union has no
    object type, so no method hook and no signature hook runs, and the
    stubs accept the call: a provable mismatch gave no error. The only
    hook that mypy asks for has the name "__rsub__ of ndarray": a function
    hook for most operators, a method hook for `/` and the comparisons.

    This hook reports the mismatch when the left operand cannot fit any
    member of the union. mypy then checks each pair of members, where
    the method hooks run as usual. A left operand that fits one member
    is not reported: the members of two unions can be paired (the same
    union on both sides).

    Issue #256. Without a mismatch, the result is the union of the results
    of `solve` (the method hook of `numpy.ndarray.<name>`) for each member
    that fits the left operand. mypy calls this hook once for each member
    without telling which one, so each call gives the whole union.
    """
    try:
        # `__rpow__` has a second formal (mod), which has no actual argument.
        if not ctx.arg_types or len(ctx.arg_types[0]) != 1:
            return ctx.default_return_type
        left = ctx.arg_types[0][0]
        operands = _operator_operands(ctx, _REFLECTED_BROADCAST[name], left)
        if operands is None:
            return ctx.default_return_type
        augmented = None if name == "__rmatmul__" else _augmented_verdict(ctx, left, operands[1])
        if augmented is not None:
            return augmented
        members = _union_members(operands[1])
        # Issue 354: with a number or `Any` among the members (`F64[5, 1] | Any`)
        # each array member is checked alone, as the forward method does.
        loose = members is None
        members = members or _scalar_union_members(operands[1])
        if members is None:
            return ctx.default_return_type
        matmul = name == "__rmatmul__"
        partner = _index_partner(ctx, left, *operands, matmul)
        if partner is not None and _parts_or_unpack(partner):
            members = [partner]
        first: str | None = None
        fits: list[Type] = []
        anys: list[Type] = []
        for member in members:
            if isinstance(get_proper_type(member), AnyType) or _is_scalar_member(member):
                if isinstance(get_proper_type(member), AnyType):
                    anys.append(member)
                continue
            message = _shape_clash(ctx, left, member, matmul)
            if message is None:
                fits.append(member)
            elif first is None:
                first = message
        if first is not None and (loose or _array_union(operands[0]) is None):
            _union_fail(ctx, first, name)
            return ctx.default_return_type
        if not fits:
            if first is not None:
                _union_fail(ctx, _union_verdict(ctx, operands[0], operands[1], matmul) or first, name)
            return ctx.default_return_type
        if solve is None:
            return ctx.default_return_type
        results = anys + [
            solve(
                MethodContext(
                    type=get_proper_type(member),
                    arg_types=ctx.arg_types,
                    arg_kinds=ctx.arg_kinds,
                    callee_arg_names=ctx.callee_arg_names,
                    arg_names=ctx.arg_names,
                    default_return_type=ctx.default_return_type,
                    args=ctx.args,
                    context=ctx.context,
                    api=ctx.api,
                )
            )
            for member in fits
        ]
        return _union_results(results)
    except Exception:
        _swallowed(ctx, "_union_reflected_hook")
    return ctx.default_return_type


def _union_signature_clash(ctx: MethodSigContext, matmul: bool) -> bool:
    """Whether a pair of members of the operands provably does not fit.

    For the signature hooks: with such a pair the method hook reports the
    mismatch, and Any formals keep mypy from adding an [operator] error
    for each pair (issues #261, #264).
    """
    call = ctx.context
    pairs: list[tuple[Expression, Expression]] = []
    if isinstance(call, OpExpr):
        pairs = [(call.left, call.right)]
    elif isinstance(call, ComparisonExpr):
        pairs = [(call.operands[i], call.operands[i + 1]) for i in range(len(call.operators))]
    for left_expr, right_expr in pairs:
        left = _quiet_type(ctx, left_expr)
        right = _quiet_type(ctx, right_expr)
        for member in _members_or_self(left):
            for other in _members_or_self(right):
                if _shape_clash(ctx, member, other, matmul) is not None:
                    return True
    return False
