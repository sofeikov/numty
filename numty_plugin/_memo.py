"""The type of an operand, checked once for each state of the names in it.

A hook asks mypy for the type of an operand expression, and mypy checks
the whole operand for it. mypy keeps the answer until its binder (the
narrowed types of names) reports a change. A conditional expression
(`x if c else y`) reports one each time it is checked, and so do a walrus
and a comprehension under `allow_redefinition`, also when every name has
the type it had. In a chain of operators each level then checks the
levels under it again, and the time multiplies at each operator.

`expression_type` compares the state itself: the narrowed type of every
name, the names whose type is still partial, and the pass. An answer is
used again only in an equal state, and it is kept only when the check
left the state as it was. As in mypy, nothing is kept in a lambda, whose
parameters have another type in each context, or in a function mypy will
check again. An answer from inside the capped rechecks of
`_builders._undegraded_args` can know less than one from outside them,
and never stands for it. The answers are held in mypy's own cache, under
a key mypy does not use, so they go when mypy empties it: after each
statement of a block.

Imports ._state and mypy only.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from mypy.checker import TypeChecker
from mypy.nodes import (
    BytesExpr, ComplexExpr, EllipsisExpr, FloatExpr, IntExpr, LambdaExpr, NameExpr, StrExpr, TempNode,
)

from ._state import STATE

if TYPE_CHECKING:
    from mypy.errors import ErrorInfo
    from mypy.nodes import Expression, Var
    from mypy.types import Type

# In the place of the type context of mypy's own keys.
_NUMTY = object()
# Checked faster than looked up, or not the same in each context.
_NOT_KEPT = (
    BytesExpr, ComplexExpr, EllipsisExpr, FloatExpr, IntExpr, LambdaExpr, NameExpr, StrExpr, TempNode,
)


class _State(NamedTuple):
    """What the type of an expression depends on, apart from the expression."""

    binder: object
    pass_num: int
    unreachable: bool
    narrowed: dict[Any, Any]
    partial: list[Var]


class _Checked(NamedTuple):
    """An operand's type with what its check gave: its errors and the types of its parts."""

    state: _State
    depth: int
    tp: Type
    errors: list[ErrorInfo]
    parts: dict[Expression, Type]


def _state(checker: TypeChecker) -> _State:
    narrowed: dict[Any, Any] = {}
    for frame in checker.binder.frames:
        narrowed.update(frame.types)
    partial = [var for scope in checker.partial_types for var in scope.map]
    return _State(checker.binder, checker.pass_num, checker.binder.is_unreachable(), narrowed, partial)


def _same_state(a: _State, b: _State) -> bool:
    if a.binder is not b.binder or a.pass_num != b.pass_num or a.unreachable != b.unreachable:
        return False
    if len(a.partial) != len(b.partial) or any(x is not y for x, y in zip(a.partial, b.partial)):
        return False
    if a.narrowed.keys() != b.narrowed.keys():
        return False
    for key, one in a.narrowed.items():
        other = b.narrowed[key]
        if one is not other and (one.from_assignment != other.from_assignment or one.type != other.type):
            return False
    return True


def expression_type(checker: Any, expr: Expression) -> Type:
    """`checker.get_expression_type(expr)`, with its errors, checked once for each state of the names in it.

    An argument may be read before mypy checks the call, and a name in
    it may have no type yet: `t = Timer(1.0, lambda: t.cancel())`. mypy
    then checks the function again, and infers no variable until it
    does. It leaves that mark out for a lambda it checks with the type
    of the parameter, so `t` gets its type from the call. The read here
    knows no parameter: it leaves the mark as it was, and mypy's own
    check of the argument sets it where it must.
    """
    deferred = getattr(checker, "current_node_deferred", False)
    try:
        return _expression_type(checker, expr)
    finally:
        if not deferred and isinstance(checker, TypeChecker):
            checker.current_node_deferred = False


def _expression_type(checker: Any, expr: Expression) -> Type:
    if (
        isinstance(expr, _NOT_KEPT)
        or not isinstance(checker, TypeChecker)
        or checker.options.disable_expression_cache
        or checker.current_node_deferred
        or checker.expr_checker.in_lambda_expr
        # One member of a union, which mypy tries an overload with.
        or expr in checker.expr_checker.type_overrides
    ):
        tp: Type = checker.get_expression_type(expr)
        return tp
    cache: dict[Any, Any] = checker.expr_checker.expr_cache
    before = _state(checker)
    kept = cache.get((expr, _NUMTY))
    if kept is not None and kept.depth <= STATE.recheck_depth and _same_state(kept.state, before):
        checker.store_types(kept.parts)
        checker.msg.add_errors(kept.errors)
        kept_type: Type = kept.tp
        return kept_type
    version = checker.binder.version
    with checker.msg.filter_errors(filter_errors=True, save_filtered_errors=True) as watcher:
        with checker.local_type_map as parts:
            tp = checker.get_expression_type(expr)
    errors = watcher.filtered_errors()
    if not checker.current_node_deferred and (
        checker.binder.version == version or _same_state(before, _state(checker))
    ):
        cache[(expr, _NUMTY)] = _Checked(before, STATE.recheck_depth, tp, errors, parts)
    checker.store_types(parts)
    checker.msg.add_errors(errors)
    return tp
