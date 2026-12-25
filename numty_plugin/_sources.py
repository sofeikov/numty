"""_sources.py — the variable that decides which member of its union a value has.

An operand made of one union variable alone (`y[:, None]`, `np.diag(y)`)
has the member that the variable has, so the members of two such operands
pair place by place. Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from typing import NamedTuple

from mypy.nodes import (
    BytesExpr, CallExpr, ComparisonExpr, ComplexExpr, EllipsisExpr, Expression, FloatExpr, IndexExpr, IntExpr,
    ListExpr, MemberExpr, NameExpr, OpExpr, RefExpr, SliceExpr, StrExpr, TupleExpr, UnaryExpr, Var,
)
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext
from mypy.types import Type, UnionType, get_proper_type

from ._errors import _whole_type
from ._bindings import _bound_values, _count_var_assignments, _enclosing_func, _variable_key
from ._types import _parts_or_unpack, _union_members

_Ctx = FunctionContext | MethodContext | FunctionSigContext

# Values with no shape of their own, whatever the program does.
_CONSTANTS = (BytesExpr, ComplexExpr, EllipsisExpr, FloatExpr, IntExpr, StrExpr)
# Functions whose answer depends on their arguments only.
_PURE_MODULES = ("numpy.", "scipy.", "math.")
_PURE_BUILTINS = frozenset("builtins." + name for name in (
    "abs", "bool", "complex", "divmod", "float", "int", "len", "pow", "range", "round", "slice", "sum",
))


class _Source(NamedTuple):
    """A variable that holds a union of arrays, and how many members it has."""

    key: tuple[object, ...]
    width: int


def _union_width(tp: Type | None) -> int:
    """How many members a union has, 1 for any other type."""
    proper = None if tp is None else get_proper_type(tp)
    return len(proper.relevant_items()) if isinstance(proper, UnionType) else 1


def _is_array(tp: Type | None) -> bool:
    """Whether a type is an array, or a union of arrays."""
    return tp is not None and all(_parts_or_unpack(member) for member in _union_members(tp) or [tp])


def _sources(
    ctx: _Ctx, expr: object, read: Callable[[Expression], Type | None], depth: int = 0
) -> set[_Source] | None:
    """The variables that decide which member of its union `expr` has, None where that is not known.

    `y[:, None]`, `y.mean(axis=0)` and `np.diag(y)` have the member that
    `y` has. A local bound once stands for its value: `sd = y.std(axis=0)`
    is decided by `y` too, where `y` is not bound again. A conditional
    expression or a call of a user's function takes a choice of its own.
    `read` gives the type of a part of the expression.
    """
    def together(parts: Iterable[object]) -> set[_Source] | None:
        out: set[_Source] = set()
        for part in parts:
            found = None if part is None else _sources(ctx, part, read, depth)
            if part is not None and found is None:
                return None
            out |= found or set()
        return out

    if expr is None or isinstance(expr, _CONSTANTS):
        return set()
    if isinstance(expr, RefExpr) and not isinstance(expr.node, Var) and expr.node is not None:
        return set()  # a module, a function, a class
    if isinstance(expr, NameExpr):
        return _sources_of_name(ctx, expr, read, depth)
    if isinstance(expr, UnaryExpr):
        return _sources(ctx, expr.expr, read, depth)
    if isinstance(expr, OpExpr):
        return None if expr.op in ("and", "or") else together((expr.left, expr.right))
    if isinstance(expr, ComparisonExpr):
        return together(expr.operands)
    if isinstance(expr, SliceExpr):
        return together((expr.begin_index, expr.end_index, expr.stride))
    if isinstance(expr, (TupleExpr, ListExpr)):
        return together(expr.items)
    if isinstance(expr, IndexExpr):
        base = expr.base
        # An item of a list or a tuple is one of several values.
        sized = _is_array(read(base)) or (isinstance(base, MemberExpr) and base.name == "shape")
        found = together((base, expr.index)) if sized else set()
    elif isinstance(expr, MemberExpr):
        found = _sources(ctx, expr.expr, read, depth)
        width = _union_width(read(expr)) if found == set() else 1
        if width > 1 and isinstance(expr.expr, NameExpr) and isinstance(expr.expr.node, Var):
            return {_Source((*_variable_key(expr.expr.node), expr.name), width)}
    elif isinstance(expr, CallExpr):
        callee = expr.callee
        if isinstance(callee, RefExpr) and (
            callee.fullname.startswith(_PURE_MODULES) or callee.fullname in _PURE_BUILTINS
        ):
            found = together(expr.args)
        elif isinstance(callee, MemberExpr) and _is_array(read(callee.expr)):
            found = together((callee.expr, *expr.args))
        else:
            return None
    else:
        return None
    # An item of a list of unions, a field: its member is a choice of its own.
    return None if found == set() and _union_width(read(expr)) > 1 else found


def _sources_of_name(
    ctx: _Ctx, expr: NameExpr, read: Callable[[Expression], Type | None], depth: int
) -> set[_Source]:
    width = _union_width(read(expr))
    if width < 2:
        return set()
    own = {_Source(_variable_key(expr.node), width)}
    line = expr.line or ctx.context.line
    scope = _enclosing_func(ctx, line)[1]
    # An annotation can name the members in another order than the value has them.
    inferred = isinstance(expr.node, Var) and expr.node.is_inferred
    if depth > 4 or scope is None or not inferred or _count_var_assignments(scope, expr.name, deep=True) != (1, False):
        return own
    values = _bound_values(scope, expr.node)
    if len(values) != 1 or not 0 < values[0][0].line < line:
        return own
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    found = _sources(ctx, values[0][0], lookup, depth + 1) if callable(lookup) else None
    if not found:
        return own
    for source in found:
        # The variable it was made of must hold the same value still.
        count, param = _count_var_assignments(scope, str(source.key[0]), deep=True)
        if len(source.key) > 3 or count != (0 if param else 1):
            return own
    return found


def _one_source(ctx: _Ctx, exprs: Iterable[Expression], width: int) -> bool:
    """Whether one variable, a union of `width` arrays, decides the member of every one of `exprs`.

    Their members then pair place by place: `(N-1,)` of
    `y = x[1:] if skip else x` never meets the `(N,)` of the same `y`.
    """
    sources = [_sources(ctx, expr, partial(_whole_type, ctx)) for expr in exprs]
    first = sources[0]
    return first is not None and len(first) == 1 and next(iter(first)).width == width and all(
        found == first for found in sources
    )
