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

from mypy.literals import literal_hash
from mypy.nodes import (
    AssignmentStmt, BytesExpr, CallExpr, ClassDef, ComparisonExpr, ComplexExpr, ConditionalExpr, Decorator,
    EllipsisExpr, Expression, FloatExpr, FuncDef, IndexExpr, IntExpr, ListExpr, MemberExpr, NameExpr, OpExpr,
    OverloadedFuncDef, RefExpr, SliceExpr, StrExpr, TupleExpr, UnaryExpr, Var,
)
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext
from mypy.types import Type, UnionType, get_proper_type

from ._errors import _whole_type
from ._guards import _holds_since
from ._bindings import (
    _bound_values, _count_var_assignments, _enclosing_func, _nested_bodies, _scope_statements, _variable_key,
    _walk_nodes,
)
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
    is decided by `y` too, until `y` is bound again. A conditional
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
        name, value = str(source.key[0]), values[0][0]
        count, param = _count_var_assignments(scope, name, deep=True)
        if len(source.key) > 3 or count != (0 if param else 1) and not _holds_since(
            ctx, name, (value.line, value.column), (line, max(expr.column, 0))
        ):
            return own
    return found


def _one_source(ctx: _Ctx, exprs: Iterable[Expression], width: int) -> bool:
    """Whether one variable, a union of `width` arrays, decides the member of every one of `exprs`.

    Their members then pair place by place: `(N-1,)` of
    `y = x[1:] if skip else x` never meets the `(N,)` of the same `y`.
    Two variables that one choice makes count as one (`_made_together`).
    """
    sources: set[_Source] = set()
    for expr in exprs:
        found = _sources(ctx, expr, partial(_whole_type, ctx))
        if not found:
            return False
        sources |= found
    return all(source.width == width for source in sources) and (len(sources) == 1 or _made_together(ctx, sources))


def _made_together(ctx: _Ctx, sources: Iterable[_Source]) -> bool:
    """Whether one choice in the program gives each of the variables its member.

    `if skip: X = X[1:]; y = y[1:]` does: the same branches and loops
    bind each of them. So does one condition, in
    `X = A if skip else B; y = a if skip else b`.
    """
    scope = _enclosing_func(ctx, ctx.context.line)[1] or getattr(ctx.api, "tree", None)
    choices = [_choice(scope, source) for source in sources]
    first = choices[0]
    if first is None:
        return False
    if isinstance(first, frozenset):
        return all(choice == first for choice in choices)
    key = literal_hash(first)  # None for a call, whose answer can be another one the second time
    return key is not None and all(isinstance(one, Expression) and literal_hash(one) == key for one in choices)


class _Bindings(NamedTuple):
    """Where a scope gives a variable its values: blocks under a condition or in a loop, conditions of a value."""

    blocks: set[int]
    conditions: list[Expression]
    plain: list[int]


# Per scope: its statements, and the bindings of its variables.
_CHOICES: dict[int, tuple[object, dict[tuple[object, ...], _Bindings]]] = {}


def _bindings_of(scope: object) -> dict[tuple[object, ...], _Bindings]:
    """The bindings of each variable of a scope: read once for each parse."""
    statements = _scope_statements(scope)
    cached = _CHOICES.get(id(scope))
    if cached is not None and cached[0] is statements:
        return cached[1]
    found: dict[tuple[object, ...], _Bindings] = {}

    def walk(statements: list, block: int) -> None:
        for stmt in statements:
            targets = stmt.lvalues if isinstance(stmt, AssignmentStmt) else ()
            for key in {_variable_key(node.node) for target in targets for node in _walk_nodes(target) if (
                isinstance(node, NameExpr)
            )}:
                one = found.setdefault(key, _Bindings(set(), [], []))
                if isinstance(stmt.rvalue, ConditionalExpr):
                    one.conditions.append(stmt.rvalue.cond)
                elif block:
                    one.blocks.add(block)
                else:
                    one.plain.append(stmt.line)
            for inner in () if isinstance(stmt, (ClassDef, Decorator, FuncDef, OverloadedFuncDef)) else (
                _nested_bodies(stmt)
            ):
                walk(inner, id(inner))

    walk(statements, 0)
    if len(_CHOICES) > 256:
        _CHOICES.clear()
    _CHOICES[id(scope)] = (statements, found)
    return found


def _choice(scope: object, source: _Source) -> frozenset[int] | Expression | None:
    """The blocks under a condition or in a loop that bind a variable, or the condition of its one value."""
    one = _bindings_of(scope).get(source.key)
    if one is None:
        return None
    if one.conditions:
        return one.conditions[0] if len(one.conditions) == 1 and not one.blocks and not one.plain else None
    return frozenset(one.blocks) or None
