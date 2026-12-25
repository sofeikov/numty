"""_bindings.py — how a name is bound in the function that uses it: the
enclosing function of a line, how many times a name is assigned there,
whether a loop rebinds it, and the value of a name bound once. Split out
of _indexing.py (near the 2000-line limit) so the size readers of earlier
layers (`_fold_dim_expr`) can follow a local too (issue 359). Top-level
imports go to earlier layers only (order in tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

from mypy.nodes import (
    BytesExpr, CallExpr, ComparisonExpr, Expression, FloatExpr, IntExpr, ListExpr, MemberExpr, NameExpr, OpExpr, RefExpr, StarExpr,
    StrExpr, TupleExpr, TypeInfo, UnaryExpr, Var,
)
from mypy.types import Instance, LiteralType, NoneType, TypeVarType, UnionType, get_proper_type

from ._errors import _swallowed
from ._forms import _ANY_TIME, _WRITTEN_MARK

if TYPE_CHECKING:
    from mypy.plugin import AttributeContext, FunctionContext, FunctionSigContext, MethodContext


def _enclosing_func(
    ctx: MethodContext | FunctionSigContext | FunctionContext | AttributeContext,
    use_line: int,
) -> tuple[str, object | None]:
    """Innermost function containing `use_line`: (fullname, node).

    Best-effort flow-insensitive scope for mask-var reuse (issue #288):
    the same mask variable in the same function reuses one count; a
    variable rebound between uses must not. Different scopes never share
    (documented limit: a global mask reused in two functions mints one
    count per function).
    """
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef

    try:
        tree = getattr(ctx.api, "tree", None)
        module = getattr(tree, "fullname", "") or ""
        if tree is None or use_line <= 0:
            return f"{module}::<module>", None
        best: tuple[str, object | None] = (f"{module}::<module>", None)
        best_span = -1

        def _visit_func(node: object, prefix: str) -> None:
            nonlocal best, best_span
            line = getattr(node, "line", 0) or 0
            end = getattr(node, "end_line", 0) or line
            if not (line <= use_line <= end):
                return
            span = end - line
            fullname = getattr(node, "fullname", "") or f"{module}::{prefix}"
            if best[1] is None or span < best_span or best_span < 0:
                best = (fullname, node)
                best_span = span
            body = getattr(getattr(node, "body", None), "body", []) or []
            for stmt in body:
                _visit_stmt(stmt)

        def _visit_stmt(stmt: object) -> None:
            if isinstance(stmt, _FuncDef):
                _visit_func(stmt, getattr(stmt, "name", "?") or "?")
            elif isinstance(stmt, _Decorator):
                _visit_func(stmt.func, getattr(stmt.func, "name", "?") or "?")
            elif isinstance(stmt, _OverloadedFuncDef):
                for item in stmt.items:
                    _visit_stmt(item)
                if stmt.impl is not None:
                    _visit_stmt(stmt.impl)
            elif isinstance(stmt, _ClassDef):
                members = getattr(getattr(stmt, "defs", None), "body", []) or []
                for member in members:
                    _visit_stmt(member)

        defs = getattr(tree, "defs", []) or []
        for top in defs:
            _visit_stmt(top)
        return best
    except Exception:
        _swallowed(ctx, "_enclosing_func")
        tree = getattr(ctx.api, "tree", None)
        module = getattr(tree, "fullname", "") or "" if tree is not None else ""
        return f"{module}::<module>", None


def _scope_statements(scope: object) -> list:
    """The statements of a scope: a function's body, or a module's own statements."""
    found = getattr(getattr(scope, "body", None), "body", None)
    if found is None:
        found = getattr(scope, "defs", None)
    return found if isinstance(found, list) else []


def _nested_bodies(stmt: object) -> list[list]:
    """The statement lists inside a compound statement.

    `body` is one block (`for`, `while`, `with`, `try`) or a list of
    blocks (`if` / `elif`); `handlers` is the list of `except` blocks.
    """
    out: list[list] = []
    for attr in ("body", "else_body", "finally_body", "handlers"):
        sub = getattr(stmt, attr, None)
        for block in sub if isinstance(sub, list) else [sub]:
            inner = getattr(block, "body", None)
            if isinstance(inner, list) and inner:
                out.append(inner)
    return out


def _shallow_bodies(stmt: object) -> list[list]:
    """`_nested_bodies` without the branches of an `if`: what the counts of issue #288 were built on.

    The records of index positions rely on it (a name assigned in both
    branches of an `if` keeps its record, `bad_index_overrun.py`).
    """
    out: list[list] = []
    for attr in ("body", "else_body", "finally_body"):
        sub = getattr(stmt, attr, None)
        inner = getattr(sub, "body", None) if sub is not None else None
        if isinstance(inner, list) and inner:
            out.append(inner)
    handlers = getattr(stmt, "handlers", None)
    if isinstance(handlers, list):
        for handler in handlers:
            hbody = getattr(getattr(handler, "body", None), "body", None)
            if isinstance(hbody, list) and hbody:
                out.append(hbody)
    return out


def _count_var_assignments(func_node: object | None, varname: str, deep: bool = False) -> tuple[int, bool]:
    """(assignments to `varname`, is_param) in one function body, or at the top level of a module.

    Flow-insensitive: any `Name = ...`, `for Name in ...`, `with ... as
    Name` or `+=` counts. Nested functions/classes are different scopes
    and are skipped (documented limit). `is_param` is whether the name is
    a parameter of the function.
    """
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import ForStmt as _ForStmt
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import OperatorAssignmentStmt as _OpAssign
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef
    from mypy.nodes import WithStmt as _WithStmt

    if func_node is None:
        return 0, False
    arg_names = getattr(func_node, "arg_names", []) or []
    is_param = varname in (arg_names or [])
    count = 0

    def _targets(lvalue: object) -> list[str]:
        if isinstance(lvalue, NameExpr):
            return [lvalue.name]
        if isinstance(lvalue, (TupleExpr, ListExpr)):
            out: list[str] = []
            for item in getattr(lvalue, "items", []) or []:
                out.extend(_targets(item))
            return out
        if isinstance(lvalue, StarExpr):
            return _targets(getattr(lvalue, "expr", None))
        return []

    def _walk(stmts: object) -> None:
        nonlocal count
        items = list(stmts) if isinstance(stmts, list) else []
        for stmt in items:
            if isinstance(stmt, (_FuncDef, _ClassDef, _Decorator, _OverloadedFuncDef)):
                continue
            if isinstance(stmt, _AssignmentStmt):
                for lv in getattr(stmt, "lvalues", []) or []:
                    if varname in _targets(lv):
                        count += 1
            elif isinstance(stmt, _OpAssign):
                if varname in _targets(getattr(stmt, "lvalue", None)):
                    count += 1
            elif isinstance(stmt, _ForStmt):
                if varname in _targets(getattr(stmt, "index", None)):
                    count += 1
            elif isinstance(stmt, _WithStmt):
                for item in getattr(stmt, "items", []) or []:
                    target = item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else None
                    if target is not None and varname in _targets(target):
                        count += 1
            for inner in _nested_bodies(stmt) if deep else _shallow_bodies(stmt):
                _walk(inner)

    _walk(_scope_statements(func_node))
    return count, is_param


def _bound_in_loop(func_node: object | None, varname: str) -> bool:
    """Whether `varname` may hold a value per run of a loop (issue 328).

    A binding inside a `for` / `while` body, or as a `for` target, does;
    so does a name with no binding of its own in the function that is
    not a parameter (a comprehension variable, a walrus, a global).
    """
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import ForStmt as _ForStmt
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef
    from mypy.nodes import WhileStmt as _WhileStmt

    count, is_param = _count_var_assignments(func_node, varname, deep=True)
    if count == 0:
        return not is_param

    def _names(lvalue: object) -> list[str]:
        if isinstance(lvalue, NameExpr):
            return [lvalue.name]
        if isinstance(lvalue, (TupleExpr, ListExpr)):
            return [n for item in getattr(lvalue, "items", []) or [] for n in _names(item)]
        if isinstance(lvalue, StarExpr):
            return _names(getattr(lvalue, "expr", None))
        return []

    def _walk(stmts: object, in_loop: bool) -> bool:
        for stmt in stmts if isinstance(stmts, list) else []:
            if isinstance(stmt, (_FuncDef, _ClassDef, _Decorator, _OverloadedFuncDef)):
                continue
            loop = in_loop or isinstance(stmt, (_ForStmt, _WhileStmt))
            if loop:
                if isinstance(stmt, _ForStmt) and varname in _names(stmt.index):
                    return True
                if isinstance(stmt, _AssignmentStmt) and any(varname in _names(lv) for lv in stmt.lvalues):
                    return True
            for inner in _nested_bodies(stmt):
                if _walk(inner, loop):
                    return True
        return False

    return _walk(getattr(getattr(func_node, "body", None), "body", None), False)


def _same_operand(a: object, b: object) -> bool:
    """Whether two operand expressions read one variable (`u + u`, `self.u * self.u`)."""
    from mypy.nodes import MemberExpr as _MemberExpr

    if isinstance(a, NameExpr) and isinstance(b, NameExpr):
        return a.node is not None and a.node is b.node
    if isinstance(a, _MemberExpr) and isinstance(b, _MemberExpr):
        return a.name == b.name and _same_operand(a.expr, b.expr)
    return False


_SKIPPED_ATTRS = frozenset({"node", "analyzed", "info", "expanded", "__match_args__"})


def _walk_nodes(root: object, line: int | None = None) -> Iterator[object]:
    """Every expression, statement and block under `root`, `root` included.

    With a `line`, statements that do not reach over it are left out, so
    a long module is not read again for each of its errors.

    mypy's compiled `TraverserVisitor` cannot be subclassed from a
    plugin, so the children are read from the attributes mypyc lists
    for each node class. A name's `node` (its symbol), a special form's
    `analyzed` copy and a class's `info` are not children, and a
    function's `expanded` list holds the function itself once mypy has
    checked it.
    """
    from mypy.nodes import Block as _Block
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef
    from mypy.nodes import Statement as _Statement

    def is_elsewhere(item: object) -> bool:
        if line is None or not isinstance(item, _Statement) or item.end_line is None:
            return False
        # The lines of these need not include their decorators.
        if isinstance(item, (_Block, _ClassDef, _Decorator, _OverloadedFuncDef)):
            return False
        return not item.line <= line <= item.end_line

    stack: list[object] = [root]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        if not isinstance(item, (Expression, _Statement, _Block)) or is_elsewhere(item):
            continue
        yield item
        for attr in _node_attrs(item):
            if attr not in _SKIPPED_ATTRS:
                value = getattr(item, attr, None)
                if isinstance(value, (list, tuple, Expression, _Statement, _Block)):
                    stack.append(value)


def _node_attrs(item: object) -> tuple[str, ...]:
    """A node's attribute names: mypyc lists them; an interpreted mypy has `__slots__` and `__dict__`."""
    listed = getattr(type(item), "__mypyc_attrs__", None)
    if listed:
        return tuple(listed)
    names: list[str] = []
    for klass in type(item).__mro__:
        slots = klass.__dict__.get("__slots__", ())
        names.extend((slots,) if isinstance(slots, str) else slots)
    names.extend(getattr(item, "__dict__", {}))
    return tuple(dict.fromkeys(names))


def _single_rvalue(func_node: object | None, varname: str) -> Expression | None:
    """The value of `varname = <expr>` when that is the only binding of the name in the function."""
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef

    count, is_param = _count_var_assignments(func_node, varname, deep=True)
    if is_param or count != 1:
        return None
    found: list[Expression] = []

    def _walk(stmts: object) -> None:
        for stmt in stmts if isinstance(stmts, list) else []:
            if isinstance(stmt, (_FuncDef, _ClassDef, _Decorator, _OverloadedFuncDef)):
                continue
            if isinstance(stmt, _AssignmentStmt) and len(stmt.lvalues) == 1:
                lv = stmt.lvalues[0]
                if isinstance(lv, NameExpr) and lv.name == varname:
                    found.append(stmt.rvalue)
            for inner in _nested_bodies(stmt):
                _walk(inner)

    _walk(getattr(getattr(func_node, "body", None), "body", None))
    return found[0] if len(found) == 1 else None


def _variable_key(var: object) -> tuple[str, int, int]:
    """A variable by its name and the place of its definition, the same in mypy's copies of a function."""
    return getattr(var, "name", "") or "", getattr(var, "line", 0) or 0, getattr(var, "column", 0) or 0


def _bound_values(scope: object, var: object) -> list[tuple[Expression, bool]]:
    """What the assignments of a scope give a variable, at any depth: (value, whether it is unpacked).

    A tuple target over a display of as many items gives the name its
    own item (`r, c = a, np.arange(5)`); over any other value the name
    is one of the parts of that value (`i, j = np.nonzero(m)`), and the
    flag is set. A `:=` counts when no statement binds the name.
    """
    from mypy.nodes import AssignmentExpr as _AssignmentExpr
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef

    found: list[tuple[Expression, bool]] = []
    key = _variable_key(var)

    def _pair(target: object, value: Expression, unpacked: bool) -> None:
        if isinstance(target, NameExpr):
            if _variable_key(target.node) == key:
                found.append((value, unpacked))
        elif isinstance(target, StarExpr):
            _pair(target.expr, value, True)
        elif isinstance(target, (TupleExpr, ListExpr)):
            items = value.items if isinstance(value, (TupleExpr, ListExpr)) and not unpacked else []
            paired = len(items) == len(target.items) and not any(
                isinstance(i, StarExpr) for i in (*target.items, *items)
            )
            for i, part in enumerate(target.items):
                _pair(part, items[i] if paired else value, not paired)

    def _walk(stmts: list) -> None:
        for stmt in stmts:
            if isinstance(stmt, (_FuncDef, _ClassDef, _Decorator, _OverloadedFuncDef)):
                continue
            if isinstance(stmt, _AssignmentStmt):
                for lvalue in stmt.lvalues:
                    _pair(lvalue, stmt.rvalue, False)
            for inner in _nested_bodies(stmt):
                _walk(inner)

    statements = _scope_statements(scope)
    _walk(statements)
    if not found:
        for node in _walk_nodes(statements):
            if isinstance(node, _AssignmentExpr) and _variable_key(node.target.node) == key:
                found.append((node.value, False))
    return found


# Calls that write into an array: methods of it, and functions of numpy
# that take it first.
_WRITING_METHODS = frozenset({"fill", "itemset", "partition", "put", "resize", "sort"})
_WRITING_FUNCTIONS = frozenset({"copyto", "fill_diagonal", "place", "put", "put_along_axis", "putmask"})
# The stubs' type of a ufunc names how many inputs it takes; the arguments past them are its outputs.
_UFUNC_INPUTS = re.compile(r"_UFunc_Nin(\d+)_")
# The place of `out` in the methods of an array (a function declares it, see `_out_place`).
_METHOD_OUT = {
    **dict.fromkeys(("all", "any", "argmax", "argmin", "choose", "dot", "max", "min", "round"), 1),
    **dict.fromkeys(("clip", "compress", "cumprod", "cumsum", "mean", "prod", "std", "sum", "take", "var"), 2),
}
# Calls whose result can be a view of the array, or the array itself.
_VIEW_CALLS = frozenset({
    "asanyarray", "asarray", "ascontiguousarray", "asfortranarray", "atleast_1d", "atleast_2d", "atleast_3d",
    "broadcast_to", "diagonal", "expand_dims", "flip", "fliplr", "flipud", "moveaxis", "ravel", "require", "reshape",
    "rollaxis", "rot90", "squeeze", "swapaxes", "transpose", "view",
})
_VIEW_ATTRS = frozenset({"T", "mT", "flat", "real"})


def _is_module(expr: object) -> bool:
    """Whether an expression is a module (`np`, `np.random`)."""
    from mypy.nodes import MypyFile as _MypyFile

    return isinstance(getattr(expr, "node", None), _MypyFile)


def _ufunc_inputs(callee: object) -> int | None:
    """How many inputs a ufunc takes, None for anything else."""
    tp = getattr(getattr(callee, "node", None), "type", None)
    found = _UFUNC_INPUTS.search(str(getattr(getattr(tp, "type", None), "name", "")))
    return int(found.group(1)) if found is not None else None


def _out_place(callee: object) -> int | None:
    """The place of the `out` argument of a function or an array method, None without one.

    A function declares it (`np.clip` at 3, `np.cumsum` at 3). A method
    is not resolved yet where this is asked, so its place is listed.
    """
    from mypy.nodes import ARG_OPT as _ARG_OPT
    from mypy.nodes import ARG_POS as _ARG_POS
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import MemberExpr as _MemberExpr
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef

    if isinstance(callee, _MemberExpr) and not _is_module(callee.expr):
        return _METHOD_OUT.get(callee.name)
    node = getattr(callee, "node", None)
    for item in node.items if isinstance(node, _OverloadedFuncDef) else [node]:
        func = item.func if isinstance(item, _Decorator) else item
        names, kinds = getattr(func, "arg_names", None) or [], getattr(func, "arg_kinds", None) or []
        if "out" in names and kinds[names.index("out")] in (_ARG_POS, _ARG_OPT):
            return int(names.index("out"))
    return None


def _shared_arrays(value: object) -> list[NameExpr]:
    """The names of the arrays that `value` is, or can be a view of: `b`, `b[1:]`, `b.T`, `b if c else d`."""
    from mypy.nodes import AssignmentExpr as _AssignmentExpr
    from mypy.nodes import CallExpr as _CallExpr
    from mypy.nodes import ConditionalExpr as _ConditionalExpr
    from mypy.nodes import EllipsisExpr as _EllipsisExpr
    from mypy.nodes import IndexExpr as _IndexExpr
    from mypy.nodes import IntExpr as _IntExpr
    from mypy.nodes import MemberExpr as _MemberExpr
    from mypy.nodes import SliceExpr as _SliceExpr

    if isinstance(value, NameExpr):
        return [value]
    if isinstance(value, _ConditionalExpr):
        return _shared_arrays(value.if_expr) + _shared_arrays(value.else_expr)
    if isinstance(value, _AssignmentExpr):
        return [value.target, *_shared_arrays(value.value)]
    if isinstance(value, _IndexExpr):
        keys = value.index.items if isinstance(value.index, TupleExpr) else [value.index]
        plain = all(isinstance(key, (_SliceExpr, _IntExpr, _EllipsisExpr)) for key in keys)
        return _shared_arrays(value.base) if plain else []
    if isinstance(value, _MemberExpr):
        return _shared_arrays(value.expr) if value.name in _VIEW_ATTRS else []
    if not isinstance(value, _CallExpr) or not isinstance(value.callee, (NameExpr, _MemberExpr)):
        return []
    callee = value.callee
    # With `copy=False` these give the array itself where they can.
    if callee.name not in _VIEW_CALLS and not (callee.name in ("array", "astype") and "copy" in value.arg_names):
        return []
    if isinstance(callee, _MemberExpr) and not _is_module(callee.expr):
        return _shared_arrays(callee.expr)
    return _shared_arrays(value.args[0]) if value.args else []


def _written_names(node: object) -> list[NameExpr]:
    """The names of the arrays a statement or a call writes into without binding them again.

    `x[i] = v` and `x[i] += v`, an `out` (by keyword or by place),
    `x.fill(v)` and torch's `x.fill_(v)`, `np.copyto(x, v)`,
    `np.add.at(x, i, v)`, `rng.shuffle(x)`. A write through a view in one
    expression (`x[1:][0] = v`, `x.flat[0] = v`) is one into `x`. A write
    inside a function the array is passed to is not seen.
    """
    from mypy.nodes import ARG_NAMED as _ARG_NAMED
    from mypy.nodes import ARG_POS as _ARG_POS
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import CallExpr as _CallExpr
    from mypy.nodes import IndexExpr as _IndexExpr
    from mypy.nodes import MemberExpr as _MemberExpr
    from mypy.nodes import OperatorAssignmentStmt as _OpAssign
    from mypy.nodes import RefExpr as _RefExpr

    def _root(expr: object) -> list[NameExpr]:
        if isinstance(expr, (TupleExpr, ListExpr)):
            return [name for item in expr.items for name in _root(item)]
        while isinstance(expr, (_IndexExpr, _MemberExpr)):
            expr = expr.base if isinstance(expr, _IndexExpr) else expr.expr
        return [expr] if isinstance(expr, NameExpr) else []

    def _targets(lvalue: object) -> list[NameExpr]:
        if isinstance(lvalue, (TupleExpr, ListExpr)):
            return [name for item in lvalue.items for name in _targets(item)]
        return [] if isinstance(lvalue, (NameExpr, StarExpr)) else _root(lvalue)

    if isinstance(node, _AssignmentStmt):
        return [name for lvalue in node.lvalues for name in _targets(lvalue)]
    if isinstance(node, _OpAssign):
        return _targets(node.lvalue)
    if not isinstance(node, _CallExpr):
        return []
    callee = node.callee
    written = [
        name
        for arg, kind, keyword in zip(node.args, node.arg_kinds, node.arg_names)
        if kind == _ARG_NAMED and keyword == "out"
        for name in _root(arg)
    ]
    if not isinstance(callee, _RefExpr):
        return written
    called = getattr(callee, "name", "")
    if isinstance(callee, _MemberExpr) and (
        called in _WRITING_METHODS or (called.endswith("_") and not called.endswith("__"))
    ):
        written += _root(callee.expr)
    # Another object can have a method of the same name (`queue.put(x)`);
    # a `shuffle` of any object shuffles what it is given.
    writes_first = (
        called == "shuffle"
        or (called in _WRITING_FUNCTIONS and callee.fullname.startswith("numpy."))
        or (called == "at" and isinstance(callee, _MemberExpr) and _ufunc_inputs(callee.expr) is not None)
    )
    if writes_first and node.args:
        written += _root(node.args[0])
    by_place = node.args[: next((i for i, k in enumerate(node.arg_kinds) if k != _ARG_POS), len(node.args))]
    inputs = _ufunc_inputs(callee)
    place = _out_place(callee) if inputs is None else None
    outputs = by_place[inputs:] if inputs is not None else by_place[place : place + 1] if place is not None else []
    return written + [name for arg in outputs for name in _root(arg)]


_VarKey = tuple[str, int, int]


class _Writes(NamedTuple):
    """The in-place writes of a scope by variable, and what decides the order they run in."""

    writes: dict[_VarKey, list[object]]
    # The variables that can hold one array, or views of it, with a variable: itself among them.
    shared: dict[_VarKey, set[_VarKey]]
    # What the assignments give each variable.
    values: dict[_VarKey, list[object]]
    loops: list[object]
    functions: list[object]


# Per scope: its statements, and what `_writes_of` found in them.
_WRITES: dict[int, tuple[object, _Writes]] = {}


def _writes_of(scope: object) -> _Writes:
    """The in-place writes of a scope, its variables that share an array, its loops and its nested functions."""
    from mypy.nodes import AssignmentExpr as _AssignmentExpr
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import ForStmt as _ForStmt
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import LambdaExpr as _LambdaExpr
    from mypy.nodes import WhileStmt as _WhileStmt

    statements = _scope_statements(scope)
    cached = _WRITES.get(id(scope))
    if cached is not None and cached[0] is statements:
        return cached[1]
    found = _Writes({}, {}, {}, [], [])

    def _bind(target: object, value: object) -> None:
        if isinstance(target, (TupleExpr, ListExpr)):
            if isinstance(value, (TupleExpr, ListExpr)) and len(value.items) == len(target.items):
                for part, item in zip(target.items, value.items):
                    _bind(part, item)
            return
        if not isinstance(target, NameExpr) or target.node is None:
            return
        found.values.setdefault(_variable_key(target.node), []).append(value)
        for name in _shared_arrays(value):
            one, other = _variable_key(target.node), _variable_key(name.node)
            if name.node is not None and one != other:
                together = found.shared.get(one, {one}) | found.shared.get(other, {other})
                found.shared.update(dict.fromkeys(together, together))

    for node in _walk_nodes(statements):
        if isinstance(node, (_ForStmt, _WhileStmt)):
            found.loops.append(node)
        elif isinstance(node, (_FuncDef, _LambdaExpr)):
            found.functions.append(node)
        elif isinstance(node, _AssignmentStmt):
            for lvalue in node.lvalues:
                _bind(lvalue, node.rvalue)
        elif isinstance(node, _AssignmentExpr):
            _bind(node.target, node.value)
        for name in _written_names(node):
            if name.node is not None:
                found.writes.setdefault(_variable_key(name.node), []).append(node)
    found.loops.sort(key=_start_of)
    if len(_WRITES) > 256:
        _WRITES.clear()
    _WRITES[id(scope)] = (statements, found)
    return found


def _start_of(node: object) -> tuple[int, int]:
    return getattr(node, "line", 0) or 0, getattr(node, "column", 0) or 0


def _end_of(node: object) -> tuple[int, int]:
    return getattr(node, "end_line", None) or 0, getattr(node, "end_column", None) or 0


def _holds(outer: object, inner: object) -> bool:
    return _start_of(outer) <= _start_of(inner) < _end_of(outer)


def _writes_before(scope: object, use: NameExpr) -> str:
    """Which writes into the array of a variable stand before this use of it: "" for none.

    Two uses with the same answer read the same values, since no write
    stands between them: `.written2` is after the second write in the
    text. In a loop that holds a write and the use, and not the binding,
    the text says so for one pass only, and the answer names the
    innermost such loop (`.written2in1`). Where a nested function holds
    the write or the use, the order of the text says nothing
    (`_ANY_TIME`). A write through a name bound to the array or to a view
    of it (`h = i`, `h = i[1:]`) counts too.
    """
    found = _writes_of(scope)
    key = _variable_key(use.node)
    shared = found.shared.get(key, {key})
    writes = {id(write): write for one in shared for write in found.writes.get(one, [])}.values()
    if not writes:
        return ""

    def _around(outer: object, inner: object) -> bool:
        """Whether `outer` holds `inner`, and a binding of the array is outside."""
        return _holds(outer, inner) and not all(_start_of(outer) <= one[1:] < _end_of(outer) for one in shared)

    if any(_around(function, node) for function in found.functions for node in (use, *writes)):
        return _ANY_TIME
    before = sum(1 for write in writes if _end_of(write) <= _start_of(use))
    again = [
        n
        for n, loop in enumerate(found.loops, 1)
        if _around(loop, use) and any(_around(loop, write) for write in writes)
    ]
    if again:
        return f"{_WRITTEN_MARK}{before}in{again[-1]}"
    return f"{_WRITTEN_MARK}{before}" if before else ""


def _count_writes(scope: object, use: NameExpr) -> str:
    """`_writes_before` for the count of a mask, `_ANY_TIME` where a local holds counts from before and after a write.

    mypy reads such a local with the type of one of its bindings: after
    `sel = x[keep]; keep[0] = False; sel = x[keep]` the size of `sel` can
    be either count, so nothing is proved from it.
    """
    label = _writes_before(scope, use)
    found = _writes_of(scope)
    key = _variable_key(use.node)
    shared = found.shared.get(key, {key})
    if label == _ANY_TIME or not any(one in found.writes for one in shared):
        return label
    for target, values in found.values.items():
        if not any(_holds(value, use) for value in values):
            continue
        for one in found.shared.get(target, {target}):
            for value in found.values.get(one, []):
                for node in _walk_nodes(value):
                    if (
                        isinstance(node, NameExpr)
                        and _variable_key(node.node) in shared
                        and _writes_before(scope, node) != label
                    ):
                        return _ANY_TIME
    return label


def _mask_var_key(ctx: MethodContext | FunctionContext, mask_expr: Expression | None) -> str | None:
    """Stable key for a mask variable use, else None to mint per site (issue #288).

    Same `Name` in the same function (module::func::name), not rebound
    between uses, reuses one unknown. Inline masks (`x[x > 0]`), member
    access, `flatnonzero` results and any rebinding bail to a fresh
    per-site unknown (documented limits). A write into the mask
    (`keep[i] = False`) changes its count: the uses after it share
    another key than the uses before it (`_count_writes`).
    """
    if not isinstance(mask_expr, NameExpr):
        return None
    varname = mask_expr.name
    if not varname or varname in ("True", "False", "None"):
        return None
    try:
        use_line = getattr(mask_expr, "line", 0) or getattr(ctx.context, "line", 0) or 0
        func_fullname, func_node = _enclosing_func(ctx, use_line)
        tree = getattr(ctx.api, "tree", None)
        scope = func_node if func_node is not None else tree
        count, is_param = _count_var_assignments(scope, varname)
        if is_param:
            if count >= 1:
                return None
        elif count > 1:
            return None
        module = getattr(tree, "fullname", "") or ""
        return f"{module}::{func_fullname}::{varname}{_count_writes(scope, mask_expr)}"
    except Exception:
        _swallowed(ctx, "_mask_var_key")
        return None


def _single_rvalue_of(ctx: MethodContext | FunctionContext, expr: NameExpr) -> Expression | None:
    """The value of `expr`'s variable when `name = <value>` is its only binding in the enclosing function."""
    use_line = getattr(expr, "line", 0) or getattr(ctx.context, "line", 0) or 0
    return _single_rvalue(_enclosing_func(ctx, use_line)[1], expr.name)


def _names_bound_to(
    ctx: MethodContext | FunctionContext | AttributeContext, expr: object
) -> tuple[list[str], object] | None:
    """The local names of `name = expr` statements whose whole value is `expr`, and the function, else None."""
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef

    _, func_node = _enclosing_func(ctx, getattr(expr, "line", 0) or 0)
    if func_node is None:
        return None
    names: list[str] = []

    def _walk(stmts: object) -> None:
        for stmt in stmts if isinstance(stmts, list) else []:
            if isinstance(stmt, (_FuncDef, _ClassDef, _Decorator, _OverloadedFuncDef)):
                continue
            if isinstance(stmt, _AssignmentStmt) and stmt.rvalue is expr:
                names.extend(lv.name for lv in stmt.lvalues if isinstance(lv, NameExpr))
            for inner in _nested_bodies(stmt):
                _walk(inner)

    _walk(getattr(getattr(func_node, "body", None), "body", None))
    return names, func_node


def _value_of_rebound_name(
    ctx: MethodContext | FunctionContext | AttributeContext, expr: object
) -> bool:
    """Whether `expr` is the whole value of `name = expr` for a name bound elsewhere too.

    mypy types a local from its first binding, so a size there (`N`,
    `K*N`, `?K@14`) refuses a later `total += y.size` or `n //= 2` that
    is correct code. The readers that give a size (`.size`, `len()`, an
    `int`-list index) give what main gave instead when the name is a
    parameter or is bound more than once in the function.
    """
    try:
        found = _names_bound_to(ctx, expr)
        if found is None:
            return False
        names, func_node = found
        for name in names:
            count, is_param = _count_var_assignments(func_node, name, deep=True)
            if is_param or count > 1:
                return True
        return False
    except Exception:
        _swallowed(ctx, "_value_of_rebound_name")
        return False


def _value_of_local_bound_once(ctx: MethodContext | FunctionContext, expr: object) -> bool:
    """Whether `expr` is the whole value of `name = expr` for a local bound nowhere else in its function."""
    try:
        found = _names_bound_to(ctx, expr)
        if found is None or not found[0]:
            return False
        names, func_node = found
        for name in names:
            count, is_param = _count_var_assignments(func_node, name, deep=True)
            if is_param or count != 1:
                return False
        return True
    except Exception:
        _swallowed(ctx, "_value_of_local_bound_once")
        return False


def _is_conditional_branch(ctx: MethodContext | FunctionContext, expr: object) -> bool:
    """Whether `expr` is a whole branch of a conditional expression (`a if c else expr`).

    The conditional is looked for as the value of an assignment, a
    `return` or an expression statement of the enclosing function.
    """
    from mypy.nodes import ConditionalExpr as _ConditionalExpr
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef

    def _branch_of(value: object) -> bool:
        if not isinstance(value, _ConditionalExpr):
            return False
        return (
            value.if_expr is expr
            or value.else_expr is expr
            or _branch_of(value.if_expr)
            or _branch_of(value.else_expr)
        )

    def _walk(stmts: object) -> bool:
        for stmt in stmts if isinstance(stmts, list) else []:
            if isinstance(stmt, (_FuncDef, _ClassDef, _Decorator, _OverloadedFuncDef)):
                continue
            if _branch_of(getattr(stmt, "rvalue", None)) or _branch_of(getattr(stmt, "expr", None)):
                return True
            if any(_walk(inner) for inner in _nested_bodies(stmt)):
                return True
        return False

    try:
        _, func_node = _enclosing_func(ctx, getattr(expr, "line", 0) or 0)
        if func_node is None:
            return False
        return _walk(getattr(getattr(func_node, "body", None), "body", None))
    except Exception:
        _swallowed(ctx, "_is_conditional_branch")
        return False


# Per module tree: (its statements, binding counts of attributes, of module
# names, names declared `global`, targets per assignment value id, targets of
# the `+=` statements). Rebuilt when the statements are a new list (a daemon
# re-parse).
_TargetIndex = tuple[
    dict[tuple[str, str], int], dict[str, int], set[str], dict[int, list[tuple[str, str, str]]], list[tuple[str, str]]
]
_TARGET_INDEX: dict[int, tuple[object, _TargetIndex]] = {}
# The count an annotated binding adds: it marks the target declared.
_DECLARED = 1 << 20


def _target_index(tree: object) -> _TargetIndex:
    """Bindings of attributes (per class) and module names across one module.

    See _value_of_rebound_target. An attribute is keyed by the innermost
    class around its binding, "" outside every class.
    """
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import Decorator as _Decorator
    from mypy.nodes import ForStmt as _ForStmt
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import GlobalDecl as _GlobalDecl
    from mypy.nodes import MemberExpr as _MemberExpr
    from mypy.nodes import OperatorAssignmentStmt as _OpAssign
    from mypy.nodes import OverloadedFuncDef as _OverloadedFuncDef
    from mypy.nodes import WithStmt as _WithStmt

    # The daemon puts the new statements of an edited module in the old tree object.
    statements = getattr(tree, "defs", None)
    cached = _TARGET_INDEX.get(id(tree))
    if cached is not None and cached[0] is statements:
        return cached[1]
    attrs: dict[tuple[str, str], int] = {}
    names: dict[str, int] = {}
    declared: set[str] = set()
    values: dict[int, list[tuple[str, str, str]]] = {}
    changed: list[tuple[str, str]] = []

    def _flat(lvalue: object) -> list[object]:
        if isinstance(lvalue, (TupleExpr, ListExpr)):
            return [leaf for item in lvalue.items for leaf in _flat(item)]
        if isinstance(lvalue, StarExpr):
            return _flat(lvalue.expr)
        return [lvalue]

    def _walk(stmts: object, level: str, owner: str = "") -> None:
        for stmt in stmts if isinstance(stmts, list) else []:
            if isinstance(stmt, _FuncDef):
                _walk(stmt.body.body, "func", owner)
                continue
            if isinstance(stmt, _Decorator):
                _walk(stmt.func.body.body, "func", owner)
                continue
            if isinstance(stmt, _OverloadedFuncDef):
                for item in stmt.items:
                    func = item.func if isinstance(item, _Decorator) else item
                    _walk(func.body.body, "func", owner)
                if stmt.impl is not None:
                    impl = stmt.impl.func if isinstance(stmt.impl, _Decorator) else stmt.impl
                    _walk(impl.body.body, "func", owner)
                continue
            if isinstance(stmt, _ClassDef):
                _walk(stmt.defs.body, "class", stmt.fullname)
                continue
            if isinstance(stmt, _GlobalDecl):
                declared.update(stmt.names)
            lvalues: list[object] = []
            if isinstance(stmt, _AssignmentStmt):
                lvalues = list(stmt.lvalues)
            elif isinstance(stmt, _OpAssign):
                lvalues = [stmt.lvalue]
            elif isinstance(stmt, _ForStmt):
                lvalues = [stmt.index]
            elif isinstance(stmt, _WithStmt):
                lvalues = [target for target in stmt.target if target is not None]
            found: list[tuple[str, str, str]] = []
            # An annotated binding declares the type, which every binding
            # is checked against: such a target is never "bound again".
            annotated = isinstance(stmt, _AssignmentStmt) and stmt.unanalyzed_type is not None
            for lvalue in lvalues:
                for leaf in _flat(lvalue):
                    if isinstance(leaf, _MemberExpr) or (isinstance(leaf, NameExpr) and level == "class"):
                        key = (owner, leaf.name)
                        attrs[key] = attrs.get(key, 0) + (_DECLARED if annotated else 1)
                        found.append(("attr", owner, leaf.name))
                    elif isinstance(leaf, NameExpr):
                        if level == "module" or leaf.name in declared:
                            names[leaf.name] = names.get(leaf.name, 0) + (_DECLARED if annotated else 1)
                        found.append((level, owner, leaf.name))
            if isinstance(stmt, _AssignmentStmt):
                values[id(stmt.rvalue)] = found
            elif isinstance(stmt, _OpAssign):
                changed.extend((owner, name) for _, owner, name in found)
            for inner in _nested_bodies(stmt):
                _walk(inner, level, owner)

    _walk(statements, "module")
    if len(_TARGET_INDEX) > 64:
        _TARGET_INDEX.clear()
    index = (attrs, names, declared, values, changed)
    _TARGET_INDEX[id(tree)] = (statements, index)
    return index


def _value_of_rebound_target(ctx: MethodContext | FunctionContext, expr: object) -> bool:
    """Whether `expr` is the whole value of an attribute or a module name bound elsewhere too.

    _value_of_rebound_name for the bindings it does not see: mypy types
    `self.Q = np.array([[1.0, 0.0], [0.0, 1.0]])` of an `__init__` from
    that binding, so a method's `self.Q = np.eye(n)` is refused, and a
    module's `g = np.array(0.0)` refuses a function's `global g; g =
    np.zeros(n)`. Flow-insensitive: another binding of `<anything>.Q`
    in the same class or outside every class, or of `g` at module level
    or under `global g`, counts. A target with an annotated binding is
    declared, and every binding is checked against the declaration.
    """
    try:
        tree = getattr(ctx.api, "tree", None)
        if tree is None:
            return False
        attrs, names, declared, values, _ = _target_index(tree)
        for kind, owner, name in values.get(id(expr), []):
            if kind == "attr":
                count = attrs.get((owner, name), 0) + (attrs.get(("", name), 0) if owner else 0)
            elif kind == "module":
                count = names.get(name, 0) + (2 if name in declared else 0)
            else:
                continue
            if 1 < count < _DECLARED:
                return True
        return False
    except Exception:
        _swallowed(ctx, "_value_of_rebound_target")
        return False


# The methods that change the layers a `torch.nn.Sequential` holds. The first three put an item in a list too.
_PUTS_ITEM = ("append", "extend", "insert")
_CHANGES_LAYERS = frozenset({*_PUTS_ITEM, "add_module", "pop", "register_module"})
# The methods of a layer that return the layer itself. The second set can give its parameters another dtype.
_RETURNS_LAYER = frozenset({
    "apply", "cpu", "cuda", "eval", "freeze", "ipu", "requires_grad_", "share_memory", "to_empty", "train",
    "unfreeze", "update", "xpu",
})
_CASTS_LAYER = frozenset({"bfloat16", "double", "float", "half", "to", "type"})
# The functions that make a tensor of the sizes they are given, whatever its values are.
_FILLS = frozenset({"empty", "ones", "rand", "randn", "zeros"})

# What else a name or an attribute that gets a layer holds: that layer alone, the layer in another
# dtype (`net = net.half()`), or another layer.
SAME_LAYER, OTHER_DTYPE, OTHER_LAYER = range(3)


def _same_base(one: object, other: object) -> bool:
    """Whether two expressions name one module, function, object or attribute. `self` is one object in a class."""
    if isinstance(one, NameExpr) and isinstance(other, NameExpr):
        if one.node is None or other.node is None:
            return False
        return one.node is other.node or all(isinstance(x.node, Var) and x.node.is_self for x in (one, other))
    return (
        isinstance(one, MemberExpr) and isinstance(other, MemberExpr) and one.name == other.name
        and _same_base(one.expr, other.expr)
    )


def _same_value(one: object, other: object) -> bool:
    """Whether two expressions make a value of one type, as the two `nn.Linear(4, n)` of two branches do.

    Numbers, integer variables, attributes and calls of the same
    function are compared, and any other expression is another value.
    """
    if isinstance(one, NameExpr) and isinstance(other, NameExpr) and isinstance(one.node, Var):
        kind = get_proper_type(one.node.type)
        return one.node is other.node and (
            isinstance(kind, (LiteralType, TypeVarType))
            or isinstance(kind, Instance) and kind.type.fullname in ("builtins.int", "builtins.bool")
        )
    if isinstance(one, RefExpr):
        return _same_base(one, other)
    if type(one) is not type(other):
        return False
    if isinstance(one, (BytesExpr, FloatExpr, IntExpr, StrExpr)):
        return one.value == getattr(other, "value", None)
    if isinstance(one, (ListExpr, TupleExpr)) and isinstance(other, (ListExpr, TupleExpr)):
        return _same_values(one.items, other.items)
    if isinstance(one, UnaryExpr) and isinstance(other, UnaryExpr):
        return one.op == other.op and _same_value(one.expr, other.expr)
    if isinstance(one, OpExpr) and isinstance(other, OpExpr):
        return one.op == other.op and _same_values([one.left, one.right], [other.left, other.right])
    if isinstance(one, ComparisonExpr) and isinstance(other, ComparisonExpr):
        return one.operators == other.operators and _same_values(one.operands, other.operands)
    if not isinstance(one, CallExpr) or not isinstance(other, CallExpr):
        return False
    makes, also = one.callee, other.callee
    filled = (
        isinstance(makes, MemberExpr) and isinstance(also, MemberExpr) and {makes.name, also.name} <= _FILLS
        and _same_base(makes.expr, also.expr)
    )
    return (
        (filled or _same_base(makes, also)) and one.arg_kinds == other.arg_kinds and one.arg_names == other.arg_names
        and _same_values(one.args, other.args)
    )


def _same_values(ones: list[Expression], others: list[Expression]) -> bool:
    return len(ones) == len(others) and all(map(_same_value, ones, others))


def _keeps_dtype(call: CallExpr) -> bool:
    """Whether `layer.to(...)` names a device only: a string, or a variable of a type or a name that says so."""
    for name, arg in zip(call.arg_names, call.args):
        if name in ("device", "non_blocking") or isinstance(arg, StrExpr):
            continue
        ref = arg.callee if isinstance(arg, CallExpr) else arg
        if not isinstance(ref, RefExpr):
            return False
        kind = get_proper_type(ref.node.type) if isinstance(ref.node, Var) else None
        for one in kind.items if isinstance(kind, UnionType) else [kind]:
            part = get_proper_type(one)
            made = part.fallback if isinstance(part, LiteralType) else part
            known = isinstance(made, Instance) and made.type.fullname in (
                "builtins.bool", "builtins.int", "builtins.str", "torch._C.device",
            )
            if not known and not isinstance(made, NoneType) and not getattr(ref, "name", "").endswith("device"):
                return False
    return True


def _layer_of(value: object) -> tuple[object, bool]:
    """`net` of `net.to(device).eval()`, and whether a call on the way can give another dtype."""
    cast = False
    while isinstance(value, CallExpr) and isinstance(value.callee, MemberExpr):
        name = value.callee.name
        if name not in _RETURNS_LAYER and name not in _CASTS_LAYER:
            break
        cast = cast or (name in _CASTS_LAYER and not (name == "to" and _keeps_dtype(value)))
        value = value.callee.expr
    return value, cast


class _Binding(NamedTuple):
    """`target = value` in one module, or a target that gets what an iterator or a `with` gives, `value` None."""

    target: NameExpr | MemberExpr
    owner: str  # the class around it, "" outside every class
    is_attr: bool  # `x.name`, or a name in the body of a class
    declared: bool
    value: object

    def of_self(self) -> bool:
        """Whether it is an attribute of the class around it."""
        if not isinstance(self.target, MemberExpr):
            return self.is_attr
        base = self.target.expr
        return isinstance(base, NameExpr) and isinstance(base.node, Var) and base.node.is_self


class _Change(NamedTuple):
    """One place where the items of a name or an attribute change, and the items it puts there."""

    target: NameExpr | MemberExpr
    owner: str  # the class around the place, "" outside every class
    items: tuple[object, ...] = ()

    def reaches(self, target: NameExpr | MemberExpr, owner: str, is_attr: bool) -> bool:
        """Whether both can be the same variable."""
        if isinstance(self.target, NameExpr) and isinstance(target, NameExpr):
            return _same_base(self.target, target)
        return (
            isinstance(self.target, MemberExpr) and is_attr
            and self.target.name == target.name and (self.owner == owner or "" in (self.owner, owner))
        )


class _Changes(NamedTuple):
    """What the names and attributes of one module are bound to, and where their items change."""

    bindings: dict[str, list[_Binding]]
    made: dict[int, list[_Binding]]  # by the id of the value
    layers: list[_Change]
    items: dict[int, _Change]  # by the id of the item
    classes: dict[str, TypeInfo]


_CHANGES: dict[int, tuple[object, _Changes]] = {}


def _changes_in(tree: object) -> _Changes:
    """The bindings of a module, where it changes the layers a name holds in place, and where it puts an item in one.

    `net.append(l)`, `net[0] = l`, `del net[0]`, `net += other`, and for
    MLX `net.layers.append(l)` and `net.layers = [...]`. An item is put
    by `append`, `insert`, `d[k] = l` and `rows = [l]`.
    """
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import ClassDef as _ClassDef
    from mypy.nodes import DelStmt as _DelStmt
    from mypy.nodes import DictExpr as _DictExpr
    from mypy.nodes import ForStmt as _ForStmt
    from mypy.nodes import FuncDef as _FuncDef
    from mypy.nodes import IndexExpr as _IndexExpr
    from mypy.nodes import OperatorAssignmentStmt as _OpAssign
    from mypy.nodes import WithStmt as _WithStmt

    # The daemon puts the new statements of an edited module in the old tree object.
    statements = getattr(tree, "defs", None)
    cached = _CHANGES.get(id(tree))
    if cached is not None and cached[0] is statements:
        return cached[1]
    found = _Changes({}, {}, [], {}, {})
    classes: dict[int, str] = {}
    in_functions: set[int] = set()

    def bind(target: object, value: object, declared: bool = False) -> None:
        if isinstance(target, StarExpr):
            bind(target.expr, None)
        elif isinstance(target, (TupleExpr, ListExpr)):
            values = value.items if isinstance(value, (TupleExpr, ListExpr)) else []
            fits = len(values) == len(target.items) and not any(
                isinstance(item, StarExpr) for item in (*values, *target.items)
            )
            for at, item in enumerate(target.items):
                bind(item, values[at] if fits else None)
        elif isinstance(target, (NameExpr, MemberExpr)):
            owner = classes.get(id(target), "")
            is_attr = isinstance(target, MemberExpr) or (owner != "" and id(target) not in in_functions)
            one = _Binding(target, owner, is_attr, declared, value)
            found.bindings.setdefault(target.name, []).append(one)
            if value is not None:
                found.made.setdefault(id(_layer_of(value)[0]), []).append(one)

    def change(target: object) -> None:
        for one in (target, target.expr if isinstance(target, MemberExpr) and target.name == "layers" else None):
            if isinstance(one, (NameExpr, MemberExpr)):
                found.layers.append(_Change(one, classes.get(id(one), "")))

    def put(target: object, *items: object) -> None:
        if isinstance(target, (NameExpr, MemberExpr)):
            where = _Change(target, classes.get(id(target), ""), items)
            found.items.update((id(item), where) for item in items)

    for node in _walk_nodes(statements):
        if isinstance(node, _ClassDef):
            found.classes[node.fullname] = node.info
            classes.update((id(inner), node.fullname) for inner in _walk_nodes(node.defs))
        elif isinstance(node, _FuncDef):
            if id(node) in classes:
                in_functions.update(id(inner) for inner in _walk_nodes(node.body))
        elif isinstance(node, CallExpr) and isinstance(node.callee, MemberExpr):
            if node.callee.name in _CHANGES_LAYERS:
                change(node.callee.expr)
            if node.callee.name in _PUTS_ITEM:
                put(node.callee.expr, *node.args)
        elif isinstance(node, _OpAssign):
            change(node.lvalue)
        elif isinstance(node, _DelStmt) and isinstance(node.expr, _IndexExpr):
            change(node.expr.base)
        elif isinstance(node, _ForStmt):
            bind(node.index, None)
        elif isinstance(node, _WithStmt):
            for target in node.target:
                bind(target, None)
        elif isinstance(node, _AssignmentStmt):
            for target in node.lvalues:
                bind(target, node.rvalue, node.unanalyzed_type is not None)
                if isinstance(target, _IndexExpr):
                    change(target.base)
                    put(target.base, node.rvalue)
                elif isinstance(target, MemberExpr) and target.name == "layers":
                    change(target.expr)
                if isinstance(node.rvalue, ListExpr) and node.rvalue.items:
                    put(target, *node.rvalue.items)
                elif isinstance(node.rvalue, _DictExpr) and node.rvalue.items:
                    put(target, *(value for _, value in node.rvalue.items))
    if len(_CHANGES) > 64:
        _CHANGES.clear()
    _CHANGES[id(tree)] = (statements, found)
    return found


def _is_one_variable(one: _Binding, other: _Binding, classes: dict[str, TypeInfo]) -> bool:
    """Whether the type of `one` is that of `other` too: one name, or one attribute of a class or an object."""
    if not one.is_attr or not other.is_attr:
        return not one.is_attr and not other.is_attr and _same_base(one.target, other.target)
    if not one.of_self():
        # `out.fc = l`: the class of `out` is not known here.
        return not other.of_self() and _same_base(one.target, other.target)
    if not other.of_self() and isinstance(getattr(other.target, "expr", None), MemberExpr) and other.owner == one.owner:
        return False  # `self.block.fc`, which is no attribute of `self`
    here, there = classes.get(one.owner), classes.get(other.owner)
    if one.owner == other.owner or other.owner == "" or here is None or there is None:
        return one.owner == other.owner or other.owner == ""
    return here.has_base(other.owner) or there.has_base(one.owner)  # a subclass gives its own layer


def other_layer(ctx: FunctionContext, *, holds_layers: bool = False, makes_type: bool = False) -> int:
    """What the name, attribute, list or dict that gets the layer a constructor makes gets elsewhere.

    mypy types `self.fc = nn.Linear(4, 10)` and the items of `layers`
    in `layers.append(nn.Linear(4, 10))` from that place, so another
    size at a later one is refused. A `Sequential` keeps the layers it
    was made with through `net.append(l)`. A name that
    `allow_redefinition` types at each binding is not bound again. With
    `makes_type`, a target whose type is not that of its value, as the
    `weight` of a layer, is not either.
    """
    expr = ctx.context
    tree = getattr(ctx.api, "tree", None)
    if tree is None:
        return SAME_LAYER
    try:
        changes = _changes_in(tree)
        found = SAME_LAYER
        targets = changes.made.get(id(expr), [])
        for one in targets:
            others = [
                other for other in changes.bindings[one.target.name]
                if other is one or _is_one_variable(one, other, changes.classes)
            ]
            if (makes_type and not one.of_self() and one.is_attr) or any(other.declared for other in others) or (
                not one.is_attr and ctx.api.options.allow_redefinition
            ):
                continue
            for other in others:
                value, cast = _layer_of(other.value)
                empty = isinstance(value, NameExpr) and value.name == "None"
                if not (empty or value is expr or _same_base(value, other.target) or _same_value(value, expr)):
                    return OTHER_LAYER
                found = OTHER_DTYPE if cast and len(others) > 1 else found
        put = changes.items.get(id(expr))
        if put is not None and any(
            other.reaches(put.target, put.owner, isinstance(put.target, MemberExpr))
            and not all(_same_value(item, expr) for item in other.items)
            for other in {id(place): place for place in changes.items.values()}.values() if other is not put
        ):
            return OTHER_LAYER
        if holds_layers and any(
            change.reaches(one.target, one.owner, one.is_attr) for one in targets for change in changes.layers
        ):
            return OTHER_LAYER
        return found
    except Exception:
        _swallowed(ctx, "other_layer")
        return SAME_LAYER


def value_of_attribute_set_again(ctx: MethodContext | FunctionContext | AttributeContext, expr: object) -> bool:
    """Whether `expr` is the whole value of an attribute, or of a name under `global`, that gets another value too.

    `allow_redefinition` gives a name a type for each value, but not an
    attribute. `x += 1` writes into the array it has.
    """
    tree = getattr(ctx.api, "tree", None)
    if tree is None:
        return False
    attrs, names, declared, values, changed = _target_index(tree)
    for kind, owner, name in values.get(id(expr), []):
        if kind == "attr":
            keys = {(owner, name), ("", name)}
            count = sum(attrs.get(key, 0) - changed.count(key) for key in keys)
        elif name in declared:
            count = names.get(name, 0) - sum(1 for _, other in changed if other == name)
        else:
            continue
        if 1 < count < _DECLARED // 2:
            return True
    return False
