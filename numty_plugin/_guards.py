"""Tests on a size's value that hold at a hook site (issue 404).

mypy has no plugin hook for narrowing on a condition, so the tests are
found here: from the site of a hook (its line and column), the source
of the function around it is read (stdlib `ast`, as `_returns` reads
it), and the tests that certainly hold at the site are collected:

- the test of an `if` whose branch holds the site (the `else` branch
  holds the test's negation);
- an `assert` before the site in its block or in a block around it;
- an `if` before the site whose branch ends in `raise`, `return`,
  `continue` or `break`: the rest of the block runs only when the
  test took the other branch.

Each test is read from mypy's own node for it as equalities `E == c`
with an integer `c` (`and`, `or` and `not` are taken apart where the
result is still certain). A test counts only when `E` is a local name,
or attributes and constant indexes of one (`n`, `self.nstates`,
`X.shape[1]`), and nothing in the function rebinds it between the test
and the site: a store to the name or to a prefix of `E` (`X = ...`,
`self.nstates = ...`) after the test and before the site, or anywhere
in a loop that holds the site and not the test. A `global` or
`nonlocal` name never counts. A site in a nested function, a lambda, a
class body or a generator expression gets nothing from the code around
it.

`_sizes_at_one` reads the equalities as sizes: `E == 1` where mypy
typed `E` as a named size `N` (`X.shape[1]` of `X: F64[P, N]`, a
parameter `n: N`, an attribute set from `A.shape[0]`, a property whose
body is `return self.A.shape[0]`) says that `N` is 1 at the site.
A test on `.ndim` does not come through here: mypy narrows the union
itself once `.ndim` has a literal type per member (`_sequences`, issue
354). Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

import ast
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from mypy.expandtype import expand_type_by_instance
from mypy.maptype import map_instance_to_supertype
from mypy.nodes import (
    ARG_POS, AssertStmt, AssignmentStmt, Block, CallExpr, ClassDef, ComparisonExpr, Decorator, Expression,
    ExpressionStmt, FuncDef, IfStmt, IndexExpr, IntExpr, MemberExpr, NameExpr, OpExpr, OverloadedFuncDef,
    ReturnStmt, StrExpr, UnaryExpr, Var,
)
from mypy.typevars import fill_typevars
from mypy.types import Instance, TupleType, TypeVarType, get_proper_type
from shaperules import Facts
from shaperules import dims as _sd
from shaperules.forms import PolyForm
from ._forms import _as_name, _names, _substitute

from ._errors import _swallowed
from ._forms import _is_unknown_fullname
from ._library import is_array_class as _is_array_class
from ._unknowns import _module_ast

if TYPE_CHECKING:
    from mypy.nodes import Statement
    from mypy.plugin import (
        AttributeContext, FunctionContext, FunctionSigContext, MethodContext, MethodSigContext,
    )
    from mypy.types import Type

    _Ctx = FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext

_Pos = tuple[int, int]
# A path of names to a value: `self.nstates` is ("self", "nstates"),
# `X.shape[1]` is ("X", "shape", "[]").
_Chain = tuple[str, ...]

_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
# Code around a site that may run after the function has moved on.
_BOUNDARIES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.GeneratorExp)
_LOOPS = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_EXITS = (ast.Raise, ast.Return, ast.Continue, ast.Break)
_MYPY_SCOPES = (FuncDef, Decorator, OverloadedFuncDef, ClassDef)


class _Test(NamedTuple):
    """A test that holds at the site: `stmt`'s condition, or its negation when `holds` is False."""

    stmt: ast.If | ast.Assert
    holds: bool


class _Scope(NamedTuple):
    """What the function around a site binds, for the rebinding check."""

    stores: list[tuple[_Chain, _Pos]]
    loops: list[tuple[_Pos, _Pos]]
    params: frozenset[str]
    declared: frozenset[str]


class _Site(NamedTuple):
    tests: list[_Test]
    scope: _Scope | None


_SITES: dict[tuple[str, int, int], tuple[ast.Module, _Site]] = {}
_FUNC_SPANS: dict[str, tuple[ast.Module, list[ast.AST]]] = {}


def _start(node: ast.AST) -> _Pos:
    return (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))


def _end(node: ast.AST) -> _Pos:
    line = getattr(node, "end_lineno", None) or getattr(node, "lineno", 0)
    col = getattr(node, "end_col_offset", None)
    return (line, col if col is not None else 1 << 30)


def _holds(node: ast.AST, at: _Pos) -> bool:
    return _start(node) <= at < _end(node)


def _in_block(block: list[ast.stmt], at: _Pos) -> bool:
    return any(_holds(stmt, at) for stmt in block)


def _exits(block: list[ast.stmt]) -> bool:
    return bool(block) and isinstance(block[-1], _EXITS)


def _child_blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        return [stmt.body, stmt.orelse]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [stmt.body]
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        return [stmt.body, *(h.body for h in stmt.handlers), stmt.orelse, stmt.finalbody]
    if isinstance(stmt, ast.Match):
        return [case.body for case in stmt.cases]
    return []


def _site_function(path: str, mod: ast.Module, at: _Pos) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """The function whose own code holds `at`, else None (module code, or a boundary in between)."""
    hit = _FUNC_SPANS.get(path)
    if hit is None or hit[0] is not mod:
        spans: list[ast.AST] = [node for node in ast.walk(mod) if isinstance(node, _BOUNDARIES)]
        hit = (mod, spans)
        _FUNC_SPANS[path] = hit
    around = [node for node in hit[1] if _holds(node, at)]
    if not around:
        return None
    inner = max(around, key=_start)
    if not isinstance(inner, _FUNCS):
        return None
    if any(_holds(arg, at) for arg in (*inner.decorator_list, *inner.args.defaults, *inner.args.kw_defaults) if arg):
        return None
    return inner


def _tests_at(func: ast.FunctionDef | ast.AsyncFunctionDef, at: _Pos) -> list[_Test]:
    """The tests that hold at `at`, outermost first."""
    tests: list[_Test] = []
    block: list[ast.stmt] = func.body
    while True:
        idx = next((i for i, stmt in enumerate(block) if _holds(stmt, at)), None)
        if idx is None:
            return tests
        for before in block[:idx]:
            if isinstance(before, ast.Assert):
                tests.append(_Test(before, True))
            elif isinstance(before, ast.If):
                if _exits(before.body):
                    tests.append(_Test(before, False))
                elif _exits(before.orelse):
                    tests.append(_Test(before, True))
        stmt = block[idx]
        if isinstance(stmt, ast.If):
            if _in_block(stmt.body, at):
                tests.append(_Test(stmt, True))
                block = stmt.body
                continue
            if _in_block(stmt.orelse, at):
                tests.append(_Test(stmt, False))
                block = stmt.orelse
                continue
            return tests
        inner = next((sub for sub in _child_blocks(stmt) if _in_block(sub, at)), None)
        if inner is None:
            return tests
        block = inner


def _target_chain(node: ast.AST) -> _Chain | None:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Starred):
        return _target_chain(node.value)
    if isinstance(node, ast.Attribute):
        head = _target_chain(node.value)
        return None if head is None else (*head, node.attr)
    if isinstance(node, ast.Subscript):
        head = _target_chain(node.value)
        return None if head is None else (*head, "[]")
    return None


def _scope_of(func: ast.FunctionDef | ast.AsyncFunctionDef) -> _Scope:
    """The stores, loops, parameters and `global`/`nonlocal` names of a function's own code."""
    stores: list[tuple[_Chain, _Pos]] = []
    loops: list[tuple[_Pos, _Pos]] = []
    declared: set[str] = set()
    args = func.args
    params = frozenset(
        a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a is not None
    )

    def nested(node: ast.AST) -> None:
        # A nested function that rebinds a name of this one.
        for inner in ast.walk(node):
            if isinstance(inner, ast.Nonlocal):
                declared.update(inner.names)

    def visit(node: ast.AST) -> None:
        if isinstance(node, (*_FUNCS, ast.ClassDef)):
            stores.append(((node.name,), _start(node)))
            nested(node)
            return
        if isinstance(node, ast.Lambda):
            nested(node)
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.update(node.names)
        elif isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            chain = _target_chain(node)
            if chain is not None:
                stores.append((chain, _start(node)))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            stores.append(((node.name,), _start(node)))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                stores.append(((alias.asname or alias.name.split(".")[0],), _start(node)))
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            stores.append(((node.name,), _start(node)))
        elif isinstance(node, ast.MatchMapping) and node.rest:
            stores.append(((node.rest,), _start(node)))
        if isinstance(node, _LOOPS):
            loops.append((_start(node), _end(node)))
        if isinstance(node, ast.comprehension):
            # The target is the comprehension's own name; a walrus in
            # the rest binds in the function.
            for part in (node.iter, *node.ifs):
                visit(part)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in func.body:
        visit(stmt)
    return _Scope(stores, loops, params, frozenset(declared))


def _site(ctx: _Ctx) -> _Site | None:
    tree = getattr(ctx.api, "tree", None)
    path = getattr(tree, "path", None)
    line = getattr(ctx.context, "line", None)
    col = getattr(ctx.context, "column", None)
    if not isinstance(path, str) or not isinstance(line, int) or not isinstance(col, int) or line <= 0:
        return None
    mod = _module_ast(path)
    if mod is None:
        return None
    key = (path, line, col)
    hit = _SITES.get(key)
    if hit is not None and hit[0] is mod:
        return hit[1]
    func = _site_function(path, mod, (line, col))
    tests = _tests_at(func, (line, col)) if func is not None else []
    site = _Site(tests, _scope_of(func) if func is not None and tests else None)
    _SITES[key] = (mod, site)
    return site


def _rebound(chain: _Chain, guard: _Pos, at: _Pos, scope: _Scope) -> bool:
    """Whether `chain` may hold another value at `at` than at the test at `guard`."""
    root = chain[0]
    if root in scope.declared:
        return True
    if root not in scope.params and not any(stored == (root,) for stored, _ in scope.stores):
        # Not a name of the function's own: another function may rebind it.
        return True
    loops = [(start, end) for start, end in scope.loops if start <= at < end and not start <= guard < end]
    for stored, pos in scope.stores:
        if stored != chain[: len(stored)]:
            continue
        if guard < pos < at or any(start <= pos < end for start, end in loops):
            return True
    return False


def _mypy_chain(expr: Expression) -> _Chain | None:
    """`expr` as a path of names (`self.nstates`, `X.shape[1]`), else None."""
    if isinstance(expr, NameExpr):
        return (expr.name,)
    if isinstance(expr, MemberExpr):
        head = _mypy_chain(expr.expr)
        return None if head is None else (*head, expr.name)
    if isinstance(expr, IndexExpr) and _int_literal(expr.index) is not None:
        head = _mypy_chain(expr.base)
        return None if head is None else (*head, "[]")
    arg = _len_arg(expr)
    if arg is not None:
        # `len(z)` is what `z.shape[0]` is (issue 580).
        head = _mypy_chain(arg)
        return None if head is None else (*head, "len()")
    return None


def _len_arg(expr: Expression) -> Expression | None:
    """`z` of a call `len(z)`, else None."""
    if (
        isinstance(expr, CallExpr)
        and isinstance(expr.callee, NameExpr)
        and expr.callee.fullname == "builtins.len"
        and len(expr.args) == 1
        and expr.arg_kinds == [ARG_POS]
    ):
        return expr.args[0]
    return None


def _int_literal(expr: Expression) -> int | None:
    if isinstance(expr, IntExpr):
        return expr.value
    if isinstance(expr, UnaryExpr) and expr.op == "-" and isinstance(expr.expr, IntExpr):
        return -expr.expr.value
    return None


def _equalities(expr: Expression, holds: bool) -> list[tuple[Expression, int]]:
    """The `E == c` that follow from `expr` being `holds`."""
    if isinstance(expr, ComparisonExpr) and len(expr.operators) == 1:
        if expr.operators[0] != ("==" if holds else "!="):
            return []
        left, right = expr.operands
        value = _int_literal(right)
        if value is not None:
            return [(left, value)]
        value = _int_literal(left)
        return [] if value is None else [(right, value)]
    if isinstance(expr, OpExpr) and expr.op in ("and", "or"):
        if (expr.op == "and") != holds:
            return []
        return _equalities(expr.left, holds) + _equalities(expr.right, holds)
    if isinstance(expr, UnaryExpr) and expr.op == "not":
        return _equalities(expr.expr, not holds)
    return []


def _blocks_of(stmt: Statement) -> list[Block]:
    """The blocks of a mypy statement that belong to the same function."""
    out: list[Block] = []
    for attr in ("body", "else_body", "handlers", "finally_body", "bodies"):
        value = getattr(stmt, attr, None)
        if isinstance(value, Block):
            out.append(value)
        elif isinstance(value, list):
            out.extend(item for item in value if isinstance(item, Block))
    return out


def _mypy_test(body: Block, stmt: ast.If | ast.Assert) -> Expression | None:
    """mypy's node for the condition of `stmt`, found in the function body `body`."""
    want = IfStmt if isinstance(stmt, ast.If) else AssertStmt
    line = stmt.lineno
    at = _start(stmt.test)
    todo: list[Block] = [body]
    while todo:
        for node in todo.pop().body:
            if isinstance(node, want) and node.line == line:
                # An `elif` starts at the keyword in one tree and not
                # in the other: the condition's own place is compared.
                cond = node.expr[0] if isinstance(node, IfStmt) and len(node.expr) == 1 else node.expr
                if isinstance(cond, Expression) and (cond.line, cond.column) == at:
                    return cond
            end = getattr(node, "end_line", None)
            if node.line <= line and (end is None or line <= end) and not isinstance(node, _MYPY_SCOPES):
                todo.extend(_blocks_of(node))
    return None


def _site_equalities(ctx: _Ctx) -> list[tuple[Expression, int, list[Expression]]]:
    """The equalities `E == c` that certainly hold at the site of `ctx`, with mypy's node for `E`.

    With each, the values a local `E` is bound to when each binding of
    it is a plain `E = <value>` (see `_plain_bindings`), else no values.
    """
    site = _site(ctx)
    if site is None or not site.tests or site.scope is None:
        return []
    scope_stack = getattr(getattr(ctx.api, "scope", None), "current_function", None)
    func = scope_stack() if callable(scope_stack) else None
    body = getattr(func, "body", None)
    if not isinstance(body, Block):
        return []
    at = (ctx.context.line, ctx.context.column)
    out: list[tuple[Expression, int, list[Expression]]] = []
    for test in site.tests:
        cond = _mypy_test(body, test.stmt)
        if cond is None:
            continue
        for expr, value in _equalities(cond, test.holds):
            chain = _mypy_chain(expr)
            if chain is not None and not _rebound(chain, _start(test.stmt), at, site.scope):
                values = _plain_bindings(body, chain, site.scope) if len(chain) == 1 else []
                out.append((expr, value, values))
    return out


def _plain_bindings(body: Block, chain: _Chain, scope: _Scope) -> list[Expression]:
    """The values a local is bound to, when every binding of it is a plain `name = <value>`; else none.

    `if flag: length = len(z)` and `else: length = z.shape[0]`: mypy
    types `length` as `int` (a name bound twice may be rebound to any
    int), but each value it can hold at a test is one of these (issue
    580). A parameter, an augmented assignment, a loop or `with`
    target, a tuple target, a walrus and any other store make it none.
    """
    name = chain[0]
    if name in scope.params:
        return []
    count = sum(1 for stored, _ in scope.stores if stored == chain)
    values: list[Expression] = []
    todo: list[Block] = [body]
    while todo:
        for node in todo.pop().body:
            if (
                isinstance(node, AssignmentStmt)
                and len(node.lvalues) == 1
                and isinstance(node.lvalues[0], NameExpr)
                and node.lvalues[0].name == name
            ):
                values.append(node.rvalue)
            if not isinstance(node, _MYPY_SCOPES):
                todo.extend(_blocks_of(node))
    return values if values and len(values) == count else []


def _property_return(owner: Instance, name: str) -> tuple[FuncDef, Expression] | None:
    """A property and the value it returns, when its body is one `return` (a docstring aside)."""
    sym = owner.type.get(name)
    node = sym.node if sym is not None else None
    if isinstance(node, OverloadedFuncDef) and node.items:
        node = node.items[0]
    func = node.func if isinstance(node, Decorator) else node
    if not isinstance(func, FuncDef) or not func.is_property:
        return None
    body = [
        stmt for stmt in func.body.body if not (isinstance(stmt, ExpressionStmt) and isinstance(stmt.expr, StrExpr))
    ]
    if len(body) != 1 or not isinstance(body[0], ReturnStmt) or body[0].expr is None:
        return None
    return func, body[0].expr


def _declared_type(expr: Expression, self_name: str, self_type: Instance) -> Type | None:
    """The type of `self.A.shape[0]` read from declarations, for a property mypy has not checked yet."""
    if isinstance(expr, NameExpr):
        return self_type if expr.name == self_name else None
    if isinstance(expr, MemberExpr):
        base = _declared_type(expr.expr, self_name, self_type)
        base = get_proper_type(base) if base is not None else None
        if not isinstance(base, Instance):
            return None
        if expr.name == "shape" and base.type.fullname == "numpy.ndarray" and len(base.args) == 2:
            return base.args[0]
        sym = base.type.get(expr.name)
        var = sym.node if sym is not None else None
        if not isinstance(var, Var) or var.type is None:
            return None
        if var.info is not base.type:
            base = map_instance_to_supertype(base, var.info)
        return expand_type_by_instance(var.type, base)
    if isinstance(expr, IndexExpr):
        index = _int_literal(expr.index)
        base = _declared_type(expr.base, self_name, self_type)
        base = get_proper_type(base) if base is not None else None
        if index is None or not isinstance(base, TupleType) or not -len(base.items) <= index < len(base.items):
            return None
        return base.items[index]
    return None


def _size_type(lookup: Callable[[Expression], Type | None], expr: Expression) -> TypeVarType | None:
    """The named size mypy gave `expr`, else None.

    A property declared `-> int` whose body is `return self.A.shape[0]`
    gives the size of that value, read in the receiver's class
    arguments: mypy's type of it once the property is checked, else
    the declared types of the attributes on the way.
    """
    tp = lookup(expr)
    proper = get_proper_type(tp) if tp is not None else None
    if isinstance(proper, TypeVarType):
        return proper
    arg = _len_arg(expr)
    if arg is not None:
        # `len(z)` bound to a name that is bound again is typed `int`
        # (`_sequences.len_function_hook`): its size is `z`'s first axis.
        return _first_axis(lookup(arg))
    if not isinstance(expr, MemberExpr):
        return None
    owner_tp = lookup(expr.expr)
    owner = get_proper_type(owner_tp) if owner_tp is not None else None
    if not isinstance(owner, Instance):
        return None
    found = _property_return(owner, expr.name)
    if found is None:
        return None
    func, value = found
    inner = lookup(value)
    self_type = fill_typevars(func.info)
    if inner is None and func.arguments and isinstance(self_type, Instance):
        inner = _declared_type(value, func.arguments[0].variable.name, self_type)
    if inner is None or not isinstance(get_proper_type(inner), TypeVarType):
        return None
    if func.info is not owner.type:
        owner = map_instance_to_supertype(owner, func.info)
    found = get_proper_type(expand_type_by_instance(inner, owner))
    return found if isinstance(found, TypeVarType) else None


def _first_axis(tp: Type | None) -> TypeVarType | None:
    """The named size of the first axis of an array type, else None."""
    proper = get_proper_type(tp) if tp is not None else None
    if not isinstance(proper, Instance) or not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return None
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType) or not shape.items:
        return None
    first = get_proper_type(shape.items[0])
    return first if isinstance(first, TypeVarType) else None


def _same_size(lookup: Callable[[Expression], Type | None], values: list[Expression]) -> TypeVarType | None:
    """The one named size every value is, else None."""
    found: TypeVarType | None = None
    for value in values:
        size = _size_type(lookup, value)
        if size is None or (found is not None and (size.id != found.id or size.fullname != found.fullname)):
            return None
        found = size
    return found


def _sizes_at_one(ctx: _Ctx | None) -> frozenset[str]:
    """Fullnames of the named sizes a test fixes at 1 where `ctx` is (issue 404).

    `if C.shape[1] == 1:` with `C: F64[P, N]` gives `N` in its branch.
    Empty without a context or on any failure: the answer only ever
    lets a check accept more.
    """
    if ctx is None:
        return frozenset()
    try:
        equalities = _site_equalities(ctx)
        if not equalities:
            return frozenset()
        lookup = getattr(ctx.api, "lookup_type_or_none", None)
        if not callable(lookup):
            return frozenset()
        from numty_plugin import _resolve_dim
        names: set[str] = set()
        for expr, value, values in equalities:
            if value != 1:
                continue
            proper = _size_type(lookup, expr)
            if proper is None and values:
                proper = _same_size(lookup, values)
            if proper is None or _is_unknown_fullname(proper.fullname):
                continue
            form = _resolve_dim(proper)
            name = _as_name(form) if form is not None else None
            if name is not None and not _is_unknown_fullname(name):
                names.add(name)
        return frozenset(names)
    except Exception:
        _swallowed(ctx, "_sizes_at_one")
        return frozenset()


def _fixed_at_one(ones: frozenset[str]) -> Facts:
    """The facts a test gives: each name in `ones` is 1 (shaperules#97)."""
    facts = Facts()
    for name in ones:
        facts = facts.equal(name, 1)
    return facts


def _one_there(d: object, ones: frozenset[str]) -> bool:
    """Whether the size `d` is 1 once the names in `ones` are 1."""
    if not ones or not isinstance(d, TypeVarType):
        return False
    from numty_plugin import _resolve_dim
    form = _resolve_dim(d)
    if form is None or not any(name in ones for name in _names(form)):
        return False
    # Put the ones in first: shaperules cannot put them in a `max(M, N)` (issue 582).
    return _sd.equal(_substitute(form, dict.fromkeys(ones, 1)), 1, facts=_fixed_at_one(ones))


def _equal_there(a: object, b: object, ones: frozenset[str]) -> bool:
    """Whether two sizes are one number once the names in `ones` are 1 (and one of them names one)."""
    if not ones or not isinstance(a, (int, TypeVarType)) or not isinstance(b, (int, TypeVarType)):
        return False
    from numty_plugin import _resolve_dim
    fa, fb = _resolve_dim(a), _resolve_dim(b)
    if fa is None or fb is None:
        return False
    if not any(name in ones for name in (*_names(fa), *_names(fb))):
        return False
    at_one: dict[str, int | PolyForm] = dict.fromkeys(ones, 1)
    return _sd.equal(_substitute(fa, at_one), _substitute(fb, at_one), facts=_fixed_at_one(ones))
