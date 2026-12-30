"""Tests on sizes that hold at a hook site, as facts for the rules (issues 404, 596).

mypy has no plugin hook for narrowing on a condition, so the tests are
found here: from the site of a hook (its line and column), the source
of the function around it is read (stdlib `ast`, as `_returns` reads
it), and the tests that certainly hold at the site are collected:

- the test of an `if` whose branch holds the site (the `else` branch
  holds the test's negation);
- an `assert` before the site in its block or in a block around it;
- an `if` before the site whose branch ends in `raise`, `return`,
  `continue` or `break`: the rest of the block runs only when the
  test took the other branch;
- the test of a conditional expression whose arm holds the site, and
  the operands before it in an `and` or an `or`.

Each test is read from mypy's own node for it as comparisons `E < F`,
with any of the six operators (`and`, `or`, `not` and `a < b < c` are
taken apart where the result is still certain; `if E:` is `E != 0`). A
side is an integer, a value, `+`, `-` or `*` of two sides, `E % c`
against 0, or a whole shape (`x.shape == y.shape`, `x.shape == (n, 3)`).
A value counts only when it is a local name, or attributes and constant
indexes of one (`n`, `self.nstates`, `X.shape[1]`), and nothing in the
function rebinds it between the test and the site: a store to the name
or to a prefix of `E` (`X = ...`, `self.nstates = ...`) after the test
and before the site, or anywhere in a loop that holds the site and not
the test. A `global` or
`nonlocal` name never counts. A site in a nested function, a lambda, a
class body or a generator expression gets nothing from the code around
it.

`_site_facts` reads the comparisons as shaperules `Facts`: `E == 1`
where mypy typed `E` as a named size `N` (`X.shape[1]` of `X: F64[P, N]`,
a parameter `n: N`, an attribute set from `A.shape[0]`, a property whose
body is `return self.A.shape[0]`) says that `N` is 1 at the site. A test
on a value mypy types as a plain `int`, or on an unknown size, says
nothing. `_asked` puts a rule's question again with those facts.

A test on `.ndim` does not come through here: mypy narrows the union
itself once `.ndim` has a literal type per member (`_sequences`, issue
354). Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

import ast
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from functools import lru_cache, wraps
from itertools import accumulate
from typing import TYPE_CHECKING, Any, NamedTuple

from mypy.expandtype import expand_type_by_instance
from mypy.maptype import map_instance_to_supertype
from mypy.nodes import (
    ARG_POS, AssertStmt, AssignmentStmt, Block, CallExpr, ClassDef, ComparisonExpr, ConditionalExpr, Decorator,
    Expression, ExpressionStmt, FuncDef, IfStmt, IndexExpr, IntExpr, MemberExpr, NameExpr, OpExpr, OverloadedFuncDef,
    ReturnStmt, Statement, StrExpr, TupleExpr, UnaryExpr, Var,
)
from mypy.typevars import fill_typevars
from mypy.types import Instance, LiteralType, TupleType, TypeVarType, UnpackType, get_proper_type
from shaperules import Dim, Doubt, Facts, Known, Outcome, Refused, Run, Unknown
from shaperules import dims as _sd
from shaperules import forms as _sf
from shaperules.cases import compare
from shaperules.forms import Floor, PolyForm
from ._errors import _swallowed
from ._forms import _as_name, _extreme_of, _extreme_positive, _form_has_unknown, _names, _substitute
from ._library import is_array_class as _is_array_class
from ._limits import CACHE_MAXSIZE, MAX_FUNC_STMTS, MAX_SITE_TESTS
from ._unknowns import _module_ast

if TYPE_CHECKING:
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
_NO_FACTS = Facts()


class _Test(NamedTuple):
    """A test that holds at the site: the condition of `node`, or its negation when `holds` is False.

    `operand` is the condition where `node` is an `and` or an `or`.
    """

    node: ast.If | ast.Assert | ast.IfExp | ast.BoolOp
    holds: bool
    operand: ast.expr | None = None

    @property
    def condition(self) -> ast.expr:
        if self.operand is not None or isinstance(self.node, ast.BoolOp):
            assert self.operand is not None
            return self.operand
        return self.node.test


class _Scope(NamedTuple):
    """What the function around a site binds, for the rebinding check."""

    stores: list[tuple[_Chain, _Pos]]
    loops: list[tuple[_Pos, _Pos]]
    params: frozenset[str]
    declared: frozenset[str]


class _Site(NamedTuple):
    tests: list[_Test]
    scope: _Scope | None


_SITES: dict[tuple[str, _Pos, _Pos], tuple[ast.Module, _Site]] = {}


class _Spans(NamedTuple):
    """The functions and other boundaries of a file by where they start, for `_site_function`."""

    module: ast.Module
    nodes: list[ast.AST]
    starts: list[_Pos]
    # The furthest end among the nodes up to each one.
    reach: list[_Pos]
    # What each function asked about binds.
    scopes: dict[ast.AST, _Scope]


_FUNC_SPANS: dict[str, _Spans] = {}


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
    spans = _FUNC_SPANS.get(path)
    if spans is None or spans.module is not mod:
        nodes: list[ast.AST] = sorted((node for node in ast.walk(mod) if isinstance(node, _BOUNDARIES)), key=_start)
        spans = _Spans(mod, nodes, [_start(node) for node in nodes], list(accumulate(map(_end, nodes), max)), {})
        _FUNC_SPANS[path] = spans
    # Boundaries nest, so the last one to start that holds `at` is the innermost.
    i = bisect_right(spans.starts, at) - 1
    while i >= 0 and at < spans.reach[i] and not _holds(spans.nodes[i], at):
        i -= 1
    if i < 0 or not at < spans.reach[i]:
        return None
    inner = spans.nodes[i]
    if not isinstance(inner, _FUNCS):
        return None
    if any(_holds(arg, at) for arg in (*inner.decorator_list, *inner.args.defaults, *inner.args.kw_defaults) if arg):
        return None
    return inner


def _tests_after(block: list[ast.stmt]) -> list[_Test]:
    """The tests that hold once every statement of `block` has run, outermost first.

    An `if` with one branch that leaves the block ran the other branch to
    its end, so the tests of that branch hold as well: an `elif` is an
    `if` in the `else` branch.
    """
    tests: list[_Test] = []
    for stmt in block:
        if isinstance(stmt, ast.Assert):
            tests.append(_Test(stmt, True))
        elif isinstance(stmt, ast.If):
            if _exits(stmt.body):
                tests.append(_Test(stmt, False))
                tests.extend(_tests_after(stmt.orelse))
            elif _exits(stmt.orelse):
                tests.append(_Test(stmt, True))
                tests.extend(_tests_after(stmt.body))
    return tests


def _tests_at(func: ast.FunctionDef | ast.AsyncFunctionDef, at: _Pos, end: _Pos) -> list[_Test]:
    """The tests that hold for the expression from `at` to `end`, outermost first."""
    tests: list[_Test] = []
    block: list[ast.stmt] = func.body
    while True:
        idx = next((i for i, stmt in enumerate(block) if _holds(stmt, at)), None)
        if idx is None:
            return tests
        tests.extend(_tests_after(block[:idx]))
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
            return tests + _tests_within(stmt, at, end)
        inner = next((sub for sub in _child_blocks(stmt) if _in_block(sub, at)), None)
        if inner is None:
            return tests + _tests_within(stmt, at, end)
        block = inner


def _tests_within(node: ast.AST, at: _Pos, end: _Pos) -> list[_Test]:
    """The tests of the conditional expressions, `and` and `or` around an expression in one statement, outermost first.

    `x @ x if n == d else None`, and `len(a) == len(b) and f(a + b)`: an
    operand runs only once every operand before it held (`and`) or
    failed (`or`). An arm stands before its test, so a test that binds a
    name (`:=`) is left out. mypy starts `(x if t else y) @ z` at the `x`,
    so the end tells that the arm does not hold the product.
    """
    tests: list[_Test] = []
    while True:
        child = next((part for part in ast.iter_child_nodes(node) if _holds(part, at) and end <= _end(part)), None)
        if child is None:
            return tests
        if isinstance(node, ast.IfExp) and child is not node.test:
            if not any(isinstance(part, ast.NamedExpr) for part in ast.walk(node.test)):
                tests.append(_Test(node, child is node.body))
        elif isinstance(node, ast.BoolOp):
            before = node.values[: next(i for i, value in enumerate(node.values) if value is child)]
            tests.extend(_Test(node, isinstance(node.op, ast.And), value) for value in before)
        node = child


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


def _function_scope(path: str, func: ast.FunctionDef | ast.AsyncFunctionDef) -> _Scope:
    scopes = _FUNC_SPANS[path].scopes
    if func not in scopes:
        scopes[func] = _scope_of(func)
    return scopes[func]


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
    at = (line, col)
    last, last_col = getattr(ctx.context, "end_line", None), getattr(ctx.context, "end_column", None)
    end = (last, last_col) if isinstance(last, int) and isinstance(last_col, int) else at
    key = (path, at, end)
    hit = _SITES.get(key)
    if hit is not None and hit[0] is mod:
        return hit[1]
    func = _site_function(path, mod, at)
    tests = _tests_at(func, at, end) if func is not None else []
    site = _Site(tests, _function_scope(path, func) if func is not None and tests else None)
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


def _holds_since(ctx: _Ctx, name: str, bound: _Pos, at: _Pos) -> bool:
    """Whether the variable `name` has at `at` the value it had when the assignment at `bound` last ran.

    `if flag: X = X[1:]` before `G = X.T @ X` changes nothing between `G` and a later use of `X`.
    A store in the line of `at` itself runs after it: `y = y - mu`.
    """
    path = getattr(getattr(ctx.api, "tree", None), "path", None)
    mod = _module_ast(path) if isinstance(path, str) else None
    if not isinstance(path, str) or mod is None:
        return False
    func = _site_function(path, mod, at)
    if func is None or func is not _site_function(path, mod, bound) or not _runs_before(func.body, bound, at):
        return False
    return not _rebound((name,), (bound[0], -1), (at[0], -1), _function_scope(path, func))


def _runs_before(block: list[ast.stmt], bound: _Pos, at: _Pos) -> bool:
    """Whether the block of the statement at `bound` holds `at` too: the statement runs in each pass that reaches it."""
    while True:
        stmt = next((stmt for stmt in block if _holds(stmt, bound)), None)
        if stmt is None:
            return False
        blocks = [stmt.body, stmt.orelse] if isinstance(stmt, ast.If) else _child_blocks(stmt)
        inner = next((sub for sub in blocks if _in_block(sub, bound)), None)
        if inner is None:
            return _in_block(block, at)
        block = inner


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


_MIRRORED = {">": "<", ">=": "<="}
_NEGATED = {"==": "!=", "!=": "==", "<": ">=", ">=": "<", ">": "<=", "<=": ">"}


def _comparisons(expr: Expression, holds: bool) -> list[tuple[Expression, str, Expression | int]]:
    """The comparisons that follow from `expr` being `holds`, a truth test as one with 0."""
    if isinstance(expr, ComparisonExpr):
        if any(op not in _NEGATED for op in expr.operators) or (not holds and len(expr.operators) > 1):
            return []
        return [
            (left, op if holds else _NEGATED[op], right)
            for left, op, right in zip(expr.operands, expr.operators, expr.operands[1:])
        ]
    if isinstance(expr, OpExpr) and expr.op in ("and", "or"):
        if (expr.op == "and") != holds:
            return []
        return _comparisons(expr.left, holds) + _comparisons(expr.right, holds)
    if isinstance(expr, UnaryExpr) and expr.op == "not":
        return _comparisons(expr.expr, not holds)
    return [(expr, "!=" if holds else "==", 0)]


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


class _Conditions:
    """The conditions of the function body asked about last, by kind of node and place."""

    body: Block | None = None
    found: dict[tuple[type, int, int], Expression] = {}
    # Those of conditional expressions, `and` and `or`, by where they start and end; read when one is asked for.
    inner: dict[tuple[_Pos, _Pos], Expression] | None = None


def _mypy_test(body: Block, test: _Test) -> Expression | None:
    """mypy's node for the condition of `test`, found in the function body `body`."""
    if _Conditions.body is not body:
        _Conditions.body, _Conditions.found, _Conditions.inner = body, _conditions(body), None
    node, start = test.node, _start(test.condition)
    if isinstance(node, (ast.IfExp, ast.BoolOp)):
        if _Conditions.inner is None:
            _Conditions.inner = _inner_conditions(body)
        return _Conditions.inner.get((start, _end(test.condition)))
    # An `elif` starts at the keyword in one tree and not in the other:
    # the condition's own place is compared.
    return _Conditions.found.get((IfStmt if isinstance(node, ast.If) else AssertStmt, *start))


def _conditions(body: Block) -> dict[tuple[type, int, int], Expression]:
    found: dict[tuple[type, int, int], Expression] = {}
    todo: list[Block] = [body]
    while todo:
        for node in todo.pop().body:
            if isinstance(node, IfStmt) and len(node.expr) == 1:
                found.setdefault((IfStmt, node.expr[0].line, node.expr[0].column), node.expr[0])
            elif isinstance(node, AssertStmt):
                found.setdefault((AssertStmt, node.expr.line, node.expr.column), node.expr)
            if not isinstance(node, _MYPY_SCOPES):
                todo.extend(_blocks_of(node))
    return found


def _inner_conditions(body: Block) -> dict[tuple[_Pos, _Pos], Expression]:
    found: dict[tuple[_Pos, _Pos], Expression] = {}
    for node in _walk_nodes(body):
        if isinstance(node, ConditionalExpr):
            parts = [node.cond]
        elif isinstance(node, OpExpr) and node.op in ("and", "or"):
            parts = [node.left, node.right]
        else:
            continue
        for part in parts:
            # mypy gives `b and c` of `a and b and c` the place of the whole.
            if _span(part) != _span(node):
                found[_span(part)] = part
    return found


def _span(node: Expression) -> tuple[_Pos, _Pos]:
    line, column = node.end_line, node.end_column
    return (node.line, node.column), (line or node.line, -1 if column is None else column)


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
    def is_elsewhere(item: object) -> bool:
        if line is None or not isinstance(item, Statement) or item.end_line is None:
            return False
        # The lines of these need not include their decorators.
        if isinstance(item, (Block, ClassDef, Decorator, OverloadedFuncDef)):
            return False
        return not item.line <= line <= item.end_line

    stack: list[object] = [root]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        if not isinstance(item, (Expression, Statement, Block)) or is_elsewhere(item):
            continue
        yield item
        for attr in _node_attrs(item):
            if attr not in _SKIPPED_ATTRS:
                value = getattr(item, attr, None)
                if isinstance(value, (list, tuple, Expression, Statement, Block)):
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


class _Size(NamedTuple):
    """One side of a comparison: its form, and the formulas in it that stop at 0.

    `x[2:]` of `x: F64[N]` is typed `N-2` and has `max(N-2, 0)`
    entries, so a test on it says less than one on `n - 2`.
    """

    form: PolyForm
    stops: tuple[PolyForm, ...] = ()


class _Pair(NamedTuple):
    """A comparison of two sizes, or `left % right == 0` with the operator `%`."""

    left: _Size
    op: str
    right: _Size


class _Reader(NamedTuple):
    """Reads the sides of a test at `guard` as sizes, for a site at `at`."""

    lookup: Callable[[Expression], Type | None]
    body: Block
    scope: _Scope
    guard: _Pos
    at: _Pos

    def value(self, expr: Expression) -> Expression | None:
        """`expr` when it is a value that nothing rebinds between the test and the site."""
        chain = _mypy_chain(expr)
        return None if chain is None or _rebound(chain, self.guard, self.at, self.scope) else expr

    def size(self, expr: Expression | int) -> _Size | None:
        """One side as a size: an integer, a value, or `+`, `-`, `*` of two sides."""
        literal = expr if isinstance(expr, int) else _int_literal(expr)
        if literal is not None:
            return _Size(_sf.const(literal))
        assert not isinstance(expr, int)
        if isinstance(expr, OpExpr):
            combine = {"+": _sf.add, "-": _sf.sub, "*": _sf.mul}.get(expr.op)
            left = self.size(expr.left) if combine is not None else None
            right = self.size(expr.right) if left is not None else None
            if combine is None or left is None or right is None:
                return None
            return _Size(combine(left.form, right.form), left.stops + right.stops)
        if self.value(expr) is None:
            return None
        found: Type | None = _size_type(self.lookup, expr)
        if found is None and isinstance(expr, NameExpr):
            found = _same_size(self.lookup, _plain_bindings(self.body, (expr.name,), self.scope))
        return _typed_size(found if found is not None else self.lookup(expr))

    def shape(self, expr: Expression | int) -> list[_Size | None] | None:
        """One side as the sizes of a shape, None when it is not a tuple of known length."""
        if isinstance(expr, int):
            return None
        if isinstance(expr, TupleExpr):
            return [self.size(item) for item in expr.items]
        tp = self.lookup(expr) if self.value(expr) is not None else None
        proper = get_proper_type(tp) if tp is not None else None
        if not isinstance(proper, TupleType) or any(isinstance(item, UnpackType) for item in proper.items):
            return None
        return [_typed_size(item) for item in proper.items]


class _Here:
    """The hook being run: its context, and what the tests that hold there say, read once and only when asked."""

    ctx: _Ctx | None = None
    facts: Facts | None = None


_HERE = _Here()


def at_site(getter: Callable[[Any, str], Callable[[Any], Any] | None]) -> Callable[[Any, str], Any]:
    """A plugin's `get_..._hook`, whose hooks read the facts of the place they are called for.

    A rule is asked in many places of a hook, some of them dry runs that
    have no context (whether mypy's own check would fail too). They all
    have to get one answer, so the place is set for the whole hook.
    """

    @wraps(getter)
    def get(plugin: Any, fullname: str) -> Callable[[Any], Any] | None:
        hook = getter(plugin, fullname)
        if hook is None:
            return None

        def run(ctx: Any) -> Any:
            before = (_HERE.ctx, _HERE.facts)
            _HERE.ctx, _HERE.facts = ctx, None
            try:
                return hook(ctx)
            finally:
                _HERE.ctx, _HERE.facts = before

        return run

    return get


def _tested() -> bool:
    """Whether any test holds where the hook is called; what the tests say is read by `_site_facts`."""
    try:
        site = _site(_HERE.ctx) if _HERE.ctx is not None else None
    except Exception:
        _swallowed(_HERE.ctx, "_tested")
        return False
    return site is not None and bool(site.tests)


def _site_facts() -> Facts:
    """What the tests that hold where the hook is called say of the named sizes there (issues 404, 596).

    `if C.shape[1] == 1:` with `C: F64[P, N]` gives `N == 1` in its
    branch, and `assert d % 4 == 0` gives `d % 4 == 0` after it. No
    facts outside a hook, without a test or on any failure.
    """
    if _HERE.ctx is None:
        return _NO_FACTS
    if _HERE.facts is None:
        # Set first: reading a type can ask for the facts again.
        _HERE.facts = _NO_FACTS
        try:
            _HERE.facts = _read_facts(_HERE.ctx)
        except Exception:
            _swallowed(_HERE.ctx, "_site_facts")
    return _HERE.facts


def _exceeds_func_stmts(body: Block) -> bool:
    """Whether `body` (excluding nested scopes) has more than `MAX_FUNC_STMTS` statements."""
    count = 0
    todo: list[Block] = [body]
    while todo:
        for node in todo.pop().body:
            count += 1
            if count > MAX_FUNC_STMTS:
                return True
            if not isinstance(node, _MYPY_SCOPES):
                todo.extend(_blocks_of(node))
    return False


def _read_facts(ctx: _Ctx) -> Facts:
    """The facts of the tests that hold at `ctx`.

    A test that contradicts the ones around it is left out: that code
    never runs, and the outer tests still hold.
    """
    site = _site(ctx)
    if site is None or not site.tests or site.scope is None:
        return _NO_FACTS
    scope_stack = getattr(getattr(ctx.api, "scope", None), "current_function", None)
    body = getattr(scope_stack() if callable(scope_stack) else None, "body", None)
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    if not isinstance(body, Block) or not callable(lookup) or _exceeds_func_stmts(body):
        return _NO_FACTS
    at = (ctx.context.line, ctx.context.column)
    pairs: list[_Pair] = []
    for test in site.tests:
        cond = _mypy_test(body, test)
        if cond is None:
            continue
        reader = _Reader(lookup, body, site.scope, _start(test.node if test.operand is None else test.operand), at)
        for left, op, right in _comparisons(cond, test.holds):
            pairs.extend(_pairs(reader, left, op, right))
            if len(pairs) >= MAX_SITE_TESTS:
                pairs = pairs[:MAX_SITE_TESTS]
                break
        if len(pairs) >= MAX_SITE_TESTS:
            break
    facts = _NO_FACTS
    # A size that stops at 0 is read again when the other tests are known: `r.shape == y.shape and len(y) > 0`.
    for pair in (*pairs, *(pair for pair in pairs if pair.left.stops or pair.right.stops)):
        facts = _with_pair(facts, *pair)
    return facts


def _nonempty_facts(*shapes: Sequence[Dim | Run]) -> Facts | None:
    """The facts here and every named size of `shapes` at least 1; None where a test makes one 0."""
    facts = _site_facts()
    for name in {name for shape in shapes for name in _sd.names(tuple(shape))}:
        if _extreme_positive(name):
            if facts.high(_sf.atom(name)) == 0:
                return None
            try:
                facts = facts.at_least(_sf.atom(name), 1)
            except ValueError:
                return None
    return facts


def _nonempty_floor_facts(facts: Facts, *shapes: Sequence[Dim | Run]) -> Facts | None:
    """`facts` with `name >= div` where a `Floor(name, div)` atom divides an entire axis."""
    for shape in shapes:
        for dim in shape:
            if not isinstance(dim, PolyForm) or not dim.terms:
                continue
            shared = set(dim.terms[0][0])
            for mono, _ in dim.terms[1:]:
                shared.intersection_update(mono)
            for atom in shared:
                if isinstance(atom, Floor) and (name := _sf.as_name(atom.inner)) is not None:
                    high = facts.high(_sf.atom(name))
                    if high is None or high >= atom.div:
                        try:
                            facts = facts.at_least(name, atom.div)
                        except ValueError:
                            return None
    return facts


def _pairs(reader: _Reader, left: Expression, op: str, right: Expression | int) -> list[_Pair]:
    """One comparison as pairs of sizes that say something of a name, none when it is not about sizes."""
    if isinstance(left, OpExpr) and left.op == "%":
        # `d % 4 == 0`, and `not d % 4`.
        divisor = _int_literal(left.right)
        zero = right == 0 if isinstance(right, int) else _int_literal(right) == 0
        size = reader.size(left.left) if op == "==" and zero and divisor is not None and divisor > 0 else None
        if size is None or divisor is None or _as_name(size.form) is None or _form_has_unknown(size.form):
            return []
        return [_Pair(size, "%", _Size(_sf.const(divisor)))]
    sides = [(reader.size(left), reader.size(right))]
    if None in sides[0] and op == "==":
        # `x.shape == y.shape`: each axis of one is that of the other.
        shape_a = reader.shape(left)
        shape_b = reader.shape(right) if shape_a is not None else None
        same_rank = shape_a is not None and shape_b is not None and len(shape_a) == len(shape_b)
        sides = list(zip(shape_a or [], shape_b or [])) if same_rank else []
    # One unknown may stand for several sizes, and two numbers say nothing of a name.
    return [
        _Pair(a, op, b)
        for a, b in sides
        if a is not None
        and b is not None
        and not (_form_has_unknown(a.form) or _form_has_unknown(b.form))
        and (_sf.as_constant(a.form) is None or _sf.as_constant(b.form) is None)
    ]


# Each place in a function repeats the tests of the place before it.
@lru_cache(maxsize=CACHE_MAXSIZE)
def _with_pair(facts: Facts, a: _Size, op: str, b: _Size) -> Facts:
    """`facts` and `a op b`, where the comparison is one that facts can state.

    A side that stops at 0 is `max(f, 0)`, never below its formula `f`.
    So `a <= b` gives `f <= b` for a side `a`, and `a != b` gives
    `f != b`. For a side `b`, `a <= b` gives `a <= f` only where `a`
    is at least 1. So `rest.shape[0] == 0` says `N-2 <= 0`, not
    `N == 2`, and `rest.shape[0] == 3` says `N == 5`.
    """
    if op == "%":
        divisor = _sf.as_constant(b.form)
        assert divisor is not None
        return _stated(facts, lambda: facts.multiple_of(a.form, divisor))
    if op in (">", ">="):
        a, op, b = b, _MIRRORED[op], a
    stops_a, stops_b = _stops(a, facts), _stops(b, facts)
    if (stops_a and a.stops != (a.form,)) or (stops_b and b.stops != (b.form,)):
        # `rest.shape[0] + 1`: a size that stops at 0 inside a sum.
        return facts
    zero, one = _sf.const(0), _sf.const(1)
    if op == "!=" and (stops_a or stops_b) and zero in (a.form, b.form):
        return _with_pair(facts, _Size(one), "<=", b if stops_b else a)
    if op == "==" and ((stops_a and not _at_least_one(b, facts)) or (stops_b and not _at_least_one(a, facts))):
        return _with_pair(_with_pair(facts, a, "<=", b), b, "<=", a)
    if op == "<=" and stops_b and not _at_least_one(a, facts):
        return facts
    left, right = a.form, b.form
    if op == "<":
        op, right = "<=", _sf.sub(right, one)
    return _stated(facts, lambda: compare(left, op, right).facts_part(facts))


def _never_negative(form: PolyForm, facts: Facts) -> bool:
    return _sd.never_negative(form, facts=facts)


def _at_least_one(size: _Size, facts: Facts) -> bool:
    return _never_negative(_sf.sub(size.form, _sf.const(1)), facts)


def _stops(size: _Size, facts: Facts) -> bool:
    """Whether a formula in a side may be below 0, where the size it stands for is 0."""
    return any(_below_zero(form, facts) for form in size.stops)


def _below_zero(size: object, facts: Facts) -> bool:
    """Whether a size typed as a formula may stand for a part that stops at 0, given the facts.

    `N-2` may, unless `N` is at least 2. `N+M-1` may be the `N-1`
    entries of a slice and `M` more, so each name on its own has to
    reach what is taken away.
    """
    if not isinstance(size, PolyForm):
        return False
    less = _sf.scale(PolyForm(tuple(term for term in size.terms if term[1] < 0)), -1)
    if not less.terms:
        return False
    more = [PolyForm((term,)) for term in size.terms if term[1] > 0]
    return not more or not all(_never_negative(_sf.sub(term, less), facts) for term in more)


def _any_below_zero(question: object, facts: Facts) -> bool:
    """`_below_zero` for any size in a rule's arguments."""
    if isinstance(question, PolyForm) or not isinstance(question, (tuple, list)):
        return _below_zero(question, facts)
    return any(_any_below_zero(item, facts) for item in question)


def _stated(facts: Facts, add: Callable[[], Facts]) -> Facts:
    try:
        return add()
    except ValueError:
        # A contradiction, or no fact about one name.
        return facts


def _plain_bindings(body: Block, chain: _Chain, scope: _Scope) -> list[Expression]:
    """The values a local is bound to, when every binding of it is a plain `name = <value>`; else none.

    `if flag: length = len(z)` and `else: length = z.shape[0]`: mypy
    types `length` as `int` (a name bound twice may be rebound to any
    int), but each value it can hold at a test is one of these (issue
    580). A parameter, an augmented assignment, a loop or `with`
    target, a tuple target, a walrus and any other store make it none.
    """
    name = chain[0]
    if name in scope.params or _exceeds_func_stmts(body):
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
        proper = get_proper_type(inner) if inner is not None else None
        if not isinstance(proper, TypeVarType) or all(var.id != proper.id for var in func.info.defn.type_vars):
            # `self.A = A` in an `__init__` over its own `N`: no size of the class.
            return None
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


def _size_form(tp: Type | None) -> PolyForm | None:
    """A size mypy knows (a literal, a named size, a formula) as a form, else None."""
    from numty_plugin import _resolve_dim
    proper = get_proper_type(tp) if tp is not None else None
    if isinstance(proper, Instance) and proper.last_known_value is not None:
        proper = proper.last_known_value
    if isinstance(proper, LiteralType):
        value = proper.value
        return _sf.const(value) if isinstance(value, int) and not isinstance(value, bool) else None
    return _resolve_dim(proper) if isinstance(proper, TypeVarType) else None


def _typed_size(tp: Type | None) -> _Size | None:
    """`_size_form` as a side of a test: a formula with a minus in it stops at 0."""
    form = _size_form(tp)
    if form is None:
        return None
    return _Size(form, (form,) if any(coeff < 0 for _, coeff in form.terms) else ())


def _there(form: PolyForm, facts: Facts) -> PolyForm:
    """`form` with the names the facts fix written as their values, in a `max(M, N)` too (issue 582).

    `N-1` where a test makes `N` 0 is the size of an empty slice: 0. A
    `max` or `min` is the argument the facts prove the largest or the
    smallest: `min(M, N)` is `M` after `if n < m: raise ValueError`.
    """
    fixed: dict[str, int | PolyForm] = {}
    for name in _names(form):
        value = facts.simplify(_sf.atom(name))
        if isinstance(value, (int, PolyForm)) and value != _sf.atom(name):
            fixed[name] = value
    there = _extremes_there(_substitute(form, fixed) if fixed else form, facts)
    if there == form:
        return form
    value = _sf.as_constant(there)
    return _sf.const(0) if value is not None and value < 0 else there


def _extremes_there(form: PolyForm, facts: Facts) -> PolyForm:
    """`form` with each `max` and `min` that the facts settle written as the argument it is."""
    settled: dict[str, int | PolyForm] = {}
    for name in _sf.names(form):
        inner = _extreme_of(name)
        if inner is None:
            continue
        sign = 1 if inner[0] == "max" else -1
        args = [_extremes_there(arg, facts) for arg in inner[1]]
        for arg in args:
            if all(_never_negative(_sf.scale(_sf.sub(arg, other), sign), facts) for other in args):
                settled[name] = arg
                break
    return _sf.substitute(form, settled) if settled else form


def _forms_equal_there(a: PolyForm, b: PolyForm, facts: Facts) -> bool:
    """Whether two forms are one number given the facts of a test; False without facts."""
    return facts != _NO_FACTS and _sd.equal(_there(a, facts), _there(b, facts), facts=facts)


def _forms_of(a: object, b: object, facts: Facts) -> tuple[PolyForm, PolyForm] | None:
    """The forms of two sizes that facts can be asked about, else None; None without facts."""
    if facts == _NO_FACTS or not isinstance(a, (int, TypeVarType)) or not isinstance(b, (int, TypeVarType)):
        return None
    from numty_plugin import _resolve_dim
    fa, fb = _resolve_dim(a), _resolve_dim(b)
    if fa is None or fb is None or _form_has_unknown(fa) or _form_has_unknown(fb):
        return None
    return fa, fb


def _equal_there(a: object, b: object, facts: Facts) -> bool:
    """Whether two sizes are one number given the facts of a test; False without facts."""
    forms = _forms_of(a, b, facts)
    return forms is not None and _forms_equal_there(*forms, facts)


def _unequal_there(a: object, b: object, facts: Facts) -> bool:
    """Whether two sizes always differ given the facts of a test; False without facts."""
    forms = _forms_of(a, b, facts)
    if forms is None or _any_below_zero(forms, facts):
        return False
    there = (_there(forms[0], facts), _there(forms[1], facts))
    # A `max` or `min` may be a formula there that stops at 0.
    return not _any_below_zero(there, facts) and _sd.unequal(*there, facts=facts)


def _never_above(small: object, large: object, facts: Facts) -> bool:
    """Whether one size is at most the other for every size of the names: `N` and `2*N`, `N` and `max(N, M)`.

    With facts, for the sizes a test lets through: `N` and `M` under `if n <= m:`.
    """
    from numty_plugin import _resolve_dim
    if not isinstance(small, (int, TypeVarType)) or not isinstance(large, (int, TypeVarType)):
        return False
    low, high = _resolve_dim(small), _resolve_dim(large)
    if low is None or high is None or _form_has_unknown(low) or _form_has_unknown(high):
        return False
    return _least_is_zero(_sf.sub(high, low), facts)


def _least_is_zero(form: PolyForm, facts: Facts) -> bool:
    """`_never_negative`, with a `max` or `min` added or taken away read through its arguments."""
    if _never_negative(form, facts):
        return True
    for mono, coeff in form.terms:
        name = mono[0] if len(mono) == 1 else None
        inner = _extreme_of(name) if isinstance(name, str) else None
        if inner is None or not isinstance(name, str):
            continue
        rest = _sf.sub(form, _sf.scale(_sf.atom(name), coeff))
        if name in _sf.names(rest):
            continue
        # One argument is enough where the largest of them counts.
        enough = any if (inner[0] == "max") == (coeff > 0) else all
        return enough(_least_is_zero(_sf.add(rest, _sf.scale(arg, coeff)), facts) for arg in inner[1])
    return False


def _one_there(d: object, facts: Facts) -> bool:
    """Whether a size with a name in it is 1 given the facts of a test."""
    return isinstance(d, TypeVarType) and _equal_there(d, 1, facts)


def _asked(rule: Callable[..., Outcome[Any]], *args: object) -> Outcome[Any]:
    """What a rule that compares sizes answers, asked again with facts where it is in doubt (issues 595, 596).

    Without `facts` a rule asks whether any whole `N` makes two formulas
    equal, and refuses `N*N` against `2*N+1`. Given `Facts()`, which says
    nothing of the names, `reshape` and `broadcast_to` settle a few more
    calls with a size like `N-1`. Given the tests that hold at the call,
    a rule also settles `N` against `M` under `if n == m:`. The first answer
    settles nearly every call, so the source is read for tests, and the
    second question put, only where the first is `Unknown`.

    A refusal by the tests does not count where a formula may be below 0
    at the sizes they let through: `x[2:]` is typed `N-2`, and after
    `if n < 2:` it is empty.
    """
    answer = rule(*args)
    if not isinstance(answer, Unknown):
        return answer
    facts = _site_facts()
    given = rule(*args, facts=facts)
    if facts != _NO_FACTS and isinstance(given, Refused) and _any_below_zero(args, facts):
        return answer
    if isinstance(given, Known):
        return replace(given, value=_as_written(answer, given.value, facts))
    if isinstance(given, Unknown):
        if facts == _NO_FACTS or (given.partial is None and answer.partial is not None):
            return answer
        return replace(given, partial=_as_written(answer, given.partial, facts))
    return given


def _as_written(answer: Unknown[Any], sizes: object, facts: Facts) -> object:
    """The sizes of an answer given facts, in the names the operands have.

    With `N == M` the rule writes one of the two for both, in every
    axis. An axis the facts did not have to settle keeps its size from
    the answer without them, and one they settled is the first of the
    pair in doubt that has its value.
    """
    before = answer.partial
    if facts == _NO_FACTS or not isinstance(sizes, tuple) or before is None or len(before) != len(sizes):
        return sizes
    out: list[object] = []
    for was, now in zip(before, sizes):
        if not isinstance(was, Doubt):
            out.append(was)
        elif isinstance(now, PolyForm):
            pair = (size for size in was.sizes if isinstance(size, PolyForm))
            out.append(next((size for size in pair if _sd.equal(size, now, facts=facts)), now))
        else:
            out.append(now)
    return tuple(out)
