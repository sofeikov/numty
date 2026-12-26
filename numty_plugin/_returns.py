"""_returns.py — return-boundary dynamic dims (issues #269/#271).

A plain-`int` dim in a directly returned array value (or in an
unannotated local that value is returned through) cannot be proven for
or against a declared named size, so at the `return` it is `Any`. Mask
counts and other unknowns keep checking: only the unprovable `int`
is rewritten. Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import NamedTuple
from mypy.errorcodes import ErrorCode

from mypy.plugin import AttributeContext, FunctionContext, FunctionSigContext, MethodContext, MethodSigContext
from mypy.types import (
    AnyType,
    CallableType,
    Instance,
    TupleType,
    Type,
    TypeOfAny,
    TypeVarType,
    UnionType,
    get_proper_type,
)

from mypy.nodes import (
    AssignmentExpr,
    AssignmentStmt,
    Block,
    CallExpr,
    ClassDef,
    Expression,
    FuncDef,
    IndexExpr,
    LambdaExpr,
    ListExpr,
    MemberExpr,
    NameExpr,
    OpExpr,
    StarExpr,
    Statement,
    TupleExpr,
    UnaryExpr,
    Var,
)
from mypy.types import LiteralType

from ._library import is_array_class as _is_array_class
from ._errors import NUMTY_NAMES, NUMTY_SHAPE, _past_overload_trial, _swallowed, _trial_failed
from ._exprs import (
    _EXPR_PREFIX, _expr_str, _form_names, _form_of, _implicit_scope_vars, _iter_tvarlikes, _ns_of_ctx, _resolve_dim,
    _short_var, _signature_names,
)
from shaperules import Facts, forms as _sf
from shaperules.forms import PolyForm

from ._bindings import _enclosing_func, _is_conditional_branch, _single_rvalue_of, _types_wanted_of
from ._forms import (
    _form_has_unknown, _forms_provably_ne, _is_dynamic_fullname, _is_unknown_fullname, _linear_coeffs, _names,
    _one_mask, _scaled_name, _substitute,
)
from ._guards import _NO_FACTS, _equal_there, _forms_equal_there, _site_facts, _tested
from ._types import (
    _OWN_NAME_OF, INT_FULLNAME, _dim_eq, _dim_str, _dim_value, _fold_int, _names_enabled, _ndarray_parts,
)
from ._unknowns import _AST_REPEATED, _module_ast

_Ctx = FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext


def _is_dynamic_return_dim(d: object) -> bool:
    """A dim the return-boundary rewrite turns into Any (issues #269/#271).

    A plain `int` (a builder's dynamic axis, e.g. `n` in `np.zeros(n)` or
    `len()` of a non-array) is an unprovable size: at a `return` it is
    written as `Any`, which fits any declared named size. Literal ints
    (including `(0,)`), mask counts and other unknowns, and named or
    formula TypeVars keep checking, so provable mismatches still fail.
    """
    if isinstance(d, int):
        return False
    if isinstance(d, Instance):
        return d.type.fullname == INT_FULLNAME and d.last_known_value is None
    if isinstance(d, TypeVarType):
        return _is_dynamic_fullname(d.fullname)
    return False


class _Statements(NamedTuple):
    """The `return` and `=` statements of a file, found by line, each with the functions around it."""

    module: ast.Module
    # By line: the innermost function there, and the returns of each function.
    functions: dict[int, ast.AST]
    returns: dict[ast.AST, list]
    # By line: the assignments that reach over it.
    assigns: dict[int, list]


_RETURN_SITES_CACHE: dict[str, _Statements] = {}


def _statements_of(path: str) -> _Statements | None:
    """The statements of the file at `path`, read once for each parse, None for a file that cannot be read.

    Parsed with stdlib `ast` (mypy's own visitor classes are compiled and
    cannot be subclassed from interpreted plugin code).
    """
    mod = _module_ast(path)
    if mod is None:
        return None
    hit = _RETURN_SITES_CACHE.get(path)
    if hit is not None and hit.module is mod:
        return hit
    found = _Statements(mod, {}, {}, {})
    stack: list = []

    def lines(node: ast.stmt) -> range:
        return range(node.lineno, (node.end_lineno or node.lineno) + 1)

    def visit(node: ast.AST, returns: list) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.append(node)
            # An inner function comes after this one and takes its lines.
            found.functions.update(dict.fromkeys(lines(node), node))
            own = found.returns[node] = []
            for child in ast.iter_child_nodes(node):
                visit(child, own)
            stack.pop()
            return
        if isinstance(node, ast.Return):
            returns.append((node, tuple(stack)))
        elif isinstance(node, ast.Assign):
            for at in lines(node):
                found.assigns.setdefault(at, []).append((node, tuple(stack)))
        for child in ast.iter_child_nodes(node):
            visit(child, returns)

    try:
        visit(mod, [])
    except Exception:
        _swallowed(None, "_statements_of")
        return None
    _RETURN_SITES_CACHE[path] = found
    return found


def _return_sites_of(path: str, line: int) -> tuple[list, list] | None:
    """`(returns, assigns)` a value at `line` of the file at `path` can reach, each with a func stack.

    The returns of the innermost function around the line, and the
    assignments that reach over it: a value is asked about where it
    stands, so no other statement of a long file is looked at. Entries
    are `(node, stack)` where `stack` is the tuple of enclosing
    `FunctionDef`/`AsyncFunctionDef` nodes, innermost last, so an
    assigned-then-returned name is scoped to its own function. A file
    that cannot be read yields None (no rewrite).
    """
    found = _statements_of(path)
    if found is None:
        return None
    function = found.functions.get(line)
    return found.returns[function] if function is not None else [], found.assigns.get(line, [])


@lru_cache(maxsize=256)
def _stores_in(func: ast.AST) -> dict[str, list[tuple[int, bool]]]:
    """The bindings of each name in the own scope of `func`: the line, and whether it is in a loop or comprehension."""
    stores: dict[str, list[tuple[int, bool]]] = {}

    def walk(node: ast.AST, in_loop: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                stores.setdefault(child.id, []).append((child.lineno, in_loop))
            walk(child, in_loop or isinstance(child, _AST_REPEATED))

    walk(func, False)
    return stores


def _holder_key(path: str | None, use_line: int, name: str) -> str | None:
    """A key for the object the variable `name` holds at `use_line`, else None.

    The key is the innermost function around the line and the line of
    the last binding of the name before it (0 for a parameter or a name
    from outside), so `ctx = ctx or Ctx(...)` starts a new object and
    the reads after it share one. Not flow-sensitive: with a binding
    inside a loop and another one anywhere, there is no key. A binding
    in a loop or a comprehension holds an object per run: the key then
    ends with `::loop` (issue 328).
    """
    found = _statements_of(path) if path else None
    if found is None or use_line <= 0:
        return None
    func = found.functions.get(use_line, found.module)
    stores = _stores_in(func).get(name, [])
    args = getattr(func, "args", None)
    is_param = args is not None and any(
        a is not None and a.arg == name
        for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    )
    if len(stores) + (1 if is_param else 0) > 1 and any(loop for _, loop in stores):
        return None
    last = max((line for line, _ in stores if line < use_line), default=0)
    loop = "::loop" if any(in_loop for _, in_loop in stores) else ""
    return f"{getattr(func, 'name', '')}@{getattr(func, 'lineno', 0)}::{name}::{last}{loop}"


def _ast_directly_returns(node: ast.AST, line: int, col: int) -> bool:
    """Whether the value `node` returns starts at `(line, col)`.

    The returned expression itself starts where the hooked call does;
    items of a returned tuple/list display and branches of a returned
    conditional do too. Anything nested deeper (an argument of a
    returned call, an operand of a returned operator) starts elsewhere,
    so a dynamic size there keeps its precise type.
    """
    if (getattr(node, "lineno", None), getattr(node, "col_offset", None)) == (
        line,
        col,
    ):
        return True
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_ast_directly_returns(e, line, col) for e in node.elts)
    if isinstance(node, ast.Starred):
        return _ast_directly_returns(node.value, line, col)
    if isinstance(node, ast.IfExp):
        return _ast_directly_returns(node.body, line, col) or _ast_directly_returns(node.orelse, line, col)
    if isinstance(node, ast.NamedExpr):
        return _ast_directly_returns(node.value, line, col)
    return False


def _ast_returns_name(node: ast.AST, name: str) -> bool:
    """Whether the value `node` returns the name `name` (same positions)."""
    if isinstance(node, ast.Name):
        return node.id == name
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_ast_returns_name(e, name) for e in node.elts)
    if isinstance(node, ast.Starred):
        return _ast_returns_name(node.value, name)
    if isinstance(node, ast.IfExp):
        return _ast_returns_name(node.body, name) or _ast_returns_name(node.orelse, name)
    if isinstance(node, ast.NamedExpr):
        return _ast_returns_name(node.value, name)
    return False


def _assigned_name_returned(returns: list, assigns: list, line: int, col: int) -> str | None:
    """The local name assigned from `(line, col)`, if it is returned.

    `out = <call>` (unannotated, plain names) followed by `return out`
    in the same function is the named twin of `return <call>`: the call
    is the value the return check sees, through the name. Returns the
    name, else None. Annotated assignments (`out: F64[N] = ...`, an
    `AnnAssign`, never a plain `Assign`) are left alone: the assignment
    itself checks those.
    """
    for assign, fstack in assigns:
        try:
            value = assign.value
            if value.lineno != line or value.col_offset != col:
                continue
            targets = assign.targets
            if not targets or not all(isinstance(t, ast.Name) for t in targets):
                continue
            names = [t.id for t in targets]
            for ret, rfstack in returns:
                if fstack != rfstack:
                    continue
                if ret.value is not None and any(
                    _ast_returns_name(ret.value, name) for name in names
                ):
                    return names[0]
        except Exception:
            _swallowed(None, "_assigned_name_returned")
            continue
    return None


def _declared_return_shapes(ctx: object, rank: int) -> list[list[Type]]:
    """Shapes of the given rank that the function being checked declares it returns.

    Read from the checker's stack of declared return types. A union
    (`F64[N, int] | None`) gives each array member of that rank. Anything
    else (a tuple of arrays, no annotation, another rank) gives nothing.
    """
    stack = getattr(getattr(ctx, "api", None), "return_types", None)
    if not stack:
        return []
    declared = get_proper_type(stack[-1])
    members = declared.items if isinstance(declared, UnionType) else [declared]
    out: list[list[Type]] = []
    for member in members:
        proper = get_proper_type(member)
        if not isinstance(proper, Instance) or not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
            continue
        shape = get_proper_type(proper.args[0])
        if isinstance(shape, TupleType) and len(shape.items) == rank:
            # Members that differ in dtype alone declare one shape
            # (`F64[K] | Arr[np.complex128, K]`, issue 357).
            items: list[Type] = [get_proper_type(item) for item in shape.items]
            if items not in out:
                out.append(items)
    return out


def _same_named_size(a: Type, b: Type) -> bool:
    return isinstance(a, TypeVarType) and isinstance(b, TypeVarType) and a.fullname == b.fullname


_ANNOTATED_VALUES_CACHE: dict[str, tuple[ast.Module, set[tuple[int, int]]]] = {}


def _is_annotated_value(path: str, line: int, col: int) -> bool:
    """Whether the expression at `(line, col)` is the value of an annotated assignment (`x: T = <here>`).

    Also of a plain assignment to a name its function declared on an
    earlier line (`d: F64[N, N]` then `d = <here>`, or a parameter
    rebound, issue 359): mypy checks it under the declared type too, and
    the annotation means the same wherever it is written.
    """
    mod = _module_ast(path)
    if mod is None:
        return False
    hit = _ANNOTATED_VALUES_CACHE.get(path)
    if hit is None or hit[0] is not mod:
        spots = {
            (node.value.lineno, node.value.col_offset)
            for node in ast.walk(mod)
            if isinstance(node, ast.AnnAssign) and node.value is not None
        }
        for func in ast.walk(mod):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            declared = _annotated_names(func) | {
                arg.arg
                for arg in (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs)
                if arg.annotation is not None
            }
            todo: list[ast.AST] = list(func.body)
            while todo:
                node = todo.pop()
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                    continue
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in declared
                ):
                    spots.add((node.value.lineno, node.value.col_offset))
                todo.extend(ast.iter_child_nodes(node))
        hit = (mod, spots)
        _ANNOTATED_VALUES_CACHE[path] = hit
    return (line, col) in hit[1]


def _misplaced_name_axes(ctx: object, items: list[Type], shapes: list[list[Type]] | None = None) -> set[int]:
    """Axes whose plain `int` must not be written as Any: the value is transposed (issue #297).

    The rewrite lets `int` fit a declared name, and a name always fits a
    declared `int`, so `(int, N)` passed where `(N, int)` is declared: a
    matrix allocated with its axes swapped. An `int` axis keeps its type
    when the name declared there is a size of the value on another axis,
    one that is not declared with that name. mypy then reports the
    return as it did before the rewrite. `(int, N)` where `(N, N)` is
    declared still passes, and so does `(S, int)` where `(S, C)` is.
    """
    try:
        value = [get_proper_type(item) for item in items]
        if shapes is None:
            shapes = _declared_return_shapes(ctx, len(value))
        if not shapes:
            return set()
        per_shape: list[set[int]] = []
        for declared in shapes:
            axes: set[int] = set()
            for i, (have, want) in enumerate(zip(value, declared)):
                if not _is_dynamic_return_dim(have) or not isinstance(want, TypeVarType):
                    continue
                if any(
                    k != i and _same_named_size(value[k], want) and not _same_named_size(declared[k], want)
                    for k in range(len(value))
                ):
                    axes.add(i)
            per_shape.append(axes)
        # With several declared members, an axis is kept only when it
        # is misplaced for every one of them.
        return set.intersection(*per_shape)
    except Exception:
        _swallowed(None, "_misplaced_name_axes")
        return set()


_FREE_NAMES_CACHE: dict[int, tuple[object, dict[str, TypeVarType], frozenset[str]]] = {}


_BODY_NAMES_CACHE: dict[int, tuple[object, set[str]]] = {}


def _is_body_name(ctx: object, want: TypeVarType) -> bool:
    """Whether `want` is a size the function being checked names in its body only (issues 321, 330).

    `Uhat: F64[n_basis, n_rank]` in a function whose signature binds
    neither: the plugin binds such a name for the body (`_heads`), once
    per function, and keeps the object by (function, name). Like a name
    of the return alone it is the function's to choose, so a size born
    in the body (an unknown, an `int`) takes it where it is declared. A
    name a parameter binds is the caller's and never does.
    """
    scope = getattr(getattr(ctx, "api", None), "scope", None)
    func = scope.current_function() if scope is not None else None
    if func is None or isinstance(func, LambdaExpr) or not isinstance(want, TypeVarType):
        return False
    if _is_unknown_fullname(want.fullname) or want.fullname.startswith(_EXPR_PREFIX) or want.values:
        return False
    upper = get_proper_type(want.upper_bound)
    if not (isinstance(upper, Instance) and upper.type.fullname == INT_FULLNAME):
        return False
    ns = _ns_of_ctx(ctx)
    cached = _implicit_scope_vars.get((ns, want.fullname)) or _implicit_scope_vars.get((ns, want.name))
    if cached is None or cached.fullname != want.fullname or cached.id != want.id:
        return False
    hit = _BODY_NAMES_CACHE.get(id(func))
    if hit is None or hit[0] is not func:
        hit = (func, _signature_names(scope, func))
        _BODY_NAMES_CACHE[id(func)] = hit
    return want.fullname not in hit[1]


def _free_return_names(ctx: object) -> dict[str, TypeVarType]:
    """Sizes the function being checked names in its return alone, by fullname (issue 307).

    `def bounds(seg: I64[N]) -> tuple[I64[K], I64[K]]`: no parameter
    binds `K`, so no caller chooses it. It is the function's to choose:
    a size born in the body. A name of the class, a name a parameter of
    an enclosing function binds, a formula and an unknown are not such
    names. A lambda has none.
    """
    return _free_names(ctx)[0]


def _free_formula_names(ctx: object) -> frozenset[str]:
    """Fullnames of the free names (see `_free_return_names`) in a formula of the return (`F64["K+1"]`, issue 357)."""
    return _free_names(ctx)[1]


def _free_names(ctx: object) -> tuple[dict[str, TypeVarType], frozenset[str]]:
    scope = getattr(getattr(ctx, "api", None), "scope", None)
    func = scope.current_function() if scope is not None else None
    if func is None or isinstance(func, LambdaExpr):
        return {}, frozenset()
    hit = _FREE_NAMES_CACHE.get(id(func))
    if hit is not None and hit[0] is func:
        return hit[1], hit[2]
    out: dict[str, TypeVarType] = {}
    in_formula: set[str] = set()
    try:
        tp = get_proper_type(func.type)
        if isinstance(tp, CallableType):
            bound = _signature_names(scope, func)
            for tv in _iter_tvarlikes(tp.ret_type):
                if not isinstance(tv, TypeVarType) or _is_unknown_fullname(tv.fullname) or tv.values:
                    continue
                if tv.fullname.startswith(_EXPR_PREFIX):
                    in_formula.update(
                        name
                        for name in _form_names(tv)
                        if name not in bound and not _is_unknown_fullname(name) and not name.startswith(_EXPR_PREFIX)
                    )
                    continue
                if tv.fullname not in bound:
                    upper = get_proper_type(tv.upper_bound)
                    if isinstance(upper, Instance) and upper.type.fullname == INT_FULLNAME:
                        out[tv.fullname] = tv
    except Exception:
        _swallowed(None, "_free_return_names")
        out, in_formula = {}, set()
    _FREE_NAMES_CACHE[id(func)] = (func, out, frozenset(in_formula))
    return out, frozenset(in_formula)


def _formula_base(want: TypeVarType, have: Type, names: frozenset[str]) -> tuple[str, object] | None:
    """The free name a formula position (`K+1`) gives `have`, and the size that leaves for the name (issue 357).

    `K+c` takes a size that is an unknown plus `c` (`np.r_[r, 1.0]` with
    `r` a selection), a literal of at least `c`, or an `int`; the name
    is then the unknown, the literal less `c`, or the `int`.
    """
    form = _form_of(want)
    named = None if form is None else _scaled_name(form)
    if form is None or named is None or named[1] != 1:
        return None
    name = named[0]
    if name not in names:
        return None
    if _is_dynamic_return_dim(have):
        return name, have
    offset = _sf.constant(form)
    value = _literal_value(have)
    if value is not None:
        return (name, _sf.const(value - offset)) if value >= offset else None
    have_form = _form_of(have) if isinstance(have, TypeVarType) else None
    have_named = None if have_form is None else _scaled_name(have_form)
    if (
        have_form is not None
        and have_named is not None
        and have_named[1] == 1
        and _is_unknown_fullname(have_named[0])
        and _sf.constant(have_form) == offset
    ):
        return name, _sf.atom(have_named[0])
    return None


def _size_key(dim: object) -> object:
    """`dim` for comparing sizes given to one free name: a literal or a variable as its form.

    The counts of one mask are one key (`_one_mask`).
    """
    if isinstance(dim, PolyForm):
        return _substitute(dim, {name: _sf.atom(_one_mask(name)) for name in _names(dim)})
    if isinstance(dim, Type):
        value = _literal_value(dim)
        if value is not None:
            return _sf.const(value)
        if isinstance(dim, TypeVarType):
            return _size_key(_form_of(dim) or _sf.atom(dim.fullname))
    return dim


def _literal_value(d: Type) -> int | None:
    if isinstance(d, LiteralType) and isinstance(d.value, int):
        return d.value
    if isinstance(d, Instance) and d.type.fullname == INT_FULLNAME and d.last_known_value is not None:
        value = d.last_known_value.value
        return value if isinstance(value, int) else None
    return None


def _is_literal_dim(d: Type) -> bool:
    return _literal_value(d) is not None


def _is_born_dim(d: Type) -> bool:
    """A size with no name of the signature in it: `int`, an unknown, a formula over an unknown."""
    if _is_dynamic_return_dim(d):
        return True
    if not isinstance(d, TypeVarType):
        return False
    if _is_unknown_fullname(d.fullname):
        return True
    if d.fullname.startswith(_EXPR_PREFIX):
        form = _resolve_dim(d)
        return form is not None and _form_has_unknown(form)
    return False


def _fits_declared(have: Type, want: Type) -> bool:
    """Whether a size can be checked against the declared one as it stands: the same, or one side not followed."""
    if have == want or isinstance(have, AnyType) or _is_born_dim(have):
        return True
    if _literal_value(want) is not None:
        return _literal_value(have) == _literal_value(want)
    return not isinstance(want, TypeVarType)


def _array_shapes(tp: Type | None, rank: int) -> list[list[Type]]:
    """Shapes of the given rank among the array members of `tp` (an array, or a union with one)."""
    if tp is None:
        return []
    proper = get_proper_type(tp)
    members = proper.items if isinstance(proper, UnionType) else [proper]
    out: list[list[Type]] = []
    for member in members:
        inst = get_proper_type(member)
        if not isinstance(inst, Instance) or not _is_array_class(inst.type.fullname) or len(inst.args) != 2:
            continue
        shape = get_proper_type(inst.args[0])
        if isinstance(shape, TupleType) and len(shape.items) == rank:
            # Members that differ in dtype alone declare one shape
            # (`F64[K] | Arr[np.complex128, K]`, issue 357).
            items: list[Type] = [get_proper_type(item) for item in shape.items]
            if items not in out:
                out.append(items)
    return out


def _return_positions_with_len(
    node: ast.AST, match: Callable[[ast.AST], bool]
) -> list[tuple[int | None, int | None]]:
    """`(pos, tuple_len)` where `node` matches: `(None, None)` for the value itself, else `(idx, len)`."""
    if isinstance(node, ast.IfExp):
        return _return_positions_with_len(node.body, match) + _return_positions_with_len(node.orelse, match)
    if isinstance(node, ast.NamedExpr):
        return _return_positions_with_len(node.value, match)
    if match(node):
        return [(None, None)]
    if isinstance(node, ast.Tuple) and not any(isinstance(e, ast.Starred) for e in node.elts):
        return [(i, len(node.elts)) for i, elt in enumerate(node.elts) if match(elt)]
    return []


def _returned_tuple_len(node: ast.AST, inner_match: Callable[[ast.AST], bool], inner_len: int) -> int | None:
    """Tuple length of `node` when it is `inner` or `inner + (a, ...)`."""
    if isinstance(node, ast.NamedExpr):
        return _returned_tuple_len(node.value, inner_match, inner_len)
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Add)
        and isinstance(node.right, ast.Tuple)
        and not any(isinstance(e, ast.Starred) for e in node.right.elts)
    ):
        left_len = _returned_tuple_len(node.left, inner_match, inner_len)
        return None if left_len is None else left_len + len(node.right.elts)
    if inner_match(node):
        return inner_len
    return None


def _whole_return_lens(node: ast.AST, inner_match: Callable[[ast.AST], bool], inner_len: int) -> list[int]:
    """Tuple lengths across branches of `node` that return `inner` or `inner + (...)`."""
    if isinstance(node, ast.IfExp):
        return _whole_return_lens(node.body, inner_match, inner_len) + _whole_return_lens(
            node.orelse, inner_match, inner_len
        )
    if isinstance(node, ast.NamedExpr):
        return _whole_return_lens(node.value, inner_match, inner_len)
    tlen = _returned_tuple_len(node, inner_match, inner_len)
    return [tlen] if tlen is not None else []


def _return_positions(node: ast.AST, match: Callable[[ast.AST], bool]) -> list[int | None]:
    """Where the returned value `node` holds what `match` accepts: None for the value itself, else the tuple index."""
    if isinstance(node, ast.IfExp):
        return _return_positions(node.body, match) + _return_positions(node.orelse, match)
    if isinstance(node, ast.NamedExpr):
        return _return_positions(node.value, match)
    if match(node):
        return [None]
    if isinstance(node, ast.Tuple):
        return [i for i, elt in enumerate(node.elts) if match(elt)]
    return []


@lru_cache(maxsize=256)
def _annotated_names(func: ast.AST) -> set[str]:
    """Names given an annotation (`clock: F64[E] = ...`, `clock: F64[E]`) in the body of `func`, its own scope."""
    out: set[str] = set()
    todo = list(ast.iter_child_nodes(func))
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.add(node.target.id)
        todo.extend(ast.iter_child_nodes(node))
    return out


def _value_matches(node: ast.AST, match: Callable[[ast.AST], bool]) -> bool:
    """Whether the bound value `node` is what `match` accepts, or a branch of a conditional that is."""
    if isinstance(node, ast.IfExp):
        return _value_matches(node.body, match) or _value_matches(node.orelse, match)
    if isinstance(node, ast.NamedExpr):
        return _value_matches(node.value, match)
    return match(node)


def _const_index(node: ast.AST, length: int) -> int | None:
    """The item a constant subscript `[i]` (or `[-i]`) picks from a tuple of `length` items, else None."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    if not isinstance(node, ast.Constant) or not isinstance(node.value, int) or isinstance(node.value, bool):
        return None
    index = sign * node.value
    if index < 0:
        index += length
    return index if 0 <= index < length else None


def _bound_names(
    assign: ast.Assign,
    match: Callable[[ast.AST], bool],
    whole: Callable[[ast.AST], bool],
    item: int | None,
    length: int,
) -> list[str]:
    """Plain names `assign` binds to the value `match` accepts (issue 332).

    `v = <value>` and its conditional (`v = a if c else b`); `v, z =
    <value>, 0`, item by item; and, for the item `item` of a hooked
    tuple (`whole` accepts the hooked call itself), `t, _ = pick(x)`.
    """
    if len(assign.targets) != 1:
        return []
    target, value = assign.targets[0], assign.value
    if isinstance(target, ast.Name):
        return [target.id] if _value_matches(value, match) else []
    if not isinstance(target, (ast.Tuple, ast.List)) or any(isinstance(e, ast.Starred) for e in target.elts):
        return []
    if isinstance(value, (ast.Tuple, ast.List)):
        if len(value.elts) != len(target.elts) or any(isinstance(e, ast.Starred) for e in value.elts):
            return []
        return [
            elt.id
            for elt, sub in zip(target.elts, value.elts)
            if isinstance(elt, ast.Name) and _value_matches(sub, match)
        ]
    if item is not None and len(target.elts) == length and whole(value):
        elt = target.elts[item]
        return [elt.id] if isinstance(elt, ast.Name) else []
    return []


def _shapes_at(declared: Type, p: int | None, rank: int, tuple_len: int | None = None) -> list[list[Type]]:
    """Array shapes of the given rank declared at a position of a return.

    The position is None for the value itself, else the tuple index. A
    union of tuples (a function that also returns a null system of
    rank-1 arrays) gives the shapes each member declares there.
    """
    if p is None:
        return _array_shapes(declared, rank)
    proper = get_proper_type(declared)
    members = proper.items if isinstance(proper, UnionType) else [proper]
    out: list[list[Type]] = []
    for member in members:
        tup = get_proper_type(member)
        if isinstance(tup, TupleType) and p < len(tup.items):
            if tuple_len is not None and len(tup.items) != tuple_len:
                continue
            out.extend(shape for shape in _array_shapes(tup.items[p], rank) if shape not in out)
    return out


def _fits_without_rename(have: Type, want: Type) -> bool:
    """Whether `have` fits `want` without renaming a free/body size (strict against born unknowns)."""
    if have == want or isinstance(have, AnyType) or _is_dynamic_return_dim(have):
        return True
    if _literal_value(want) is not None:
        return _literal_value(have) == _literal_value(want)
    return not isinstance(want, TypeVarType)


def _pick_declared_shape(
    ctx: _Ctx,
    candidates: list[list[Type]],
    items: Sequence[Type],
    free: dict[str, TypeVarType],
    free_formula: frozenset[str],
    in_return: bool,
) -> list[Type] | None:
    """Choose the one declared shape from `candidates` that `items` can take a free/body name into."""
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None
    matching: list[list[Type]] = []
    for cand in candidates:
        if len(cand) != len(items):
            continue
        renamed = False
        ok = True
        for have, want in zip(items, cand):
            can_rename = False
            if isinstance(want, TypeVarType):
                if want.fullname.startswith(_EXPR_PREFIX):
                    can_rename = in_return and _formula_base(want, have, free_formula) is not None
                elif want.fullname in free:
                    can_rename = want.id == free[want.fullname].id and (
                        _is_born_dim(have) or (in_return and _is_literal_dim(have))
                    )
                elif _is_body_name(ctx, want):
                    can_rename = _is_born_dim(have) or (in_return and _is_literal_dim(have))
            if can_rename:
                renamed = True
            elif not _fits_without_rename(have, want):
                ok = False
                break
        if ok and renamed:
            matching.append(cand)
    return matching[0] if len(matching) == 1 else None


# Sizes already given to a free name in one `return`, by position:
# (path, line and column of the return, name) -> {position: size}. A
# position is (tuple index, axis) for an item of the `return` itself,
# and (tuple index, axis, line, column, item) for a binding of a local
# that is returned there: each binding holds a size of its own.
_OWN_RETURN_SIZES: dict[tuple[str, int, int, str], dict[tuple[int, ...], object]] = {}


def _fits_first(key: tuple[str, int, int, str], where: tuple[int, ...], dim: object) -> bool:
    """Record `dim` for this position, and say whether it is the size the first position has.

    Every position a `return` declares with one free name must hold one
    size, and so must every binding of a local returned there. The
    position checked first is the reference (a local that is returned,
    then the items of the `return` from the left). `int` is not
    followed, so it fits anything, as it fits a name a parameter binds,
    and it is not the reference: `int`, then two selection counts, is
    still two sizes. The counts of one mask before and after a write into
    it fit too: they may be equal, and nothing is reported between them.
    """
    seen = _OWN_RETURN_SIZES.setdefault(key, {})
    seen[where] = dim
    if _is_dynamic_return_dim(dim):
        return True
    # The position recorded first, which keeps its place when it is
    # recorded again: the same reference in every pass.
    first = next((w for w, d in seen.items() if not _is_dynamic_return_dim(d)), where)
    if first == where:
        return True
    return bool(_size_key(seen[first]) == _size_key(dim))


def _plain_tuple(proper: TupleType) -> bool:
    """A tuple of arrays: a plain one, or a NamedTuple result (`SVDResult`, issue 330)."""
    fallback = get_proper_type(proper.partial_fallback)
    return isinstance(fallback, Instance) and (
        fallback.type.fullname == "builtins.tuple" or fallback.type.is_named_tuple
    )


def _assign_of(block: Block | list[Statement], value: object) -> AssignmentStmt | None:
    """The assignment in `block` (nested blocks too, not nested functions) whose value is
    `value` or a subscript of it."""
    todo: list[object] = [block]
    while todo:
        node = todo.pop()
        if isinstance(node, Block):
            todo.extend(node.body)
        elif isinstance(node, list):
            todo.extend(node)
        elif isinstance(node, AssignmentStmt):
            rvalue = node.rvalue
            if rvalue is value or (isinstance(rvalue, IndexExpr) and rvalue.base is value):
                return node
        elif not isinstance(node, (FuncDef, ClassDef)):
            for attr in ("body", "else_body", "finally_body", "handlers", "bodies"):
                sub = getattr(node, attr, None)
                if isinstance(sub, (Block, list)):
                    todo.append(sub)
    return None


def _unpacked_into(ctx: FunctionContext) -> int | None:
    """How many targets the hooked value is unpacked into (`a, b = f(x)`: 2), else None.

    None also with a starred target, and with a second target list, which may want the value whole.
    """
    scope = getattr(ctx.api, "scope", None)
    func = scope.current_function() if scope is not None else None
    if func is not None and not isinstance(func, FuncDef):
        return None
    block = func.body if func is not None else getattr(getattr(ctx.api, "tree", None), "defs", None)
    stmt = _assign_of(block, ctx.context) if block is not None else None
    if stmt is None or stmt.rvalue is not ctx.context or len(stmt.lvalues) != 1:
        return None
    target = stmt.lvalues[0]
    if not isinstance(target, (TupleExpr, ListExpr)) or any(isinstance(item, StarExpr) for item in target.items):
        return None
    return len(target.items)


def _target_declared(
    ctx: _Ctx, item: int
) -> Type | None:
    """The declared type of the local bound to item `item` of the hooked value, else None.

    By a tuple target (`u, s, vt = svd(a)`) or a constant subscript
    (`s = svd(a)[1]`): mypy checks either with no type context.
    """
    scope = getattr(ctx.api, "scope", None)
    func = scope.current_function() if scope is not None else None
    if not isinstance(func, FuncDef):
        return None
    stmt = _assign_of(func.body, ctx.context)
    if stmt is None or len(stmt.lvalues) != 1:
        return None
    elt = stmt.lvalues[0]
    if isinstance(elt, (TupleExpr, ListExpr)):
        if stmt.rvalue is not ctx.context or item >= len(elt.items):
            return None
        elt = elt.items[item]
    if not isinstance(elt, NameExpr) or not isinstance(elt.node, Var) or elt.node.is_inferred:
        return None
    return elt.node.type


def _name_born_sizes(
    ctx: _Ctx, tp: Type
) -> Type:
    """`tp` with the sizes born here written as the free name declared for them (issues 306, 307, 332).

    A free name is a size the function names in its return alone (see
    `_free_return_names`). Where a value meets a position declared with
    one, a size with no name in it (`int`, a selection count, any other
    unknown) takes the name:

    - a value under a declared type: `ex: F64[E] = col.to_numpy()`, a
      directly returned call, an item of a returned tuple;
    - a value bound to a plain local that is returned, `starts =
      np.flatnonzero(...)` then `return starts, ends`. The local then
      has the name, so what is computed from it is in the name's terms:
      `np.r_[starts[1:], n]` is `(K,)` and `np.r_[starts, n]` is
      `(K+1,)`, which mypy refuses for `K`. The local may be bound more
      than once (a rebound parameter, both branches of an `if`, a
      conditional, a tuple target): every binding must hold the size
      the first one holds, and one that does not keeps its own size, so
      mypy reports it there (issue 332).

    A tuple (`np.nonzero(m)`, a call of a function that returns two
    arrays) is followed into the item a constant subscript or a tuple
    target picks (issue 332).

    In a `return`, a literal size takes the name too (`return
    np.zeros(0), np.zeros(0)`), and every position declared with one
    name must hold the size the first one checked holds; a position that
    does not keeps its own size, and mypy reports the return. A size with a
    name of the signature in it (`N`, `N+1`) is never renamed.

    A name the body alone declares (`_is_body_name`) is taken the same
    way by a local annotated with it, also through a tuple target
    (`Uhat, s, Vt = np.linalg.svd(B)`, issue 330).
    """
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        if not proper.items or not _plain_tuple(proper):
            return tp
        try:
            items = [
                _name_born_item(ctx, item, index, len(proper.items)) for index, item in enumerate(proper.items)
            ]
            if all(new is old for new, old in zip(items, proper.items)):
                return tp
            return proper.copy_modified(items=items)
        except Exception:
            _swallowed(ctx, "_name_born_sizes")
            return tp
    return _name_born_array(ctx, tp, None, 0)


def _name_born_item(
    ctx: _Ctx,
    tp: Type,
    item: int,
    length: int,
) -> Type:
    """`_name_born_array` for the item `item` of a tuple, each array member of a union item included.

    `pick(x)` returning `tuple[F64[N], np.float64 | F64[K]]` forwarded
    as the same tuple: the union's `F64[?K]` takes `K` as it does when
    the union is returned alone (issue 580).
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, UnionType):
        return _name_born_array(ctx, tp, item, length)
    members = [_name_born_array(ctx, member, item, length) for member in proper.items]
    if all(new is old for new, old in zip(members, proper.items)):
        return tp
    return UnionType.make_union(members, proper.line, proper.column)


def _at_site(line: int, col: int) -> Callable[[ast.AST], bool]:
    """Whether an `ast` node is the expression mypy places at `line`, `col`."""

    def here(node: ast.AST) -> bool:
        if (getattr(node, "lineno", None), getattr(node, "col_offset", None)) == (line, col):
            return True
        # mypy places an operator at its left operand inside the
        # parentheses: `(S**2) / n` is where `S**2` is, one column
        # past the `(` (issue 330).
        while isinstance(node, ast.BinOp):
            node = node.left
            if (node.lineno, node.col_offset) == (line, col):
                return True
        return False

    return here


def _name_born_class(ctx: FunctionContext | MethodContext, tp: Type) -> Type:
    """`tp`, an object of a user generic class, with sizes born here written as their free name (issue 358).

    `def ar(y: F64[N]) -> Model[N, W]` with `W` free: `return Model(y,
    y[y > 0])` gives `Model[N, ?U]`, and the unknown takes `W` as it
    would on an array axis. Only a value that is returned (whole, or as
    an item of a returned tuple) under the class it is of takes it, and
    every position declared with one name must hold one size.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or _is_array_class(proper.type.fullname) or not proper.args:
        return tp
    free = _free_return_names(ctx)
    items = [get_proper_type(a) for a in proper.args]
    if not free or not any(_is_born_dim(i) for i in items):
        return tp
    try:
        tree = getattr(ctx.api, "tree", None)
        path = getattr(tree, "path", None) if tree is not None else None
        line = getattr(ctx.context, "line", None)
        col = getattr(ctx.context, "column", None)
        sites = _return_sites_of(path, line) if isinstance(path, str) and line is not None else None
        ret_stack = getattr(ctx.api, "return_types", None)
        if not isinstance(path, str) or sites is None or line is None or col is None or not ret_stack:
            return tp
        here = _at_site(line, col)
        want_ret = get_proper_type(ret_stack[-1])
        declared: list[Type] | None = None
        uses: list[tuple[ast.Return, int]] = []
        for ret, _ in sites[0]:
            if ret.value is None:
                continue
            for p in _return_positions(ret.value, lambda n: here(n) and not isinstance(n, (ast.Tuple, ast.List))):
                want = want_ret
                if p is not None:
                    items_at = want_ret.items if isinstance(want_ret, TupleType) else []
                    want = get_proper_type(items_at[p]) if p < len(items_at) else None
                if not isinstance(want, Instance) or want.type is not proper.type or len(want.args) != len(items):
                    return tp
                args = [get_proper_type(a) for a in want.args]
                if declared is not None and declared != args:
                    return tp
                declared = args
                uses.append((ret, -1 if p is None else p))
        if declared is None:
            return tp
        named = [
            i
            for i, (have, want) in enumerate(zip(items, declared))
            if isinstance(want, TypeVarType)
            and want.fullname in free
            and want.id == free[want.fullname].id
            and _is_born_dim(have)
        ]
        if not named or any(
            i not in named and not _fits_declared(have, want) for i, (have, want) in enumerate(zip(items, declared))
        ):
            return tp
        new_args = list(proper.args)
        for i in named:
            want = declared[i]
            assert isinstance(want, TypeVarType)
            if all(
                _fits_first((path, ret.lineno, ret.col_offset, want.fullname), (p, -1 - i), items[i]) for ret, p in uses
            ):
                new_args[i] = want
        if all(new is old for new, old in zip(new_args, proper.args)):
            return tp
        return proper.copy_modified(args=new_args)
    except Exception:
        _swallowed(ctx, "_name_born_class")
        return tp


def _name_born_array(
    ctx: _Ctx,
    tp: Type,
    item: int | None,
    length: int,
) -> Type:
    """`_name_born_sizes` for one array: the hooked value, or its item `item` of `length` items."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return tp
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType) or not shape.items:
        return tp
    free = _free_return_names(ctx)
    free_formula = _free_formula_names(ctx)
    items = [get_proper_type(i) for i in shape.items]
    if not any(_is_born_dim(i) or ((free or free_formula) and _is_literal_dim(i)) for i in items):
        # Without a name of the return alone, only a size born here can
        # take a name: one the body declares (issue 330).
        return tp
    try:
        tree = getattr(ctx.api, "tree", None)
        path = getattr(tree, "path", None) if tree is not None else None
        line = getattr(ctx.context, "line", None)
        col = getattr(ctx.context, "column", None)
        if path is None or line is None or col is None:
            return tp
        sites = _return_sites_of(path, line)
        if sites is None:
            return tp
        returns, assigns = sites

        here = _at_site(line, col)

        def whole(node: ast.AST) -> bool:
            # A tuple display starts where its first item does.
            return here(node) and not isinstance(node, (ast.Tuple, ast.List))

        def match(node: ast.AST) -> bool:
            if item is None:
                return whole(node)
            return (
                isinstance(node, ast.Subscript)
                and whole(node.value)
                and _const_index(node.slice, length) == item
            )

        ret_stack = getattr(ctx.api, "return_types", None)
        want_ret = get_proper_type(ret_stack[-1]) if ret_stack else None
        # (declared shape, and the positions it is declared at: the
        # return, its tuple index, and the binding for a local)
        declared: list[Type] | None = None
        uses: list[tuple[ast.Return, int, tuple[int, ...], int | None]] = []
        for ret, _ in returns:
            if ret.value is not None:
                uses.extend(
                    (ret, -1 if p is None else p, (), tlen)
                    for p, tlen in _return_positions_with_len(ret.value, match)
                )
                if item is not None:
                    # `return pick(x)` or `return pick(x) + (dt,)`: the whole tuple is returned, so
                    # its item `item` is at that index of the return (issues 357, 590).
                    # A subscript of the call starts where the call does.
                    def _whole_call(n: ast.AST) -> bool:
                        return whole(n) and not (isinstance(n, ast.Subscript) and whole(n.value))

                    uses.extend(
                        (ret, item, (), tlen)
                        for tlen in _whole_return_lens(ret.value, _whole_call, length)
                    )
        stack = getattr(getattr(ctx.api, "expr_checker", None), "type_context", None)
        context = stack[-1] if stack else None
        shapes = _array_shapes(context, len(items))
        picked_ctx = _pick_declared_shape(ctx, shapes, items, free, free_formula, bool(uses))
        if uses:
            if picked_ctx is not None:
                declared = picked_ctx
            elif want_ret is not None:
                # `return np.nonzero(m)[0]` / union returns / union items:
                # read the declared shape from the return type.
                for ret, p, _, tlen in uses:
                    found = _shapes_at(want_ret, None if p < 0 else p, len(items), tuple_len=tlen)
                    picked = _pick_declared_shape(ctx, found, items, free, free_formula, True)
                    if picked is None or (declared is not None and declared != picked):
                        return tp
                    declared = picked
        else:
            bound: list[tuple[str, tuple]] = []
            whole_bound: list[tuple[str, tuple]] = []
            for assign, fstack in assigns:
                bound.extend((name, fstack) for name in _bound_names(assign, match, whole, item, length))
                if (
                    item is not None
                    and len(assign.targets) == 1
                    and isinstance(assign.targets[0], ast.Name)
                    and _value_matches(assign.value, whole)
                    and fstack
                ):
                    wname = assign.targets[0].id
                    if wname not in _annotated_names(fstack[-1]):
                        whole_bound.append((wname, fstack))
            # A plain local is checked under the type its first binding
            # gave it: that is no declaration, so only a local the
            # function annotates takes a name from its context.
            plain = [(name, fstack) for name, fstack in bound if fstack and name not in _annotated_names(fstack[-1])]
            if not plain and not whole_bound:
                if picked_ctx is not None:
                    declared = picked_ctx
                elif item is not None and bound:
                    # `Uhat, s, Vt = np.linalg.svd(B)` into annotated
                    # locals: mypy checks a tuple target with no context,
                    # so the declared type is read off the target.
                    found = _array_shapes(_target_declared(ctx, item), len(items))
                    declared = _pick_declared_shape(ctx, found, items, free, free_formula, False)
            elif want_ret is not None:
                site = (line, col, -1 if item is None else item)
                for name, fstack in plain:
                    for ret, rstack in returns:
                        if rstack != fstack or ret.value is None:
                            continue
                        for p, tlen in _return_positions_with_len(
                            ret.value, lambda n, _name=name: isinstance(n, ast.Name) and n.id == _name
                        ):
                            found = _shapes_at(want_ret, p, len(items), tuple_len=tlen)
                            picked = _pick_declared_shape(ctx, found, items, free, free_formula, True)
                            if picked is not None and (declared is None or declared == picked):
                                declared = picked
                                uses.append((ret, -1 if p is None else p, site, tlen))
                for name, fstack in whole_bound:
                    assert item is not None
                    for ret, rstack in returns:
                        if rstack != fstack or ret.value is None:
                            continue

                        def _sub_match(n: ast.AST, _name: str = name) -> bool:
                            return (
                                isinstance(n, ast.Subscript)
                                and isinstance(n.value, ast.Name)
                                and n.value.id == _name
                                and _const_index(n.slice, length) == item
                            )

                        for p, tlen in _return_positions_with_len(ret.value, _sub_match):
                            found = _shapes_at(want_ret, p, len(items), tuple_len=tlen)
                            picked = _pick_declared_shape(ctx, found, items, free, free_formula, True)
                            if picked is not None and (declared is None or declared == picked):
                                declared = picked
                                uses.append((ret, -1 if p is None else p, site, tlen))
                        for tlen in _whole_return_lens(
                            ret.value, lambda n, _name=name: isinstance(n, ast.Name) and n.id == _name, length
                        ):
                            found = _shapes_at(want_ret, item, len(items), tuple_len=tlen)
                            picked = _pick_declared_shape(ctx, found, items, free, free_formula, True)
                            if picked is not None and (declared is None or declared == picked):
                                declared = picked
                                uses.append((ret, item, site, tlen))
        if declared is None:
            return tp
        new_items: list[Type] = list(shape.items)
        named: list[int] = []
        for axis, (have, want) in enumerate(zip(items, declared)):
            # By id: a callee's variable of the same name (the formal an
            # argument is checked under) is not this function's name.
            if not isinstance(want, TypeVarType):
                continue
            if want.fullname.startswith(_EXPR_PREFIX):
                # `F64["K+1"]` takes an unknown plus one (issue 357).
                if uses and _formula_base(want, have, free_formula) is not None:
                    named.append(axis)
                continue
            if want.fullname in free:
                if want.id != free[want.fullname].id:
                    continue
            elif not _is_body_name(ctx, want):
                continue
            if _is_born_dim(have) or (uses and _is_literal_dim(have)):
                named.append(axis)
        if any(
            axis not in named and not _fits_declared(have, want)
            for axis, (have, want) in enumerate(zip(items, declared))
        ):
            # A value that does not fit keeps its sizes: the name printed
            # over a literal would hide the one that shows the mistake
            # (`(3, 5)` returned as `F64["k 3"]`, issue 357).
            return tp
        for axis in named:
            have, want = items[axis], declared[axis]
            assert isinstance(want, TypeVarType)
            name, size = want.fullname, have
            base = _formula_base(want, have, free_formula) if want.fullname.startswith(_EXPR_PREFIX) else None
            if base is not None:
                name, size = base
            if all(
                _fits_first((path, ret.lineno, ret.col_offset, name), (p, axis, *site), size)
                for ret, p, site, _ in uses
            ):
                new_items[axis] = want
                if isinstance(have, TypeVarType) and _is_unknown_fullname(have.fullname):
                    # The name is this unknown: one count is not two
                    # sizes when it meets itself under the name.
                    _OWN_NAME_OF.setdefault(want.id, set()).add(_one_mask(have.fullname))
        if all(new is old for new, old in zip(new_items, shape.items)):
            return tp
        return proper.copy_modified(args=[shape.copy_modified(items=new_items), proper.args[1]])
    except Exception:
        _swallowed(ctx, "_name_born_sizes")
        return tp


def _checked_against(ctx: _Ctx, rank: int) -> list[list[Type]]:
    """The array shapes mypy checks the hooked value against, else those declared for the local it is given to."""
    stack = getattr(getattr(ctx.api, "expr_checker", None), "type_context", None)
    # A size of a function that is called has the name of no size here.
    shapes = [
        shape for shape in _array_shapes(stack[-1] if stack else None, rank)
        if not any(isinstance(size, TypeVarType) and size.id.is_meta_var() for size in shape)
    ]
    if shapes:
        return shapes
    returned = getattr(ctx.api, "return_types", None)
    scope = _enclosing_func(ctx, ctx.context.line)[1]
    for tp in _types_wanted_of(scope, returned[-1] if returned else None, ctx.context):
        shapes.extend(shape for shape in _array_shapes(tp, rank) if shape not in shapes)
    return shapes


def _sizes_as_declared(ctx: _Ctx, tp: Type) -> Type:
    """`tp` with a size written as the declared one a test makes it equal to (issues 404, 596).

    After `if B.shape[1] != 1: raise`, with `B: F64[N, M]`, `M` is 1, so
    `return u.reshape(1, -1)` of shape (1, K) is the declared (M, K).
    Under `if n == m:` a returned (N, K) is the declared (M, K).
    Only against the one shape of its rank that is declared for the value:
    that of the `return` or the annotated assignment it is in (directly,
    or through one unannotated local), or of the item, the argument or
    the local it is checked against there.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return tp
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType):
        return tp
    items = [get_proper_type(item) for item in shape.items]
    sizes = [_dim_value(item) for item in items]
    if all(size is None for size in sizes) or not _tested():
        return tp
    try:
        tree = getattr(ctx.api, "tree", None)
        path = getattr(tree, "path", None)
        line = getattr(ctx.context, "line", None)
        col = getattr(ctx.context, "column", None)
        if not isinstance(path, str) or not isinstance(line, int) or not isinstance(col, int):
            return tp
        sites = _return_sites_of(path, line)
        if sites is None:
            return tp
        returns, assigns = sites
        if any(ret.value is not None and _ast_directly_returns(ret.value, line, col) for ret, _ in returns) or (
            _assigned_name_returned(returns, assigns, line, col) is not None
        ):
            wanted = _declared_return_shapes(ctx, len(items))
        else:
            wanted = []
        if not wanted:
            wanted = _checked_against(ctx, len(items))
        if len(wanted) != 1:
            return tp
        want = wanted[0]
        sought = [None if have is None or _dim_eq(have, w) else _dim_value(w) for have, w in zip(sizes, want)]
        facts = _site_facts() if any(size is not None for size in sought) else _NO_FACTS
        if facts == _NO_FACTS:
            return tp
        new_items: list[Type] = [
            w if size is not None and _equal_there(have, size, facts) else item
            for have, size, w, item in zip(sizes, sought, want, shape.items)
        ]
        if all(new is old for new, old in zip(new_items, shape.items)):
            return tp
        return proper.copy_modified(args=[shape.copy_modified(items=new_items), proper.args[1]])
    except Exception:
        _swallowed(ctx, "_sizes_as_declared")
        return tp


# Transient atom prefix for `int` count expressions checked inside a single
# builder call against its declared shape (issue #306). Never enters STATE.
_COUNT_PREFIX = "__numty_count__."

_SHAPE_BUILDERS = frozenset({"zeros", "ones", "empty", "full", "broadcast_to"})
_LIKE_BUILDERS = frozenset({"zeros_like", "ones_like", "empty_like", "full_like"})
_EYE_BUILDERS = frozenset({"eye", "tri"})
_RESHAPE_BUILDERS = frozenset({"reshape", "view"})
_TORCH_SIZE_BUILDERS = frozenset({"zeros", "ones", "empty", "full", "rand", "randn", "randint"})


def _formal_exprs(ctx: FunctionContext | MethodContext, name: str) -> list[Expression] | None:
    """Actual expressions bound to formal `name`, else None."""
    try:
        index = ctx.callee_arg_names.index(name)
    except ValueError:
        return None
    if index >= len(ctx.args) or not ctx.args[index]:
        return None
    return list(ctx.args[index])


def _unwrap_shape_exprs(
    ctx: FunctionContext | MethodContext, exprs: list[Expression], rank: int | None
) -> list[Expression] | None:
    """Per-axis expressions from a shape/size argument (tuple, list, single int, or varargs)."""
    if len(exprs) > 1:
        if (rank is not None and len(exprs) != rank) or any(isinstance(e, StarExpr) for e in exprs):
            return None
        return exprs
    if len(exprs) != 1:
        return None
    expr = exprs[0]
    if isinstance(expr, NameExpr):
        rvalue = _single_rvalue_of(ctx, expr)
        if isinstance(rvalue, (TupleExpr, ListExpr)):
            expr = rvalue
    if isinstance(expr, (TupleExpr, ListExpr)):
        if (rank is not None and len(expr.items) != rank) or any(isinstance(e, StarExpr) for e in expr.items):
            return None
        return list(expr.items) if expr.items else None
    if (rank is None or rank == 1) and not isinstance(expr, StarExpr):
        # For unknown rank, accept a single expression only if mypy types it as int (not a tuple variable).
        if rank is None:
            lookup = getattr(ctx.api, "lookup_type_or_none", None)
            tp = get_proper_type(lookup(expr)) if lookup is not None else None
            if not (isinstance(tp, Instance) and tp.type.fullname == INT_FULLNAME):
                return None
        return [expr]
    return None


def _is_none_expr(ctx: FunctionContext | MethodContext, expr: Expression) -> bool:
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    tp = get_proper_type(lookup(expr)) if lookup is not None else None
    return tp is not None and type(tp).__name__ == "NoneType"


def _builder_axis_exprs(
    ctx: FunctionContext | MethodContext, fullname: str, rank: int | None
) -> tuple[list[Expression], bool] | None:
    """`(axis_exprs, is_reshape)` for a known builder/reshape call, else None."""
    if not fullname or not fullname.startswith(("numpy.", "jax.", "torch.")):
        return None
    short = fullname.rsplit(".", 1)[-1]
    if short in _SHAPE_BUILDERS:
        exprs = _formal_exprs(ctx, "shape")
        if exprs is None and fullname.startswith("torch."):
            exprs = _formal_exprs(ctx, "size")
        if exprs is None and ctx.args and ctx.args[0]:
            exprs = list(ctx.args[0])
        if exprs is not None:
            unwrapped = _unwrap_shape_exprs(ctx, exprs, rank)
            if unwrapped is not None:
                return unwrapped, False
        return None
    if short in _LIKE_BUILDERS:
        exprs = _formal_exprs(ctx, "shape")
        if exprs is None or (len(exprs) == 1 and _is_none_expr(ctx, exprs[0])):
            return None
        unwrapped = _unwrap_shape_exprs(ctx, exprs, rank)
        return (unwrapped, False) if unwrapped is not None else None
    if short in _EYE_BUILDERS and (rank is None or rank == 2):
        n_exprs = _formal_exprs(ctx, "N") or _formal_exprs(ctx, "n")
        if not n_exprs or len(n_exprs) != 1:
            return None
        m_exprs = _formal_exprs(ctx, "M") or _formal_exprs(ctx, "m")
        if not m_exprs or (len(m_exprs) == 1 and _is_none_expr(ctx, m_exprs[0])):
            return [n_exprs[0], n_exprs[0]], False
        if len(m_exprs) == 1:
            return [n_exprs[0], m_exprs[0]], False
        return None
    if short in _RESHAPE_BUILDERS:
        exprs = _formal_exprs(ctx, "shape") or _formal_exprs(ctx, "newshape")
        if exprs is None and isinstance(ctx, MethodContext):
            exprs = [
                e
                for name, group in zip(ctx.callee_arg_names, ctx.args)
                if name is None or name in ("shape", "newshape")
                for e in group
            ]
            if not exprs and ctx.args and ctx.args[0]:
                exprs = list(ctx.args[0])
        if exprs is not None:
            unwrapped = _unwrap_shape_exprs(ctx, exprs, rank)
            if unwrapped is not None:
                return unwrapped, True
        return None
    if "random." in fullname or (fullname.startswith("torch.") and short in _TORCH_SIZE_BUILDERS):
        exprs = _formal_exprs(ctx, "size")
        if exprs is not None and not (len(exprs) == 1 and _is_none_expr(ctx, exprs[0])):
            unwrapped = _unwrap_shape_exprs(ctx, exprs, rank)
            if unwrapped is not None:
                return unwrapped, False
    return None


def _expr_path(expr: Expression) -> str | None:
    """Dotted path for a variable or attribute chain (`n`, `self._dim_x`), else None."""
    if isinstance(expr, NameExpr):
        return expr.name
    if isinstance(expr, MemberExpr):
        base = _expr_path(expr.expr)
        return f"{base}.{expr.name}" if base is not None else None
    return None


def _count_expr_form(
    ctx: FunctionContext | MethodContext,
    expr: Expression,
    display: dict[str, str],
    *,
    is_reshape: bool = False,
    is_cond: bool = False,
    depth: int = 0,
    seen: frozenset[str] = frozenset(),
) -> PolyForm | None:
    """Linear `PolyForm` of an `int` builder-axis expression over known sizes and count atoms."""
    if depth > 6 or isinstance(expr, AssignmentExpr):
        return None
    val = _fold_int(expr)
    if val is not None:
        if (is_reshape and val == -1) or (is_cond and val == 0):
            return None
        return _sf.const(val)
    if isinstance(expr, UnaryExpr):
        if expr.op == "+":
            return _count_expr_form(
                ctx, expr.expr, display, is_reshape=is_reshape, is_cond=is_cond, depth=depth + 1, seen=seen
            )
        if expr.op == "-":
            inner = _count_expr_form(
                ctx, expr.expr, display, is_reshape=is_reshape, is_cond=is_cond, depth=depth + 1, seen=seen
            )
            return None if inner is None else _sf.neg(inner)
        return None
    if isinstance(expr, OpExpr):
        if expr.op in ("+", "-"):
            left = _count_expr_form(ctx, expr.left, display, depth=depth + 1, seen=seen)
            right = _count_expr_form(ctx, expr.right, display, depth=depth + 1, seen=seen)
            if left is None or right is None:
                return None
            return _sf.add(left, right) if expr.op == "+" else _sf.sub(left, right)
        if expr.op == "*":
            for factor, other in ((expr.left, expr.right), (expr.right, expr.left)):
                k = _fold_int(factor)
                if k is not None:
                    inner = _count_expr_form(ctx, other, display, depth=depth + 1, seen=seen)
                    return None if inner is None else _sf.scale(inner, k)
            return None
        return None
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    tp = get_proper_type(lookup(expr)) if lookup is not None else None
    if isinstance(tp, TypeVarType) and not _is_unknown_fullname(tp.fullname):
        return _resolve_dim(tp)
    if tp is not None:
        lit = _literal_value(tp)
        if lit is not None:
            if (is_reshape and lit == -1) or (is_cond and lit == 0):
                return None
            return _sf.const(lit)
    if isinstance(expr, CallExpr):
        callee = expr.callee
        if isinstance(callee, NameExpr) and callee.fullname == "builtins.len" and len(expr.args) == 1:
            arg = expr.args[0]
            arg_tp = lookup(arg) if lookup is not None else None
            parts = _ndarray_parts(arg_tp) if arg_tp is not None else None
            if parts is not None and parts[0]:
                first = parts[0][0]
                if isinstance(first, int):
                    return _sf.const(first)
                if isinstance(first, TypeVarType) and not _is_unknown_fullname(first.fullname):
                    return _resolve_dim(first)
            path = _expr_path(arg)
            if path is not None:
                key = f"{_COUNT_PREFIX}len:{path}"
                display[key] = f"len({path})"
                return _sf.atom(key)
        return None
    if isinstance(expr, IndexExpr) and isinstance(expr.base, MemberExpr) and expr.base.name == "shape":
        idx = _fold_int(expr.index)
        path = _expr_path(expr.base.expr)
        if idx is not None and path is not None:
            if idx < 0 and lookup is not None:
                arr_tp = lookup(expr.base.expr)
                parts = _ndarray_parts(arr_tp) if arr_tp is not None else None
                if parts is not None and -len(parts[0]) <= idx < 0:
                    idx += len(parts[0])
            key = f"{_COUNT_PREFIX}shape:{path}[{idx}]"
            display[key] = f"{path}.shape[{idx}]"
            return _sf.atom(key)
        return None
    if not (isinstance(tp, Instance) and tp.type.fullname == INT_FULLNAME):
        return None
    if isinstance(expr, NameExpr):
        if expr.name not in seen:
            rvalue = _single_rvalue_of(ctx, expr)
            if rvalue is not None:
                inner = _count_expr_form(ctx, rvalue, display, depth=depth + 1, seen=seen | {expr.name})
                if inner is not None:
                    return inner
        key = f"{_COUNT_PREFIX}var:{expr.name}"
        display[key] = expr.name
        return _sf.atom(key)
    if isinstance(expr, MemberExpr):
        path = _expr_path(expr)
        if path is not None:
            key = f"{_COUNT_PREFIX}attr:{path}"
            display[key] = path
            return _sf.atom(key)
    return None


def _split_count_form(form: PolyForm) -> tuple[PolyForm, PolyForm]:
    """Split `form` into `(count_part, rest_part)` where `form == count_part + rest_part`."""
    count = _sf.ZERO
    rest = _sf.ZERO
    for mono, coeff in form.terms:
        has_count = any(isinstance(a, str) and a.startswith(_COUNT_PREFIX) for a in mono)
        term = PolyForm(((mono, coeff),))
        if has_count:
            count = _sf.add(count, term)
        else:
            rest = _sf.add(rest, term)
    return count, rest


def _proportional_factors(a: PolyForm, b: PolyForm) -> tuple[int, int] | None:
    """Nonzero `(ka, kb)` with `kb * a == ka * b`, else None."""
    if not a.terms or not b.terms or len(a.terms) != len(b.terms):
        return None
    m0, c0 = a.terms[0]
    m1, c1 = b.terms[0]
    if m0 != m1:
        return None
    g = math.gcd(abs(c0), abs(c1))
    ka, kb = c0 // g, c1 // g
    if _sf.scale(a, kb) == _sf.scale(b, ka):
        return ka, kb
    return None


def _no_int_solution(diff: PolyForm) -> bool:
    """Whether linear `diff == 0` has no integer solution (gcd of coefficients does not divide constant)."""
    coeffs = _linear_coeffs(diff)
    if not coeffs:
        return False
    g = math.gcd(*(abs(c) for c in coeffs.values()))
    return g > 1 and _sf.constant(diff) % g != 0


def _format_count_form(form: PolyForm, display: dict[str, str]) -> str:
    return _sf.format_form(form, lambda n: display.get(n) or _short_var(n))


def _builder_shape_problem(
    have_items: list[Type],
    axis_forms: list[PolyForm | None],
    want: list[Type],
    display: dict[str, str],
    names_on: bool,
    facts: Facts,
) -> tuple[ErrorCode, str] | None:
    """Check a builder's `int`-expression axes against one declared shape (issue #306).

    Returns `(NUMTY_SHAPE, message)` for a provable algebraic contradiction
    (e.g. `(2 * n, n)` for `("2*N+1", N)` or `2 * n` for `"2*N+1"`),
    `(NUMTY_NAMES, message)` when `names_on` and two axes assign distinct
    counts to the same declared name or one count to two different names,
    else None.
    """
    constrained: list[tuple[int, PolyForm, PolyForm, PolyForm, PolyForm]] = []
    for i, (a_form, w) in enumerate(zip(axis_forms, want)):
        if a_form is None or not isinstance(w, TypeVarType):
            continue
        w_form = _resolve_dim(w)
        if w_form is None or _form_has_unknown(w_form):
            continue
        count, rest = _split_count_form(a_form)
        if count == _sf.ZERO:
            continue
        rhs = _sf.sub(w_form, rest)
        constrained.append((i, a_form, count, rhs, w_form))
    if not constrained:
        return None

    actual_parts = [
        _format_count_form(f, display) if f is not None else _dim_str(h)
        for f, h in zip(axis_forms, have_items)
    ]
    want_parts = [_dim_str(w) for w in want]
    actual_str = f"({actual_parts[0]},)" if len(actual_parts) == 1 else f"({', '.join(actual_parts)})"
    want_str = f"({want_parts[0]},)" if len(want_parts) == 1 else f"({', '.join(want_parts)})"

    # 1a. Pairwise elimination of proportional count parts: provable contradiction.
    for pos_a, (i, _ai, count_i, rhs_i, _wi) in enumerate(constrained):
        for j, _aj, count_j, rhs_j, _wj in constrained[pos_a + 1:]:
            factors = _proportional_factors(count_i, count_j)
            if factors is None:
                continue
            ki, kj = factors
            lhs = _sf.scale(rhs_i, kj)
            rhs = _sf.scale(rhs_j, ki)
            if _forms_provably_ne(lhs, rhs, nonzero=False):
                return (
                    NUMTY_SHAPE,
                    f"shape {actual_str} cannot match declared {want_str}: "
                    f"axes {i} and {j} require {_expr_str(lhs)} == {_expr_str(rhs)}",
                )
            if _no_int_solution(_sf.sub(lhs, rhs)):
                return (
                    NUMTY_SHAPE,
                    f"shape {actual_str} cannot match declared {want_str}: "
                    f"axes {i} and {j} have no integer solution for {_expr_str(lhs)} == {_expr_str(rhs)}",
                )

    # 1b. Single-axis integer divisibility (e.g. `2 * n` for `"2*N+1"`).
    for i, a_form, _count, _rhs, w_form in constrained:
        if _no_int_solution(_sf.sub(a_form, w_form)):
            return (
                NUMTY_SHAPE,
                f"shape {actual_str} cannot match declared {want_str}: "
                f"axis {i} has no integer solution for {_format_count_form(a_form, display)} == {_expr_str(w_form)}",
            )

    if not names_on:
        return None

    # 2a. Two axes giving different counts for the same declared name/formula.
    for pos_a, (i, ai, _ci, _ri, wi) in enumerate(constrained):
        si = _scaled_name(wi)
        for j, aj, _cj, _rj, wj in constrained[pos_a + 1:]:
            if wi == wj and ai != aj:
                return (
                    NUMTY_NAMES,
                    f"shape {actual_str} for declared {want_str}: "
                    f"axes {i} and {j} give different sizes for {_expr_str(wi)} "
                    f"({_format_count_form(ai, display)} vs {_format_count_form(aj, display)})",
                )
            sj = _scaled_name(wj)
            if si is not None and sj is not None and si[0] == sj[0]:
                name, c_i = si
                _, c_j = sj
                ei = _sf.scale(_sf.sub(ai, _sf.const(_sf.constant(wi))), c_j)
                ej = _sf.scale(_sf.sub(aj, _sf.const(_sf.constant(wj))), c_i)
                if ei != ej:
                    return (
                        NUMTY_NAMES,
                        f"shape {actual_str} for declared {want_str}: "
                        f"axes {i} and {j} give different sizes for {_short_var(name)} "
                        f"({_format_count_form(ai, display)} vs {_format_count_form(aj, display)})",
                    )

    # 2b. Two axes equating different declared names through one count.
    for pos_a, (i, _ai, count_i, rhs_i, _wi) in enumerate(constrained):
        for j, _aj, count_j, rhs_j, _wj in constrained[pos_a + 1:]:
            factors = _proportional_factors(count_i, count_j)
            if factors is None:
                continue
            ki, kj = factors
            lhs = _sf.scale(rhs_i, kj)
            rhs = _sf.scale(rhs_j, ki)
            if lhs != rhs and not _forms_equal_there(lhs, rhs, facts):
                return (
                    NUMTY_NAMES,
                    f"shape {actual_str} for declared {want_str}: "
                    f"axes {i} and {j} equate different names ({_expr_str(lhs)} vs {_expr_str(rhs)})",
                )

    return None


def _target_shapes_for_builder(
    ctx: FunctionContext | MethodContext, path: str, line: int, col: int, rank: int
) -> list[list[Type]]:
    """Declared array shapes of `rank` that the builder at `(line, col)` flows into."""
    sites = _return_sites_of(path, line)
    if sites is None:
        return []
    returns, assigns = sites
    ret_stack = getattr(ctx.api, "return_types", None)
    want_ret = get_proper_type(ret_stack[-1]) if ret_stack else None
    here = _at_site(line, col)
    out: list[list[Type]] = []
    if want_ret is not None:
        for ret, _ in returns:
            if ret.value is None:
                continue
            for p in _return_positions(ret.value, lambda n: here(n) and not isinstance(n, (ast.Tuple, ast.List))):
                for shape in _shapes_at(want_ret, p, rank):
                    if shape not in out:
                        out.append(shape)
        if not out:
            name = _assigned_name_returned(returns, assigns, line, col)
            if name is not None:
                # Match only returns in the same function as the assignment.
                fstack = next(
                    (
                        fs
                        for a, fs in assigns
                        if (a.value.lineno, a.value.col_offset) == (line, col)
                    ),
                    None,
                )
                for ret, rstack in returns:
                    if rstack != fstack or ret.value is None:
                        continue
                    for p in _return_positions(ret.value, lambda n: isinstance(n, ast.Name) and n.id == name):
                        for shape in _shapes_at(want_ret, p, rank):
                            if shape not in out:
                                out.append(shape)
    if not out and _is_annotated_value(path, line, col):
        stack = getattr(getattr(ctx.api, "expr_checker", None), "type_context", None)
        out = _array_shapes(stack[-1] if stack else None, rank)
    return out


def _is_any_shape(shape: Type) -> bool:
    """Whether `shape` is `Any` or `tuple[Any, ...]` (the catch-all overload of all-`int` builders)."""
    if isinstance(shape, AnyType):
        return True
    return (
        isinstance(shape, Instance)
        and shape.type.fullname == "builtins.tuple"
        and len(shape.args) == 1
        and isinstance(get_proper_type(shape.args[0]), AnyType)
    )


def _check_builder_consistency(
    ctx: _Ctx,
    tp: Type,
    fullname: str,
) -> None:
    """Report provably inconsistent or mismatched `int` counts in a builder against its declared shape (issue #306)."""
    if not fullname or not isinstance(ctx, (FunctionContext, MethodContext)):
        return
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return
    shape = get_proper_type(proper.args[0])
    known_rank: int | None = None
    have_items: list[Type] | None = None
    if isinstance(shape, TupleType) and shape.items:
        have_items = [get_proper_type(item) for item in shape.items]
        if not any(_is_dynamic_return_dim(item) or isinstance(item, AnyType) for item in have_items):
            return
        known_rank = len(have_items)
    elif not _is_any_shape(shape):
        return
    if _trial_failed(ctx):
        return
    try:
        extracted = _builder_axis_exprs(ctx, fullname, known_rank)
        if extracted is None:
            return
        axis_exprs, is_reshape = extracted
        rank = len(axis_exprs)
        if have_items is None:
            int_tp = ctx.api.named_generic_type(INT_FULLNAME, [])
            have_items = [int_tp] * rank
        tree = getattr(ctx.api, "tree", None)
        path = getattr(tree, "path", None) if tree is not None else None
        line = getattr(ctx.context, "line", None)
        col = getattr(ctx.context, "column", None)
        if not isinstance(path, str) or not isinstance(line, int) or not isinstance(col, int):
            return
        targets = _target_shapes_for_builder(ctx, path, line, col, rank)
        if not targets:
            return
        is_cond = _is_conditional_branch(ctx, ctx.context)
        display: dict[str, str] = {}
        axis_forms = [
            _count_expr_form(ctx, expr, display, is_reshape=is_reshape, is_cond=is_cond)
            for expr in axis_exprs
        ]
        if not any(f is not None for f in axis_forms):
            return
        names_on = _names_enabled(ctx)
        facts = _site_facts()
        problems = [
            _builder_shape_problem(have_items, axis_forms, want, display, names_on, facts)
            for want in targets
        ]
        if any(p is None for p in problems):
            return
        # Report only when every declared target member disagrees.
        first = problems[0]
        assert first is not None
        code, message = first
        if code is NUMTY_SHAPE and any(p is not None and p[0] is NUMTY_NAMES for p in problems):
            names_msg = next(p for p in problems if p is not None and p[0] is NUMTY_NAMES)
            code, message = names_msg
        with _past_overload_trial(ctx):
            ctx.api.fail(message, ctx.context, code=code)
    except Exception:
        _swallowed(ctx, "_check_builder_consistency")


def _return_any_for_dynamic(
    ctx: _Ctx,
    tp: Type,
    fullname: str = "",
) -> Type:
    """`tp` with returned dynamic dims written as Any (issues #269/#271).

    A plain-`int` dim in a directly returned array value (or in an
    unannotated local that value is returned through) cannot be proven
    for or against a declared named size, so it is `Any`, which fits
    any declared size. Runs on the hook result (or the kept stub
    default) in `_guard_mixed`, so every producer shares it; mypy
    still reports the check itself as [return-value] when a literal,
    an unknown, or a named dim disagrees. Literals, unknowns, named
    and formula TypeVars, unpacks and dtypes are untouched.
    """
    _check_builder_consistency(ctx, tp, fullname)
    tp = _name_born_sizes(ctx, tp)
    tp = _sizes_as_declared(ctx, tp)
    proper = get_proper_type(tp)
    if isinstance(proper, UnionType):
        members = [_return_any_for_dynamic(ctx, item) for item in proper.items]
        if all(new is old for new, old in zip(members, proper.items)):
            return tp
        try:
            return UnionType.make_union(members)
        except Exception:
            _swallowed(ctx, "_return_any_for_dynamic")
            return tp
    if not isinstance(proper, Instance) or not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return tp
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType):
        return tp
    if not any(_is_dynamic_return_dim(get_proper_type(item)) for item in shape.items):
        return tp
    try:
        tree = getattr(ctx.api, "tree", None)
        target = ctx.context
        path = getattr(tree, "path", None) if tree is not None else None
        line = getattr(target, "line", None)
        col = getattr(target, "column", None)
        if path is None or line is None or col is None:
            return tp
        sites = _return_sites_of(path, line)
        if sites is None:
            return tp
        returns, assigns = sites
        directly = any(ret.value is not None and _ast_directly_returns(ret.value, line, col) for ret, _ in returns)
        # An annotated local (`out: F64[S, C] = np.full((len(steps), k), 0.0)`):
        # the annotation is the author's word for the `int` size, as a
        # declared return is. Only an axis declared with a name takes it.
        local: list[list[Type]] | None = None
        if not directly and _assigned_name_returned(returns, assigns, line, col) is None:
            if not _is_annotated_value(path, line, col):
                return tp
            stack = getattr(getattr(ctx.api, "expr_checker", None), "type_context", None)
            local = _array_shapes(stack[-1] if stack else None, len(shape.items))
            if len(local) != 1:
                return tp
    except Exception:
        _swallowed(ctx, "_return_any_for_dynamic")
        return tp
    keep = _misplaced_name_axes(ctx, list(shape.items), local)
    if local is not None:
        keep |= {i for i, want in enumerate(local[0]) if not isinstance(want, TypeVarType)}
    new_items: list[Type] = [
        AnyType(TypeOfAny.explicit) if i not in keep and _is_dynamic_return_dim(get_proper_type(item)) else item
        for i, item in enumerate(shape.items)
    ]
    if all(new is old for new, old in zip(new_items, shape.items)):
        return tp
    try:
        new_shape = shape.copy_modified(items=new_items)
    except Exception:
        _swallowed(ctx, "_return_any_for_dynamic")
        return tp
    try:
        return proper.copy_modified(args=[new_shape, proper.args[1]])
    except Exception:
        _swallowed(ctx, "_return_any_for_dynamic")
        return tp


def _return_sig_for_dynamic(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> CallableType:
    """`sig` for a call that is returned, with the result's plain `int` sizes as Any.

    `return np.zeros(n)` fits a declared `F64[N]` through the rewrite of
    the hook's result. `return helper(n)`, with `helper` a function of
    the project that returns `F64[int]`, has no hook for its result, so
    it was still an error: the same value passed or failed by where it
    was built. The call's signature is where its result type can be
    reached, so the rewrite is done on the return type there, at the
    same sites (a direct `return`, or one unannotated local that is
    returned).
    """
    try:
        ret = _return_any_for_dynamic(ctx, sig.ret_type)
        if ret is sig.ret_type:
            return sig
        return sig.copy_modified(ret_type=ret)
    except Exception:
        _swallowed(ctx, "_return_sig_for_dynamic")
        return sig
