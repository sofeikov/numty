"""Which names a statement gives a new value, and which values they get.

The lowering keeps a table of what each name holds. A name that gets a value
the lowering cannot follow must leave that table, or it keeps the shape of an
older value: after ``a, *rest = f(a)`` nothing is known about ``a``.
"""
from __future__ import annotations

import ast
from collections.abc import Generator, Iterable, Iterator, Sequence
from typing import TypeGuard, TypeVar

_T = TypeVar("_T")

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
# Methods that give the array they are called on another shape.
_RESHAPE_IN_PLACE = frozenset({"resize", "resize_", "squeeze_", "unsqueeze_", "t_", "transpose_", "swapaxes_"})


def in_scope(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and all below it that runs in the same scope: no body of a function, class or lambda."""
    yield node
    if not isinstance(node, _SCOPES):
        for child in ast.iter_child_nodes(node):
            yield from in_scope(child)


def bound_names(node: ast.AST) -> set[str]:
    """Every name that running ``node`` can bind, delete or give another shape in the scope it is in."""
    return {name for name, _ in bindings(node)}


def bindings(node: ast.AST) -> Iterator[tuple[str, ast.AST]]:
    """Each name ``node`` can bind, with the part of the code that binds it."""
    local = {
        id(sub)
        for comp in in_scope(node) if isinstance(comp, _COMPREHENSIONS)
        for generator in comp.generators
        for sub in ast.walk(generator.target)
    }
    for sub in in_scope(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            if id(sub) not in local:
                yield sub.id, sub
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield sub.name, sub
            for name in nonlocal_names(sub):
                yield name, sub
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for alias in sub.names:
                yield alias.asname or alias.name.split(".")[0], sub
        elif isinstance(sub, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and sub.name is not None:
            yield sub.name, sub
        elif isinstance(sub, ast.MatchMapping) and sub.rest is not None:
            yield sub.rest, sub
        elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
            # `x.shape = (3, -1)` and `x.resize(3, 4)`.
            if (sub.attr == "shape" and isinstance(sub.ctx, ast.Store)) or sub.attr in _RESHAPE_IN_PLACE:
                yield sub.value.id, sub


def walrus_names(node: ast.AST) -> set[str]:
    """The names that ``:=`` binds inside ``node``."""
    return {
        sub.target.id for sub in in_scope(node) if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name)
    }


def nonlocal_names(node: ast.AST) -> set[str]:
    """The names that functions defined inside ``node`` can give another value when they are called."""
    return {name for sub in ast.walk(node) if isinstance(sub, ast.Nonlocal) for name in sub.names}


def returns_inside(node: ast.AST) -> bool:
    """Whether a function can return from inside ``node``."""
    return any(isinstance(sub, ast.Return) for sub in in_scope(node))


def is_generator(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether a call of ``fn`` gives a generator. Its body runs later, and ``return x`` gives nothing to the caller."""
    return any(isinstance(sub, (ast.Yield, ast.YieldFrom)) for stmt in fn.body for sub in in_scope(stmt))


def returns_to_caller(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether a call of ``fn`` gives what its ``return`` says: not a generator, and not a coroutine."""
    return isinstance(fn, ast.FunctionDef) and not is_generator(fn)


def hides_arguments(call: ast.Call) -> bool:
    """Whether ``call`` can pass arguments that its text does not show: ``np.sum(x, **options)``."""
    return any(kw.arg is None for kw in call.keywords) or any(isinstance(arg, ast.Starred) for arg in call.args)


def suppresses(manager: ast.expr) -> bool:
    """Whether the context manager keeps an exception from the caller: ``contextlib.suppress``."""
    called = manager.func if isinstance(manager, ast.Call) else manager
    return ast.unparse(called).rsplit(".", 1)[-1] in ("suppress", "raises", "assertRaises")


def refuses(stmt: ast.AST) -> TypeGuard[ast.If]:
    """Whether ``stmt`` is a check that only raises: ``if x.ndim != 3: raise ValueError(...)``."""
    return (
        isinstance(stmt, ast.If) and not stmt.orelse and isinstance(stmt.body[-1], ast.Raise)
        and not returns_inside(stmt)
    )


def run_by_all(body: Sequence[ast.stmt]) -> Iterator[tuple[ast.AST, str | None]]:
    """The statements and expressions in ``body`` that run in each call that raises nothing.

    A branch, a loop and what follows a statement that can return do not run
    in each call. After ``if x is None: return`` the rest runs in each call
    that gives an ``x``. It comes with the name ``x``, all the rest with None.
    """
    yield from _run_by_all(body, None)


def _run_by_all(
    body: Sequence[ast.stmt], given: str | None
) -> Generator[tuple[ast.AST, str | None], None, tuple[bool, str | None]]:
    """``run_by_all``, which returns whether the code after ``body`` runs too, and the name it runs for."""
    for stmt in body:
        yield stmt, given
        for part in _own_parts(stmt):
            for node in _evaluated(part):
                yield node, given
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return False, given
        whole: list[ast.stmt] | None = None
        if isinstance(stmt, (ast.With, ast.AsyncWith)) and not any(suppresses(i.context_expr) for i in stmt.items):
            whole = stmt.body
        elif isinstance(stmt, (ast.Try, ast.TryStar)) and not stmt.handlers:
            whole = [*stmt.body, *stmt.finalbody]
        if whole is not None:
            goes_on, given = yield from _run_by_all(whole, given)
            if not goes_on:
                return False, given
        elif child_blocks(stmt) and not isinstance(stmt, _SCOPES) and returns_inside(stmt):
            name = _none_test(stmt)
            if name is None or given not in (None, name):
                return False, given
            given = name
    return True, given


def _none_test(stmt: ast.stmt) -> str | None:
    """The name ``x`` in ``if x is None: ...``."""
    if not (isinstance(stmt, ast.If) and not stmt.orelse and isinstance(stmt.test, ast.Compare)):
        return None
    test = stmt.test
    if isinstance(test.left, ast.Name) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Is):
        other = test.comparators[0]
        return test.left.id if isinstance(other, ast.Constant) and other.value is None else None
    return None


def _own_parts(stmt: ast.stmt) -> list[ast.AST]:
    """The expressions that ``stmt`` always evaluates itself, not those in its blocks."""
    if isinstance(stmt, (ast.If, ast.While, ast.Assert)):
        return [stmt.test]
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return [stmt.iter]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [item.context_expr for item in stmt.items]
    if isinstance(stmt, ast.Match):
        return [stmt.subject]
    return [] if child_blocks(stmt) else list(ast.iter_child_nodes(stmt))


def _evaluated(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and each expression in it that runs whenever it runs: not both sides of ``a if c else b``."""
    yield node
    for part in evaluated_parts(node):
        yield from _evaluated(part)


def evaluated_parts(node: ast.AST) -> list[ast.AST]:
    """The expressions directly in ``node`` that run whenever it runs."""
    if isinstance(node, ast.IfExp):
        return [node.test]
    if isinstance(node, ast.BoolOp):
        return list(node.values[:1])
    if isinstance(node, ast.Compare):
        return [node.left, node.comparators[0]]
    if isinstance(node, _COMPREHENSIONS):
        return [node.generators[0].iter]
    return [] if isinstance(node, ast.Lambda) else list(ast.iter_child_nodes(node))


def literal_items(value: ast.AST) -> list[ast.expr] | None:
    """The items of a tuple or list written out, or None when their number is not known."""
    if isinstance(value, (ast.Tuple, ast.List)) and not any(isinstance(item, ast.Starred) for item in value.elts):
        return list(value.elts)
    return None


def unpack(target: ast.expr, items: Sequence[_T] | None) -> list[tuple[ast.expr, _T | None]]:
    """What each part of the target ``a, *b, c`` gets from ``items``.

    A part gets None when its value is not known. ``*b`` gets a list, so it
    never has one of the items.
    """
    if not isinstance(target, (ast.Tuple, ast.List)):
        return [(target, None)]
    parts = target.elts
    star = next((i for i, part in enumerate(parts) if isinstance(part, ast.Starred)), None)
    fits = items is not None and (len(items) == len(parts) if star is None else len(items) >= len(parts) - 1)
    if items is None or not fits:
        return [(part, None) for part in parts]
    if star is None:
        return list(zip(parts, items))
    after = len(parts) - star - 1
    return [
        *zip(parts[:star], items),
        (parts[star], None),
        *zip(parts[star + 1 :], items[len(items) - after :]),
    ]


def assigned(target: ast.expr, value: ast.expr) -> list[tuple[str, ast.expr | None]]:
    """Each name in ``target`` with the expression it gets from ``value``, None when that is not known."""
    if isinstance(target, ast.Name):
        return [(target.id, value)]
    items = literal_items(value)
    if not isinstance(target, (ast.Tuple, ast.List)) or items is None:
        return [(name, None) for name in sorted(bound_names(target))]
    found: list[tuple[str, ast.expr | None]] = []
    for part, item in unpack(target, items):
        if item is None:
            found += [(name, None) for name in sorted(bound_names(part))]
        else:
            found += assigned(part, item)
    return found


def child_blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """The blocks of statements directly in ``stmt``: the branches of an ``if``, the body of a loop."""
    blocks = [
        block for name in ("body", "orelse", "finalbody")
        if isinstance(block := getattr(stmt, name, None), list) and block
    ]
    for part in (*getattr(stmt, "handlers", ()), *getattr(stmt, "cases", ())):
        blocks.append(part.body)
    return blocks


def value_bindings(node: ast.AST) -> list[tuple[str, ast.expr | None]]:
    """Each name that running ``node`` can bind, with the value it gets, None when no expression gives it.

    Imports are left out: they bind modules and functions.
    """
    found: list[tuple[str, ast.expr | None]] = []
    seen: set[int] = set()
    for sub in in_scope(node):
        if isinstance(sub, ast.Assign):
            pairs = [(target, sub.value) for target in sub.targets]
        elif isinstance(sub, (ast.AnnAssign, ast.NamedExpr)) and sub.value is not None:
            pairs = [(sub.target, sub.value)]
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
            name = ast.copy_location(ast.Name(id=sub.target.id, ctx=ast.Load()), sub)
            pairs = [(sub.target, ast.copy_location(ast.BinOp(left=name, op=sub.op, right=sub.value), sub))]
        elif isinstance(sub, (ast.For, ast.AsyncFor)) and _is_range(sub.iter):
            pairs = [(sub.target, ast.Constant(value=0))]
        elif isinstance(sub, ast.AnnAssign):
            seen |= {id(part) for part in ast.walk(sub.target)}
            continue
        else:
            continue
        for target, value in pairs:
            found += assigned(target, value)
            seen |= {id(part) for part in ast.walk(target)}
    found += [
        (name, None) for name, part in bindings(node)
        if id(part) not in seen and not isinstance(part, (ast.Import, ast.ImportFrom))
    ]
    return found


def _is_range(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range"


def comprehension_names(nodes: Iterable[ast.AST]) -> dict[int, frozenset[str]]:
    """The names that comprehensions bind around each call in ``nodes``, by the id of the call."""
    found: dict[int, frozenset[str]] = {}
    for comp in nodes:
        if isinstance(comp, _COMPREHENSIONS):
            names = {
                sub.id for generator in comp.generators for sub in ast.walk(generator.target)
                if isinstance(sub, ast.Name)
            }
            for sub in ast.walk(comp):
                if isinstance(sub, ast.Call):
                    found[id(sub)] = found.get(id(sub), frozenset()) | names
    return found


def default_values(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[str, ast.expr]]:
    """The parameters of ``fn`` that have a default, with it."""
    positional = [*fn.args.posonlyargs, *fn.args.args]
    pairs = list(zip(positional[len(positional) - len(fn.args.defaults) :], fn.args.defaults))
    pairs += [(arg, value) for arg, value in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if value is not None]
    return [(arg.arg, value) for arg, value in pairs]


# Decorators after which a call gives the shape that the body gives.
_SAME_CALL = frozenset({
    "jit", "njit", "filter_jit", "compile", "script", "checkpoint", "remat", "cache", "lru_cache", "wraps",
    "no_grad", "inference_mode", "enable_grad", "staticmethod", "classmethod", "override", "final", "no_type_check",
    "typechecked", "beartype", "jaxtyped", "reveal_guard", "custom_jvp", "custom_vjp", "errstate", "deprecated",
})


def keeps_calls(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether a call of ``fn`` runs its body on the arguments as they are: ``@jax.vmap`` does not."""
    return all(_keeps_calls(decorator) for decorator in fn.decorator_list)


def _keeps_calls(decorator: ast.expr) -> bool:
    if isinstance(decorator, ast.Call):
        name = _last_name(decorator.func)
        if name == "partial":
            return bool(decorator.args) and _keeps_calls(decorator.args[0])
        return name in _SAME_CALL
    return _last_name(decorator) in _SAME_CALL


# These call the function for each row, or with other arguments than the caller gives.
_MAPS = frozenset({
    "vmap", "pmap", "filter_vmap", "filter_pmap", "xmap", "smap", "shard_map", "vectorize", "guvectorize",
})


def mapped_by(fn: ast.FunctionDef | ast.AsyncFunctionDef, body: Sequence[ast.stmt]) -> str | None:
    """The decorator after which the callers of ``fn`` give other shapes than its body gets: ``jax.vmap``.

    ``body`` is the module or the class that ``fn`` is in. It can also say ``f = jax.vmap(f)``.
    A decorator from elsewhere that is not known is taken to pass its arguments on.
    """
    helpers = {stmt.name: stmt for stmt in body if isinstance(stmt, ast.FunctionDef) and stmt is not fn}
    later = [
        made_by for stmt in body
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call) and fn.name in bound_names(stmt)
        for made_by in _calls_around(stmt.value, fn.name)
    ]
    for decorator in (*fn.decorator_list, *later):
        made_by = decorator.func if isinstance(decorator, ast.Call) else decorator
        if _last_name(made_by) == "partial" and isinstance(decorator, ast.Call) and decorator.args:
            made_by = decorator.args[0]
        name = _last_name(made_by)
        helper = helpers.get(made_by.id) if isinstance(made_by, ast.Name) else None
        if name is not None and (not _passes_on(helper) if helper is not None else name in _MAPS):
            return ast.unparse(made_by)
    return None


def _calls_around(call: ast.Call, name: str) -> list[ast.expr]:
    """What ``call`` gives ``name`` to, outside in: ``jax.jit`` and ``jax.vmap`` of ``jax.jit(jax.vmap(f))``."""
    for arg in call.args:
        if isinstance(arg, ast.Name) and arg.id == name:
            return [call.func]
        if isinstance(arg, ast.Call) and (inside := _calls_around(arg, name)):
            return [call.func, *inside]
    return []


def _passes_on(helper: ast.FunctionDef) -> bool:
    """Whether the decorator ``helper`` returns what it gets, or calls it with the arguments as they are."""
    inner = [
        sub for sub in ast.walk(helper) if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
    ]
    given = {arg.arg for sub in inner for arg in (*sub.args.posonlyargs, *sub.args.args)}

    def is_given(node: ast.expr | None) -> bool:
        """``fn``, or ``jax.jit(fn)`` or ``partial(fn)``, which take the same arguments."""
        if isinstance(node, ast.Call) and len(node.args) == 1 and (
            _last_name(node.func) in _SAME_CALL or (_last_name(node.func) == "partial" and not node.keywords)
        ):
            node = node.args[0]
        return isinstance(node, ast.Name) and node.id in given

    given |= {
        name for sub in ast.walk(helper) if isinstance(sub, ast.Assign) and is_given(sub.value)
        for name in bound_names(sub)
    }
    if any(isinstance(sub, ast.Return) and is_given(sub.value) for sub in ast.walk(helper)):
        return True
    for fn in inner:
        params = [arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)]
        if fn.args.vararg is not None:
            params.append(f"*{fn.args.vararg.arg}")
        body = [fn.body] if isinstance(fn, ast.Lambda) else fn.body
        changed = {name for stmt in body for name in bound_names(stmt)}
        if not params or changed & {name.lstrip("*") for name in params}:
            continue
        for sub in ast.walk(fn):
            if not (isinstance(sub, ast.Call) and is_given(sub.func)):
                continue
            named = [kw.arg for kw in sub.keywords if isinstance(kw.value, ast.Name) and kw.value.id == kw.arg]
            if [*(ast.unparse(arg) for arg in sub.args), *(name for name in named if name in params)] == params:
                return True
    return False


def _last_name(node: ast.expr) -> str | None:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None


def module_functions(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """The functions that a call of a module-level name runs, one for each name.

    The last definition counts. A name that something else rebinds is left out,
    except ``f = jax.jit(f)``.
    """
    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[stmt.name] = stmt
            continue
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call) and _keeps_calls(stmt.value):
            if len(stmt.value.args) == 1 and isinstance(stmt.value.args[0], ast.Name):
                same = {stmt.value.args[0].id}
                for name in bound_names(stmt) - same:
                    found.pop(name, None)
                continue
        for name in bound_names(stmt):
            found.pop(name, None)
    return {name: fn for name, fn in found.items() if keeps_calls(fn)}
