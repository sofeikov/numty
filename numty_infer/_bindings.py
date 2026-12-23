"""Which names a statement gives a new value, and which values they get.

The lowering keeps a table of what each name holds. A name that gets a value
the lowering cannot follow must leave that table, or it keeps the shape of an
older value: after ``a, *rest = f(a)`` nothing is known about ``a``.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence
from typing import TypeVar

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


def made_from(stmt: ast.AST, names: set[str]) -> set[str]:
    """The names that ``stmt`` can bind to a value made from one of ``names``."""
    pairs: list[tuple[set[str], set[str]]] = []
    for sub in in_scope(stmt):
        if isinstance(sub, ast.Assign):
            targets, value = list(sub.targets), sub.value
        elif isinstance(sub, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and sub.value is not None:
            targets, value = [sub.target], sub.value
        elif isinstance(sub, (ast.For, ast.AsyncFor)):
            targets, value = [sub.target], sub.iter
        elif isinstance(sub, ast.withitem) and sub.optional_vars is not None:
            targets, value = [sub.optional_vars], sub.context_expr
        else:
            continue
        read = {name.id for name in ast.walk(value) if isinstance(name, ast.Name)}
        pairs.append(({name for target in targets for name in bound_names(target)}, read))
    found: set[str] = set()
    while more := {name for bound, read in pairs if read & (names | found) for name in bound} - found:
        found |= more
    return found


def returns_inside(node: ast.AST) -> bool:
    """Whether a function can return from inside ``node``."""
    return any(isinstance(sub, ast.Return) for sub in in_scope(node))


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
