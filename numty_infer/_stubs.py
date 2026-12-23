"""Generate ``.pyi`` stub files for inferred shape signatures (``--stubs``).

Emits minimal, valid PEP 484 stub files containing only the inferred
functions/methods and their required ``numty`` / ``TypeVar`` imports, so
callers can adopt static shape checking with zero edits to ``.py`` files.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator

from ._emit import qualified_libraries
from ._ir import LIBRARY_IMPORT_MODULE, PRELUDE_DIMS, InferredFunction


def _format_arg(
    arg: ast.arg,
    *,
    inferred: InferredFunction,
    heads: str,
    has_default: bool,
) -> str:
    spec = inferred.params.get(arg.arg)
    if spec is not None:
        ann = heads + spec.format()
    elif arg.annotation is not None:
        ann = ast.unparse(arg.annotation)
    else:
        ann = None
    out = f"{arg.arg}: {ann}" if ann is not None else arg.arg
    if has_default:
        out += " = ..."
    return out


def _format_def_stub(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    inferred: InferredFunction,
    *,
    heads: str = "",
    indent: str = "",
) -> str:
    args = fn.args
    pos_all = list(args.posonlyargs) + list(args.args)
    n_pos_defaults = len(args.defaults)
    first_default_idx = len(pos_all) - n_pos_defaults

    parts: list[str] = []
    for i, a in enumerate(args.posonlyargs):
        parts.append(_format_arg(a, inferred=inferred, heads=heads, has_default=i >= first_default_idx))
    if args.posonlyargs:
        parts.append("/")
    offset = len(args.posonlyargs)
    for j, a in enumerate(args.args):
        parts.append(_format_arg(a, inferred=inferred, heads=heads, has_default=(offset + j) >= first_default_idx))
    if args.vararg is not None:
        va = args.vararg
        parts.append(f"*{va.arg}: {ast.unparse(va.annotation)}" if va.annotation is not None else f"*{va.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for a, default in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(_format_arg(a, inferred=inferred, heads=heads, has_default=default is not None))
    if args.kwarg is not None:
        ka = args.kwarg
        parts.append(f"**{ka.arg}: {ast.unparse(ka.annotation)}" if ka.annotation is not None else f"**{ka.arg}")

    ret = ""
    if inferred.returns is not None:
        ret = f" -> {heads}{inferred.returns.format()}"
    elif fn.returns is not None:
        ret = f" -> {ast.unparse(fn.returns)}"
    else:
        ret = " -> Any"

    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    return f"{indent}{prefix} {fn.name}({', '.join(parts)}){ret}: ..."


def _names_in(text: str) -> set[str]:
    """The names of an annotation written as a string: ``"Namespace | None"``."""
    try:
        return {node.id for node in ast.walk(ast.parse(text, mode="eval")) if isinstance(node, ast.Name)}
    except SyntaxError:
        return set()


def _top_level(tree: ast.Module) -> Iterator[ast.stmt]:
    """The module's statements, with those of an ``if TYPE_CHECKING:``."""
    for stmt in tree.body:
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test).rpartition(".")[2] == "TYPE_CHECKING":
            yield from stmt.body
        else:
            yield stmt


def _imports_of_annotations(tree: ast.Module, functions: list[ast.FunctionDef | ast.AsyncFunctionDef]) -> list[str]:
    """The file's imports that the annotations kept from the source need: `Namespace` of `xp: Namespace`."""
    used: set[str] = set()
    for fn in functions:
        args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg]
        for ann in [fn.returns, *(arg.annotation for arg in args if arg is not None)]:
            nodes = list(ast.walk(ann)) if ann is not None else []
            for node in nodes:
                if isinstance(node, ast.Name):
                    used.add(node.id)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    used.update(_names_in(node.value))
    lines = []
    for stmt in _top_level(tree):
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            names = [a for a in stmt.names if (a.asname or a.name).partition(".")[0] in used]
            if names:
                if isinstance(stmt, ast.Import):
                    lines.append(ast.unparse(ast.Import(names)))
                else:
                    lines.append(ast.unparse(ast.ImportFrom(stmt.module, names, stmt.level)))
    return lines


def render_stub(
    src: str,
    inferred_list: list[InferredFunction],
) -> str:
    """Render a ``.pyi`` stub for all inferred functions/methods in ``src``.

    Returns ``""`` when no function in ``inferred_list`` has inferred edits.
    """
    by_qual = {fn.qualname: fn for fn in inferred_list if fn.has_edits}
    if not by_qual:
        return ""

    tree = ast.parse(src)
    needed_by_module: dict[str, set[str]] = {}
    needed_tvars: set[str] = set()
    need_any = False
    primary, qualified = qualified_libraries({inf.library for inf in by_qual.values()})

    def collect_specs(inf: InferredFunction, fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        nonlocal need_any
        specs = list(inf.params.values()) + ([inf.returns] if inf.returns is not None else [])
        for spec in specs:
            if inf.library not in qualified:
                needed_by_module.setdefault(inf.import_module, set()).add(spec.head)
            bare = spec.one_d_bare_name()
            if bare is not None:
                if bare in PRELUDE_DIMS:
                    needed_by_module.setdefault(LIBRARY_IMPORT_MODULE[primary], set()).add(bare)
                else:
                    needed_tvars.add(bare)
        if inf.returns is None and fn_node.returns is None:
            need_any = True

    def heads(inf: InferredFunction) -> str:
        return f"{qualified[inf.library]}." if inf.library in qualified else ""

    body_blocks: list[str] = []
    emitted: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inf = by_qual.get(stmt.name)
            if inf is None:
                continue
            collect_specs(inf, stmt)
            emitted.append(stmt)
            body_blocks.append(_format_def_stub(stmt, inf, heads=heads(inf)))
        elif isinstance(stmt, ast.ClassDef):
            methods: list[str] = []
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{stmt.name}.{member.name}"
                    inf = by_qual.get(qname)
                    if inf is None:
                        continue
                    collect_specs(inf, member)
                    emitted.append(member)
                    for dec in member.decorator_list:
                        if isinstance(dec, ast.Name) and dec.id in ("staticmethod", "classmethod", "property"):
                            methods.append(f"    @{dec.id}")
                    methods.append(_format_def_stub(member, inf, heads=heads(inf), indent="    "))
            if methods:
                body_blocks.append(f"class {stmt.name}:\n" + "\n".join(methods))

    if not body_blocks:
        return ""

    header: list[str] = []
    typing_names: set[str] = set()
    if need_any:
        typing_names.add("Any")
    if needed_tvars:
        typing_names.add("TypeVar")
    if typing_names:
        header.append(f"from typing import {', '.join(sorted(typing_names))}")
    for mod_name in sorted(needed_by_module):
        names = needed_by_module[mod_name]
        if names:
            header.append(f"from {mod_name} import {', '.join(sorted(names))}")
    header.extend(f"import {LIBRARY_IMPORT_MODULE[lib]} as {alias}" for lib, alias in qualified.items())
    header.extend(line for line in _imports_of_annotations(tree, emitted) if line not in header)
    for tv in sorted(needed_tvars):
        header.append(f'{tv} = TypeVar("{tv}", bound=int)')

    return "\n".join(header) + "\n\n" + "\n\n".join(body_blocks) + "\n"
