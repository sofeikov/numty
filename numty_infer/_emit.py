"""Render inferred signatures and splice them into Python source text.

Preserves comments, pragmas, blank lines, formatting and line endings
byte for byte outside the exact parameter/return/import spans edited.
"""
from __future__ import annotations

import ast
import builtins
import difflib
import io
import keyword
import symtable
import tokenize
from collections.abc import Container, Iterable, Set

from _numty_source import Edit, Source, import_insert_position, imported_names, splice

from ._bindings import bindings, bound_names, default_values
from ._chains import is_refinable_array_annotation
from ._dialects import aliases_of_module
from ._ir import LIBRARY_IMPORT_MODULE, PRELUDE_DIMS, VALID_DTYPES, InferredFunction

_RESERVED = set(dir(builtins)) | set(keyword.kwlist) | {"TypeVar"} | VALID_DTYPES


def is_typevar(stmt: ast.stmt) -> bool:
    """Whether ``stmt`` is ``N = TypeVar("N", ...)``."""
    return (
        isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and (getattr(stmt.value.func, "id", None) or getattr(stmt.value.func, "attr", None)) == "TypeVar"
    )


def _names_from_elsewhere(tree: ast.Module) -> set[str]:
    """The names that the module reads and nothing in it binds. With ``from config import *`` they come from there."""
    found: set[str] = set()
    todo = [symtable.symtable(ast.unparse(tree), "<module>", "exec")]
    while todo:
        table = todo.pop()
        todo += table.get_children()
        found |= {
            symbol.get_name() for symbol in table.get_symbols()
            if symbol.is_referenced() and (symbol.is_global() or table.get_type() == "module")
        }
    return found - set(dir(builtins)) - {name for stmt in tree.body for name in bound_names(stmt)}


def names_of_others(tree: ast.Module, modules: Container[str | None]) -> set[str]:
    """The module's names, without those that it imports under the same name from one of ``modules``."""
    stars = [stmt for stmt in ast.walk(tree) if isinstance(stmt, ast.ImportFrom) and stmt.names[0].name == "*"]
    if any(star.level or star.module not in LIBRARY_IMPORT_MODULE.values() for star in stars):
        found = _names_from_elsewhere(tree)
    else:
        found = set()
    found |= {name for sub in ast.walk(tree) if isinstance(sub, ast.Global) for name in sub.names}
    for stmt in tree.body:
        for name, part in bindings(stmt):
            ours = (
                isinstance(part, ast.ImportFrom)
                and part.level == 0
                and part.module in modules
                and any(alias.name == name and alias.asname in (None, name) for alias in part.names)
            )
            if not ours:
                found.add(name)
    return found


def module_non_typevar_names(tree: ast.Module) -> set[str]:
    """Module-level names bound to something other than a ``TypeVar``.

    Used so a 1-d dim ``TypeVar`` emitted at module scope never rebinds an
    existing global variable, function, class, or import. The ready-made
    dims of ``numty`` are such TypeVars, whichever of its modules they come from.
    """
    others = ast.Module([stmt for stmt in tree.body if not is_typevar(stmt)], [])
    ready_made = PRELUDE_DIMS - names_of_others(others, LIBRARY_IMPORT_MODULE.values())
    return (names_of_others(others, ()) - ready_made) | _RESERVED


def class_names(tree: ast.Module) -> dict[str, set[str]]:
    """The names that the body of each class binds. The annotations of its methods see them first."""
    found: dict[str, set[str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            found.setdefault(stmt.name, set()).update(name for part in stmt.body for name in bound_names(part))
    return found


def module_typevar_names(tree: ast.Module) -> set[str]:
    """Names already defined as module-level ``TypeVar(...)``."""
    return {name for stmt in tree.body if is_typevar(stmt) for name in bound_names(stmt)}


def _def_header_colon_offset(fn: ast.FunctionDef | ast.AsyncFunctionDef, source: Source) -> int | None:
    """Exact string offset of the ``:`` ending ``def name(...):``."""
    # Tokenize from the `def` line through the first statement of the body.
    start_line = fn.lineno
    end_line = fn.body[0].lineno if fn.body else (fn.end_lineno or fn.lineno)
    chunk_start = source.starts[start_line - 1]
    chunk = "".join(source.lines[start_line - 1 : end_line])
    depth = 0
    seen_close_paren = False
    try:
        tokens = tokenize.generate_tokens(io.StringIO(chunk).readline)
        for tok in tokens:
            if tok.type == tokenize.OP:
                if tok.string in ("(", "[", "{"):
                    depth += 1
                elif tok.string in (")", "]", "}"):
                    depth -= 1
                    if depth == 0 and tok.string == ")":
                        seen_close_paren = True
                elif tok.string == ":" and depth == 0 and seen_close_paren:
                    tok_line = start_line + tok.start[0] - 1
                    tok_col = tok.start[1]
                    # tok.start[1] is a character column in chunk line (str index).
                    if tok_line == start_line:
                        return chunk_start + tok_col
                    return source.starts[tok_line - 1] + tok_col
    except tokenize.TokenError:
        return None
    return None


def heads_of_others(tree: ast.Module) -> set[str]:
    """``numty.F64`` for each head ``F64`` of a library's module that is something else in ``tree``."""
    modules = LIBRARY_IMPORT_MODULE.values()
    return {f"{module}.{head}" for module in modules for head in names_of_others(tree, {module}) & VALID_DTYPES}


def qualified_libraries(
    inferred: Iterable[InferredFunction], tree: ast.Module, star_importers: Set[str] = frozenset()
) -> tuple[str, dict[str, str]]:
    """The library whose ready-made dims are imported, and the module alias of each library with qualified heads.

    Two libraries in one file can need the same head (`numty.F32` and
    `numty.jax.F32`), so the heads of the others are `_numty_jax.F32`. A
    library is also qualified when the file has its own name for one of
    the heads: `F64 = np.float64`. So it is when a module that imports all
    of this one has such a name, as `heads_of_others` says in ``star_importers``.
    """
    heads: dict[str, set[str]] = {}
    for inf in inferred:
        specs = [*inf.params.values(), *([inf.returns] if inf.returns is not None else [])]
        heads.setdefault(inf.library, set()).update(spec.head for spec in specs)
    primary = "numpy" if "numpy" in heads else min(heads)
    in_classes = set().union(*class_names(tree).values())
    taken = {*star_importers, *heads_of_others(tree)}
    return primary, {
        lib: "_" + LIBRARY_IMPORT_MODULE[lib].replace(".", "_")
        for lib in sorted(heads)
        if lib != primary
        or any(head in in_classes or f"{LIBRARY_IMPORT_MODULE[lib]}.{head}" in taken for head in heads[lib])
    }


def splice_inferred(
    src: str,
    tree: ast.Module,
    inferred_pairs: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, InferredFunction]],
    *,
    refine: bool = False,
    star_importers: Set[str] = frozenset(),
) -> tuple[str, list[str]]:
    """Splice all inferred signatures and required imports into ``src``."""
    active = [(fn, inf) for fn, inf in inferred_pairs if inf.has_edits]
    if not active:
        return src, []

    source = Source(src)
    aliases = aliases_of_module(tree)
    edits: list[Edit] = []
    warnings: list[str] = []
    # Map import_module ("numty", "numty.jax", "numty.torch") -> set of head/prelude names.
    needed_by_module: dict[str, set[str]] = {}
    needed_typevars: set[str] = set()
    existing_tvars = module_typevar_names(tree)
    forbidden = module_non_typevar_names(tree)
    in_classes = class_names(tree)

    primary_lib, qualify_mods = qualified_libraries([inf for _, inf in active], tree, star_importers)

    def render_spec(spec_fmt: str, lib: str) -> str:
        prefix = qualify_mods.get(lib)
        return f"{prefix}.{spec_fmt}" if prefix else spec_fmt

    for fn, inf in active:
        all_args = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
        arg_by_name = {a.arg: a for a in all_args}
        defaults = dict(default_values(fn))
        mod_key = inf.import_module

        # Collect 1-d bare names to check whether any would shadow a module binding.
        specs = list(inf.params.values()) + ([inf.returns] if inf.returns is not None else [])
        shadowed_1d = [
            name
            for spec in specs
            if (name := spec.one_d_bare_name()) is not None
            and name in forbidden | in_classes.get(inf.qualname.rpartition(".")[0], set())
        ]
        if shadowed_1d:
            warnings.append(
                f"line {fn.lineno}: skipped {inf.qualname}: 1-d dim name(s) "
                f"{', '.join(sorted(set(shadowed_1d)))} would shadow a module binding"
            )
            continue

        for pname, spec in inf.params.items():
            arg_node = arg_by_name.get(pname)
            if arg_node is None:
                continue
            rendered = render_spec(spec.format(), inf.library)
            if arg_node.annotation is None:
                _, end = source.span(arg_node)
                default = defaults.get(pname)
                if default is not None and source.text[end : source.span(default)[0]] == "=":
                    edits.append((end, end + 1, f": {rendered} = "))
                else:
                    edits.append((end, end, f": {rendered}"))
            elif refine and is_refinable_array_annotation(arg_node.annotation, aliases)[0]:
                a_start, a_end = source.span(arg_node.annotation)
                edits.append((a_start, a_end, rendered))
            else:
                continue
            if inf.library not in qualify_mods:
                needed_by_module.setdefault(mod_key, set()).add(spec.head)
            bare = spec.one_d_bare_name()
            if bare is not None:
                if bare in PRELUDE_DIMS - existing_tvars:
                    primary_mod = LIBRARY_IMPORT_MODULE[primary_lib]
                    needed_by_module.setdefault(primary_mod, set()).add(bare)
                elif bare not in existing_tvars:
                    needed_typevars.add(bare)

        if inf.returns is not None:
            rendered_ret = render_spec(inf.returns.format(), inf.library)
            if fn.returns is None:
                colon_off = _def_header_colon_offset(fn, source)
                if colon_off is not None:
                    edits.append((colon_off, colon_off, f" -> {rendered_ret}"))
                else:
                    continue
            elif refine and is_refinable_array_annotation(fn.returns, aliases)[0]:
                r_start, r_end = source.span(fn.returns)
                edits.append((r_start, r_end, rendered_ret))
            else:
                continue
            if inf.library not in qualify_mods:
                needed_by_module.setdefault(mod_key, set()).add(inf.returns.head)
            bare = inf.returns.one_d_bare_name()
            if bare is not None:
                if bare in PRELUDE_DIMS - existing_tvars:
                    primary_mod = LIBRARY_IMPORT_MODULE[primary_lib]
                    needed_by_module.setdefault(primary_mod, set()).add(bare)
                elif bare not in existing_tvars:
                    needed_typevars.add(bare)

    if not edits:
        return src, warnings

    first_line = min(fn.lineno for fn, _ in active)
    insert_pos, preceding_imports = import_insert_position(tree, source, first_line)
    already_typing = imported_names(preceding_imports, "typing")

    header_lines: list[str] = []
    if needed_typevars and "TypeVar" not in already_typing:
        header_lines.append("from typing import TypeVar")
    for mod_name in sorted(needed_by_module):
        missing = needed_by_module[mod_name] - imported_names(preceding_imports, mod_name)
        if missing:
            header_lines.append(f"from {mod_name} import {', '.join(sorted(missing))}")
    for lib, alias in sorted(qualify_mods.items()):
        line = f"import {LIBRARY_IMPORT_MODULE[lib]} as {alias}"
        if line not in map(ast.unparse, preceding_imports):
            header_lines.append(line)
    for tv in sorted(needed_typevars):
        header_lines.append(f'{tv} = TypeVar("{tv}", bound=int)')

    if header_lines:
        nl = source.newline()
        edits.append((insert_pos, insert_pos, "".join(line + nl for line in header_lines)))

    return splice(src, edits), warnings


def unified_diff(src: str, out: str, filename: str = "<string>") -> str:
    """Return a unified diff between ``src`` and ``out``, or ``""`` when equal."""
    if src == out:
        return ""
    return "".join(
        difflib.unified_diff(
            src.splitlines(keepends=True),
            out.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )
