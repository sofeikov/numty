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
import tokenize

from _numty_source import Edit, Source, import_insert_position, imported_names, splice

from ._bindings import default_values
from ._chains import is_refinable_array_annotation
from ._dialects import aliases_of_module
from ._ir import LIBRARY_IMPORT_MODULE, PRELUDE_DIMS, InferredFunction

_RESERVED = set(dir(builtins)) | set(keyword.kwlist) | {"TypeVar"}


def module_non_typevar_names(tree: ast.Module) -> set[str]:
    """Module-level names bound to something other than a ``TypeVar``.

    Used so a 1-d dim ``TypeVar`` emitted at module scope never rebinds an
    existing global variable, function, class, or import.
    """
    bound: set[str] = set()
    tvars: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            is_tv = (
                isinstance(stmt.value, ast.Call)
                and (
                    (isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "TypeVar")
                    or (isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == "TypeVar")
                )
            )
            for tgt in stmt.targets:
                for node in ast.walk(tgt):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        if is_tv:
                            tvars.add(node.id)
                        else:
                            bound.add(node.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            bound.add(stmt.target.id)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name.split(".")[0])
    return (bound - tvars) | _RESERVED


def module_typevar_names(tree: ast.Module) -> set[str]:
    """Names already defined as module-level ``TypeVar(...)``."""
    tvars: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            fn = stmt.value.func
            if (isinstance(fn, ast.Name) and fn.id == "TypeVar") or (
                isinstance(fn, ast.Attribute) and fn.attr == "TypeVar"
            ):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        tvars.add(tgt.id)
    return tvars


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


def qualified_libraries(used: set[str]) -> tuple[str, dict[str, str]]:
    """The library whose heads are imported by name, and the module alias of each other one.

    Two libraries in one file can need the same head (`numty.F32` and
    `numty.jax.F32`), so the heads of the others are `_numty_jax.F32`.
    """
    primary = "numpy" if "numpy" in used else min(used)
    return primary, {
        lib: "_" + LIBRARY_IMPORT_MODULE[lib].replace(".", "_") for lib in sorted(used) if lib != primary
    }


def splice_inferred(
    src: str,
    tree: ast.Module,
    inferred_pairs: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, InferredFunction]],
    *,
    refine: bool = False,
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

    primary_lib, qualify_mods = qualified_libraries({inf.library for _, inf in active})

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
            and name not in PRELUDE_DIMS
            and name not in existing_tvars
            and name in forbidden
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
                if bare in PRELUDE_DIMS:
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
                if bare in PRELUDE_DIMS:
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
        header_lines.append(f"import {LIBRARY_IMPORT_MODULE[lib]} as {alias}")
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
