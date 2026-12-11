"""numty_infer: infer static shape annotations for unannotated NumPy code.

Lowers straight-line NumPy function bodies to ``shaperules.chains.Chain``
and solves cross-parameter axis equalities, symbolic formulas and return
shapes via ``shaperules.requires(...).parts(generic=True)``.

Usage:
    python -m numty_infer [--default-dtype F64] [--in-place] [--verify] file.py

API:
    infer_source(src, *, default_dtype=None, filename="<string>") -> InferResult
"""
from __future__ import annotations

import ast

from _numty_source import numpy_alias

from ._chains import collect_same_file_callsites, lower_function
from ._cli import main as main, verify_source as verify_source
from ._emit import module_non_typevar_names, splice_inferred, unified_diff
from ._ir import (
    PRELUDE_DIMS as PRELUDE_DIMS,
    VALID_DTYPES as VALID_DTYPES,
    ArraySpec as ArraySpec,
    InferredFunction as InferredFunction,
    InferResult as InferResult,
)
from ._solve import annotated_param_names, solve_function


def _iter_functions(
    tree: ast.Module,
) -> list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, bool]]:
    """Top-level functions and direct methods of top-level classes."""
    found: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, bool]] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append((stmt, stmt.name, False))
        elif isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found.append((member, f"{stmt.name}.{member.name}", True))
    return found


def infer_source(
    src: str,
    *,
    default_dtype: str | None = None,
    filename: str = "<string>",
) -> InferResult:
    """Infer shape annotations for functions in ``src``.

    Args:
        src: Python source text.
        default_dtype: Optional numty dtype head (e.g. ``"F64"``, ``"F32"``)
            used when a parameter's dtype is not observed from same-file
            call sites.
        filename: Label used in the returned unified diff.

    Returns:
        ``InferResult`` holding the rewritten source, unified diff,
        per-function inferred signatures (with residual guard notes),
        and any warnings.
    """
    if default_dtype is not None and default_dtype not in VALID_DTYPES:
        raise ValueError(
            f"unknown default_dtype {default_dtype!r}; expected one of {sorted(VALID_DTYPES)}"
        )

    tree = ast.parse(src)
    np_name = numpy_alias(tree)
    callsites = collect_same_file_callsites(tree, np_name)
    # Module-level non-TypeVar bindings must not be shadowed by emitted TypeVars.
    forbidden = module_non_typevar_names(tree) - PRELUDE_DIMS

    inferred_pairs: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, InferredFunction]] = []
    functions: list[InferredFunction] = []
    warnings: list[str] = []

    for fn, qualname, is_method in _iter_functions(tree):
        fn_callsites = callsites.get(fn.name, {}) if not is_method else {}
        fc, skip_reason = lower_function(fn, qualname, np_name, fn_callsites, is_method=is_method)
        if fc is None:
            if skip_reason:
                functions.append(
                    InferredFunction(
                        name=fn.name,
                        qualname=qualname,
                        lineno=fn.lineno,
                        skipped_reason=skip_reason,
                    )
                )
            continue

        existing_params = annotated_param_names(fn)
        inferred = solve_function(
            fc,
            default_dtype=default_dtype,
            existing_annotated_params=existing_params,
            has_existing_return=fn.returns is not None,
            forbidden_names=forbidden,
        )
        functions.append(inferred)
        if inferred.has_edits:
            inferred_pairs.append((fn, inferred))

    out, emit_warnings = splice_inferred(src, tree, inferred_pairs)
    warnings.extend(emit_warnings)
    diff = unified_diff(src, out, filename=filename)
    return InferResult(source_out=out, diff=diff, functions=functions, warnings=warnings)
