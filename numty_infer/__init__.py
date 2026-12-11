"""numty_infer: infer static shape annotations for unannotated NumPy code.

Lowers straight-line NumPy function bodies to ``shaperules.chains.Chain``
and solves cross-parameter axis equalities, symbolic formulas and return
shapes via ``shaperules.requires(...).parts(generic=True)``. Across a whole
repository, harvests cross-file call-site shapes and dtypes passively via
``mypy`` (``NUMTY_INFER_EXPORT``) over multiple fixed-point rounds.

Usage:
    python -m numty_infer [--default-dtype F64] [--in-place] [--verify] path...

API:
    infer_source(src, *, default_dtype=None, filename="<string>") -> InferResult
    infer_repo(paths, *, default_dtype=None, max_rounds=3, ...) -> RepoInferResult
"""
from __future__ import annotations

import ast
from collections.abc import Mapping

from _numty_source import numpy_alias

from ._chains import (
    ObservedArray as ObservedArray,
    collect_same_file_callsites,
    is_refinable_array_annotation,
    lower_function,
)
from ._cli import main as main, verify_source as verify_source
from ._emit import module_non_typevar_names, splice_inferred, unified_diff
from ._ir import (
    PRELUDE_DIMS as PRELUDE_DIMS,
    VALID_DTYPES as VALID_DTYPES,
    ArraySpec as ArraySpec,
    InferredFunction as InferredFunction,
    InferResult as InferResult,
)
from ._repo import (
    RepoInferResult as RepoInferResult,
    RolledBackFunction as RolledBackFunction,
    discover_python_files as discover_python_files,
    infer_repo as infer_repo,
)
from ._solve import annotated_param_names, solve_function
from ._stubs import render_stub as render_stub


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
    external_callsites: Mapping[str, Mapping[str, list[ObservedArray]]] | None = None,
    callee_defs: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, str | None]] | None = None,
    refine: bool = False,
    skip_functions: set[str] | None = None,
) -> InferResult:
    """Infer shape annotations for functions in ``src``.

    Args:
        src: Python source text.
        default_dtype: Optional numty dtype head (e.g. ``"F64"``, ``"F32"``)
            used when a parameter's dtype is not observed from call sites.
        filename: Label used in the returned unified diff.
        external_callsites: Optional harvested call-site observations keyed by
            ``qualname -> param_name -> [ObservedArray, ...]``.
        refine: When True, replace bare/unshaped annotations (``np.ndarray``,
            ``NDArray[...]``, ``LooseArray``) with inferred shaped heads.
        skip_functions: Optional set of function ``qualname``s to skip (used
            by per-function ``--rollback``).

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
    local_callsites = collect_same_file_callsites(tree, np_name)
    forbidden = module_non_typevar_names(tree) - PRELUDE_DIMS
    skipped = skip_functions or set()

    # Build same-file + imported callee table for straight-line body inlining.
    merged_callees: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, str | None]] = {}
    if callee_defs:
        merged_callees.update(callee_defs)
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            merged_callees.setdefault(stmt.name, (stmt, np_name))

    inferred_pairs: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, InferredFunction]] = []
    functions: list[InferredFunction] = []
    warnings: list[str] = []

    for fn, qualname, is_method in _iter_functions(tree):
        if qualname in skipped:
            continue

        merged_cs: dict[str, list[ObservedArray]] = {}
        if not is_method and fn.name in local_callsites:
            for pname, obs in local_callsites[fn.name].items():
                merged_cs.setdefault(pname, []).extend(obs)
        if external_callsites and qualname in external_callsites:
            for pname, obs in external_callsites[qualname].items():
                merged_cs.setdefault(pname, []).extend(obs)

        fc, skip_reason = lower_function(
            fn,
            qualname,
            np_name,
            merged_cs,
            is_method=is_method,
            callee_defs=merged_callees,
        )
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
        has_existing_return = fn.returns is not None
        if refine:
            all_args = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
            refinable_params = {
                a.arg
                for a in all_args
                if is_refinable_array_annotation(a.annotation, np_name)[0]
            }
            existing_params -= refinable_params
            if has_existing_return and is_refinable_array_annotation(fn.returns, np_name)[0]:
                has_existing_return = False

        inferred = solve_function(
            fc,
            default_dtype=default_dtype,
            existing_annotated_params=existing_params,
            has_existing_return=has_existing_return,
            forbidden_names=forbidden,
        )
        functions.append(inferred)
        if inferred.has_edits:
            inferred_pairs.append((fn, inferred))

    out, emit_warnings = splice_inferred(src, tree, inferred_pairs, refine=refine)
    warnings.extend(emit_warnings)
    diff = unified_diff(src, out, filename=filename)
    return InferResult(source_out=out, diff=diff, functions=functions, warnings=warnings)
