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
from collections.abc import Mapping, Set

from ._bindings import bound_names, keeps_calls, mapped_by, module_functions
from ._chains import (
    ObservedArray as ObservedArray,
    collect_same_file_callsites,
    is_refinable_array_annotation,
    lower_function,
    pass_on,
)
from ._cli import main as main, verify_source as verify_source
from ._dialects import LibAliases, aliases_of_module
from ._emit import class_names, module_non_typevar_names, splice_inferred, unified_diff
from ._harvest import calls_between
from ._ir import (
    PRELUDE_DIMS as PRELUDE_DIMS,
    VALID_DTYPES as VALID_DTYPES,
    ArraySpec as ArraySpec,
    InferredFunction as InferredFunction,
    InferResult as InferResult,
)
from ._layers import (
    LayerSpec,
    extract_class_layers,
    mlx_nn_names_of_module,
    module_int_constants,
    nn_aliases_of_module,
    replaced_layers,
)
from ._repo import (
    RepoInferResult as RepoInferResult,
    RolledBackFunction as RolledBackFunction,
    discover_python_files as discover_python_files,
    infer_repo as infer_repo,
)
from ._solve import annotated_param_names, solve_function
from ._stubs import render_stub as render_stub


def _is_nn_module_class(cls: ast.ClassDef) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id == "Module":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "Module":
            return True
    return False


def _iter_functions(
    tree: ast.Module,
    aliases: LibAliases,
    replaced: Mapping[str, Set[str]],
) -> list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, bool, bool, dict[str, LayerSpec]]]:
    """Top-level functions and direct methods of top-level classes.

    Returns ``(node, qualname, is_method, is_nn_module_method, class_layers)``.
    """
    nn_alias, nn_direct = nn_aliases_of_module(tree)
    mlx_nn = mlx_nn_names_of_module(tree)
    mod_consts = module_int_constants(tree)
    found: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, bool, bool, dict[str, LayerSpec]]] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append((stmt, stmt.name, False, False, {}))
        elif isinstance(stmt, ast.ClassDef):
            nn_mod = _is_nn_module_class(stmt)
            others = replaced.get("", frozenset()) | replaced.get(stmt.name, frozenset())
            layers = extract_class_layers(stmt, aliases, nn_alias, nn_direct, mod_consts, mlx_nn, others)
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found.append((member, f"{stmt.name}.{member.name}", True, nn_mod, layers))
    return found


def infer_source(
    src: str,
    *,
    default_dtype: str | None = None,
    filename: str = "<string>",
    external_callsites: Mapping[str, Mapping[str, list[ObservedArray]]] | None = None,
    callee_defs: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]] | None = None,
    refine: bool = False,
    skip_functions: set[str] | None = None,
    star_names: Mapping[int, Set[str]] | None = None,
    replaced: Mapping[str, Set[str]] | None = None,
    star_importers: Set[str] = frozenset(),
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
        star_names: The names that ``from module import *`` binds, by the line
            of the import, where they are known.
        replaced: The layers that code in any file replaces, see
            `replaced_layers`. Without it, only this file is read.
        star_importers: The names of the modules that import all of this one.
            A size gets none of them, and no head that is there as ``numty.F64``.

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
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.names[0].name == "*" and (star_names or {}).get(stmt.lineno):
            stmt.names = [ast.alias(name) for name in sorted((star_names or {})[stmt.lineno])]
    aliases = aliases_of_module(tree)
    local_callsites = collect_same_file_callsites(tree, aliases)
    pass_on(local_callsites, calls_between(tree, aliases, str, {}))
    forbidden = module_non_typevar_names(tree) | star_importers
    in_classes = class_names(tree)
    skipped = skip_functions or set()
    scopes = {stmt.name: stmt.body for stmt in tree.body if isinstance(stmt, ast.ClassDef)}

    # Build same-file + imported callee table for straight-line body inlining.
    merged_callees: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, LibAliases]] = {}
    if callee_defs:
        merged_callees.update(callee_defs)
    own_functions = module_functions(tree)
    for stmt in tree.body:
        if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for name in bound_names(stmt) - set(own_functions):
                merged_callees.pop(name, None)
    merged_callees.update({name: (fn, aliases) for name, fn in own_functions.items()})

    inferred_pairs: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, InferredFunction]] = []
    functions: list[InferredFunction] = []
    warnings: list[str] = []

    for fn, qualname, is_method, is_nn_mod, class_layers in _iter_functions(
        tree, aliases, replaced_layers([tree]) if replaced is None else replaced
    ):
        if qualname in skipped:
            continue
        if (decorator := mapped_by(fn, scopes.get(qualname.rpartition(".")[0], tree.body))) is not None:
            reason = f"@{decorator} gives the callers other shapes than the body"
            functions.append(InferredFunction(fn.name, qualname, fn.lineno, skipped_reason=reason))
            continue

        merged_cs: dict[str, list[ObservedArray]] = {}
        # A call says what the function gets only when it runs this definition, and as it is written.
        called = keeps_calls(fn) if is_method else own_functions.get(fn.name) is fn
        local_key = qualname if is_method else fn.name
        if called and local_key in local_callsites:
            for pname, obs in local_callsites[local_key].items():
                merged_cs.setdefault(pname, []).extend(obs)
        if called and external_callsites and qualname in external_callsites:
            for pname, obs in external_callsites[qualname].items():
                merged_cs.setdefault(pname, []).extend(obs)

        fc, skip_reason = lower_function(
            fn,
            qualname,
            aliases,
            merged_cs,
            is_method=is_method,
            is_nn_module_method=is_nn_mod,
            callee_defs=merged_callees,
            class_layers=class_layers,
            default_dtype=default_dtype,
        )
        if fc is None:
            if skip_reason:
                functions.append(
                    InferredFunction(
                        name=fn.name,
                        qualname=qualname,
                        lineno=fn.lineno,
                        complete=False,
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
                if is_refinable_array_annotation(a.annotation, aliases)[0]
            }
            existing_params -= refinable_params
            if has_existing_return and is_refinable_array_annotation(fn.returns, aliases)[0]:
                has_existing_return = False

        inferred = solve_function(
            fc,
            default_dtype=default_dtype,
            existing_annotated_params=existing_params,
            has_existing_return=has_existing_return,
            forbidden_names=forbidden | in_classes.get(qualname.rpartition(".")[0], set()),
        )
        functions.append(inferred)
        if inferred.has_edits:
            inferred_pairs.append((fn, inferred))

    out, emit_warnings = splice_inferred(src, tree, inferred_pairs, refine=refine, star_importers=star_importers)
    warnings.extend(emit_warnings)
    diff = unified_diff(src, out, filename=filename)
    return InferResult(source_out=out, diff=diff, functions=functions, warnings=warnings)
