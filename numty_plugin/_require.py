"""_require.py — `reveal_guard(fn)` hook: report a function's size guard (issue #551).

Top-level imports go to earlier layers only (order in tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

import ast
from typing import TYPE_CHECKING, cast

import shaperules as sr
from mypy.nodes import Decorator, FuncDef
from mypy.types import (
    CallableType,
    Instance,
    LiteralType,
    Type,
    TypeVarType,
    UnpackType,
    get_proper_type,
)
from shaperules import Dim, Run, Shape
from shaperules.forms import Floor, PolyForm

from numty_infer._dialects import aliases_of_module
from numty_infer._guards import _module_head_libraries, analyze_function_guard

from ._errors import _swallowed
from ._exprs import _short_var
from ._forms import _is_unknown_fullname
from ._library import (
    JAX_ARRAY_FULLNAME,
    MLX_ARRAY_FULLNAME,
    NDARRAY_FULLNAME,
    STRICT_ARRAY_FULLNAME,
    TORCH_TENSOR_FULLNAME,
    both_arrays_mode,
)
from ._reshape import _fold_flag, _formal_pair
from ._types import _ndarray_parts, _parts_or_unpack
from ._unknowns import _module_ast

if TYPE_CHECKING:
    from mypy.checker import TypeChecker
    from mypy.plugin import FunctionContext


def _short_form(form: PolyForm) -> PolyForm:
    """Rewrite module-qualified dim fullnames inside a ``PolyForm`` to their short display names."""
    new_terms: list[tuple[tuple[str | Floor, ...], int]] = []
    for factors, coeff in form.terms:
        new_factors: list[str | Floor] = []
        for fac in factors:
            if isinstance(fac, Floor):
                inner = _short_form(fac.inner) if isinstance(fac.inner, PolyForm) else fac.inner
                new_factors.append(Floor(inner, fac.div))
            elif isinstance(fac, str):
                new_factors.append(_short_var(fac))
            else:
                new_factors.append(fac)
        new_terms.append((tuple(new_factors), coeff))
    return PolyForm(tuple(new_terms))


def _mypy_dim_to_sr(d: object) -> Dim | Run:
    """Convert one mypy shape item (int, TypeVarType, UnpackType, etc.) to a shaperules dim."""
    if isinstance(d, int):
        return d if d >= 0 else sr.ANY
    if isinstance(d, UnpackType):
        return sr.ANY_RUN
    if isinstance(d, LiteralType) and isinstance(d.value, int) and not isinstance(d.value, bool):
        return d.value if d.value >= 0 else sr.ANY
    if isinstance(d, TypeVarType):
        if _is_unknown_fullname(d.fullname):
            return sr.ANY
        from numty_plugin import _resolve_dim

        form = _resolve_dim(d)
        if form is not None:
            if isinstance(form, int):
                return form
            if isinstance(form, PolyForm):
                return _short_form(form)
        try:
            return sr.dim(d.name)
        except Exception:
            _swallowed(None, "_mypy_dim_to_sr")
            return sr.ANY
    return sr.ANY


def _extract_mypy_param_shapes(func: FuncDef) -> tuple[dict[str, Shape], str | None]:
    """Read mypy's analyzed parameter shapes and library from ``func``."""
    ft = get_proper_type(func.type) if func.type is not None else None
    if not isinstance(ft, CallableType):
        return {}, None

    shapes: dict[str, Shape] = {}
    libs: set[str] = set()
    for arg_name, arg_type in zip(ft.arg_names, ft.arg_types):
        if not arg_name:
            continue
        proper = get_proper_type(arg_type)
        if not isinstance(proper, Instance):
            continue
        fullname = proper.type.fullname
        if fullname == NDARRAY_FULLNAME:
            lib = "numpy"
        elif fullname == JAX_ARRAY_FULLNAME:
            lib = "jax"
        elif fullname == TORCH_TENSOR_FULLNAME:
            lib = "torch"
        elif fullname == MLX_ARRAY_FULLNAME:
            lib = "mlx"
        elif fullname == STRICT_ARRAY_FULLNAME:
            lib = "array-api-strict"
        else:
            continue
        with both_arrays_mode():
            parts = _ndarray_parts(proper)
            if parts is None:
                parts_u = _parts_or_unpack(proper)
                if parts_u is None:
                    continue
                dims_raw = parts_u[0]
            else:
                dims_raw = parts[0]
        shapes[arg_name] = tuple(_mypy_dim_to_sr(d) for d in dims_raw)
        libs.add(lib)

    lib_override = next(iter(libs)) if len(libs) == 1 else None
    return shapes, lib_override


def _find_ast_func(
    mod: ast.Module,
    target_line: int,
    target_name: str,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, bool, bool] | None:
    """Locate the ``ast.FunctionDef`` matching ``(target_line, target_name)``."""
    for stmt in mod.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.lineno == target_line and stmt.name == target_name:
                return stmt, stmt.name, False, False
        elif isinstance(stmt, ast.ClassDef):
            nn_mod = any(
                (isinstance(b, ast.Name) and b.id == "Module")
                or (isinstance(b, ast.Attribute) and b.attr == "Module")
                for b in stmt.bases
            )
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if member.lineno == target_line and member.name == target_name:
                        return member, f"{stmt.name}.{member.name}", True, nn_mod
    # Fallback: walk nested defs if not top-level/class-method.
    for node in ast.walk(mod):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.lineno == target_line and node.name == target_name:
                return node, node.name, False, False
    return None


def _func_module_path(ctx: FunctionContext, func: FuncDef) -> str | None:
    fullname = func.fullname or ""
    if fullname:
        mod_name = fullname.rpartition(".")[0]
        modules = getattr(ctx.api, "modules", None) or {}
        # Try longest module prefix match (for methods `pkg.mod.Cls.meth`).
        probe = mod_name
        while probe:
            mod = modules.get(probe)
            path = getattr(mod, "path", None)
            if isinstance(path, str) and path:
                return path
            probe = probe.rpartition(".")[0]
    tree = getattr(ctx.api, "tree", None)
    path = getattr(tree, "path", None)
    return path if isinstance(path, str) and path else None


def reveal_guard_hook(ctx: FunctionContext) -> Type:
    """Emit a mypy note showing the size guard needed by ``reveal_guard(fn)``."""
    try:
        if not ctx.arg_types or not ctx.arg_types[0]:
            return ctx.default_return_type
        fn_type = get_proper_type(ctx.arg_types[0][0])
        if not isinstance(fn_type, CallableType):
            return ctx.default_return_type
        defn = fn_type.definition
        if isinstance(defn, Decorator):
            defn = defn.func
        if not isinstance(defn, FuncDef):
            return ctx.default_return_type

        no_copy = _fold_flag(_formal_pair(ctx, "no_copy")) is True

        path = _func_module_path(ctx, defn)
        if not path:
            return ctx.default_return_type
        mod = _module_ast(path)
        if mod is None:
            return ctx.default_return_type
        found = _find_ast_func(mod, int(defn.line), defn.name)
        if found is None:
            return ctx.default_return_type
        fn_node, qualname, is_method, is_nn_mod = found

        aliases = aliases_of_module(mod)
        head_libs = _module_head_libraries(mod)
        callees = {
            s.name: (s, aliases)
            for s in mod.body
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        param_shapes, lib_override = _extract_mypy_param_shapes(defn)

        fg = analyze_function_guard(
            fn_node,
            qualname=qualname,
            aliases=aliases,
            head_libs=head_libs,
            is_method=is_method,
            is_nn_module_method=is_nn_mod,
            no_copy=no_copy,
            param_shapes_override=param_shapes or None,
            library_override=lib_override,
            callee_defs=callees,
        )
        if fg is not None:
            note = fg.format_note()
            if note is not None:
                cast("TypeChecker", ctx.api).note(note, ctx.context)
    except Exception:
        _swallowed(ctx, "reveal_guard_hook")
    return ctx.default_return_type
