"""Passive call-site export for ``numty_infer`` (Part of #27).

When ``NUMTY_INFER_EXPORT=<path>`` is set, wraps user function/method hooks
passively to append one JSONL record per call site with resolved parameter
array types (library, rank, dtype head, literal dims) and defining location.
When unset, returns immediately with zero extra hooks and zero overhead.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from mypy.nodes import Decorator, FuncDef, OverloadedFuncDef, TypeInfo
from mypy.types import Instance, LiteralType, NoneType, TupleType, Type, UnionType, UnpackType, get_proper_type

from ._errors import _swallowed
from ._library import (
    JAX_ARRAY_FULLNAME,
    MLX_ARRAY_FULLNAME,
    NDARRAY_FULLNAME,
    STRICT_ARRAY_FULLNAME,
    TORCH_PARAMETER_FULLNAME,
    TORCH_TENSOR_FULLNAME,
)
from ._reshape import _dtype_fullname
from ._types import _dim_value

if TYPE_CHECKING:
    from mypy.plugin import FunctionContext, MethodContext, Plugin

_DTYPE_TO_HEAD: dict[str, str] = {
    "numpy.float64": "F64",
    "numpy.float32": "F32",
    "numpy.float16": "F16",
    "numpy.int64": "I64",
    "numpy.int32": "I32",
    "numpy.int16": "I16",
    "numpy.int8": "I8",
    "numpy.uint8": "U8",
    "numpy.uint16": "U16",
    "numpy.uint32": "U32",
    "numpy.uint64": "U64",
    "numpy.intp": "Intp",
    "numpy.bool": "Bool",
    "numpy.complex64": "C64",
    "numpy.complex128": "C128",
    "numpy.floating": "Floating",
    "numpy.integer": "Integer",
}

_NUMBERS = frozenset({"builtins.int", "builtins.float", "builtins.bool", "builtins.complex"})
_CONTAINERS = frozenset(
    {f"builtins.{name}" for name in ("str", "bytes", "list", "tuple", "dict", "set", "frozenset", "range")}
)

_SKIP_PREFIXES = (
    "builtins.",
    "typing.",
    "types.",
    "collections.",
    "itertools.",
    "functools.",
    "operator.",
    "numpy.",
    "numty.",
    "jax.",
    "torch.",
    "mlx.",
    "array_api_strict.",
    "os.",
    "sys.",
    "pathlib.",
    "re.",
    "json.",
    "math.",
    "unittest.",
    "pytest.",
    "_pytest.",
)


def infer_export_path() -> str | None:
    """JSONL export path from ``NUMTY_INFER_EXPORT``, or None when inactive."""
    path = os.environ.get("NUMTY_INFER_EXPORT")
    return path if path else None


def _is_project_file(path: str) -> bool:
    if not path:
        return False
    lowered = path.replace("\\", "/").lower()
    if lowered.endswith(".pyi"):
        return False
    for marker in ("site-packages/", "dist-packages/", "/typeshed/", "typeshed/", "/numty_plugin/"):
        if marker in lowered:
            return False
    return True


def _dtype_head(dtype: Type) -> str | None:
    name = _dtype_fullname(dtype)
    if name is not None and name in _DTYPE_TO_HEAD:
        return _DTYPE_TO_HEAD[name]
    proper = get_proper_type(dtype)
    if isinstance(proper, Instance) and proper.type.fullname == "numpy.dtype" and len(proper.args) == 1:
        inner = get_proper_type(proper.args[0])
        if isinstance(inner, Instance):
            if inner.type.fullname == "numpy.floating":
                return "Floating"
            if inner.type.fullname in ("numpy.integer", "numpy.signedinteger", "numpy.unsignedinteger"):
                return "Integer"
    return None


def _describe_array(tp: Type) -> dict[str, Any] | None:
    """Serialize an array/tensor mypy type to ``{lib, rank, dtype, shape}``."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance):
        return None
    fullname = proper.type.fullname
    if fullname == NDARRAY_FULLNAME:
        lib = "numpy"
    elif fullname == JAX_ARRAY_FULLNAME:
        lib = "jax"
    elif fullname in (TORCH_TENSOR_FULLNAME, TORCH_PARAMETER_FULLNAME):
        lib = "torch"
    elif fullname == MLX_ARRAY_FULLNAME:
        lib = "mlx"
    elif fullname == STRICT_ARRAY_FULLNAME:
        lib = "array-api-strict"
    else:
        return None
    shape = get_proper_type(proper.args[0]) if len(proper.args) == 2 else None
    if not isinstance(shape, TupleType) or any(isinstance(item, UnpackType) for item in shape.items):
        return None
    # A size can be no more than `int`: the rank is known all the same.
    dims = [_dim_value(item) for item in shape.items]
    return {
        "lib": lib,
        "rank": len(dims),
        "dtype": _dtype_head(proper.args[1]),
        "shape": [d if isinstance(d, int) else None for d in dims],
    }


def _describe_argument(tp: Type) -> dict[str, Any] | None:
    """``_describe_array``, and ``{lib: kind}`` for a value that is surely no array.

    The kinds are ``number``, ``scalar`` for a NumPy number, ``none`` and ``other``.
    """
    proper = get_proper_type(tp)
    if isinstance(proper, UnionType):
        found = [desc for item in proper.items if (desc := _describe_argument(item)) is not None]
        return next((desc for desc in found if "rank" not in desc), None)
    if isinstance(proper, NoneType):
        return {"lib": "none"}
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    elif isinstance(proper, TupleType):
        return {"lib": "other"}
    if isinstance(proper, Instance):
        if proper.type.fullname in _NUMBERS:
            return {"lib": "number"}
        if proper.type.fullname in _CONTAINERS:
            return {"lib": "other"}
        if proper.type.has_base("numpy.generic"):
            return {"lib": "scalar"}
    return _describe_array(proper)


def _resolve_target_node(
    plugin: Plugin, fullname: str, *, method: bool
) -> tuple[str, int] | None:
    """Return ``(mod_name, def_line)`` for a user function/method, else None."""
    if fullname.startswith(_SKIP_PREFIXES):
        return None
    try:
        if method:
            owner, _, attr = fullname.rpartition(".")
            if not owner or (attr.startswith("__") and attr.endswith("__")):
                return None
            sym = plugin.lookup_fully_qualified(owner)
            info = sym.node if sym is not None else None
            if not isinstance(info, TypeInfo):
                return None
            node: object = info.get_method(attr)
            mod_name = info.module_name
        else:
            sym = plugin.lookup_fully_qualified(fullname)
            node = sym.node if sym is not None else None
            mod_name = fullname.rpartition(".")[0]
        if isinstance(node, Decorator):
            node = node.func
        if isinstance(node, OverloadedFuncDef):
            return None
        if not isinstance(node, FuncDef):
            return None
        return mod_name, int(node.line)
    except Exception:
        _swallowed(None, "_resolve_target_node")
        return None


def _write_record(path: str, record: dict[str, Any]) -> None:
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        return


def export_jitted_call(ctx: MethodContext, func: FuncDef) -> None:
    """Record a call to an unannotated ``@jax.jit`` function when ``NUMTY_INFER_EXPORT`` is set."""
    export_path = infer_export_path()
    if export_path is None:
        return
    try:
        fullname = func.fullname
        if not fullname or fullname.startswith(_SKIP_PREFIXES):
            return
        mod_name = fullname.rpartition(".")[0]
        modules = getattr(ctx.api, "modules", None) or {}
        mod = modules.get(mod_name)
        def_file = str(getattr(mod, "path", "") or "")
        if not _is_project_file(def_file):
            return
        args_out: dict[str, dict[str, Any]] = {}
        arg_names = [a.variable.name for a in func.arguments]
        # Match positional/keyword actuals from MethodContext.arg_types/arg_names.
        flat_types = [tp for group in ctx.arg_types for tp in group]
        flat_names = [nm for group in ctx.arg_names for nm in group]
        pos_idx = 0
        for nm, tp in zip(flat_names, flat_types):
            if nm is not None:
                formal = nm
            elif pos_idx < len(arg_names):
                formal = arg_names[pos_idx]
                pos_idx += 1
            else:
                continue
            desc = _describe_argument(tp)
            if desc is not None:
                args_out[formal] = desc
        if args_out:
            caller_file = str(getattr(ctx.api, "path", "") or "")
            caller_line = int(getattr(ctx.context, "line", 0) or 0)
            _write_record(
                export_path,
                {
                    "kind": "call",
                    "target": fullname,
                    "def_file": os.path.abspath(def_file),
                    "def_line": int(func.line),
                    "caller_file": os.path.abspath(caller_file) if caller_file else "",
                    "caller_line": caller_line,
                    "args": args_out,
                    "ret": None,
                },
            )
    except Exception:
        _swallowed(ctx, "export_jitted_call")


def wrap_infer_export(
    plugin: Plugin,
    fullname: str,
    hook: Callable[..., Type] | None,
    *,
    method: bool = False,
) -> Callable[..., Type] | None:
    """Wrap ``hook`` passively to record call-site array types when ``NUMTY_INFER_EXPORT`` is set."""
    export_path = infer_export_path()
    if export_path is None:
        return hook
    target = _resolve_target_node(plugin, fullname, method=method)
    if target is None:
        return hook
    mod_name, def_line = target

    def observer(ctx: FunctionContext | MethodContext) -> Type:
        result = hook(ctx) if hook is not None else ctx.default_return_type
        try:
            modules = getattr(ctx.api, "modules", None) or {}
            mod = modules.get(mod_name)
            def_file = str(getattr(mod, "path", "") or "")
            if not _is_project_file(def_file):
                return result
            args_out: dict[str, dict[str, Any]] = {}
            for formal_name, actual_types in zip(ctx.callee_arg_names, ctx.arg_types):
                if not formal_name or not actual_types:
                    continue
                if len(actual_types) == 1:
                    desc = _describe_argument(actual_types[0])
                    if desc is not None:
                        args_out[formal_name] = desc
            ret_desc = _describe_array(result)
            if args_out or ret_desc is not None:
                caller_file = str(getattr(ctx.api, "path", "") or "")
                caller_line = int(getattr(ctx.context, "line", 0) or 0)
                _write_record(
                    export_path,
                    {
                        "kind": "call",
                        "target": fullname,
                        "def_file": os.path.abspath(def_file),
                        "def_line": def_line,
                        "caller_file": os.path.abspath(caller_file) if caller_file else "",
                        "caller_line": caller_line,
                        "args": args_out,
                        "ret": ret_desc,
                    },
                )
        except Exception:
            _swallowed(ctx, "infer_export_observer")
        return result

    return observer
