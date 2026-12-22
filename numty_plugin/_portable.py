"""_portable.py — calls of a function written for any library, from code written for one.

`def norms(xp: Namespace, x: F64["n k"]) -> F64["n"]` is checked inside by
the Array API standard's rules, and its result is an array of the
library it was called with. mypy knows only the declaration, so
`norms(np, np.zeros((3, 4)))` would be a `numty.array_api.Array`, which
no NumPy function takes. `library_signature` puts the caller's library
in the signature for the length of the call: the arrays among the
arguments name it, and with none the module given as `xp` does. The
sizes are then checked and carried as for a function of that library.

Where the library's own array type holds no shape (array-api-strict's,
CuPy's), the arrays of the signature are `Any`: nothing is checked, and
nothing false is reported.

array-api-strict's own functions come in here too. They take and give
its one `Array` class, which holds no shape. A call with an array of
`numty.array_api` (`def f(x: F64["n k"]): return xp.sum(x, axis=0)`,
`xp` the module) is a call of `xp: Namespace`: `strict_module_signature`
lets the array in and `strict_module_hook` solves it. A call with
array-api-strict's own arrays alone stays its own.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from mypy.nodes import Expression, MypyFile, RefExpr, TypeInfo
from mypy.plugin import FunctionContext, FunctionSigContext, MethodSigContext
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, TupleType, Type, TypeAliasType, TypeOfAny, UnionType,
    get_proper_type,
)

from ._array_api import NAMESPACE_FULLNAME, ArrayApiRouter
from ._errors import _quiet_type
from ._jax import ARRAY_API_MODULE
from ._library import (
    JAX_ARRAY_FULLNAME, JAX_BASE_FULLNAME, MLX_ARRAY_FULLNAME, MLX_BASE_FULLNAME, NDARRAY_FULLNAME,
    STRICT_ARRAY_FULLNAME, TORCH_BASE_FULLNAME, TORCH_PARAMETER_FULLNAME, TORCH_TENSOR_FULLNAME,
)

# The class that holds the shape of each library's array, by the classes its arrays may have.
_ARRAY_OF = {
    NDARRAY_FULLNAME: NDARRAY_FULLNAME,
    JAX_ARRAY_FULLNAME: JAX_ARRAY_FULLNAME, JAX_BASE_FULLNAME: JAX_ARRAY_FULLNAME,
    TORCH_TENSOR_FULLNAME: TORCH_TENSOR_FULLNAME, TORCH_BASE_FULLNAME: TORCH_TENSOR_FULLNAME,
    TORCH_PARAMETER_FULLNAME: TORCH_TENSOR_FULLNAME,
    MLX_ARRAY_FULLNAME: MLX_ARRAY_FULLNAME, MLX_BASE_FULLNAME: MLX_ARRAY_FULLNAME,
    STRICT_ARRAY_FULLNAME: STRICT_ARRAY_FULLNAME,
}
# The same by the module given as `xp`.
_MODULE_ARRAY = {
    "numpy": NDARRAY_FULLNAME, "jax.numpy": JAX_ARRAY_FULLNAME, "torch": TORCH_TENSOR_FULLNAME,
    "mlx.core": MLX_ARRAY_FULLNAME, "array_api_compat.numpy": NDARRAY_FULLNAME,
    "array_api_compat.torch": TORCH_TENSOR_FULLNAME,
}
# A library whose arrays numty reads no shape from.
_UNREAD = ""


def _class_of(info: TypeInfo) -> str | None:
    """The array class a type stands for, `_UNREAD` for another library's, None for no array."""
    for base in info.mro:
        found = _ARRAY_OF.get(base.fullname)
        if found is not None:
            return found
    if info.fullname.startswith(("numpy.", "builtins.")):
        return None  # a NumPy scalar has a shape and a dtype, and fits as it is
    return _UNREAD if info.get("shape") is not None and info.get("dtype") is not None else None


def _arrays_in(tp: Type, depth: int = 0) -> Iterator[Instance]:
    """The array types in an argument's type, those in a tuple, a list or a union included."""
    if depth > 6 or isinstance(tp, TypeAliasType) and tp.is_recursive:
        return
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        if _class_of(proper.type) is not None:
            yield proper
            return
        for arg in proper.args:
            yield from _arrays_in(arg, depth + 1)
    elif isinstance(proper, (TupleType, UnionType)):
        for item in proper.items:
            yield from _arrays_in(item, depth + 1)


def _mentions_portable(tp: Type) -> bool:
    return any(array.type.fullname == STRICT_ARRAY_FULLNAME for array in _arrays_in(tp))


def _is_namespace(tp: Type) -> bool:
    proper = get_proper_type(tp)
    if isinstance(proper, UnionType):
        return any(_is_namespace(item) for item in proper.items)
    return isinstance(proper, Instance) and proper.type.fullname == NAMESPACE_FULLNAME


def _module_class(ctx: FunctionSigContext | MethodSigContext, expr: Expression) -> str | None:
    """The array class of the module given as `xp`; None when `xp` is itself a `Namespace`."""
    if isinstance(expr, RefExpr) and isinstance(expr.node, MypyFile):
        return _MODULE_ARRAY.get(expr.node.fullname, _UNREAD)
    given = _quiet_type(ctx, expr)
    return None if given is None or _is_namespace(given) else _UNREAD


def _class_info(api: Any, fullname: str) -> TypeInfo | None:
    module, _, name = fullname.rpartition(".")
    found = (getattr(api, "modules", None) or {}).get(module)
    sym = found.names.get(name) if found is not None else None
    return sym.node if sym is not None and isinstance(sym.node, TypeInfo) else None


def _mapped(tp: Type, change: Callable[[Instance], Type | None]) -> Type:
    """`tp` with each class in it that `change` answers for replaced, in tuples, unions and lists too."""
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return tp
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        changed = change(proper)
        if changed is not None:
            return changed
        return tp if not proper.args else proper.copy_modified(args=[_mapped(arg, change) for arg in proper.args])
    if isinstance(proper, TupleType):
        return proper.copy_modified(items=[_mapped(item, change) for item in proper.items])
    if isinstance(proper, UnionType):
        return UnionType([_mapped(item, change) for item in proper.items], proper.line, proper.column)
    return tp


def _replaced(tp: Type, info: TypeInfo | None, *, result: bool = False) -> Type:
    """`tp` with each `numty.array_api.Array` made the class `info`, or `Any` when there is none.

    In a result, a NumPy array of no axes is `Any`: NumPy returns a
    scalar in its place from most functions.
    """
    def change(array: Instance) -> Type | None:
        if array.type.fullname != STRICT_ARRAY_FULLNAME:
            return None
        shape = get_proper_type(array.args[0]) if len(array.args) == 2 else None
        scalar = result and isinstance(shape, TupleType) and not shape.items
        if info is None or scalar and info.fullname == NDARRAY_FULLNAME:
            return AnyType(TypeOfAny.special_form)
        return Instance(info, list(array.args), array.line, array.column)

    return _mapped(tp, change)


def _takes_no_axes(tp: Type) -> bool:
    """Whether an argument annotated `tp` may be an array of no axes: `F64[()]`, `Array[Any, Any]`."""
    for array in _arrays_in(tp):
        shape = get_proper_type(array.args[0]) if len(array.args) == 2 else None
        if isinstance(shape, AnyType) or isinstance(shape, TupleType) and not shape.items:
            return True
    return False


def _is_numpy_scalar(tp: Type) -> bool:
    proper = get_proper_type(tp)
    return isinstance(proper, Instance) and proper.type.has_base("numpy.generic")


def library_signature(sig: FunctionLike, ctx: FunctionSigContext | MethodSigContext) -> FunctionLike:
    """The signature of a function over `numty.array_api` arrays, in the array class of the call's library.

    `F64[()]` takes a NumPy scalar, what `np.sum(x)` returns: it has the
    shape, the dtype and the operators of an array of no axes.
    """
    if not isinstance(sig, CallableType) or len(sig.arg_types) != len(ctx.args):
        return sig
    portable = [_mentions_portable(tp) for tp in sig.arg_types]
    returns = _mentions_portable(sig.ret_type)
    if not returns and not any(portable):
        return sig
    classes: list[set[str]] = [set() for _ in sig.arg_types]
    named: set[str] = set()
    scalars: set[int] = set()
    for i, exprs in enumerate(ctx.args):
        for expr in exprs:
            if portable[i]:
                given = _quiet_type(ctx, expr)
                if given is not None and _is_numpy_scalar(given) and _takes_no_axes(sig.arg_types[i]):
                    scalars.add(i)
                elif given is not None:
                    classes[i].update(_class_of(array.type) or _UNREAD for array in _arrays_in(given))
            elif _is_namespace(sig.arg_types[i]):
                module = _module_class(ctx, expr)
                if module is not None:
                    named.add(module)
    found = set().union(*classes) or named
    if not scalars and (not found or found == {STRICT_ARRAY_FULLNAME}):
        return sig  # called from another portable function
    # Arrays of two libraries in one call, or of one numty reads no shape from: Any.
    library = found.pop() if len(found) == 1 else NDARRAY_FULLNAME if not found else _UNREAD
    info = _class_info(ctx.api, library) if library else None
    formals = [
        AnyType(TypeOfAny.special_form) if i in scalars else _replaced(tp, info) if classes[i] else tp
        for i, tp in enumerate(sig.arg_types)
    ]
    return sig.copy_modified(arg_types=formals, ret_type=_replaced(sig.ret_type, info, result=True))


def strict_module_signature(ctx: FunctionSigContext) -> FunctionLike:
    """The signature of a function of array-api-strict, over `numty.array_api` arrays when it is given one.

    Its `dtype: DType` is then `Any`: `x.dtype` of such an array is a
    `numpy.dtype`, a name for the element type.
    """
    sig = ctx.default_signature
    given = [_quiet_type(ctx, expr) for exprs in ctx.args for expr in exprs]
    info = _class_info(ctx.api, STRICT_ARRAY_FULLNAME)
    if not isinstance(sig, CallableType) or info is None or not any(
        tp is not None and _mentions_portable(tp) for tp in given
    ):
        return sig
    any_type = AnyType(TypeOfAny.special_form)

    def change(tp: Instance) -> Type | None:
        if tp.type.fullname == "array_api_strict._array_object.Array":
            return Instance(info, [any_type, any_type])
        return any_type if tp.type.fullname == "array_api_strict._dtypes.DType" else None

    return sig.copy_modified(
        arg_types=[_mapped(tp, change) for tp in sig.arg_types], ret_type=_mapped(sig.ret_type, change)
    )


def strict_module_hook(fullname: str, router: ArrayApiRouter) -> Callable[..., Type] | None:
    """The hook of a function of array-api-strict: that of `xp`'s, for a call `strict_module_signature` changed."""
    _, module, *_ = fullname.split(".")
    solve = router.function({"_linalg": "linalg.", "_fft": "fft."}.get(module, "") + fullname.rpartition(".")[2])
    if solve is None:
        return None

    def solved(ctx: FunctionContext) -> Type:
        return solve(ctx) if _mentions_portable(ctx.default_return_type) else ctx.default_return_type

    return solved


def is_array_namespace(fullname: str) -> bool:
    """Whether a function is `array_api_compat.array_namespace` or a copy of it (SciPy, scikit-learn have theirs)."""
    return fullname.rpartition(".")[2] == "array_namespace"


def array_namespace_hook(ctx: FunctionContext) -> Type:
    """`xp = array_namespace(x)`: the `Namespace` of `x`, for an array of `numty.array_api`."""
    if not any(_mentions_portable(tp) for group in ctx.arg_types for tp in group):
        return ctx.default_return_type
    info = _class_info(ctx.api, NAMESPACE_FULLNAME)
    return ctx.default_return_type if info is None else Instance(info, [])


def loads_array_api(api: Any) -> bool:
    """Whether `numty.array_api` is in the build, a module read from mypy's cache included."""
    return ARRAY_API_MODULE in (getattr(api, "modules", None) or ())
