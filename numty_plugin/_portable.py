"""_portable.py — calls of a function written for any library, from code written for one.

`def norms(xp: Namespace, x: F64["n k"]) -> F64["n"]` is checked inside by
the Array API standard's rules, and its result is an array of the
library it was called with. mypy knows only the declaration, so
`norms(np, np.zeros((3, 4)))` would be a `numty.array_api.Array`, which
no NumPy function takes. `library_signature` puts the caller's library
in the signature for the length of the call: the arrays among the
arguments name it, and with none the module given as `xp` does. The
sizes are then checked and carried as for a function of that library.

A callback is read too: `def solve(xp, fun: Callable[[F64[k]], F64[k]],
x0: F64[k])` gives `fun` the caller's arrays. So is `partial(norms, np)`,
where mypy asks for no signature: `partial_hook` puts the library in when
the partial is made, and `partial_call_hook` when it is called.

Where the library's own array type holds no shape (array-api-strict's,
CuPy's), the arrays of the signature are `Any`: nothing is checked, and
nothing false is reported.

array-api-strict's own functions come in here too. They take and give
its one `Array` class, which holds no shape. A call with an array of
`numty.array_api` (`def f(x: F64["n k"]): return xp.sum(x, axis=0)`,
`xp` the module), and any call inside a function annotated with one, is a
call of `xp: Namespace`: `strict_module_signature` lets the array in and
`strict_module_hook` solves it. Any other call stays array-api-strict's
own.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

from mypy.argmap import map_actuals_to_formals
from mypy.expandtype import expand_type
from mypy.nodes import (
    Decorator, Expression, FuncDef, FuncItem, ListExpr, MypyFile, RefExpr, TupleExpr, TypeInfo, Var,
)
from mypy.plugin import AttributeContext, FunctionContext, FunctionSigContext, MethodContext, MethodSigContext
from mypy.plugins.functools import partial_call_callback, partial_new_callback
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, LiteralType, TupleType, Type, TypeAliasType, TypeOfAny, TypeVarId,
    TypeVarType, UnionType, get_proper_type,
)

from ._array_api import ArrayApiRouter, _is_object, named_item
from ._callsite import without_never
from ._errors import _quiet_type
from ._exprs import _EXPR_PREFIX, _form_names, _iter_tvarlikes
from ._jax import (
    ARRAY_API_MODULE, JAX_JIT, JAX_SCAN, MAPS, jitted_function, library_value_hook, mapped_function, scan_signature,
)
from ._library import (
    JAX_ARRAY_FULLNAME, JAX_BASE_FULLNAME, MLX_ARRAY_FULLNAME, MLX_BASE_FULLNAME, NAMESPACE_FULLNAME,
    NDARRAY_FULLNAME, STRICT_ARRAY_FULLNAME, STRICT_BASE_FULLNAME, TORCH_BASE_FULLNAME, TORCH_PARAMETER_FULLNAME,
    TORCH_TENSOR_FULLNAME,
)
from ._repairs import is_namespace_type
from ._reshape import _construct_dtype
from ._types import DTYPE_FULLNAME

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
_STRICT_DTYPE = "array_api_strict._dtypes.DType"

# Where mypy keeps the function of a `functools.partial`.
_PARTIAL = "__mypy_partial"

_AnyContext = FunctionSigContext | MethodSigContext | FunctionContext | MethodContext


def _class_of(info: TypeInfo) -> str | None:
    """The array class a type stands for, `_UNREAD` for another library's, None for no array."""
    for base in info.mro:
        found = _ARRAY_OF.get(base.fullname)
        if found is not None:
            return found
    if info.fullname.startswith(("numpy.", "builtins.")):
        return None  # a NumPy scalar has a shape and a dtype, and fits as it is
    return _UNREAD if info.get("shape") is not None and info.get("dtype") is not None else None


def _arrays_in(tp: Type, depth: int = 0, *, callbacks: bool = False) -> Iterator[Instance]:
    """The array types in an argument's type, those in a tuple, a list or a union included.

    With `callbacks`, also those a function in it takes and returns.
    """
    if depth > 6 or isinstance(tp, TypeAliasType) and tp.is_recursive:
        return
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        if _class_of(proper.type) is not None:
            yield proper
            return
        parts: Sequence[Type] = proper.args
    elif isinstance(proper, (TupleType, UnionType)):
        parts = proper.items
    elif callbacks and isinstance(proper, CallableType):
        parts = [*proper.arg_types, proper.ret_type]
    else:
        return
    for part in parts:
        yield from _arrays_in(part, depth + 1, callbacks=callbacks)


def _mentions_portable(tp: Type) -> bool:
    return any(array.type.fullname == STRICT_ARRAY_FULLNAME for array in _arrays_in(tp, callbacks=True))


def _module_class(ctx: _AnyContext, expr: Expression) -> str | None:
    """The array class of the module given as `xp`; None when `xp` is itself a `Namespace`."""
    if isinstance(expr, RefExpr) and isinstance(expr.node, MypyFile):
        return _MODULE_ARRAY.get(expr.node.fullname, _UNREAD)
    given = _quiet_type(ctx, expr)
    return None if given is None or is_namespace_type(given) else _UNREAD


def _class_info(api: Any, fullname: str) -> TypeInfo | None:
    module, _, name = fullname.rpartition(".")
    found = (getattr(api, "modules", None) or {}).get(module)
    sym = found.names.get(name) if found is not None else None
    return sym.node if sym is not None and isinstance(sym.node, TypeInfo) else None


def _mapped(tp: Type, change: Callable[[Instance], Type | None], *, returned: bool = True) -> Type:
    """`tp` with each class in it that `change` answers for replaced, in tuples, unions and lists too.

    So are those a callback takes, and those it returns if `returned`.
    """
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return tp

    def inner(parts: Sequence[Type]) -> list[Type]:
        return [_mapped(part, change, returned=returned) for part in parts]

    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        changed = change(proper)
        if changed is not None:
            return changed
        return tp if not proper.args else proper.copy_modified(args=inner(proper.args))
    if isinstance(proper, TupleType):
        return proper.copy_modified(items=inner(proper.items))
    if isinstance(proper, UnionType):
        return UnionType(inner(proper.items), proper.line, proper.column)
    if isinstance(proper, CallableType):
        ret = _mapped(proper.ret_type, change, returned=returned) if returned else proper.ret_type
        return proper.copy_modified(arg_types=inner(proper.arg_types), ret_type=ret)
    return tp


def _replaced(tp: Type, info: TypeInfo | None, *, result: bool = False) -> Type:
    """`tp` with each `numty.array_api.Array` made the class `info`, or `Any` when there is none.

    In a result, a NumPy array of no axes is `Any`: NumPy returns a
    scalar in its place from most functions. In a parameter, what a
    callback returns stays the protocol, which the library's arrays and
    a function written over `numty.array_api` both fit.
    """
    def change(array: Instance) -> Type | None:
        if array.type.fullname != STRICT_ARRAY_FULLNAME:
            return None
        shape = get_proper_type(array.args[0]) if len(array.args) == 2 else None
        scalar = result and isinstance(shape, TupleType) and not shape.items
        if info is None or scalar and info.fullname == NDARRAY_FULLNAME:
            return AnyType(TypeOfAny.special_form)
        return Instance(info, list(array.args), array.line, array.column)

    return _mapped(tp, change, returned=result or info is None)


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
    return _in_library(sig, ctx.args, ctx)


def _in_library(sig: CallableType, args: Sequence[Sequence[Expression]], ctx: _AnyContext) -> CallableType:
    """`library_signature` for the arguments each parameter gets."""
    portable = [_mentions_portable(tp) for tp in sig.arg_types]
    returns = _mentions_portable(sig.ret_type)
    if not returns and not any(portable):
        return sig
    classes: set[str] = set()
    named: set[str] = set()
    scalars: set[int] = set()
    for i, exprs in enumerate(args):
        for expr in exprs:
            if portable[i]:
                given = _quiet_type(ctx, expr)
                if given is not None and _is_numpy_scalar(given) and _takes_no_axes(sig.arg_types[i]):
                    scalars.add(i)
                elif given is not None:
                    classes.update(_class_of(array.type) or _UNREAD for array in _arrays_in(given))
            elif is_namespace_type(sig.arg_types[i]):
                module = _module_class(ctx, expr)
                if module is not None:
                    named.add(module)
    found = classes or named
    if not scalars and (not found or found == {STRICT_ARRAY_FULLNAME}):
        return sig  # called from another portable function
    # Arrays of two libraries in one call, or of one numty reads no shape from: Any.
    library = found.pop() if len(found) == 1 else NDARRAY_FULLNAME if not found else _UNREAD
    info = _class_info(ctx.api, library) if library else None
    formals = [
        AnyType(TypeOfAny.special_form) if i in scalars else _replaced(tp, info) if portable[i] else tp
        for i, tp in enumerate(sig.arg_types)
    ]
    return sig.copy_modified(arg_types=formals, ret_type=_replaced(sig.ret_type, info, result=True))


def _applied(sig: Type, ctx: FunctionContext | MethodContext, first: int) -> CallableType | None:
    """The function of a `partial` in the library of the arguments after `first`, None when nothing changes."""
    function = get_proper_type(sig)
    if not isinstance(function, CallableType):
        return None
    given = [
        (expr, kind, name)
        for exprs, kinds, names in zip(ctx.args[first:], ctx.arg_kinds[first:], ctx.arg_names[first:])
        for expr, kind, name in zip(exprs, kinds, names)
    ]
    formals = map_actuals_to_formals(
        [kind for _, kind, _ in given], [name for _, _, name in given], function.arg_kinds, function.arg_names,
        lambda i: _quiet_type(ctx, given[i][0]),
    )
    changed = _in_library(function, [[given[i][0] for i in actuals] for actuals in formals], ctx)
    return None if changed is function else changed


# Marks a `partial(jax.vmap, in_axes=...)` or a `partial(jax.jit, ...)` with the name of the function.
_OF = "__numty_partial_of"


def _open_formulas(function: CallableType, held: Expression, ctx: FunctionContext) -> CallableType:
    """`function` with each size that is a formula over its own names (`F64["m 2*k"]`) written as `Any`.

    The hook that solves formulas runs for a call by name. mypy applies
    a partial itself, and a formula is one fixed size to it, which no
    argument fits.
    """
    node = held.node if isinstance(held, RefExpr) else None
    func = node.func if isinstance(node, Decorator) else node or function.definition
    # A function at the top of a module has no name of a class or of a function around it.
    at_top = (
        isinstance(func, FuncDef) and not func.info
        and func.fullname.rpartition(".")[0] in getattr(ctx.api, "modules", ())
    )
    names = {v.fullname for v in function.variables}
    if isinstance(func, FuncDef) and func.info:
        names |= {v.fullname for v in func.info.defn.type_vars}
    env: dict[TypeVarId, Type] = {
        tv.id: AnyType(TypeOfAny.special_form)
        for part in (*function.arg_types, function.ret_type)
        for tv in _iter_tvarlikes(part)
        if tv.fullname.startswith(_EXPR_PREFIX) and (at_top or names & _form_names(tv))
    }
    # A name only the formulas mention is solved by nothing now.
    kept = {tv.id for tp in function.arg_types for tv in _iter_tvarlikes(tp)}
    loose = [v for v in function.variables if env and isinstance(v, TypeVarType) and v.id not in kept]
    env.update({v.id: AnyType(TypeOfAny.special_form) for v in loose})
    return expand_type(function, env) if env else function


def partial_hook(ctx: FunctionContext) -> Type:
    """`partial(norms, np)`: the function in NumPy's arrays, for mypy to apply."""
    held = ctx.args[0][0] if ctx.args and len(ctx.args[0]) == 1 else None
    name = held.fullname if isinstance(held, RefExpr) else None
    if held is not None and isinstance(taken := get_proper_type(ctx.arg_types[0][0]), CallableType):
        opened = scan_signature(taken) if name == JAX_SCAN else _open_formulas(taken, held, ctx)
        if opened is not taken:
            ctx = ctx._replace(arg_types=[[opened], *ctx.arg_types[1:]])
    made = partial_new_callback(ctx)
    if name is not None and (name in MAPS or name == JAX_JIT) and isinstance(made, Instance):
        return made.copy_with_extra_attr(_OF, LiteralType(name, ctx.api.named_generic_type("builtins.str", [])))
    return made


def partial_call_hook(ctx: MethodContext) -> Type:
    """`partial(norms, axis=1)(np, x)`: a call that names the library where the partial does not."""
    held = ctx.type.extra_attrs if isinstance(ctx.type, Instance) else None
    if held is not None and _PARTIAL in held.attrs and isinstance(ctx.type, Instance):
        changed = _applied(held.attrs[_PARTIAL], ctx, 0)
        if changed is not None:
            attrs = held.copy()
            attrs.attrs[_PARTIAL] = changed
            receiver = ctx.type.copy_modified()
            receiver.extra_attrs = attrs
            ctx = ctx._replace(type=receiver)
    made = without_never(partial_call_callback(ctx))
    of = get_proper_type(held.attrs[_OF]) if held is not None and _OF in held.attrs else None
    name = of.value if isinstance(of, LiteralType) else None
    if name == JAX_JIT:
        return jitted_function(ctx, get_proper_type(made))
    if isinstance(name, str) and name in MAPS:
        return mapped_function(ctx.api, made, MAPS[name])
    return library_value_hook(ctx._replace(default_return_type=made), hook=None)


def field_hook(hook: Callable[..., Type] | None) -> Callable[[AttributeContext], Type]:
    """`test(np, x).statistic`: the field of a named tuple as the call typed it, not as its class declares it."""

    def solved(ctx: AttributeContext) -> Type:
        found = ctx.default_attr_type if hook is None else hook(ctx)
        if not loads_array_api(ctx.api) or not _mentions_portable(found):
            return found
        name = getattr(ctx.context, "name", None)
        item = named_item(ctx.type, name) if isinstance(name, str) else None
        return found if item is None else item

    return solved


def dtype_signature(ctx: MethodSigContext) -> FunctionLike:
    """The signature of a function of `xp`, with a `dtype=` of type `object` let in.

    mypy joins `xp.float32` and `xp.complex64`, the values of one dict or
    the items of one list, to `object`. What it is then is not known.
    """
    sig = ctx.default_signature
    if not isinstance(sig, CallableType) or len(sig.arg_types) != len(ctx.args):
        return sig
    formals = list(sig.arg_types)
    for i, exprs in enumerate(ctx.args):
        if exprs and _names_dtype(formals[i]):
            joined = [tp for expr in exprs if _is_object(tp := _quiet_type(ctx, expr))]
            formals[i] = joined[0] if joined else formals[i]
    return sig if formals == sig.arg_types else sig.copy_modified(arg_types=formals)


def _names_dtype(tp: Type) -> bool:
    proper = get_proper_type(tp)
    if isinstance(proper, UnionType):
        return any(_names_dtype(item) for item in proper.items)
    return isinstance(proper, Instance) and proper.type.fullname == DTYPE_FULLNAME


def _in_portable_code(ctx: FunctionSigContext) -> bool:
    """Whether a call of array-api-strict is one of `xp: Namespace`.

    It is when an argument is an array of `numty.array_api` or its dtype,
    when one is asked for, and inside a function or a class annotated
    with one: `xp.zeros(x.shape, dtype=x.dtype)`.
    """
    contexts = getattr(ctx.api, "type_context", None) or [None]
    if contexts[-1] is not None and _mentions_portable(contexts[-1]):
        return True
    for expr in (expr for exprs in ctx.args for expr in exprs):
        for part in expr.items if isinstance(expr, (ListExpr, TupleExpr)) else [expr]:
            given = _quiet_type(ctx, part)
            if given is not None and (_mentions_portable(given) or _names_dtype(given)):
                return True
    for scope in getattr(getattr(ctx.api, "scope", None), "stack", ()):
        if isinstance(scope, FuncItem):
            declared: list[Type | None] = [scope.type]
        elif isinstance(scope, TypeInfo):
            declared = [sym.node.type for sym in scope.names.values() if isinstance(sym.node, Var)]
        else:
            continue
        if any(tp is not None and _mentions_portable(tp) for tp in declared):
            return True
    return False


def strict_module_signature(ctx: FunctionSigContext) -> FunctionLike:
    """The signature of a function of array-api-strict, over `numty.array_api` arrays in code annotated with them.

    Its `dtype: DType` is then `Any`: `x.dtype` of such an array is a
    `numpy.dtype`, a name for the element type.
    """
    sig = ctx.default_signature
    info = _class_info(ctx.api, STRICT_ARRAY_FULLNAME)
    if not isinstance(sig, CallableType) or info is None or not _in_portable_code(ctx):
        return sig
    any_type = AnyType(TypeOfAny.special_form)

    def change(tp: Instance) -> Type | None:
        if tp.type.fullname == STRICT_BASE_FULLNAME:
            return Instance(info, [any_type, any_type])
        return any_type if tp.type.fullname == _STRICT_DTYPE else None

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
        if not _mentions_portable(ctx.default_return_type):
            return ctx.default_return_type
        return solve(ctx._replace(arg_types=[
            [_named_dtype(ctx, tp, expr) for tp, expr in zip(types, exprs)]
            for types, exprs in zip(ctx.arg_types, ctx.args)
        ]))

    return solved


def _named_dtype(ctx: FunctionContext, tp: Type, expr: Expression) -> Type:
    """`xp.float32` of array-api-strict, whose type names no element type, as the `np.dtype` it stands for."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or proper.type.fullname != _STRICT_DTYPE or not isinstance(expr, RefExpr):
        return tp
    module, _, name = expr.fullname.rpartition(".")
    made = _construct_dtype(ctx, "numpy." + name) if module == "array_api_strict._dtypes" else None
    return tp if made is None else made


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
