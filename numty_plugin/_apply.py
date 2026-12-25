"""_apply.py — np.apply_along_axis (issue 412), and the signatures of
np.moveaxis and np.rollaxis with their array argument's type put in.

Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from mypy.erasetype import erase_typevars
from mypy.expandtype import expand_type
from mypy.nodes import ARG_NAMED, ARG_POS, ARG_STAR, ARG_STAR2, CallExpr, Expression, RefExpr, TempNode
from mypy.plugin import FunctionContext, FunctionSigContext
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, ProperType, Type, TypeOfAny, TypeVarLikeType, TypeVarType,
    get_proper_type,
)

from ._callbind import _callsite_formula_return
from ._errors import _quiet_type, _swallowed
from ._dtypes import _WEAK_DEFAULT
from ._exprs import _EXPR_PREFIX, _iter_tvarlikes
from ._types import NDARRAY_FULLNAME, _ndarray_parts, _ndarray_type
from ._reshape import _construct_dtype, _fail_axis, _formal_pair, _normalize_axis, _parse_axis_arg, _weak_name
from ._reshape import _is_numpy_scalar


def _result_parts(ctx: FunctionContext, ret: Type) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of what `func1d` returns: an array, or a scalar with no dims."""
    parts = _ndarray_parts(ret)
    if parts is not None:
        return list(parts[0]), parts[1]
    weak = _weak_name(ret)
    if weak is not None:
        dtype = _construct_dtype(ctx, _WEAK_DEFAULT[weak])
        return ([], dtype) if dtype is not None else None
    if _is_numpy_scalar(ret):
        return [], ctx.api.named_generic_type("numpy.dtype", [ret])
    return None


def _argument(call: CallExpr, position: int, name: str) -> Expression | None:
    """The expression passed for a parameter, by position or by name."""
    for i, (kind, arg_name) in enumerate(zip(call.arg_kinds, call.arg_names)):
        if (kind == ARG_POS and i == position) or (kind == ARG_NAMED and arg_name == name):
            return call.args[i]
    return None


def apply_along_axis_signature_hook(ctx: FunctionSigContext) -> FunctionLike:
    """Plain items of `apply_along_axis` when the axis is out of range.

    The function hook reports the axis. With an overloaded `func1d`
    (`np.diag`) mypy cannot match either item of `apply_along_axis`
    once the report fails both, and adds `No overload variant` in its
    place; with plain items the first one matches and the report stands
    alone, as einsum does for its operands (issue 335).
    """
    sig = ctx.default_signature
    try:
        call = ctx.context
        if not isinstance(sig, CallableType) or not isinstance(call, CallExpr):
            return sig
        arr, axis = _argument(call, 2, "arr"), _argument(call, 1, "axis")
        if arr is None or axis is None:
            return sig
        parts = _ndarray_parts(_quiet_type(ctx, arr))
        axes = _parse_axis_arg((_quiet_type(ctx, axis), axis))
        if parts is None or not isinstance(axes, list) or len(axes) != 1:
            return sig
        if _normalize_axis(axes[0], len(parts[0])) is not None:
            return sig
        # The `*args`/`**kwargs` of `func1d` are a ParamSpec, which keeps
        # mypy from matching an item too: the item becomes plain, with Any
        # for `func1d` and for them.
        any_type = AnyType(TypeOfAny.explicit)
        arg_types = [
            any_type if i == 0 or kind in (ARG_STAR, ARG_STAR2) else tp
            for i, (tp, kind) in enumerate(zip(sig.arg_types, sig.arg_kinds))
        ]
        return sig.copy_modified(arg_types=arg_types, ret_type=erase_typevars(sig.ret_type), variables=[])
    except Exception:
        _swallowed(ctx, "apply_along_axis_signature_hook")
        return sig


def _in_callers_sizes(func: ProperType, row: Expression, ctx: FunctionContext) -> ProperType:
    """`func1d` with the formulas of its result (`-> F64["N-1"]`) in the sizes of the row.

    `check_call` runs no signature hook, which does that for a call by name.
    """
    if not isinstance(func, CallableType) or not func.arg_types:
        return func
    have = {v.fullname for v in func.variables}
    formulas: dict[str, TypeVarLikeType] = {
        tv.fullname: tv
        for tp in func.arg_types for tv in _iter_tvarlikes(tp)
        if tv.fullname.startswith(_EXPR_PREFIX) and tv.fullname not in have
    }
    func = func.copy_modified(variables=[*func.variables, *formulas.values()])
    args: list[list[Expression]] = [[row], *([] for _ in func.arg_types[1:])]
    return _callsite_formula_return(func, FunctionSigContext(args, func, ctx.context, ctx.api))


def apply_along_axis_function_hook(ctx: FunctionContext) -> Type:
    """np.apply_along_axis(func1d, axis, arr): the axis replaced by what func1d returns.

    numpy calls `func1d` on each 1-D slice along `axis` and puts the
    shape of its result where the axis was: a scalar drops the axis, a
    `(K,)` result puts K there, an `(N, N)` one two axes. The result is
    mypy's own type for a call of `func1d` on an array of the axis'
    size, so `np.diag` and a function of the caller's are read alike.
    Extra arguments for `func1d`, a call that does not type-check, or a
    result without a shape keep the stubs.
    """
    func = _formal_pair(ctx, "func1d")
    arr = _formal_pair(ctx, "arr")
    if func is None or arr is None or any(ctx.arg_types[3:]):
        return ctx.default_return_type
    parts = _ndarray_parts(arr[0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = list(parts[0]), parts[1]
    axes = _parse_axis_arg(_formal_pair(ctx, "axis"))
    if not isinstance(axes, list) or len(axes) != 1:
        return ctx.default_return_type
    ax = _normalize_axis(axes[0], len(dims))
    if ax is None:
        _fail_axis(ctx, "apply_along_axis axis", axes[0], dims)
        return ctx.default_return_type
    checker = getattr(ctx.api, "expr_checker", None)
    if checker is None:
        return ctx.default_return_type
    name = func[1].fullname if isinstance(func[1], RefExpr) else None
    row = TempNode(_ndarray_type(ctx, [dims[ax]], dtype), context=ctx.context)
    try:
        callee = _in_callers_sizes(get_proper_type(func[0]), row, ctx)
        with ctx.api.msg.filter_errors() as watcher:
            ret = checker.check_call(callee, [row], [ARG_POS], ctx.context, callable_name=name)[0]
    except Exception:
        _swallowed(ctx, "apply_along_axis_function_hook")
        return ctx.default_return_type
    if watcher.has_new_errors():
        return ctx.default_return_type
    out = _result_parts(ctx, ret)
    if out is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, dims[:ax] + out[0] + dims[ax + 1 :], out[1])


def axis_move_signature_hook(ctx: FunctionSigContext) -> FunctionLike:
    """np.moveaxis and np.rollaxis typed for the array actually passed (issue #187).

    The stubs return the argument's own type (`ArrayT`). mypy infers
    `ArrayT` from the expected result first, the moved shape, and then
    rejects the argument: a nested `np.moveaxis(np.moveaxis(t, 0, -1),
    -1, 0)` and `y: F64[5, 3] = np.moveaxis(t, 0, -1)` were errors.
    With the argument's type put in for `ArrayT` nothing is inferred
    from the context; the function hook moves the axes, and keeps that
    type where it cannot.
    """
    sig = ctx.default_signature
    try:
        if not isinstance(sig, CallableType) or len(sig.variables) != 1 or not ctx.args or len(ctx.args[0]) != 1:
            return sig
        var = sig.variables[0]
        formal = get_proper_type(sig.arg_types[0])
        if not isinstance(var, TypeVarType) or not isinstance(formal, TypeVarType) or formal.id != var.id:
            return sig
        actual = get_proper_type(_quiet_type(ctx, ctx.args[0][0]))
        if not (isinstance(actual, Instance) and actual.type.has_base(NDARRAY_FULLNAME)):
            return sig
        expanded = expand_type(sig, {var.id: actual})
        assert isinstance(expanded, CallableType)
        return expanded.copy_modified(variables=[])
    except Exception:
        _swallowed(ctx, "axis_move_signature_hook")
        return sig
