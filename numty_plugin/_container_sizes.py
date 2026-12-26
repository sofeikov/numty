"""_container_sizes.py — the sizes a call gets from an argument other than an array, and those a callable value gets.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Sequence

from mypy.constraints import SUPERTYPE_OF, infer_constraints
from mypy.nodes import ARG_STAR, ARG_STAR2, CallExpr, DictExpr, Expression, LambdaExpr, StrExpr
from mypy.plugin import FunctionSigContext, MethodSigContext
from mypy.typeops import get_all_type_vars
from mypy.types import (
    AnyType, CallableType, Instance, Overloaded, TupleType, Type, TypeAliasType, TypedDictType, TypeOfAny, TypeVarId,
    TypeVarType, UnionType, get_proper_type,
)

from shaperules.forms import PolyForm

from ._errors import _quiet_type
from ._exprs import _EXPR_PREFIX, _form_names, _iter_tvarlikes
from ._memo import expression_type
from ._types import _dim_value, _parts_or_unpack


def _values(formal: Type, expr: Expression) -> list[tuple[Type, Expression]]:
    """The items of a typed dict with their values, where `expr` is a display given for one, else the pair as it is.

    Alone, `{"a": x}` is a `dict[str, F64[K]]`, which says nothing about
    the `N` of the typed dict.
    """
    proper = get_proper_type(formal)
    members = proper.items if isinstance(proper, UnionType) else [proper]
    typed = [member for tp in members if isinstance(member := get_proper_type(tp), TypedDictType)]
    if not isinstance(expr, DictExpr) or len(typed) != 1:
        return [(formal, expr)]
    return [
        pair for key, value in expr.items if isinstance(key, StrExpr) and key.value in typed[0].items
        for pair in _values(typed[0].items[key.value], value)
    ]


def sizes_in_containers(
    sig: CallableType, bindings: dict[str, int | Type | PolyForm], ctx: FunctionSigContext | MethodSigContext
) -> dict[str, int | Type]:
    """The sizes that only an argument other than an array gives, for the names in the formulas of the return.

    `b: Box[N]`, `xs: list[F64[N]]`, `*xs: F64[N]`. mypy solves such a
    name itself where the return is `F64[N]`, and `F64["N-1"]` needs it
    here. Its own constraints are read, and a name for which they do not
    agree on one size stays unknown.
    """
    own = {v.fullname: v.id for v in sig.variables if isinstance(v, TypeVarType)}
    needed = {
        own[name] for tv in _iter_tvarlikes(sig.ret_type) if tv.fullname.startswith(_EXPR_PREFIX)
        for name in _form_names(tv) if name in own and name not in bindings
    }
    call = ctx.context
    starred = (
        {expr for expr, kind in zip(call.args, call.arg_kinds) if kind in (ARG_STAR, ARG_STAR2)}
        if isinstance(call, CallExpr) else set()
    )
    found: dict[str, int | Type | None] = {}
    for formal, exprs in zip(sig.arg_types, ctx.args):
        if isinstance(get_proper_type(formal), TypeVarType) or needed.isdisjoint(
            tv.id for tv in get_all_type_vars(formal)
        ):
            continue
        for part, expr in [pair for given in exprs for pair in _values(formal, given)]:
            if expr in starred or isinstance(expr, LambdaExpr):
                continue
            actual = get_proper_type(_quiet_type(ctx, expr))
            if isinstance(actual, Overloaded) or isinstance(actual, CallableType) and actual.variables:
                continue  # its names are its own
            named = {tv.fullname for tv in get_all_type_vars(actual)}
            for constraint in infer_constraints(part, actual, SUPERTYPE_OF):
                name = constraint.origin_type_var.fullname
                if constraint.type_var not in needed:
                    continue
                size = _dim_value(constraint.target)
                if isinstance(get_proper_type(constraint.target), AnyType):
                    size = AnyType(TypeOfAny.explicit)
                elif not isinstance(size, int) and not (isinstance(size, TypeVarType) and size.fullname in named):
                    size = None  # `int`, or a size of a base class written with a formula
                found[name] = size if found.setdefault(name, size) == size else None
    return {name: size for name, size in found.items() if size is not None}


def _named_outside_callables(tp: Type) -> set[TypeVarId]:
    """The sizes that a parameter names, but those of a callable in it (`f: Callable[[F64[N]], F64[N]] | None`)."""
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return set()
    proper = get_proper_type(tp)
    if isinstance(proper, (TupleType, UnionType)):
        parts: Sequence[Type] = proper.items
    elif isinstance(proper, Instance) and _parts_or_unpack(proper) is None:
        parts = proper.args
    else:
        return set() if isinstance(proper, CallableType) else {tv.id for tv in _iter_tvarlikes(proper)}
    return {name for part in parts for name in _named_outside_callables(part)}


def handed_sizes(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> set[str]:
    """The sizes in the parameters of a callable value that this call gives only sizes an array of the caller names.

    Another size (`f(np.zeros(3))`, `f(x[:half])`) is no evidence
    against the call: the callable may take any length.
    """
    named: set[TypeVarId] = set()
    for item in getattr(getattr(ctx.api, "scope", None), "stack", None) or []:
        tp = get_proper_type(getattr(item, "type", None))
        for arg in tp.arg_types if isinstance(tp, CallableType) else ():
            named |= _named_outside_callables(arg)
    handed: set[str] = set()
    other: set[str] = set()
    for formal, actuals in zip(sig.arg_types, ctx.args):
        want = (_parts_or_unpack(formal) or [[]])[0]
        for actual in actuals if want else ():
            have = (_parts_or_unpack(expression_type(ctx.api, actual)) or [[]])[0]
            for i, dim in enumerate(want):
                size = have[i] if len(have) == len(want) else None
                if isinstance(dim, TypeVarType):
                    fits = isinstance(size, TypeVarType) and {dim.id, size.id} <= named
                    (handed if fits else other).add(dim.fullname)
    return handed - other
