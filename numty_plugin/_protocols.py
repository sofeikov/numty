"""_protocols.py — a user generic class against a protocol formal at a call
(issue 358). Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).

A formula size (`2*N+1`) is one type variable whose fullname spells the
formula. When mypy compares the members of `Merwe[Literal[4]]` with those
of `Pts[X]`, it puts the type arguments in for `N` and `X`, but neither
occurs in a formula's variables, so `2*N+1` is compared with `2*X+1` and
the call is refused. That comparison runs inside mypy's subtype check,
where a plugin has no hook. At a call the signature hook does it first:
it writes the class's names as the protocol's, formulas included, and
compares the members itself. When every member agrees, the formal is
written as the class with the formal's arguments in the places of the
protocol's names (`Pts[X]` becomes `Merwe[X]`). mypy matches that as
usual, so the call still binds `X`, and a different size is still
refused. A member that does not agree leaves the formal as it is.
"""
from __future__ import annotations

from mypy.expandtype import expand_type
from mypy.nodes import ARG_NAMED, ARG_NAMED_OPT, ARG_OPT, ARG_POS, TypeInfo
from mypy.plugin import FunctionSigContext, MethodSigContext
from mypy.subtypes import find_member, is_subtype
from mypy.typeops import get_all_type_vars
from mypy.types import (
    AnyType, CallableType, Instance, TupleType, Type, TypeOfAny, TypeVarId, TypeVarType, UnionType,
    get_proper_type,
)
from mypy.typevars import fill_typevars

from ._errors import _swallowed
from shaperules import forms as _sf
from ._forms import _as_name, _names, _substitute

from ._exprs import _EXPR_PREFIX, _expr_forms, _expr_ids, _expr_str, _form_of
from ._memo import expression_type

_SINGLE = (ARG_POS, ARG_OPT, ARG_NAMED, ARG_NAMED_OPT)


def _own_vars(info: TypeInfo) -> dict[TypeVarId, TypeVarType] | None:
    """A class's type variables by id; None when one is not a plain TypeVar."""
    out: dict[TypeVarId, TypeVarType] = {}
    for tv in info.defn.type_vars:
        if not isinstance(tv, TypeVarType):
            return None
        out[tv.id] = tv
    return out


def _pair_names(
    proto: Type,
    cls: Type,
    pvars: dict[TypeVarId, TypeVarType],
    cvars: dict[TypeVarId, TypeVarType],
    pairs: dict[TypeVarId, TypeVarType],
    depth: int = 0,
) -> bool:
    """Record the class's name in each place where the protocol member has one of its own bare.

    Walks the two types side by side. A class name that meets two
    protocol names gives no answer (False).
    """
    if depth > 8:
        return True
    p = get_proper_type(proto)
    c = get_proper_type(cls)
    if isinstance(p, TypeVarType) and isinstance(c, TypeVarType):
        if p.id in pvars and c.id in cvars:
            have = pairs.get(c.id)
            if have is not None and have.id != p.id:
                return False
            pairs[c.id] = pvars[p.id]
        return True
    subs: list[tuple[Type, Type]] = []
    if isinstance(p, CallableType) and isinstance(c, CallableType):
        if len(p.arg_types) == len(c.arg_types):
            subs.extend(zip(p.arg_types, c.arg_types))
        subs.append((p.ret_type, c.ret_type))
    elif isinstance(p, Instance) and isinstance(c, Instance) and p.type is c.type:
        subs.extend(zip(p.args, c.args))
    elif isinstance(p, TupleType) and isinstance(c, TupleType) and len(p.items) == len(c.items):
        subs.extend(zip(p.items, c.items))
    elif isinstance(p, UnionType) and isinstance(c, UnionType) and len(p.items) == len(c.items):
        subs.extend(zip(p.items, c.items))
    return all(_pair_names(a, b, pvars, cvars, pairs, depth + 1) for a, b in subs)


def _formula_names(tp: Type) -> set[str]:
    """The names inside the formula sizes of `tp`."""
    out: set[str] = set()
    for tv in get_all_type_vars(tp):
        form = _form_of(tv) if isinstance(tv, TypeVarType) else None
        if form is not None:
            out.update(_names(form))
    return out


def _renamed(
    cls_member: Type, by_name: dict[str, TypeVarType], env: dict[TypeVarId, Type], proto_member: Type
) -> Type | None:
    """`cls_member` with the class's names written as the protocol's, inside formulas too.

    `by_name` maps a class name's fullname to the protocol's variable and
    `env` the class name's id to it. A rewritten formula is the protocol
    member's own variable when it spells the same form, so the two
    compare as one; otherwise it is the form-keyed variable that every
    formula of that form shares. None when a formula turns into a number.
    """
    theirs = {
        tv.fullname: tv
        for tv in get_all_type_vars(proto_member)
        if isinstance(tv, TypeVarType) and tv.fullname.startswith(_EXPR_PREFIX)
    }
    names = {n: _sf.atom(v.fullname) for n, v in by_name.items()}
    targets = {v.fullname: v for v in by_name.values()}
    full_env = dict(env)
    for tv in get_all_type_vars(cls_member):
        form = _form_of(tv) if isinstance(tv, TypeVarType) else None
        if not isinstance(tv, TypeVarType) or form is None or tv.id in full_env:
            continue
        if not any(name in names for name in _names(form)):
            continue
        new_form = _substitute(form, names)
        if _sf.as_constant(new_form) is not None:
            return None
        single = _as_name(new_form)
        if single is not None:
            target = targets.get(single)
            if target is None:
                return None
            full_env[tv.id] = target
            continue
        fullname = f"{_EXPR_PREFIX}{new_form!r}"
        mine = theirs.get(fullname)
        if mine is None:
            vid = _expr_ids.get(fullname)
            if vid is None:
                vid = TypeVarId.new(0)
                _expr_ids[fullname] = vid
            _expr_forms[fullname] = new_form
            mine = TypeVarType(
                name=_expr_str(new_form),
                fullname=fullname,
                id=vid,
                values=[],
                upper_bound=tv.upper_bound,
                default=AnyType(TypeOfAny.from_omitted_generics),
                line=tv.line,
                column=tv.column,
            )
        full_env[tv.id] = mine
    return expand_type(cls_member, full_env)


def _class_for_protocol(actual: Instance, formal: Instance) -> Instance | None:
    """The formal `formal` (a protocol) written as the class of `actual`, or None.

    The class's names are paired with the protocol's where a member has
    them bare, then every protocol member of the class, with the
    class's names written as the protocol's (formulas too), must be a
    subtype of the protocol's. Only a protocol or a class whose members
    have a formula over those names is taken: elsewhere mypy's own
    check already holds.
    """
    proto_info, cls_info = formal.type, actual.type
    pvars = _own_vars(proto_info)
    cvars = _own_vars(cls_info)
    if not pvars or not cvars or len(formal.args) != len(pvars):
        return None
    self_p = fill_typevars(proto_info)
    self_c = fill_typevars(cls_info)
    if not isinstance(self_p, Instance) or not isinstance(self_c, Instance):
        return None
    members: list[tuple[Type, Type]] = []
    for name in proto_info.protocol_members:
        pm = find_member(name, self_p, self_p)
        cm = find_member(name, self_c, self_c)
        if pm is None or cm is None:
            return None
        members.append((pm, cm))
    pairs: dict[TypeVarId, TypeVarType] = {}
    for pm, cm in members:
        if not _pair_names(pm, cm, pvars, cvars, pairs):
            return None
    # Every protocol name must have a class name in its place, or the
    # class cannot carry the formal's argument for it.
    if {p.id for p in pairs.values()} != set(pvars):
        return None
    watched = {tv.fullname for tv in pvars.values()} | {tv.fullname for tv in cvars.values()}
    if not any(watched & (_formula_names(pm) | _formula_names(cm)) for pm, cm in members):
        return None
    by_name = {cvars[cid].fullname: target for cid, target in pairs.items()}
    env: dict[TypeVarId, Type] = dict(pairs)
    for pm, cm in members:
        renamed = _renamed(cm, by_name, env, pm)
        if renamed is None or not is_subtype(renamed, pm):
            return None
    position = {tv.id: i for i, tv in enumerate(proto_info.defn.type_vars) if isinstance(tv, TypeVarType)}
    args: list[Type] = []
    for tv, own in zip(cls_info.defn.type_vars, actual.args):
        target = pairs.get(tv.id)
        args.append(own if target is None else formal.args[position[target.id]])
    return actual.copy_modified(args=args)


def widen_protocol_formals(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> CallableType:
    """`sig` with each protocol formal whose argument's class agrees with it written as that class."""
    try:
        if len(ctx.args) != len(sig.arg_types):
            return sig
        arg_types = list(sig.arg_types)
        for i, formal in enumerate(sig.arg_types):
            proper = get_proper_type(formal)
            if (
                len(ctx.args[i]) != 1
                or sig.arg_kinds[i] not in _SINGLE
                or not isinstance(proper, Instance)
                or not proper.type.is_protocol
            ):
                continue
            actual = get_proper_type(expression_type(ctx.api, ctx.args[i][0]))
            if not isinstance(actual, Instance) or actual.type.is_protocol or not actual.args:
                continue
            widened = _class_for_protocol(actual, proper)
            if widened is not None:
                arg_types[i] = widened
        if all(new is old for new, old in zip(arg_types, sig.arg_types)):
            return sig
        return sig.copy_modified(arg_types=arg_types)
    except Exception:
        _swallowed(ctx, "widen_protocol_formals")
        return sig
