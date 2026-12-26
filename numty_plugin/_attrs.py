"""_attrs.py — attribute & generic method-signature substitution and scope safety (#128, #276, #560).

Extracted from `_hooks.py` to keep `_hooks.py` focused on dispatch.
Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence, Set
from functools import partial, wraps
from typing import Any

from mypy.constraints import SUPERTYPE_OF, infer_constraints
from mypy.expandtype import expand_type, expand_type_by_instance
from mypy.maptype import class_derivation_paths, map_instance_to_supertype
from mypy.nodes import ARG_STAR2, CallExpr, Decorator, FuncDef, NameExpr, OverloadedFuncDef, TypeInfo, Var
from mypy.plugin import AttributeContext, FunctionSigContext, MethodSigContext
from mypy.typeops import get_all_type_vars, make_simplified_union
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, LiteralType, ProperType, TupleType, Type, TypeAliasType, TypeOfAny,
    TypeVarId, TypeVarLikeType, TypeVarTupleType, TypeVarType, TypedDictType, UnionType, UnpackType, get_proper_type,
)
from mypy.typevars import fill_typevars
from shaperules import forms as _sf
from ._forms import _as_name, _names, _substitute
from shaperules.forms import PolyForm

from ._bindings import value_of_attribute_set_again
from ._callbind import _is_int_bound, _is_plain_int, _parts_with_int, _strip_optional
from ._errors import NUMTY_ANNOTATION, _quiet_type, _swallowed
from ._exprs import (
    _EXPR_PREFIX, _LATE_PREFIXES, _form_names, _form_of, _iter_tvarlikes, _materialize_dim, _normalize_ns, _ns_of_ctx,
    _resolve_dim,
)
from ._forms import _form_has_unknown, _forms_provably_ne, _is_single_site_fullname, _is_unknown_fullname
from ._library import _CARRIERS, _JOINED_SCALARS, is_array_class as _is_array_class
from ._memo import expression_type
from ._returns import _holder_key
from ._types import INT_FULLNAME, _dim_value, _parts_or_unpack
from ._unknowns import _HELD_MARK, _fresh_own_size, _fresh_unknown

_MemberContext = AttributeContext | FunctionSigContext | MethodSigContext


def _has_expr_var(tp: Type, seen: set[int] | None = None) -> bool:
    """Whether a type mentions a numty dim-expression var (issue #128)."""
    if seen is None:
        seen = set()
    if id(tp) in seen:
        return False
    seen.add(id(tp))
    proper = get_proper_type(tp)
    if isinstance(proper, TypeVarType):
        return proper.fullname.startswith(_EXPR_PREFIX)
    if isinstance(proper, TupleType):
        return any(_has_expr_var(item, seen) for item in proper.items)
    if isinstance(proper, Instance):
        return any(_has_expr_var(arg, seen) for arg in proper.args)
    if isinstance(proper, UnionType):
        return any(_has_expr_var(item, seen) for item in proper.relevant_items())
    if isinstance(proper, CallableType):
        return any(_has_expr_var(item, seen) for item in [*proper.arg_types, proper.ret_type])
    return False


def _subst_expr_dim(
    ctx: _MemberContext, dim: int | Type, mapping: dict[str, Type]
) -> int | Type | None:
    """An attribute or method-signature dim with class args substituted (#128, #560).

    Expression vars (`N+2`) are rewritten from their stored form; `N := 4`
    turns `N+2` into `6`, and `N+K` (where `K` is method-scoped) into
    `K+4`. Returns the original dim untouched when none of its names are
    in `mapping`, or None when a mapped arg cannot be substituted.
    """
    if isinstance(dim, int):
        return dim
    if not isinstance(dim, TypeVarType):
        return dim
    if not dim.fullname.startswith(_EXPR_PREFIX):
        return dim
    form = _form_of(dim)
    if form is None:
        return None
    values: dict[str, int | PolyForm] = {}
    for name in _names(form):
        if _is_unknown_fullname(name):
            continue
        actual = mapping.get(name)
        if actual is None:
            continue  # leave method-scoped or unrelated vars intact
        proper_actual = get_proper_type(actual)
        if isinstance(proper_actual, AnyType):
            return AnyType(TypeOfAny.explicit)
        if (
            isinstance(proper_actual, Instance)
            and proper_actual.type.fullname == INT_FULLNAME
            and proper_actual.last_known_value is None
        ):
            return proper_actual
        value = _dim_value(actual)
        if isinstance(value, int):
            values[name] = value
        elif isinstance(value, TypeVarType):
            values[name] = _form_of(value) or _sf.atom(value.fullname)
        else:
            return None
    if not values:
        return dim
    result = _substitute(form, values)
    fixed = _sf.as_constant(result)
    if fixed is not None:
        return fixed
    only = _as_name(result)
    if only is not None:
        # A single substituted var: return the real object, not a lookalike.
        for tp in mapping.values():
            proper = get_proper_type(tp)
            if isinstance(proper, TypeVarType) and proper.fullname == only:
                return proper
    return _materialize_dim(ctx, "attr", 0, result)


def _subst_attr_type(
    ctx: _MemberContext, tp: Type, mapping: dict[str, Type], keep: frozenset[str] = frozenset()
) -> Type | None:
    """Attribute or formal type with class args substituted, but not in the formulas of `keep`; None to bail."""
    proper = get_proper_type(tp)
    if isinstance(proper, TypeVarType):
        if not proper.fullname.startswith(_EXPR_PREFIX) or proper.fullname in keep:
            return proper
        dim = _subst_expr_dim(ctx, proper, mapping)
        if dim is None:
            return None
        if isinstance(dim, int):
            int_instance = ctx.api.named_generic_type(INT_FULLNAME, [])
            return LiteralType(dim, fallback=int_instance)
        return dim
    if isinstance(proper, UnpackType):
        inner = _subst_attr_type(ctx, proper.type, mapping, keep)
        if inner is None:
            return None
        return proper if inner is proper.type else UnpackType(inner, proper.line, proper.column)
    if isinstance(proper, TupleType):
        parts = proper.items
    elif isinstance(proper, Instance):
        parts = list(proper.args)
        if any(isinstance(arg, UnpackType) for arg in parts):
            return None
    elif isinstance(proper, UnionType):
        parts = list(proper.relevant_items())
    elif isinstance(proper, CallableType):
        parts = [*proper.arg_types, proper.ret_type]
    else:
        return proper
    items: list[Type] = []
    for part in parts:
        sub = _subst_attr_type(ctx, part, mapping, keep)
        if sub is None:
            return None
        items.append(sub)
    if items == parts and not isinstance(proper, UnionType):
        return proper
    return _rebuilt(ctx, proper, items)


def _rebuilt(ctx: _MemberContext, proper: Type, items: list[Type]) -> Type:
    """A tuple, a class, a function or a union with `items` for its parts."""
    if isinstance(proper, TupleType):
        has_any = any(isinstance(get_proper_type(i), AnyType) for i in items)
        has_int = any(
            isinstance(pi := get_proper_type(i), Instance)
            and pi.type.fullname == INT_FULLNAME
            and pi.last_known_value is None
            for i in items
        )
        fb = proper.partial_fallback
        if has_int and not has_any and isinstance(fb, Instance) and fb.type.fullname == "builtins.tuple":
            fb = ctx.api.named_generic_type("builtins.tuple", [ctx.api.named_generic_type(INT_FULLNAME, [])])
        return proper.copy_modified(items=items, fallback=fb)
    if isinstance(proper, Instance):
        return proper.copy_modified(args=items)
    if isinstance(proper, CallableType):
        return proper.copy_modified(arg_types=items[:-1], ret_type=items[-1])
    # UnionType has no copy_modified (it raised AttributeError here).
    return UnionType(items, proper.line, proper.column)


def _args_by_name(tvars: Sequence[TypeVarLikeType], args: Sequence[Type]) -> dict[str, Type] | None:
    """The type arguments `args` of a class, by the fullnames of its variables; a `*Ts` has its run as a tuple."""
    at = next((i for i, tvar in enumerate(tvars) if isinstance(tvar, TypeVarTupleType)), None)
    if at is None:
        return {tvar.fullname: arg for tvar, arg in zip(tvars, args)} if len(tvars) == len(args) else None
    behind = len(tvars) - at - 1
    end = len(args) - behind
    if end < at or any(isinstance(get_proper_type(arg), UnpackType) for arg in [*args[:at], *args[end:]]):
        return None
    run = tvars[at]
    assert isinstance(run, TypeVarTupleType)
    out: dict[str, Type] = {run.fullname: TupleType(list(args[at:end]), run.tuple_fallback)}
    out.update((tvar.fullname, arg) for tvar, arg in zip(tvars[:at], args[:at]))
    out.update((tvar.fullname, arg) for tvar, arg in zip(tvars[at + 1 :], args[end:]))
    return out


def _receiver_instance(tp: Type) -> Instance | None:
    """The class of a receiver: of a named tuple its own, of a type variable that of its bound."""
    base = get_proper_type(tp)
    if isinstance(base, TypeVarType):
        base = get_proper_type(base.upper_bound)
    if isinstance(base, TupleType):
        base = get_proper_type(base.partial_fallback)
    return base if isinstance(base, Instance) else None


def as_base(ctx: _MemberContext, receiver: Type, owner: TypeInfo) -> Instance | None:
    """A receiver as its base class `owner`, with the receiver's class arguments in the formulas; None to bail.

    A base class written with a formula (`class AR(Model[N, "N-1"])`)
    gives it in the names of the subclass. mypy puts an argument in for
    a plain name only, so each step to the base puts them in here.
    """
    base = _receiver_instance(receiver)
    if base is None or base.type is owner:
        return base
    for step in next(iter(class_derivation_paths(base.type, owner)), []):
        sizes = _args_by_name(base.type.defn.type_vars, base.args)
        parent = next((b for b in base.type.bases if b.type is step), None)
        if sizes is None or parent is None:
            return None
        args: list[Type] = []
        for arg in parent.args:
            size = _subst_declared(ctx, arg, arg, sizes)
            if size is None:
                return None
            args.append(size)
        base = parent.copy_modified(args=args)
    return base if base.type is owner else None


def _member_sizes(
    ctx: _MemberContext, receiver: Type, name: str
) -> dict[str, Type] | None:
    """The receiver's class arguments, by the TypeVars of the class that declares the member `name`."""
    base = _receiver_instance(receiver)
    if base is None:
        return None
    owner = next((info for info in base.type.mro if name in info.names), base.type)
    held = as_base(ctx, base, owner)
    return (_args_by_name(owner.defn.type_vars, held.args) or None) if held is not None else None


def base_has_formula(info: TypeInfo, name: str) -> bool:
    """Whether the class `info` gets the member `name` from a base class written with a formula (`Model[N, "N-1"]`)."""
    if name in info.names:
        return False
    return any(_has_expr_var(arg) for cls in info.mro for base in cls.bases for arg in base.args)


def _subst_declared(
    ctx: _MemberContext, declared: Type, given: Type, sizes: dict[str, Type]
) -> Type | None:
    """`given`, mypy's type of a member, with the class arguments put in the formulas of its declaration.

    mypy has put the arguments in for the plain names. A formula in
    `given` is one of the declaration (`y: F64["N-1"]`, to be put in
    terms of the argument) or an argument itself (`x: F64[N]` of a
    `P["N-1"]`, right as it is), and over one TypeVar the two are the
    same type. So the declaration, walked beside `given`, says which.
    None to bail.
    """
    want, have = get_proper_type(declared), get_proper_type(given)
    if isinstance(have, AnyType):
        return given
    if isinstance(want, TypeVarType):
        if want.fullname.startswith(_EXPR_PREFIX):
            return _subst_attr_type(ctx, want, sizes)
        return sizes.get(want.fullname, given)
    parts: tuple[list[Type], list[Type]] | None = None
    if isinstance(want, TupleType) and isinstance(have, TupleType):
        parts = want.items, have.items
    elif isinstance(want, Instance) and isinstance(have, Instance):
        if want.type is have.type:
            parts = list(want.args), list(have.args)
    elif isinstance(want, UnionType) and isinstance(have, UnionType):
        parts = want.items, have.items
    elif isinstance(want, CallableType) and isinstance(have, CallableType):
        parts = [*want.arg_types, want.ret_type], [*have.arg_types, have.ret_type]
    if parts is None:
        return given if not _has_expr_var(have) else _subst_attr_type(ctx, given, sizes, _formula_names(sizes))
    wants, haves = parts
    at = next((i for i, item in enumerate(wants) if isinstance(get_proper_type(item), UnpackType)), None)
    run: list[Type] = []
    if at is not None and len(haves) >= len(wants) - 1:
        # The run a `*Ts` stands for is the argument, right as it is.
        end = len(haves) - (len(wants) - at - 1)
        run, haves = haves[at:end], [*haves[:at], *haves[end:]]
        wants = [*wants[:at], *wants[at + 1 :]]
    if len(wants) != len(haves):
        return _subst_attr_type(ctx, given, sizes, _formula_names(sizes))
    items: list[Type] = []
    for w, h in zip(wants, haves):
        sub = _subst_declared(ctx, w, h, sizes)
        if sub is None:
            return None
        items.append(sub)
    if all(new is old or new == old for new, old in zip(items, haves)):
        return given
    return _rebuilt(ctx, have, items if at is None else [*items[:at], *run, *items[at:]])


def fields_with_args(tp: Type, inside: frozenset[TypeInfo] = frozenset()) -> Type:
    """A `Row[K]` with unknown sizes for the formulas over `N` in the fields of `Row[N]`, for a typed dict too.

    mypy keeps the fields in the type and puts an argument in for a plain
    name only, and an unpack, an index and a typed dict's item read them
    with no hook: `F64["N-1"]` stayed the `N-1` of the class. A `K-1`
    here would be one more type variable, which mypy does not solve from
    a `Row[Literal[5]]`: it reads the arguments of the two. `row.b` has a
    hook, and gives `K-1`.
    """
    proper = get_proper_type(tp)
    held = _fields_class(proper)
    if held is None or held.type in inside:
        return tp
    whole = held.type.tuple_type if isinstance(proper, TupleType) else held.type.typeddict_type
    sizes = _args_by_name(held.type.defn.type_vars, held.args) or {}
    put = _renamed(sizes)
    if whole is None or not put:
        return tp
    fields = _parts(whole)
    again = partial(fields_with_args, inside=inside | {held.type})
    opened = [_with_unknown(field, put) for field in fields]
    items = [_in_containers(expand_type_by_instance(field, held), again) for field in opened]
    changed = any(new is not old for new, old in zip(opened, fields)) or any(
        new is not old for new, old in zip(items, _parts(proper))
    )
    return _with_parts(proper, items) if changed else tp


def alias_with_args(tp: Type) -> Type:
    """An `Edges[K]` with unknown sizes for the formulas over `A` in `type Edges[A] = tuple[F64[A], F64["A+1"]]`.

    mypy puts an argument in for a plain name only: see `fields_with_args`.
    """
    if not isinstance(tp, TypeAliasType) or tp.alias is None:
        return tp
    sizes = _args_by_name(tp.alias.alias_tvars, tp.args) or {}
    put = _renamed(sizes)
    return _with_unknown(get_proper_type(tp), put) if put else tp


def _renamed(sizes: dict[str, Type]) -> set[str]:
    """The names whose argument is not the name itself."""
    return {
        name for name, arg in sizes.items()
        if not (isinstance(size := get_proper_type(arg), TypeVarType) and size.fullname == name)
    }


def _fields_class(proper: ProperType) -> Instance | None:
    """The class of a named tuple or a typed dict."""
    if isinstance(proper, TypedDictType):
        return proper.fallback
    if isinstance(proper, TupleType) and proper.partial_fallback.type.tuple_type is not None:
        return proper.partial_fallback
    return None


def _parts(proper: ProperType) -> list[Type]:
    if isinstance(proper, TypedDictType):
        return list(proper.items.values())
    if isinstance(proper, (TupleType, UnionType)):
        return proper.items
    return list(proper.args) if isinstance(proper, Instance) else []


def _with_parts(proper: ProperType, parts: list[Type]) -> Type:
    if isinstance(proper, TypedDictType):
        return proper.copy_modified(item_types=parts)
    if isinstance(proper, TupleType):
        return proper.copy_modified(items=parts)
    return proper.copy_modified(args=parts) if isinstance(proper, Instance) else UnionType(parts)


def _in_containers(tp: Type, change: Callable[[Type], Type], seen: frozenset[TypeAliasType] = frozenset()) -> Type:
    """`tp` with `change` applied to each named tuple and typed dict in its unions, tuples and class arguments."""
    if isinstance(tp, TypeAliasType):
        if tp in seen:
            return tp  # an alias that names itself
        seen |= {tp}
    proper = get_proper_type(tp)
    if _fields_class(proper) is not None:
        return change(tp)
    if isinstance(proper, Instance) and _is_array_class(proper.type.fullname):
        return tp
    parts = _parts(proper)
    changed = [_in_containers(part, change, seen) for part in parts]
    return tp if all(new is old for new, old in zip(changed, parts)) else _with_parts(proper, changed)


def _with_unknown(tp: Type, names: set[str] | None = None) -> Type:
    """`tp` with `Any` for its formulas, or for those over one of `names`."""
    env: dict[TypeVarId, Type] = {
        tv.id: AnyType(TypeOfAny.special_form) for tv in _iter_tvarlikes(tp)
        if tv.fullname.startswith(_EXPR_PREFIX) and (names is None or not names.isdisjoint(_form_names(tv)))
    }
    return expand_type(tp, env) if env else tp


def with_open_fields(sig: CallableType) -> CallableType:
    """A signature whose parameters have unknown sizes for the formulas of a named tuple's or a typed dict's fields.

    The arguments of a `Row[N]` say what its fields are, and mypy solves
    `N` from them alone.
    """

    def opened(tp: Type) -> Type:
        proper = get_proper_type(tp)
        fields = _parts(proper)
        items = [_with_unknown(field) for field in fields]
        return tp if all(new is old for new, old in zip(items, fields)) else _with_parts(proper, items)

    formals = [_in_containers(tp, opened) for tp in sig.arg_types]
    if all(new is old for new, old in zip(formals, sig.arg_types)):
        return sig
    return sig.copy_modified(arg_types=formals)


def _formula_names(sizes: dict[str, Type]) -> frozenset[str]:
    """The formulas among the class arguments, by fullname."""
    return frozenset(
        tv.fullname for arg in sizes.values() for tv in _iter_tvarlikes(arg) if tv.fullname.startswith(_EXPR_PREFIX)
    )


def _declared_type(receiver: Type, name: str) -> Type | None:
    """The type the class of the receiver declares for its member `name`, a property's by its getter."""
    base = _receiver_instance(receiver)
    member = base.type.get(name) if base is not None else None
    node = member.node if member is not None else None
    if isinstance(node, OverloadedFuncDef) and node.is_property and node.items:
        node = node.items[0]
    if isinstance(node, Decorator) and node.var.is_property:
        getter = get_proper_type(node.func.type)
        return getter.ret_type if isinstance(getter, CallableType) else None
    if isinstance(node, Decorator):
        return node.var.type
    return node.type if isinstance(node, (Var, FuncDef)) else None


def _apart(sig: CallableType, sizes: dict[str, Type], declared: CallableType | None) -> dict[str, TypeVarType]:
    """New names for the method's own sizes that share one with the receiver's arguments, by fullname.

    `def outer(self, w: F64[K]) -> F64[N, K]` called on a `P[K]`: the
    method's `K` is not the caller's, and the call checks and formulas
    know a size by its fullname.
    """
    taken = {name for arg in sizes.values() for tv in _iter_tvarlikes(arg) for name in _form_names(tv)}
    owner = getattr(sig.definition, "fullname", None) or ""
    own_ids = {v.id for v in sig.variables}
    out: dict[str, TypeVarType] = {}

    def renamed(name: str, tv: TypeVarType, vid: TypeVarId) -> TypeVarType:
        fullname = f"{_LATE_PREFIXES[0]}call.{owner}.{name}"
        return TypeVarType(name, fullname, vid, [], tv.upper_bound, tv.default, line=tv.line, column=tv.column)

    for tp in [*sig.arg_types, sig.ret_type]:
        for tv in _iter_tvarlikes(tp):
            if not isinstance(tv, TypeVarType) or tv.values or tv.fullname not in taken or tv.fullname in out:
                continue
            if tv.id in own_ids or (owner and _normalize_ns(tv.id.namespace) == owner):
                out[tv.fullname] = renamed(tv.name, tv, tv.id)
    if declared is None or "@" in owner or "." not in owner:
        # A local class also sees the names of the functions around it.
        return out
    for tp in [*declared.arg_types, declared.ret_type]:
        for tv in _iter_tvarlikes(tp):
            if not isinstance(tv, TypeVarType) or not tv.fullname.startswith(_EXPR_PREFIX):
                continue
            for name in _form_names(tv):
                if name in taken and name not in sizes and name not in out:
                    out[name] = renamed(name.rsplit(".", 1)[-1], tv, TypeVarId.new(0))
    return out


def _may_be(size: int | Type, formula: TypeVarType) -> bool:
    """Whether `size` may be the size `formula`: it is an unknown, an `int`, or a formula over the same names."""
    if isinstance(size, int):
        return False
    given, wanted = _resolve_dim(size), _form_of(formula)
    if given is None or wanted is None:
        return True
    if given == wanted:
        return False
    if _form_has_unknown(given) or _form_has_unknown(wanted):
        return True
    return set(_names(given)) == set(_names(wanted)) and not _forms_provably_ne(given, wanted)


def _mentions_open_size(tp: Type) -> bool:
    """Whether an array in `tp` has an unknown size, or an `int` one."""
    proper = get_proper_type(tp)
    if isinstance(proper, Instance) and _is_array_class(proper.type.fullname) and proper.args:
        shape = get_proper_type(proper.args[0])
        dims = shape.items if isinstance(shape, TupleType) else [shape]
        return any(_is_plain_int(d) or any(map(_is_unknown_fullname, _type_names(d))) for d in dims)
    if isinstance(proper, Instance):
        return any(map(_mentions_open_size, proper.args))
    if isinstance(proper, (TupleType, UnionType)):
        return any(map(_mentions_open_size, proper.items))
    return False


def _type_names(tp: Type) -> set[str]:
    return {name for tv in _iter_tvarlikes(tp) for name in _form_names(tv)}


def _holds_function(
    tp: Type, inside: bool = False, names: Set[str] | None = None, seen: frozenset[Type] = frozenset()
) -> bool:
    """Whether `tp` is or holds a function; `inside` asks for one in a container.

    With `names`, the sizes of a class, only a function whose result has
    a formula or one of these sizes counts.
    """
    proper = get_proper_type(tp)
    if isinstance(proper, CallableType):
        result = proper.ret_type
        return not inside and (names is None or _has_expr_var(result) or not names.isdisjoint(_type_names(result)))
    if proper in seen:
        return False
    seen |= {proper}
    if isinstance(proper, UnionType):
        return any(_holds_function(item, inside, names, seen) for item in proper.items)
    held = proper.args if isinstance(proper, Instance) else proper.items if isinstance(proper, TupleType) else ()
    return any(_holds_function(item, False, names, seen) for item in held)


def _with_open_sizes(ctx: MethodSigContext, formals: list[Type], fixed: set[str]) -> list[Type]:
    """The parameters, with `Any` for a formula of `fixed` where the size of the argument is not known to be another.

    The receiver gives a formula of `fixed` its size, so an argument of
    another size is an error. An unknown size may be the right one.
    """
    out = list(formals)
    for i, formal in enumerate(formals):
        held = {tv.id: tv for tv in _iter_tvarlikes(formal) if tv.fullname in fixed and isinstance(tv, TypeVarType)}
        if not held or i >= len(ctx.args):
            continue
        wanted = _parts_or_unpack(_strip_optional(formal))
        env: dict[TypeVarId, Type] = {}
        for expr in ctx.args[i]:
            actual = expression_type(ctx.api, expr)
            given = _parts_or_unpack(_strip_optional(actual)) or _parts_with_int(_strip_optional(actual))
            if wanted is None or given is None or len(wanted[0]) != len(given[0]):
                if _mentions_open_size(actual):
                    env.update((vid, AnyType(TypeOfAny.special_form)) for vid in held)
                continue
            for want, size in zip(wanted[0], given[0]):
                if isinstance(want, TypeVarType) and want.id in held and _may_be(size, want):
                    env[want.id] = AnyType(TypeOfAny.special_form)
        if env:
            out[i] = expand_type(formal, env)
    return out


def _subst_method_sig(ctx: MethodSigContext, sig: CallableType, name: str) -> tuple[CallableType, set[str]]:
    """Substitute receiver class args into expr dims in a generic method's signature (#560).

    `PadLayer(Generic[I, O])` with `def forward(self, x: F64[batch, "I+2"]) -> F64[batch, "O+2"]`
    called on `PadLayer[Literal[3], Literal[4]]` rewrites `"I+2"` -> `Literal[5]` and
    `"O+2"` -> `Literal[6]` before late-bound variables are collected.

    Also the fullnames of the formulas that are sizes of the caller's
    now, so none for the call to solve.
    """
    sizes = _member_sizes(ctx, ctx.type, name)
    if not sizes:
        return sig, set()
    try:
        node = sig.definition
        declared = get_proper_type(node.type if isinstance(node, FuncDef) else _declared_type(ctx.type, name))
        if not isinstance(declared, CallableType) or len(declared.arg_types) - len(sig.arg_types) not in (0, 1):
            declared = None
        apart = _apart(sig, sizes, declared)
        if not apart and not any(_has_expr_var(t) for t in [*sig.arg_types, sig.ret_type]):
            return sig, set()
        given = [*sig.arg_types, sig.ret_type]
        if apart:
            env: dict[TypeVarId, Type] = {tv.id: tv for tv in apart.values()}
            given = [expand_type(tp, env) for tp in given]
        # A bound `self` is not in `sig`.
        wants = [*declared.arg_types, declared.ret_type][-len(given):] if declared is not None else given
        names: dict[str, Type] = {**apart, **sizes}
        out: list[Type] = []
        left: set[str] = set()
        for want, have in zip(wants, given):
            if len(out) < len(given) - 1 and _holds_function(want, names=sizes.keys()):
                # mypy solves no `N+1` of a function that is given, so
                # its formulas are compared as they are declared.
                out.append(have)
                left.update(tv.fullname for tv in _iter_tvarlikes(have))
                continue
            sub = (
                _subst_declared(ctx, want, have, names)
                if want is not have
                else _subst_attr_type(ctx, have, names, _formula_names(sizes))
            )
            out.append(have if sub is None else sub)
            for tv in _iter_tvarlikes(want):
                # A formula over a name of the method's own stays one to solve.
                if tv.fullname.startswith(_EXPR_PREFIX) and not _form_names(tv) <= sizes.keys():
                    got = _subst_attr_type(ctx, tv, names)
                    if got is not None:
                        left.update(t.fullname for t in _iter_tvarlikes(got))
        fixed = {tv.fullname for tp in out for tv in _iter_tvarlikes(tp) if tv.fullname.startswith(_EXPR_PREFIX)} - left
        by_id = {tv.id: tv for tv in apart.values()}
        variables = [by_id.get(v.id, v) for v in sig.variables if v.fullname not in fixed]
        formals = _with_open_sizes(ctx, out[:-1], fixed) if fixed else out[:-1]
        return sig.copy_modified(arg_types=formals, ret_type=out[-1], variables=variables), fixed
    except Exception:
        _swallowed(ctx, "_subst_method_sig")
        return sig, set()


def _receiver_holder(ctx: AttributeContext) -> tuple[str, str] | None:
    """`(var_name, holder_key)` when the attribute receiver is a plain variable (`c.xs`)."""
    receiver = getattr(ctx.context, "expr", None)
    if isinstance(receiver, NameExpr) and receiver.name:
        tree = getattr(ctx.api, "tree", None)
        hkey = _holder_key(getattr(tree, "path", None), ctx.context.line, receiver.name)
        if hkey is not None:
            return (receiver.name, hkey)
    return None


def _is_size_or_dtype(tv: TypeVarType) -> bool:
    """Whether a type variable may stand in an array type: bound to `int` or to a numpy scalar type."""
    bounds = [get_proper_type(tp) for tp in tv.values or [tv.upper_bound]]
    return _is_int_bound(tv) or all(isinstance(tp, Instance) and tp.type.has_base("numpy.generic") for tp in bounds)


def _own_sizes_unknown(ctx: AttributeContext, default: Type, name: str) -> Type:
    """A property's type with the sizes only its getter names made unknown (issue 276)."""
    try:
        if next(_iter_tvarlikes(default), None) is None:
            return default
        base = get_proper_type(ctx.type)
        members = [get_proper_type(item) for item in base.relevant_items()] if isinstance(base, UnionType) else [base]
        own: dict[str, int] = {}
        classes: set[str] = set()
        for inst in members:
            if not isinstance(inst, Instance):
                continue
            member = inst.type.get(name)
            node = member.node if member is not None else None
            if isinstance(node, OverloadedFuncDef) and node.items:
                node = node.items[0]
            if not isinstance(node, Decorator) or not node.var.is_property:
                continue
            getter = get_proper_type(node.func.type)
            if not isinstance(getter, CallableType):
                continue
            classes.add(inst.type.fullname)
            for index, v in enumerate(getter.variables):
                if isinstance(v, TypeVarType) and _is_size_or_dtype(v):
                    own.setdefault(v.fullname, index)
        if not own:
            return default
        owner = "|".join(sorted(classes))
        holder = _receiver_holder(ctx)
        env: dict[TypeVarId, Type] = {}
        for tv in _iter_tvarlikes(default):
            if isinstance(tv, TypeVarType) and tv.fullname in own and not tv.id.namespace and tv.id not in env:
                if holder is None:
                    env[tv.id] = _fresh_unknown(ctx, "property", own[tv.fullname])
                else:
                    env[tv.id] = _fresh_own_size(ctx, tv.name, f"{owner}::{tv.fullname}", holder)
        if not env:
            return default
        return expand_type(default, env)
    except Exception:
        _swallowed(ctx, "_own_sizes_unknown")
        return default


def _isolate_attr_leaks(ctx: AttributeContext, tp: Type, attr_name: str) -> Type:
    """Catch method-scoped dim leaks and isolate single-site `?U`s across instances (#560).

    1. When a non-generic class stores a method-scoped dim on `self.w` in `__init__`
       and another method reads `self.w`, `inp@__init__` is NOT the caller's `inp`.
       Report a diagnostic suggesting `Generic[...]` and replace the escaped dim
       with an instance-scoped unknown so downstream checks never vacuously match.
    2. When an attribute holds a single-site `?U` minted in `__init__` (`self.sel = x[x > 0]`),
       scope it to the receiver variable (`p1.sel` vs `p2.sel` become distinct sizes).
    """
    try:
        if next(_iter_tvarlikes(tp), None) is None:
            return tp
        base = get_proper_type(ctx.type)
        if not isinstance(base, Instance):
            return tp
        cur_ns = _ns_of_ctx(ctx)
        class_tvar_names = {
            v.fullname for v in base.type.defn.type_vars if isinstance(getattr(v, "fullname", None), str)
        }
        cls_fullname = base.type.fullname
        cls_prefix = cls_fullname + "."
        holder = _receiver_holder(ctx)

        leaked_names: list[str] = []
        leaked_from: str = ""
        env: dict[TypeVarId, Type] = {}
        idx = 0
        for tv in _iter_tvarlikes(tp):
            if not isinstance(tv, TypeVarType) or tv.id in env or not _is_size_or_dtype(tv):
                continue
            if tv.fullname.startswith(_EXPR_PREFIX):
                continue
            # Single-site `?U` stored on an attribute: isolate per receiver instance.
            if _is_unknown_fullname(tv.fullname):
                if _is_single_site_fullname(tv.fullname):
                    if holder is None:
                        env[tv.id] = _fresh_unknown(ctx, "attr_u", idx)
                    else:
                        env[tv.id] = _fresh_own_size(
                            ctx, tv.name, f"{_HELD_MARK}{cls_fullname}.{attr_name}::{tv.fullname}", holder
                        )
                    idx += 1
                continue
            # Method-scoped dim bound in a method of this class (e.g. `__init__`)
            # escaping into another method or external caller.
            tv_ns = _normalize_ns(getattr(tv.id, "namespace", "") or "")
            if (
                tv.id.raw_id < 0
                and tv_ns.startswith(cls_prefix)
                and tv_ns != cur_ns
                and tv.fullname not in class_tvar_names
            ):
                short = tv.name
                if short not in leaked_names:
                    leaked_names.append(short)
                if not leaked_from:
                    leaked_from = tv_ns.rsplit(".", 1)[-1]
                if holder is None:
                    env[tv.id] = _fresh_unknown(ctx, "attr_leak", idx)
                else:
                    env[tv.id] = _fresh_own_size(ctx, short, f"{cls_fullname}::{tv.fullname}", holder)
                idx += 1

        if leaked_names:
            dims_list = ", ".join(leaked_names)
            cls_short = base.type.name
            ctx.api.fail(
                f"attribute '{attr_name}' of '{cls_short}' holds method-scoped dim"
                f"{'s' if len(leaked_names) > 1 else ''} {dims_list} (bound in {leaked_from}); "
                f"parameterize {cls_short} with Generic[{dims_list}] to share shapes across methods",
                ctx.context,
                code=NUMTY_ANNOTATION,
            )
        if not env:
            return tp
        return expand_type(tp, env)
    except Exception:
        _swallowed(ctx, "_isolate_attr_leaks")
        return tp


def _put_in(ctx: _MemberContext, receiver: Type, declarer: str, name: str, default: Type) -> Type:
    """The type of the member `name`, with the class arguments of `receiver` or `Any` in its formulas.

    `declarer` is the class whose member it is. `super().d`, and mypy's
    check of an override, read the member of a base class that the class
    of the receiver has too.
    """
    seen = _receiver_instance(receiver)
    info = next((cls for cls in seen.type.mro if cls.fullname == declarer), None) if seen is not None else None
    if seen is not None and info is not None:
        receiver = as_base(ctx, seen, info) or receiver
    sizes = _member_sizes(ctx, receiver, name)
    declared = _declared_type(receiver, name)
    sub: Type | None = None
    if sizes:
        sub = (
            _subst_attr_type(ctx, default, sizes, _formula_names(sizes))
            if declared is None
            else _subst_declared(ctx, declared, default, sizes)
        )
    if sub is not None:
        return sub
    base = _receiver_instance(receiver)
    owner = next((info for info in base.type.mro if name in info.names), None) if base is not None else None
    own = {tvar.fullname for tvar in owner.defn.type_vars} if owner is not None else set()
    env: dict[TypeVarId, Type] = {
        tv.id: AnyType(TypeOfAny.special_form)
        for tv in _iter_tvarlikes(default)
        if tv.fullname.startswith(_EXPR_PREFIX) and _form_names(tv) & own
    }
    return expand_type(default, env) if env else default


def replace_signature_hook(ctx: FunctionSigContext, hook: Callable[[FunctionSigContext], FunctionLike]) -> FunctionLike:
    """`dataclasses.replace(p, d=d)` as mypy checks it, with the class arguments of `p` in the formulas.

    A call that gives every field that has a size may change that size:
    `replace(d, x=d.x[mask], y=d.y[mask])` of a `Data[N, D]` is a
    `Data[Any, D]`. A size that is no argument of the class (`F64["n d"]`
    in a class that is not generic) is unknown, as it is to the
    constructor.
    """
    sig = hook(ctx)
    try:
        if not isinstance(sig, CallableType):
            return sig
        receiver = get_proper_type(sig.arg_types[0])
        base = get_proper_type(receiver.upper_bound) if isinstance(receiver, TypeVarType) else receiver
        new = _sizes_set_again(ctx, sig, base) if isinstance(base, Instance) else {}
        unknown = AnyType(TypeOfAny.special_form)
        words = [
            _own_words(base, name) if name is not None and isinstance(base, Instance) else {} for name in sig.arg_names
        ]
        if any(words):
            sig = sig.copy_modified(arg_types=[
                expand_type(tp, dict.fromkeys(ids, unknown)) for ids, tp in zip(words, sig.arg_types)
            ])
        if not new and not any(_has_expr_var(tp) for tp in sig.arg_types[1:]):
            return sig
        given = base
        ret = sig.ret_type
        if new and isinstance(base, Instance):
            given = base.copy_modified(args=[new.get(i, arg) for i, arg in enumerate(base.args)])
            if ret is sig.arg_types[0] and base is receiver:
                ret = base.copy_modified(args=[unknown if i in new else arg for i, arg in enumerate(base.args)])
        fields: list[Type] = []
        for name, tp, ids in zip(sig.arg_names[1:], sig.arg_types[1:], words[1:]):
            if name is None or not isinstance(given, Instance) or given.type.get(name) is None:
                fields.append(unknown if new else _with_unknown(tp))
                continue
            declared = _field_type(given, name) if new else None
            if declared is not None:
                declared = expand_type(declared, dict.fromkeys(ids, unknown))
            fields.append(_put_in(ctx, given, given.type.fullname, name, tp if declared is None else declared))
        return sig.copy_modified(arg_types=[sig.arg_types[0], *fields], ret_type=ret)
    except Exception:
        _swallowed(ctx, "replace_signature_hook")
        return sig


def _field_type(owner: Instance, name: str) -> Type | None:
    """The declared type of a field, with the class arguments of `owner` in it."""
    sym = owner.type.get(name)
    node = sym.node if sym is not None else None
    if not isinstance(node, Var) or node.type is None or not node.info:
        return None
    return expand_type_by_instance(node.type, map_instance_to_supertype(owner, node.info))


def _own_words(owner: Instance, name: str) -> set[TypeVarId]:
    """The sizes in the annotation of a field that are no arguments of its class, with the formulas over them."""
    sym = owner.type.get(name)
    node = sym.node if sym is not None else None
    if not isinstance(node, Var) or node.type is None or not node.info:
        return set()
    args = {tv.id for tv in node.info.defn.type_vars}
    names = {tv.fullname for tv in node.info.defn.type_vars}
    return {tv.id for tv in _iter_tvarlikes(node.type) if tv.id not in args and (
        not tv.fullname.startswith(_EXPR_PREFIX) or not _form_names(tv) <= names
    )}


def _names_of(tv: TypeVarLikeType) -> set[str]:
    return {tv.fullname, *_form_names(tv)}


def _sizes_set_again(ctx: FunctionSigContext, sig: CallableType, base: Instance) -> dict[int, Type]:
    """What a `replace` gives for each size of the class that no field it keeps has, by the place of the size.

    A size that the new fields do not agree on is left out, so that
    mypy reports the one that does not fit the object. A field that is
    kept and may be `None` says nothing.
    """
    call = ctx.context
    own = fill_typevars(base.type)
    if not isinstance(call, CallExpr) or not isinstance(own, Instance):
        return {}
    exprs = dict(zip(call.arg_names, call.args))
    starred = ARG_STAR2 in call.arg_kinds
    found: dict[TypeVarId, list[Type]] = {}
    kept: set[str] = set()
    for name in sig.arg_names[1:]:
        declared = _field_type(own, name) if name is not None else None
        if declared is None:
            continue
        if name in exprs:
            actual = _quiet_type(ctx, exprs[name])
            for constraint in infer_constraints(declared, actual, SUPERTYPE_OF):
                found.setdefault(constraint.type_var, []).append(constraint.target)
        elif not starred and _strip_optional(declared) is declared:
            kept.update(*map(_names_of, get_all_type_vars(declared)))
    new: dict[int, Type] = {}
    for i, (tv, old) in enumerate(zip(base.type.defn.type_vars, base.args)):
        if not isinstance(tv, TypeVarType) or not _is_int_bound(tv) or tv.fullname in kept or _dim_value(old) is None:
            continue
        sizes = [_dim_value(target) for target in found.get(tv.id, ())]
        if sizes and all(size == _dim_value(old) for size in sizes):
            continue
        if not sizes or any(
            size is None or isinstance(size, TypeVarType) and any(map(_is_unknown_fullname, _names_of(size)))
            for size in sizes
        ):
            new[i] = AnyType(TypeOfAny.special_form)
        elif all(size == sizes[0] for size in sizes):
            new[i] = found[tv.id][0]
    return new


def substituted_attribute_hook(ctx: AttributeContext, fullname: str) -> Type:
    """Generic attribute access: substitute class args into expr dims and guard leaks (#128, #560).

    `fullname` is the member's, by the class that declares it. The
    context has a name in `p.y` only: a class pattern (`case Fit(y=yy)`)
    is a context with none.
    """
    default = ctx.default_attr_type
    owner, _, name = fullname.rpartition(".")
    try:
        # A function put in a field is compared as it is: the `N+1` of
        # `fit.f = grown` is the `N+1` the class declares.
        # So is one in a list: `fit.fs.append(grown)`.
        written = _holds_function(default, inside=not ctx.is_lvalue)
        if _has_expr_var(default) and not written:
            receiver = get_proper_type(ctx.type)
            members: list[Type] = [ctx.type]
            if isinstance(receiver, UnionType):
                # mypy asks once for each member of the union and does not
                # say for which, so each answer is the type in all of them.
                members = [
                    member
                    for member in receiver.relevant_items()
                    if (base := _receiver_instance(member)) is not None and base.type.has_base(owner)
                ]
            types = [_put_in(ctx, member, owner, name, default) for member in members]
            if types:
                default = types[0] if len(types) == 1 else make_simplified_union(types)
    except Exception:
        _swallowed(ctx, "substituted_attribute_hook")
    return _isolate_attr_leaks(ctx, _own_sizes_unknown(ctx, default, name), name)


def _with_int_sizes(ctx: Any, tp: Type) -> Type:
    """`tp` with `int` for its unknown sizes and for an axis of size 0."""
    size = ctx.api.named_generic_type(INT_FULLNAME, [])
    env: dict[TypeVarId, Type] = {
        tv.id: size for tv in _iter_tvarlikes(tp)
        if isinstance(tv, TypeVarType) and any(_is_unknown_fullname(name) for name in _form_names(tv))
    }

    def without_empty(part: Type) -> Type:
        proper = get_proper_type(part)
        if isinstance(proper, TupleType):
            return proper.copy_modified(items=[without_empty(item) for item in proper.items])
        parts = _parts_or_unpack(part) or _parts_with_int(part)
        if parts is None or 0 not in parts[0] or not isinstance(proper, Instance):
            return part
        shape = get_proper_type(proper.args[0])
        assert isinstance(shape, TupleType)
        items = [size if dim == 0 else item for dim, item in zip(parts[0], shape.items)]
        return proper.copy_modified(args=[shape.copy_modified(items=items), proper.args[1]])

    return without_empty(expand_type(tp, env) if env else tp)


def _joined_item(ctx: Any, found: Type) -> Type | None:
    """The type asked for, where that is one mypy made of JAX, torch or MLX arrays of several dtypes, else None.

    `batch = {"x": torch.zeros(2, 5), "y": torch.zeros(2, dtype=torch.int64)}`
    has the item type `Tensor[..., object]`, which no array is. Another
    array put there (`batch = {"x": torch.zeros(4, 5), ...}`) fits.
    """
    proper = get_proper_type(found)
    if not isinstance(proper, Instance) or len(proper.args) != 2 or proper.type.fullname not in _CARRIERS:
        return None
    stack = getattr(getattr(ctx.api, "expr_checker", None), "type_context", None)
    wanted = get_proper_type(stack[-1]) if stack and stack[-1] is not None else None
    if not isinstance(wanted, Instance) or wanted.type is not proper.type or len(wanted.args) != 2:
        return None
    shape, dtype = get_proper_type(wanted.args[0]), get_proper_type(wanted.args[1])
    if not isinstance(dtype, Instance):
        return None
    # float32 and int32 have a common base, `dtype[number[_32Bit]]`. A shape of any length says that mypy joined it.
    scalar = get_proper_type(dtype.args[0]) if dtype.args and isinstance(shape, Instance) else None
    number = isinstance(scalar, Instance) and scalar.type.fullname in _JOINED_SCALARS
    return wanted if number or dtype.type.fullname == "builtins.object" else None


def open_attributes(getter: Callable[[Any, str], Callable[[Any], Type] | None]) -> Callable[[Any, str], Any]:
    """A plugin's `get_..._hook`, whose hooks give no size of its own to an attribute that is set again.

    And no size to an array that goes among arrays of several dtypes (`_joined_item`).

    mypy types an attribute from its first value. `self.sel = x[x > 0]`
    had the count of that line, and `self.rows = np.zeros((0, 3))` the
    size 0, so another method could not set it to another selection or
    to a longer array.
    """

    @wraps(getter)
    def get(plugin: Any, fullname: str) -> Callable[[Any], Type] | None:
        hook = getter(plugin, fullname)
        if hook is None:
            return None

        def run(ctx: Any) -> Type:
            found = hook(ctx)
            try:
                item = _joined_item(ctx, found)
                if item is not None:
                    return item
                return _with_int_sizes(ctx, found) if value_of_attribute_set_again(ctx, ctx.context) else found
            except Exception:
                _swallowed(ctx, "open_attributes")
                return found

        return run

    return get
