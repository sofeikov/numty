"""_attrs.py — attribute & generic method-signature substitution and scope safety (#128, #276, #560).

Extracted from `_hooks.py` to keep `_hooks.py` focused on dispatch.
Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from mypy.expandtype import expand_type
from mypy.maptype import class_derivation_paths
from mypy.nodes import Decorator, FuncDef, NameExpr, OverloadedFuncDef, Var
from mypy.plugin import AttributeContext, MethodSigContext
from mypy.types import (
    AnyType, CallableType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarId, TypeVarType, UnionType,
    UnpackType, get_proper_type,
)
from shaperules import forms as _sf
from ._forms import _as_name, _names, _substitute
from shaperules.forms import PolyForm

from ._errors import NUMTY_ANNOTATION, _swallowed
from ._exprs import (
    _EXPR_PREFIX, _LATE_PREFIXES, _expr_var, _form_names, _form_of, _iter_tvarlikes, _normalize_ns, _ns_of_ctx,
)
from ._forms import _is_single_site_fullname, _is_unknown_fullname
from ._returns import _holder_key
from ._types import INT_FULLNAME, _dim_value
from ._unknowns import _HELD_MARK, _fresh_own_size, _fresh_unknown

if TYPE_CHECKING:
    pass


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
    return False


def _subst_expr_dim(
    ctx: AttributeContext | MethodSigContext, dim: int | Type, mapping: dict[str, Type]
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
    return _expr_var(ctx, "attr", 0, result)


def _subst_attr_type(
    ctx: AttributeContext | MethodSigContext, tp: Type, mapping: dict[str, Type], keep: frozenset[str] = frozenset()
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


def _rebuilt(ctx: AttributeContext | MethodSigContext, proper: Type, items: list[Type]) -> Type:
    """A tuple, a class or a union with `items` for its parts."""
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
    # UnionType has no copy_modified (it raised AttributeError here).
    return UnionType(items, proper.line, proper.column)


def _class_arg_mapping(tp: Type) -> dict[str, Type] | None:
    """Map class TypeVar fullnames -> actual type args of an `Instance` receiver."""
    base = _receiver_instance(tp)
    if base is None:
        return None
    try:
        tvars = base.type.defn.type_vars
    except Exception:
        _swallowed(None, "_class_arg_mapping")
        return None
    if not tvars or len(tvars) != len(base.args):
        return None
    mapping: dict[str, Type] = {}
    for tvar, arg in zip(tvars, base.args):
        fullname = getattr(tvar, "fullname", None)
        if isinstance(fullname, str):
            mapping[fullname] = arg
    return mapping or None


def _receiver_instance(tp: Type) -> Instance | None:
    base = get_proper_type(tp)
    if isinstance(base, TupleType):
        base = get_proper_type(base.partial_fallback)
    return base if isinstance(base, Instance) else None


def _member_sizes(ctx: AttributeContext | MethodSigContext, name: str) -> dict[str, Type] | None:
    """The receiver's class arguments, by the TypeVars of the class that declares the member `name`.

    A base class written with a formula (`class AR(Model[N, "N-1"])`)
    gives it in the names of the subclass. mypy puts an argument in for
    a plain name only, so each step to the base puts them in here.
    """
    sizes = _class_arg_mapping(ctx.type)
    base = _receiver_instance(ctx.type)
    if base is None:
        return None
    owner = next((info for info in base.type.mro if name in info.names), None)
    if owner is None or owner is base.type:
        return sizes
    for path in class_derivation_paths(base.type, owner)[:1]:
        info = base.type
        for step in path:
            parent = next((b for b in info.bases if b.type is step), None)
            if parent is None or len(parent.args) != len(step.defn.type_vars):
                return None
            held: dict[str, Type] = {}
            for tvar, arg in zip(step.defn.type_vars, parent.args):
                size = _subst_declared(ctx, arg, arg, sizes or {})
                if size is None:
                    return None
                held[tvar.fullname] = size
            sizes, info = held, step
    return sizes or None


def _subst_declared(
    ctx: AttributeContext | MethodSigContext, declared: Type, given: Type, sizes: dict[str, Type]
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
    if parts is None:
        return given if not _has_expr_var(have) else _subst_attr_type(ctx, given, sizes, _formula_names(sizes))
    wants, haves = parts
    at = next((i for i, item in enumerate(wants) if isinstance(get_proper_type(item), UnpackType)), None)
    if at is not None and len(haves) >= len(wants) - 1:
        # The run a `*Ts` stands for has no counterpart to compare with.
        behind = len(wants) - at - 1
        run = haves[at : len(haves) - behind]
        wants = [*wants[:at], *run, *wants[at + 1 :]]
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
    return _rebuilt(ctx, have, items)


def _formula_names(sizes: dict[str, Type]) -> frozenset[str]:
    """The formulas among the class arguments, by fullname."""
    return frozenset(
        tv.fullname for arg in sizes.values() for tv in _iter_tvarlikes(arg) if tv.fullname.startswith(_EXPR_PREFIX)
    )


def _declared_type(ctx: AttributeContext | MethodSigContext, name: str) -> Type | None:
    """The type the class of the receiver declares for its member `name`, a property's by its getter."""
    base = _receiver_instance(ctx.type)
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


def _subst_method_sig(ctx: MethodSigContext, sig: CallableType, name: str) -> tuple[CallableType, set[str]]:
    """Substitute receiver class args into expr dims in a generic method's signature (#560).

    `PadLayer(Generic[I, O])` with `def forward(self, x: F64[batch, "I+2"]) -> F64[batch, "O+2"]`
    called on `PadLayer[Literal[3], Literal[4]]` rewrites `"I+2"` -> `Literal[5]` and
    `"O+2"` -> `Literal[6]` before late-bound variables are collected.

    Also the fullnames of the formulas in the return that are sizes of
    the caller's now, so none for the call to solve.
    """
    sizes = _member_sizes(ctx, name)
    if not sizes:
        return sig, set()
    try:
        node = sig.definition
        declared = get_proper_type(node.type if isinstance(node, FuncDef) else _declared_type(ctx, name))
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
        # In a parameter a formula takes what the call gives, as before.
        solved = {tv.fullname for tp in out[:-1] for tv in _iter_tvarlikes(tp)}
        fixed = {tv.fullname for tv in _iter_tvarlikes(out[-1]) if tv.fullname.startswith(_EXPR_PREFIX)}
        fixed -= left | solved
        by_id = {tv.id: tv for tv in apart.values()}
        variables = [by_id.get(v.id, v) for v in sig.variables if v.fullname not in fixed]
        return sig.copy_modified(arg_types=out[:-1], ret_type=out[-1], variables=variables), fixed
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


def _own_sizes_unknown(ctx: AttributeContext, default: Type) -> Type:
    """A property's type with the sizes only its getter names made unknown (issue 276)."""
    try:
        if next(_iter_tvarlikes(default), None) is None:
            return default
        base = get_proper_type(ctx.type)
        name = getattr(ctx.context, "name", None)
        if not isinstance(name, str):
            return default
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
                if isinstance(v, TypeVarType):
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


def _isolate_attr_leaks(ctx: AttributeContext, tp: Type) -> Type:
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
        attr_name = getattr(ctx.context, "name", None)
        if not isinstance(attr_name, str):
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
            if not isinstance(tv, TypeVarType) or tv.id in env:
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


def substituted_attribute_hook(ctx: AttributeContext) -> Type:
    """Generic attribute access: substitute class args into expr dims and guard leaks (#128, #560)."""
    default = ctx.default_attr_type
    name = getattr(ctx.context, "name", None)
    try:
        sizes = _member_sizes(ctx, name) if isinstance(name, str) and _has_expr_var(default) else None
        if sizes and isinstance(name, str):
            declared = _declared_type(ctx, name)
            sub = (
                _subst_attr_type(ctx, default, sizes, _formula_names(sizes))
                if declared is None
                else _subst_declared(ctx, declared, default, sizes)
            )
            default = default if sub is None else sub
    except Exception:
        _swallowed(ctx, "substituted_attribute_hook")
    return _isolate_attr_leaks(ctx, _own_sizes_unknown(ctx, default))
