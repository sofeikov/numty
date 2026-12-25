"""_attrs.py — attribute & generic method-signature substitution and scope safety (#128, #276, #560).

Extracted from `_hooks.py` to keep `_hooks.py` focused on dispatch.
Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from mypy.expandtype import expand_type
from mypy.nodes import Decorator, NameExpr, OverloadedFuncDef
from mypy.plugin import AttributeContext, MethodSigContext
from mypy.types import (
    AnyType, CallableType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarId, TypeVarType, UnionType,
    UnpackType, get_proper_type,
)
from shaperules import forms as _sf
from ._forms import _as_name, _names, _substitute
from shaperules.forms import PolyForm

from ._errors import NUMTY_ANNOTATION, _swallowed
from ._exprs import _EXPR_PREFIX, _expr_var, _form_of, _iter_tvarlikes, _normalize_ns, _ns_of_ctx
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
    ctx: AttributeContext | MethodSigContext, tp: Type, mapping: dict[str, Type]
) -> Type | None:
    """Attribute or formal type with class args substituted; None to bail."""
    proper = get_proper_type(tp)
    if isinstance(proper, TypeVarType):
        if not proper.fullname.startswith(_EXPR_PREFIX):
            return proper
        dim = _subst_expr_dim(ctx, proper, mapping)
        if dim is None:
            return None
        if isinstance(dim, int):
            int_instance = ctx.api.named_generic_type(INT_FULLNAME, [])
            return LiteralType(dim, fallback=int_instance)
        return dim
    if isinstance(proper, TupleType):
        items: list[Type] = []
        for item in proper.items:
            if isinstance(item, UnpackType):
                sub_inner = _subst_attr_type(ctx, item.type, mapping)
                if sub_inner is None:
                    return None
                items.append(item if sub_inner is item.type else UnpackType(sub_inner, item.line, item.column))
                continue
            sub = _subst_attr_type(ctx, item, mapping)
            if sub is None:
                return None
            items.append(sub)
        if items == list(proper.items):
            return proper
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
        args: list[Type] = []
        for arg in proper.args:
            if isinstance(arg, UnpackType):
                return None
            sub = _subst_attr_type(ctx, arg, mapping)
            if sub is None:
                return None
            args.append(sub)
        if args == list(proper.args):
            return proper
        return proper.copy_modified(args=args)
    if isinstance(proper, UnionType):
        items = []
        for item in proper.relevant_items():
            sub = _subst_attr_type(ctx, item, mapping)
            if sub is None:
                return None
            items.append(sub)
        # UnionType has no copy_modified (it raised AttributeError here).
        return UnionType(items, proper.line, proper.column)
    return proper


def _class_arg_mapping(tp: Type) -> dict[str, Type] | None:
    """Map class TypeVar fullnames -> actual type args of an `Instance` receiver."""
    base = get_proper_type(tp)
    if isinstance(base, TupleType):
        base = get_proper_type(base.partial_fallback)
    if not isinstance(base, Instance):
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


def _subst_method_sig(ctx: MethodSigContext, sig: CallableType) -> CallableType:
    """Substitute receiver class args into expr dims in a generic method's signature (#560).

    `PadLayer(Generic[I, O])` with `def forward(self, x: F64[batch, "I+2"]) -> F64[batch, "O+2"]`
    called on `PadLayer[Literal[3], Literal[4]]` rewrites `"I+2"` -> `Literal[5]` and
    `"O+2"` -> `Literal[6]` before late-bound variables are collected.
    """
    mapping = _class_arg_mapping(ctx.type)
    if not mapping:
        return sig
    if not any(_has_expr_var(t) for t in [*sig.arg_types, sig.ret_type]):
        return sig
    try:
        changed = False
        new_args: list[Type] = []
        for arg in sig.arg_types:
            if _has_expr_var(arg):
                sub = _subst_attr_type(ctx, arg, mapping)
                if sub is not None and sub is not arg:
                    new_args.append(sub)
                    changed = True
                    continue
            new_args.append(arg)
        new_ret = sig.ret_type
        if _has_expr_var(new_ret):
            sub_ret = _subst_attr_type(ctx, new_ret, mapping)
            if sub_ret is not None and sub_ret is not new_ret:
                new_ret = sub_ret
                changed = True
        if not changed:
            return sig
        remaining = {
            tv.fullname
            for t in [*new_args, new_ret]
            for tv in _iter_tvarlikes(t)
        }
        new_vars = tuple(
            v for v in sig.variables
            if not v.fullname.startswith(_EXPR_PREFIX) or v.fullname in remaining
        )
        return sig.copy_modified(arg_types=new_args, ret_type=new_ret, variables=new_vars)
    except Exception:
        _swallowed(ctx, "_subst_method_sig")
        return sig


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
    default = _isolate_attr_leaks(ctx, _own_sizes_unknown(ctx, ctx.default_attr_type))
    if not _has_expr_var(default):
        return default
    mapping = _class_arg_mapping(ctx.type)
    if not mapping:
        return default
    try:
        sub = _subst_attr_type(ctx, default, mapping)
    except Exception:
        _swallowed(ctx, "substituted_attribute_hook")
        return default
    if sub is None:
        return default
    return sub
