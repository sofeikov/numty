"""Expr registries + TypeVar minting (Phase 2, #196).

Depends on ._forms + ._unknowns + ._state + mypy types. Singletons
alias STATE (Phase 4 Phase 0 verbatim bundle); _unknown_* singletons
live in _state via _unknowns. _iter_tvarlikes lives in _types and is
imported lazily through the facade (a top-level import would cycle)
(_swallowed comes directly from ._errors, no cycle).
"""
from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

from mypy.types import AnyType, Type, TypeOfAny, TypeVarId, TypeVarLikeType, TypeVarType

from ._errors import _swallowed
from shaperules import forms as _sf
from ._forms import _as_name, _extreme_of, _is_unknown_fullname, _joined, _names, _one_mask
from shaperules.forms import PolyForm

from ._forms import _eval_form
from ._state import STATE
from ._unknowns import _fresh_unknown, _unknown_names
from mypy.types import (
    CallableType, Instance, TupleType, TypeAliasType, TypedDictType, UnionType, UnpackType, get_proper_type,
)

if TYPE_CHECKING:
    from mypy.plugin import AttributeContext, FunctionContext, FunctionSigContext, MethodContext, MethodSigContext

def _iter_tvarlikes_lazy(tp: Type) -> Iterator[TypeVarLikeType]:
    # lazy: _iter_tvarlikes lives in _types; a top-level import would cycle.

    return _iter_tvarlikes(tp)


def _normalize_ns(ns: str) -> str:
    return (ns or "").split("#", 1)[0]


def _ns_of_ctx(ctx: object) -> str:
    """Caller/defining function fullname for namespaced B keys."""
    try:
        api = getattr(ctx, "api", None)
        tscope = getattr(api, "tscope", None) if api is not None else None
        if tscope is not None:
            try:
                ns = tscope.current_target()
                if ns:
                    return _normalize_ns(ns)
            except Exception:
                _swallowed(ctx, "_ns_of_ctx")
        scope = getattr(api, "scope", None) if api is not None else None
        if scope is not None:
            try:
                fn = scope.current_function()
                if fn is not None and getattr(fn, "fullname", None):
                    return _normalize_ns(fn.fullname)
            except Exception:
                _swallowed(ctx, "_ns_of_ctx")
        tree = getattr(api, "tree", None) if api is not None else None
        if tree is not None and getattr(tree, "fullname", None):
            return _normalize_ns(tree.fullname)
    except Exception:
        _swallowed(ctx, "_ns_of_ctx")
    return ""

def _lookup_ns(
    table: Mapping[tuple[str, str], TypeVarType], ns: str, fullname: str
) -> TypeVarType | None:
    """The object for `fullname` in a table keyed (namespace, fullname).

    The entry of namespace `ns` wins. Without one, the result is the
    first entry of any namespace in insertion order: a stale entry or a
    namespace that did not normalize to the same string must still
    resolve (#198). None when no namespace has the name.
    """
    found = table.get((ns, fullname))
    if found is not None:
        return found
    for (_, full), obj in table.items():
        if full == fullname:
            return obj
    return None


# Singletons live in STATE (Phase 4 Phase 0, #198); module attrs alias
# them (same objects, tests/test_layout.py identity + mutation probes).
_expr_forms = STATE.expr_forms
_expr_ids = STATE.expr_ids
_seen_vars = STATE.seen_vars
# Implicit dims by defining function (issue #145): (namespace, word) ->
# the TypeVarType minted for the signature. A local `r: F64["batch out"]`
# is analyzed in a scope that does not see the signature's bindings, so a
# fresh mint there has the same display name but a different id and native
# subtype checking fails on identical shapes. Reusing the signature's
# object (via bind_existing) keeps one word one dim per function, like
# declared TypeVars, while different functions keep independent vars.
_implicit_scope_vars = STATE.implicit_scope_vars
# Per-expr constituent objects by scope (issue #32 finish): expr fullname
# -> {constituent fullname -> TypeVarType object from the defining scope}.
# Lets diff(M+1) -> M return the *current* function's M instead of the
# process-wide _seen_vars entry (which caused N@first vs N@second in
# issue #43).
_expr_constituents = STATE.expr_constituents

# Synthetic tvar namespaces the plugin mints (issue #42): implicit dims
# for undeclared string-spec words, and formula-named expression dims.
# Anything under these markers in a signature is late-bound by
# construction, with or without the process-local `_fam_late_bound` set
# (which a module loaded from mypy's incremental cache never fills).
_LATE_PREFIXES = ("__numty_implicit__.", "__numty_expr__.")
_EXPR_PREFIX = "__numty_expr__."
# _unknown_ids/_unknown_names/_unknown_per_line live in _unknowns.py
# (single owner; imported above so _exprs helpers read the same objects).
# Unknowns minted inside a comprehension (issue #63): one site is
# evaluated once per element at runtime, so every element shares the
# same ?U even when sizes differ. Never prove such an unknown equal,
# not even to itself — the result bails instead of claiming (3, 3).
# In practice every shared ?U is treated this way (not just
# comprehensions): same-array uses bail to a fresh ?U instead of a
# false proof, which is safe and never a false error.


def _form_from_fullname(fullname: str) -> PolyForm | None:
    """Parse the canonical form embedded in an expr fullname (issue #42).

    A type deserialized from mypy's cache has no entry in the
    process-local `_expr_forms` registry; its fullname still spells the
    form, so read it back instead of degrading to Any.
    """
    if not fullname.startswith(_EXPR_PREFIX):
        return None
    src = fullname[len(_EXPR_PREFIX):]
    if len(src) > 4000:
        return None
    try:
        tree = ast.parse(src, mode="eval")
    except (SyntaxError, ValueError):
        return None
    try:
        form = _eval_form(tree.body)
    except Exception:
        _swallowed(None, "_form_from_fullname")
        return None
    _expr_forms[fullname] = form
    return form


def _form_of(d: int | Type) -> PolyForm | None:
    """Canonical form of a dim var: registry first, fullname fallback."""
    if not isinstance(d, TypeVarType):
        return None
    form = _expr_forms.get(d.fullname)
    if form is not None:
        return form
    form = _form_from_fullname(d.fullname)
    if form is not None:
        _learn_names(d.name, form)
    return form


def _learn_names(text: str, form: PolyForm) -> None:
    """Take the display names of the unknowns in `form` from `text`, the name of the variable it came with.

    A variable read from mypy's cache holds the formula as it was printed
    where it was made (`?U@15-1`), and the unknown in it by its key only.
    The formula is printed again with a group in the place of each such
    unknown, and read against the text.
    """
    unnamed = [name for name in _names(form) if _is_unknown_fullname(name) and name not in _unknown_names]
    if not unnamed:
        return
    places = {name: f"<{i}>" for i, name in enumerate(unnamed)}
    pattern = ""
    seen: set[str] = set()
    for i, part in enumerate(re.split(r"<(\d+)>", _expr_str(form, places))):
        if i % 2 == 0:
            pattern += re.escape(part)
        else:
            pattern += f"(?P=u{part})" if part in seen else f"(?P<u{part}>[?][?@.\\w]+)"
            seen.add(part)
    found = re.fullmatch(pattern, text)
    if found is not None:
        for i, name in enumerate(unnamed):
            _unknown_names[name] = found[f"u{i}"]


def _current_scope_vars(
    ctx: FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext,
) -> dict[str, TypeVarType]:
    """TypeVars visible in the current call's actual types, by fullname.

    Walks all positional actual types (and self for method hooks) so
    materialization prefers the caller's own objects over the process-wide
    _seen_vars fallback (issue #43 leak scoped to #32's diff path).
    """
    found: dict[str, TypeVarType] = {}
    try:
        nested: list[Type] = []
        for group in getattr(ctx, "arg_types", []):
            # mypy passes groups of overload-candidate types; flatten.
            if isinstance(group, list):
                nested.extend(group)
            else:
                nested.append(group)
        self_tp = getattr(ctx, "type", None)
        if self_tp is not None:
            nested.append(self_tp)
        for tp in nested:
            try:
                for tv in _iter_tvarlikes_lazy(tp):
                    if isinstance(tv, TypeVarType):
                        found.setdefault(tv.fullname, tv)
            except Exception:
                _swallowed(ctx, "_current_scope_vars")
                continue
    except Exception:
        _swallowed(ctx, "_current_scope_vars")
        pass
    return found


def _enclosing_scope_vars(ctx: object) -> dict[str, TypeVarType]:
    """TypeVars the functions being checked bind, by fullname: the innermost function's win.

    The variables of each function on the checker's scope stack (its
    signature's) and of each class there, so a size that cancels back
    to a bare name (`(N+1)-1`) is this function's `N` (issue 580).
    """
    found: dict[str, TypeVarType] = {}
    try:
        scope = getattr(getattr(ctx, "api", None), "scope", None)
        for item in reversed(getattr(scope, "stack", None) or []):
            tp = get_proper_type(getattr(item, "type", None))
            if isinstance(tp, CallableType):
                for tv in tp.variables:
                    if isinstance(tv, TypeVarType):
                        found.setdefault(tv.fullname, tv)
            defn = getattr(item, "defn", None)
            for tv in getattr(defn, "type_vars", None) or []:
                if isinstance(tv, TypeVarType):
                    found.setdefault(tv.fullname, tv)
    except Exception:
        _swallowed(ctx, "_enclosing_scope_vars")
    return found


def _short_var(fullname: str, shown: Mapping[str, str] | None = None) -> str:
    """Display name for a var: ?U name when unknown, `max(M, N)` for a larger of sizes, else the short name.

    `shown` gives other names to use first.
    """
    inner = _extreme_of(fullname)
    if inner is not None:
        kind, args = inner
        return f"{kind}({', '.join(_expr_str(arg, shown) for arg in args)})"
    if shown is not None and fullname in shown:
        return shown[fullname]
    if _is_unknown_fullname(fullname):
        return _unknown_names.get(fullname) or "?U"
    return fullname.rsplit(".", 1)[-1]


def _resolve_dim(d: int | Type, ns: str | None = None) -> PolyForm | None:
    """Canonical form of a dim: ints and TypeVars (expressions included).

    A plain TypeVar reads as the form of its one name, so N and N*1
    compare equal; anything else is unresolvable. Seen variables are remembered
    namespaced ((ns, fullname)) so materialization can return the real
    object for the current function; last-wins, not first-wins (#43).
    """
    if isinstance(d, int):
        return _sf.const(d)
    if isinstance(d, TypeVarType):
        form = _form_of(d)
        if form is not None:
            return form
        key_ns = ns if ns is not None else _normalize_ns(getattr(getattr(d, "id", None), "namespace", "") or "")
        _seen_vars[(key_ns, d.fullname)] = d
        if _is_unknown_fullname(d.fullname):
            # From mypy's cache, the variable alone says how it prints.
            _unknown_names.setdefault(d.fullname, d.name)
        return _sf.atom(d.fullname)
    return None


def _expr_str(form: PolyForm, shown: Mapping[str, str] | None = None) -> str:
    """Readable dim formula: 2*N+3, N-1, (N+1)//2, N//2+1, H*D, M*N+M.

    Unknowns print by their display name (?U@line); their fullname is an
    internal site key that must never reach a message. `shown` gives
    other names to use first.
    """
    return _sf.format_form(form, lambda name: _short_var(name, shown))


def _expr_id(fullname: str) -> TypeVarId:
    """The id of the variable for the formula `fullname`: one per canonical form.

    A formula over the count of a mask has one id before and after a write
    into the mask, as the count has (`_unknowns._fresh_mask_count`).
    """
    key = _one_mask(fullname)
    vid = _expr_ids.get(key)
    if vid is None:
        vid = _expr_ids[key] = TypeVarId.new(0)
    return vid


def _expr_var(
    ctx: FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext,
    op: str,
    index: int,
    form: PolyForm,
) -> TypeVarType:
    """Mint (or reuse) the variable denoting a dim expression (issue #32).

    Form-keyed (not site-keyed): the same canonical form reuses one
    variable id everywhere, so an inferred `N+1` is the same variable as
    an annotated `I64["N+1"]` with the same form and native subtype
    checking accepts it. Different forms never collide. Re-checks and
    overload candidates with the same form still mint identically, and
    `?U`-containing forms stay per-site via the unknown's own site key.
    The registry maps the fullname back to the canonical form.
    """
    # `op`/`index` only disambiguate the call site for debugging; identity
    # comes from the form itself.
    _ = op, index
    tree = getattr(ctx.api, "tree", None)
    _ = getattr(tree, "fullname", "") or ""
    line = ctx.context.line
    column = ctx.context.column
    fullname = f"__numty_expr__.{form!r}"
    vid = _expr_id(fullname)
    _expr_forms[fullname] = form
    upper = ctx.api.named_generic_type("builtins.int", [])
    obj = TypeVarType(
        name=_expr_str(form),
        fullname=fullname,
        id=vid,
        values=[],
        upper_bound=upper,
        default=AnyType(TypeOfAny.from_omitted_generics),
        line=line,
        column=column,
    )
    # Remember current-scope constituents so a later diff of this inferred
    # expr finds its own M (concat N -> N+1 -> diff -> N roundtrip).
    if _names(form):
        try:
            current = _current_scope_vars(ctx)
            consts = {
                (_ns_of_ctx(ctx), fullname_c): current[fullname_c]
                for fullname_c in _names(form)
                if fullname_c in current
            }
            if consts:
                _expr_constituents.setdefault(fullname, {}).update(consts)
        except Exception:
            _swallowed(ctx, "_expr_var")
            pass
    return obj


def _materialize_dim(
    ctx: FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext,
    op: str,
    index: int,
    form: PolyForm,
    prefer: int | Type | None = None,
) -> int | Type:
    """A dim for a canonical form: int, the real variable, or a fresh var.

    A form that is just one known variable returns that variable's own
    object (so N*2/2 checks as F64[N], not as a lookalike); anything else
    mints a formula-named variable. A form of more terms than shaperules
    keeps (`forms.MAX_TERMS`, a product of many sums) is a fresh unknown.
    """
    form = _joined(form)
    if len(form.terms) > _sf.MAX_TERMS:
        return _fresh_unknown(ctx, op, index)
    value = _sf.as_constant(form)
    if value is not None:
        return value
    if prefer is not None and _resolve_dim(prefer) == form:
        return prefer
    want = _as_name(form)
    if want is not None:
        # Issue #146: the process-wide `_expr_constituents`/`_seen_vars`
        # registries hold whichever module was checked first, so a stale
        # entry (another scope's object for the same fullname) must never
        # shadow the current call's own object. Check the current call
        # first, then the input expr's constituents, then the registry.
        # 1) Current call's own object (reshape/split second-function
        # leak, #146 cold-vs-warm): prefer it over the process-wide
        # registry.
        try:
            current = _current_scope_vars(ctx)
            if want in current:
                return current[want]
            # 1a) A name the function being checked (or one around it,
            # or its class) binds in its signature: that object, never
            # another function's (issue 580). `len(x) + 1` and `k + 1`
            # are ints, so the formula they make records no constituent
            # of this function, and the registries below would hand
            # back whichever function named the same TypeVar first.
            enclosing = _enclosing_scope_vars(ctx)
            if want in enclosing:
                return enclosing[want]
            # 1b) Transitive (issue #43): the current call's args hold an
            # expr (e.g. repeat's N*2 feeding reshape's -1), not the bare
            # var. That expr's constituents were just recorded by the
            # inner call in this same body, so they are the current
            # function's objects; namespaces keep them apart (#43/#146).
            ns = _ns_of_ctx(ctx)
            for tv in current.values():
                if isinstance(tv, TypeVarType):
                    consts = _expr_constituents.get(tv.fullname)
                    if consts is not None:
                        found = _lookup_ns(consts, ns, want)
                        if found is not None:
                            return found
        except Exception:
            _swallowed(ctx, "_materialize_dim")
            pass
        # 2) diff(M+1)->M: the input expr knows its own scope's M.
        if isinstance(prefer, TypeVarType):
            consts = _expr_constituents.get(prefer.fullname)
            if consts is not None:
                found = _lookup_ns(consts, _ns_of_ctx(ctx), want)
                if found is not None:
                    return found
        seen = _lookup_ns(_seen_vars, _ns_of_ctx(ctx), want)
        if seen is not None:
            return seen
    return _expr_var(ctx, op, index, form)


def _iter_tvarlikes(
    tp: Type, _seen: frozenset[TypeAliasType] = frozenset()
) -> Iterator[TypeVarLikeType]:
    """Every TypeVar-like nested in an analyzed type (any container).

    A recursive alias (`Json = dict[str, "Json"] | list["Json"]`, or the
    nested-sequence aliases behind numpy's ArrayLike) expands to a type
    that mentions itself, so each alias is expanded once per path:
    without that this recursed until RecursionError, which the
    call-site hooks used to swallow, dropping their checks for the
    whole call (issue #164).
    """
    if isinstance(tp, TypeAliasType):
        if tp in _seen:
            return
        _seen = _seen | {tp}
        for a in tp.args:
            yield from _iter_tvarlikes(a, _seen)
    tp = get_proper_type(tp)
    if isinstance(tp, TypeVarLikeType):
        yield tp
    elif isinstance(tp, Instance):
        for a in tp.args:
            yield from _iter_tvarlikes(a, _seen)
    elif isinstance(tp, TupleType):
        for item in tp.items:
            yield from _iter_tvarlikes(item, _seen)
    elif isinstance(tp, UnionType):
        for item in tp.relevant_items():
            yield from _iter_tvarlikes(item, _seen)
    elif isinstance(tp, TypedDictType):
        for item in tp.items.values():
            yield from _iter_tvarlikes(item, _seen)
    elif isinstance(tp, UnpackType):
        yield from _iter_tvarlikes(tp.type, _seen)


def _form_names(tv: TypeVarLikeType) -> set[str]:
    """Fullnames a size names: its own, or for a formula (`N+1`) the names in it."""
    form = _form_of(tv) if isinstance(tv, TypeVarType) else None
    if form is not None:
        return set(_names(form))
    return {tv.fullname}


def _signature_names(scope: object, func: object) -> set[str]:
    """Fullnames of the names a parameter (of `func` or an enclosing function) or a class binds.

    A formula in a parameter (`x: F64["N+1"]`) binds the names in it.
    """
    bound: set[str] = set()
    for item in getattr(scope, "stack", []):
        item_tp = get_proper_type(getattr(item, "type", None))
        if isinstance(item_tp, CallableType):
            for arg in item_tp.arg_types:
                for tv in _iter_tvarlikes(arg):
                    bound.add(tv.fullname)
                    bound |= _form_names(tv)
        defn = getattr(item, "defn", None)  # a class on the stack
        for tv in getattr(defn, "type_vars", None) or []:
            bound.add(tv.fullname)
    info = getattr(func, "info", None)
    for tv in getattr(getattr(info, "defn", None), "type_vars", None) or []:
        bound.add(tv.fullname)
    return bound
