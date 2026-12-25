"""_callbind.py — what a call binds: the call-site conflict check and the
return type put in the caller's terms (issues #32, #53, #218, #274, #284).
Split from `_types`, which was over the size limit. Top-level imports go to
earlier layers only (order in tests/test_layout.py, _LAYERS). A
function-local facade import is used only for a monkeypatch seam
(_LAZY_SEAMS).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from mypy.checker import TypeChecker
from mypy.constraints import SUPERTYPE_OF, infer_constraints
from mypy.expandtype import expand_type
from mypy.maptype import map_instance_to_supertype
from mypy.subtypes import is_same_type, is_subtype
from mypy.nodes import (
    ARG_NAMED, ARG_NAMED_OPT, ARG_OPT, ARG_POS, ARG_STAR, ARG_STAR2, CallExpr, Expression, IntExpr, LambdaExpr,
    ListExpr, StarExpr, TupleExpr,
)
from mypy.plugin import FunctionSigContext, MethodSigContext
from mypy.typeops import get_all_type_vars
from mypy.types import (
    AnyType, CallableType, FunctionLike, Instance, LiteralType, NoneType, Overloaded, TupleType, Type, TypeAliasType,
    TypeOfAny, TypeVarId, TypeVarLikeType, TypeVarTupleType, TypeVarType, TypedDictType, UnionType, UnpackType,
    get_proper_type,
)

from ._library import is_array_class as _is_array_class
from ._errors import NUMTY_CALLSITE, _quiet_type, _swallowed
from ._memo import expression_type
from ._unknowns import _fresh_own_size
from shaperules import forms as _sf
from ._forms import _as_name, _joined, _names, _substitute
from shaperules.forms import PolyForm

from ._forms import _form_has_unknown, _is_unknown_fullname, _linear_in, _scaled_name
from ._exprs import (
    _EXPR_PREFIX, _expr_constituents, _expr_forms, _expr_id, _expr_str, _form_names, _form_of, _iter_tvarlikes,
    _lookup_ns, _normalize_ns, _ns_of_ctx, _seen_vars, _short_var, _signature_names,
)
from ._types import (
    INT_FULLNAME, NDARRAY_FULLNAME, TUPLE_FULLNAME, _dim_value, _free_unpack, _has_unknown_shape, _is_int_tuple,
    _optional_members, _parts_or_unpack, _union_members,
)


def _formal_name(sig: CallableType, i: int) -> str:
    """The name of formal `i` for a message, or its position from 1 when it has none (see `_arg_phrase`).

    Issue 335: a positional-only parameter (`def __call__(self, Z, /)`,
    the usual spelling of a callback Protocol) has no name in the
    callable type, so the call-site reports said `argument '?'`. The
    definition still has it: read it there, past a bound `self`.
    """
    name = sig.arg_names[i] if i < len(sig.arg_names) else None
    if name:
        return name
    try:
        arguments = list(getattr(sig.definition, "arguments", None) or [])
        offset = len(arguments) - len(sig.arg_names)
        if offset >= 0 and 0 <= i + offset < len(arguments):
            found = arguments[i + offset].variable.name
            if found:
                return found
    except Exception:
        _swallowed(None, "_formal_name")
    # A `Callable[[...], ...]` value names none of its parameters:
    # its position, as mypy's `Argument 1` (issue 363).
    return str(i + 1)


def _arg_phrase(name: str) -> str:
    """`argument 'x'` for a named formal, `argument 1` for one known by its position (`_formal_name`)."""
    return f"argument {name}" if name.isdigit() else f"argument '{name}'"


def _shape_tvar_formals(sig: CallableType) -> list[tuple[int, list[tuple[int, TypeVarType]]]]:
    """Formals with shape TypeVars: (formal index, [(dim index, tvar)]).

    Plain ndarray formals, positional, defaulted or keyword-only, and
    `X | None` of one; anything fancier (star args, non-array shapes)
    stays out of the check.
    """
    out: list[tuple[int, list[tuple[int, TypeVarType]]]] = []
    for i, (tp, kind) in enumerate(zip(sig.arg_types, sig.arg_kinds)):
        if kind not in (ARG_POS, ARG_OPT, ARG_NAMED, ARG_NAMED_OPT):
            continue
        parts = _parts_or_unpack(tp)
        if parts is None:
            # `breaks: Bool[N] | None = None`: the array member names the size.
            stripped = _strip_optional(tp)
            parts = _parts_or_unpack(stripped) if stripped is not tp else None
        if parts is None:
            continue
        positions = [(d, t) for d, t in enumerate(parts[0]) if isinstance(t, TypeVarType)]
        if positions:
            out.append((i, positions))
    return out


def _strip_optional(tp: Type) -> Type:
    """The single non-None union member, else the type itself."""
    proper = get_proper_type(tp)
    if not isinstance(proper, UnionType):
        return tp
    members = [m for m in proper.relevant_items() if not isinstance(get_proper_type(m), NoneType)]
    if len(members) != 1:
        return tp
    return members[0]


_SEQUENCE_FULLNAMES = frozenset(
    {"builtins.list", "collections.abc.Sequence", "typing.Sequence"}
)


def _actual_axes(formal: Type, adims: Sequence[int | Type]) -> dict[int, int]:
    """Formal dim index -> the axis of the actual it stands for.

    The same index, unless the formal has a `*Ts`: the dims behind it
    are counted from the end of the actual. `x: F64[*Ts, K, N]` given a
    `(4, 7)` array has `K` on axis 0, and given `(2, 6, 4, 7)` on axis
    2; read at index 1, `K` was right only where `*Ts` stood for one
    axis. An actual with a `*Ts` of its own has no known rank: its dims
    before that are counted from the start and those after it from the
    end.
    """
    parts = _parts_or_unpack(formal)
    if parts is None:
        stripped = _strip_optional(formal)
        parts = _parts_or_unpack(stripped) if stripped is not formal else None
    if parts is None:
        return {}
    fdims = parts[0]

    def unpack_at(dims: Sequence[int | Type]) -> int | None:
        for k, d in enumerate(dims):
            if not isinstance(d, int) and isinstance(get_proper_type(d), UnpackType):
                return k
        return None

    f_at, a_at = unpack_at(fdims), unpack_at(adims)
    if f_at is None:
        return {k: k for k in range(min(len(fdims), len(adims)))}
    behind = len(fdims) - f_at - 1
    if a_at is None and len(adims) < f_at + behind:
        return {}
    head = f_at if a_at is None else min(f_at, a_at)
    tail = behind if a_at is None else min(behind, len(adims) - a_at - 1)
    axes = {k: k for k in range(head)}
    axes.update({len(fdims) - 1 - j: len(adims) - 1 - j for j in range(tail)})
    return axes


def _sequence_element(tp: Type) -> Type | None:
    """Element type of a homogeneous list/Sequence formal, else None."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance):
        return None
    if proper.type.fullname not in _SEQUENCE_FULLNAMES:
        return None
    if len(proper.args) != 1:
        return None
    return proper.args[0]


def _align_pair(
    fname: str, fdims: list[int | Type], adims: list[int | Type]
) -> list[tuple[str, int, TypeVarLikeType, int, int | None]]:
    """Align formal dims (possibly with one *Ts segment) to actual dims.

    Returns (formal name, axis, tvar, actual size, segment index) for
    each provable actual int under a shape tvar; unprovable dims are
    skipped. The segment index scopes *Ts comparisons element-wise:
    elements of one unpack segment never conflict with each other,
    only with the same position of another segment.
    """
    raw: list[tuple[int | Type, int | Type, int | None]] = []
    uidx = -1
    unpack_dim: Type | None = None
    for k, fd in enumerate(fdims):
        if isinstance(fd, int):
            continue
        if isinstance(get_proper_type(fd), UnpackType):
            uidx = k
            unpack_dim = fd
            break
    if uidx == -1:
        raw = [(fd, ad, None) for fd, ad in zip(fdims, adims)]
    else:
        pre, suf = fdims[:uidx], fdims[uidx + 1 :]
        if len(adims) < len(pre) + len(suf):
            return []
        raw = [(fd, ad, None) for fd, ad in zip(pre, adims[: len(pre)])]
        if suf:
            raw.extend(
                (fd, ad, None)
                for fd, ad in zip(suf, adims[len(adims) - len(suf) :])
            )
        seg = adims[len(pre) : len(adims) - len(suf) if suf else len(adims)]
        assert unpack_dim is not None
        upack = get_proper_type(unpack_dim)
        assert isinstance(upack, UnpackType)
        tvt = get_proper_type(upack.type)
        if isinstance(tvt, TypeVarTupleType):
            raw.extend((tvt, a, j) for j, a in enumerate(seg))
    out: list[tuple[str, int, TypeVarLikeType, int, int | None]] = []
    for axis, (fd, ad, seg) in enumerate(raw):
        if isinstance(fd, (TypeVarType, TypeVarTupleType)) and isinstance(ad, int):
            out.append((fname, axis, fd, ad, seg))
    return out


# One member type for each union-typed actual expression of a call (see
# `_union_actual_variants`).
ActualOverrides = dict[Expression, Type]


def _actual_type(
    ctx: FunctionSigContext | MethodSigContext, expr: Expression, overrides: ActualOverrides | None
) -> Type:
    """The type of an actual argument, or the member `overrides` gives it."""
    if overrides and expr in overrides:
        return overrides[expr]
    return expression_type(ctx.api, expr)


def _actual_members(tp: Type) -> list[Type] | None:
    """The array members of a union actual (`None` dropped), else None."""
    members = _union_members(tp)
    if members is not None:
        return members
    optional = _optional_members(tp)
    if optional is None:
        return None
    arrays = [m for m in optional if not isinstance(get_proper_type(m), NoneType)]
    return arrays or None


def _union_actual_variants(
    sig: CallableType, ctx: FunctionSigContext | MethodSigContext
) -> list[ActualOverrides]:
    """Per-member views of the union-typed array actuals of a call (issue 331).

    `xl(t, p)` with `p: F64[3, 2] | F64[6, 2]` is checked once for each
    member of `p`, as operators are: a member that conflicts is a call
    that can fail. An optional actual (`F64[N] | None`) is checked with
    its array member. Several union actuals pair index-wise (exact for
    co-derived unions, see `_distribute_pairings`); actuals of different
    member counts are not split. One empty view when nothing splits.
    """
    found: list[tuple[Expression, list[Type]]] = []
    if len(ctx.args) != len(sig.arg_types):
        return [{}]
    for i, kind in enumerate(sig.arg_kinds):
        if kind not in (ARG_POS, ARG_OPT, ARG_NAMED, ARG_NAMED_OPT) or len(ctx.args[i]) != 1:
            continue
        expr = ctx.args[i][0]
        try:
            members = _actual_members(expression_type(ctx.api, expr))
        except Exception:
            _swallowed(ctx, "_union_actual_variants")
            continue
        if members is not None:
            found.append((expr, members))
    widths = {len(members) for _, members in found if len(members) > 1}
    if not found or len(widths) > 1:
        return [{}]
    width = widths.pop() if widths else 1
    return [
        {expr: members[k] if len(members) == width else members[0] for expr, members in found}
        for k in range(width)
    ]


def _literal_dims(tp: Type) -> list[int | Type] | None:
    """The dims of an actual for the call-site check, an `int` or `Any` size as `Any`.

    Only literal sizes are compared there, so an `int` axis
    (`F64[int, 3]`, `np.zeros((n, 3))`) no longer hides its known
    neighbours (issue 355).
    """
    parts = _parts_or_unpack(tp)
    if parts is not None:
        return list(parts[0])
    proper = get_proper_type(tp)
    if not (isinstance(proper, Instance) and _is_array_class(proper.type.fullname) and len(proper.args) == 2):
        return None
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType) or any(isinstance(get_proper_type(i), UnpackType) for i in shape.items):
        return None
    dims: list[int | Type] = []
    for item in shape.items:
        value = _dim_value(item)
        dims.append(AnyType(TypeOfAny.explicit) if value is None else value)
    return dims


def _pairs_for_actual(
    fname: str,
    formal_tp: Type,
    actual_expr: Expression,
    ctx: FunctionSigContext | MethodSigContext,
    overrides: ActualOverrides | None = None,
) -> list[tuple[str, int, TypeVarLikeType, int, int | None]]:
    """Pair one formal type with one actual expression (issue #53).

    Bare ndarrays (and single-non-None unions like Optional) align
    directly; homogeneous list/Sequence element types align element-wise
    for list displays (and once for stored lists via the joined arg).
    """
    fparts = _parts_or_unpack(_strip_optional(formal_tp))
    union = fparts is None and isinstance(get_proper_type(formal_tp), UnionType)
    if fparts is not None or union:
        try:
            actual_tp = _actual_type(ctx, actual_expr, overrides)
        except Exception:
            _swallowed(ctx, "_pairs_for_actual")
            return []
        adims = _literal_dims(actual_tp)
        if adims is None:
            return []
        if fparts is None:
            # A union of heads (`x: F64[N] | F64[N, 1]`, issue 355, or with
            # a scalar member, issue 415): the one member of the actual's
            # rank is the formal it binds.
            member = _ranked_member(formal_tp, adims)
            mparts = _parts_or_unpack(member) if member is not None else None
            return _align_pair(fname, mparts[0], adims) if mparts is not None else []
        return _align_pair(fname, fparts[0], adims)
    elem = _sequence_element(_strip_optional(formal_tp))
    if elem is None:
        return []
    eparts = _parts_or_unpack(elem)
    if eparts is None:
        return []
    edims = eparts[0]
    if isinstance(actual_expr, (ListExpr, TupleExpr)):
        out: list[tuple[str, int, TypeVarLikeType, int, int | None]] = []
        for el in actual_expr.items:
            if isinstance(el, StarExpr):
                continue
            try:
                el_tp = expression_type(ctx.api, el)
            except Exception:
                _swallowed(ctx, "_pairs_for_actual")
                continue
            el_parts = _parts_or_unpack(el_tp)
            if el_parts is None:
                continue
            out.extend(_align_pair(fname, edims, el_parts[0]))
        return out
    try:
        actual_tp = expression_type(ctx.api, actual_expr)
    except Exception:
        _swallowed(ctx, "_pairs_for_actual")
        return []
    aproper = get_proper_type(actual_tp)
    if isinstance(aproper, TupleType):
        out: list[tuple[str, int, TypeVarLikeType, int, int | None]] = []
        for item in aproper.items:
            iparts = _parts_or_unpack(item)
            if iparts is None:
                continue
            out.extend(_align_pair(fname, edims, iparts[0]))
        return out
    if isinstance(aproper, Instance) and len(aproper.args) == 1:
        iparts = _parts_or_unpack(aproper.args[0])
        if iparts is not None:
            return _align_pair(fname, edims, iparts[0])
    return []


def _ranked_member(formal: Type, adims: Sequence[int | Type]) -> Type | None:
    """The one array member of a union formal with as many axes as `adims`, else None.

    `rowcov: F64[N, N] | F64[N] | float` given a 2-D array binds through
    `F64[N, N]` (issues 355, 415). Two members of that rank, or an actual
    of unknown rank, choose none.
    """
    proper = get_proper_type(formal)
    if not isinstance(proper, UnionType) or any(
        not isinstance(d, int) and isinstance(get_proper_type(d), UnpackType) for d in adims
    ):
        return None
    ranked: list[Type] = []
    for item in proper.items:
        member = get_proper_type(item)
        if not (isinstance(member, Instance) and _is_array_class(member.type.fullname) and len(member.args) == 2):
            continue
        shape = get_proper_type(member.args[0])
        if not isinstance(shape, TupleType):
            return None
        if any(isinstance(get_proper_type(i), UnpackType) for i in shape.items):
            return None
        if len(shape.items) == len(adims):
            ranked.append(item)
    return ranked[0] if len(ranked) == 1 else None


def _where(axis: int) -> str:
    """`axis 1`, or for a class's type argument (a negative axis, see `_sized_positions`) `type argument 0`."""
    return f"axis {axis}" if axis >= 0 else f"type argument {-1 - axis}"


def _conflict_pairs(
    sig: CallableType,
    ctx: FunctionSigContext | MethodSigContext,
    overrides: ActualOverrides | None = None,
) -> list[tuple[str, int, TypeVarLikeType, int, int | None]]:
    """(formal name, axis, tvar, actual size) for the call-site check.

    Covers bare ndarray formals (positional, defaulted, keyword-only
    and named), single-non-None unions (Optional/PEP-604), homogeneous
    list/Sequence element types, *args element types (every actual), and
    *Ts unpack segments element-wise (issue #53).
    """
    out: list[tuple[str, int, TypeVarLikeType, int, int | None]] = []
    if len(ctx.args) != len(sig.arg_types):
        return out
    for i, (tp, kind) in enumerate(zip(sig.arg_types, sig.arg_kinds)):
        fname = _formal_name(sig, i)
        actuals = ctx.args[i]
        if kind in (ARG_POS, ARG_OPT, ARG_NAMED, ARG_NAMED_OPT):
            if len(actuals) != 1:
                continue
            out.extend(_pairs_for_actual(fname, tp, actuals[0], ctx, overrides))
        elif kind == ARG_STAR:
            # *args: the formal type is the element type; every actual
            # binds to it, so each one is checked.
            for expr in actuals:
                out.extend(_pairs_for_actual(fname, tp, expr, ctx))
    # Only a name the call binds (issue 363): a caller's name in a
    # `Callable[[F64[N]], ...]` parameter is mypy's `[arg-type]`.
    own = {v.id for v in sig.variables}
    return [pair for pair in out if pair[2].id in own]


def _emit_call_site_conflicts(
    ctx: FunctionSigContext | MethodSigContext,
    pairs: list[tuple[str, int, TypeVarLikeType, int, int | None]],
) -> None:
    """Report shared-TypeVar size conflicts collected from call actuals.

    Occurrences key on (tvar, segment index) so one *Ts segment's own
    elements never conflict with each other, only with the same
    position of another segment.
    """
    by_var: dict[tuple[str, int | None], tuple[str, list[tuple[str, int, int]]]] = {}
    for fname, axis, tvar, size, seg in pairs:
        tname = getattr(tvar, "name", None) or tvar.fullname.rpartition(".")[2]
        key = (tvar.fullname, seg)
        name, occs = by_var.get(key, (tname, []))
        occs.append((fname, axis, size))
        by_var[key] = (name, occs)
    for _, (name, occs) in by_var.items():
        first = occs[0]
        for other in occs[1:]:
            if other[2] != first[2]:
                message = (
                    f"call-site shape conflict for '{name}': "
                    f"{first[2]} ({_arg_phrase(first[0])}, {_where(first[1])}) vs "
                    f"{other[2]} ({_arg_phrase(other[0])}, {_where(other[1])})"
                )
                # No dedup here (issue #44): mypy already collapses
                # identical messages on one line, and a process-lifetime
                # set hides real errors — under dmypy the daemon keeps
                # one plugin instance across rechecks, and in plain mypy
                # the throw-away inference pass inside comprehensions /
                # generator expressions / lambdas consumes the single
                # allowed emission, so the pass that counts stays quiet.
                ctx.api.fail(message, ctx.context, code=NUMTY_CALLSITE)
                break


def _with_fresh_ids(sig: CallableType) -> CallableType:
    """`sig` with a new id for each of its variables.

    A formula has one id for each form (`_expr_var`), and a function that
    calls itself has the ids of its own names. A size of the caller put
    in the return would then be a variable of the call, which mypy solves
    again from the arguments: `P(x[1:], x[2:])` with `y: F64["N-1"]` was
    a `P["N-2"]`.
    """
    env: dict[TypeVarId, Type] = {}
    variables: list[TypeVarLikeType] = []
    for v in sig.variables:
        if isinstance(v, TypeVarType):
            fresh = v.copy_modified(id=TypeVarId.new(0))
            env[v.id] = fresh
            variables.append(fresh)
        else:
            variables.append(v)
    if not env:
        return sig
    made = expand_type(sig, env)
    return made.copy_modified(variables=variables)


def _callsite_formula_return(
    sig: CallableType, ctx: FunctionSigContext | MethodSigContext
) -> CallableType:
    """`sig` with formula dims in its return put in the caller's terms.

    mypy cannot infer M+1 from M, so callers of `-> I64["M+1"]` saw Any
    (issue #32). The actual bindings are substituted into the return
    here: plain vars reuse the caller's object, new exprs reuse the
    form-keyed global id. Functions and methods share this.
    """
    try:
        fresh = _with_fresh_ids(sig)
        ctx = ctx._replace(default_signature=fresh) if fresh is not sig else ctx
        sig = fresh
        formals = _shape_tvar_formals(sig)
        bindings = _callsite_expr_bindings(sig, formals, ctx)
        sig = _sizes_of_chained_lambdas(sig, bindings, ctx)
        sig = _union_formula_formals(sig, bindings, ctx)
        new_ret = _substitute_return_exprs(sig, bindings, ctx)
        if new_ret is not None:
            # Formula variables only the old return mentioned are no longer
            # the callee's to bind.
            # Also a name in a `Callable[..., F64[K]]` formal (issue 357).
            formal_ids = {tv.id for formal in sig.arg_types for tv in get_all_type_vars(formal)}
            ret_ids = {tv.id for tv in _iter_tvarlikes(new_ret)}
            sig = sig.copy_modified(
                ret_type=new_ret,
                variables=[
                    v
                    for v in sig.variables
                    if v.id in formal_ids or (v.id in ret_ids and not v.fullname.startswith(_EXPR_PREFIX))
                ],
            )
        return _settle_any_bound(sig, bindings)
    except Exception:
        _swallowed(ctx, "_callsite_formula_return")
        return sig


def _union_formula_formals(
    sig: CallableType, bindings: dict[str, int | Type | PolyForm], ctx: FunctionSigContext | MethodSigContext
) -> CallableType:
    """`sig` with the union formals that hold a formula put in the caller's terms (issue 415).

    `fill(alpha: F64[K], x: F64[K] | F64["K-1"])`: an argument matches
    either member, so mypy infers nothing from `x`, and the formula, a
    variable of its own, was solved to `Never`; a `(K-1,)` argument was
    refused. When the other formals bind every name of the formula, the
    member is written in the sizes those give (the caller's `K-1`, or
    `2` for a `3`), and so are the plain names of the union that they
    bind, so that the union solves nothing and the argument is compared
    with both members. A name bound to `int` or `Any` makes its size
    `Any`. A formula that another formal mentions is mypy's to solve.
    """
    if not any(
        isinstance(get_proper_type(formal), UnionType)
        and any(tv.fullname.startswith(_EXPR_PREFIX) for tv in _iter_tvarlikes(formal))
        for formal in sig.arg_types
    ):
        return sig
    own_ids = {v.id for v in sig.variables}
    bindings = {**bindings, **_loose_bindings(sig, bindings, ctx)}
    new_args = list(sig.arg_types)
    solved: set[TypeVarId] = set()
    for i, formal in enumerate(sig.arg_types):
        proper = get_proper_type(formal)
        if not isinstance(proper, UnionType):
            continue
        elsewhere = {tv.id for j, other in enumerate(sig.arg_types) if j != i for tv in get_all_type_vars(other)}

        def bound_formula(tvar: TypeVarType) -> bool:
            form = _form_of(tvar)
            return (
                form is not None
                and tvar.id in own_ids
                and tvar.id not in elsewhere
                and all(name in bindings for name in _names(form))
            )

        shapes: list[tuple[int, Instance, TupleType]] = []
        for k, item in enumerate(proper.items):
            member = get_proper_type(item)
            if isinstance(member, Instance) and _is_array_class(member.type.fullname) and len(member.args) == 2:
                shape = get_proper_type(member.args[0])
                if isinstance(shape, TupleType):
                    shapes.append((k, member, shape))
        if not any(
            isinstance(tv, TypeVarType) and bound_formula(tv)
            for _, _, shape in shapes
            for tv in map(get_proper_type, shape.items)
        ):
            continue
        # Each size is solved as a return size would be, from the other formals.
        rest = sig.copy_modified(
            arg_types=[AnyType(TypeOfAny.special_form) if j == i else a for j, a in enumerate(sig.arg_types)]
        )
        items = list(proper.items)
        for k, member, shape in shapes:
            dims = list(shape.items)
            for d, dim in enumerate(dims):
                tvar = get_proper_type(dim)
                if not isinstance(tvar, TypeVarType):
                    continue
                form = _form_of(tvar)
                if form is None:
                    names = [tvar.fullname] if tvar.id in own_ids and tvar.fullname in bindings else []
                elif bound_formula(tvar):
                    names = list(_names(form))
                else:
                    names = []
                if not names:
                    continue
                values = [bindings[name] for name in names]
                if any(
                    isinstance(v, Type) and (isinstance(get_proper_type(v), AnyType) or _is_plain_int(v))
                    for v in values
                ):
                    sized: Type | None = AnyType(TypeOfAny.special_form)
                else:
                    sized = _substitute_size(rest, tvar, bindings, ctx, frozenset())
                sized_proper = get_proper_type(sized) if sized is not None else None
                if sized is None or (
                    isinstance(sized_proper, TypeVarType) and _is_unknown_fullname(sized_proper.fullname)
                ):
                    continue
                dims[d] = sized
                if form is not None:
                    solved.add(tvar.id)
            if any(new is not old for new, old in zip(dims, shape.items)):
                items[k] = member.copy_modified(args=[shape.copy_modified(items=dims), member.args[1]])
        new_args[i] = UnionType(items, line=proper.line, column=proper.column)
    if not solved:
        return sig
    # A solved formula is a size of the caller's now, even where it prints
    # as the callee's own (the caller names `K` too): no longer inferred.
    return sig.copy_modified(arg_types=new_args, variables=[v for v in sig.variables if v.id not in solved])


def _sizes_of_chained_lambdas(
    sig: CallableType, bindings: dict[str, int | Type | PolyForm], ctx: FunctionSigContext | MethodSigContext
) -> CallableType:
    """`sig` with the sizes its arrays bind in the caller's terms, for a lambda that takes what another returns.

    `pipe(x, lambda z: z[1:], lambda z: z[1:])`, with `x: F64[A]`,
    `Callable[[F64[A]], F64[B]]` and `Callable[[F64[B]], F64[C]]`. mypy
    types the lambdas while `A` and `B` are not solved, so `B` was `A-1`
    and `C` was `B-1`: sizes of their own, in which nothing puts the
    caller's. The lambdas are read here one after the other, each with
    the sizes that are known by then. A size this cannot read is `Any`.
    """
    lambdas: list[tuple[CallableType, LambdaExpr]] = []
    for formal, actuals in zip(sig.arg_types, ctx.args):
        proper = get_proper_type(formal)
        if isinstance(proper, CallableType) and len(actuals) == 1 and isinstance(actuals[0], LambdaExpr):
            lambdas.append((proper, actuals[0]))
    taken = {tv.id for formal, _ in lambdas for tp in formal.arg_types for tv in get_all_type_vars(tp)}
    linked = taken & {tv.id for formal, _ in lambdas for tv in get_all_type_vars(formal.ret_type)}
    own = {v.id: v for v in sig.variables if isinstance(v, TypeVarType) and _is_int_bound(v)}
    if not linked & own.keys():
        return sig
    env: dict[TypeVarId, Type] = {}
    for ident in taken & own.keys():
        if own[ident].fullname in bindings:
            size = _substitute_size(sig, own[ident], bindings, ctx, frozenset())
            if size is not None:
                env[ident] = size
    for _ in lambdas:
        for formal, given in lambdas:
            wanted = {tv.id for tv in get_all_type_vars(formal.ret_type)} & linked - env.keys()
            known = [expand_type(tp, env) for tp in formal.arg_types]
            if wanted and not any(tv.id in own for tp in known for tv in get_all_type_vars(tp)):
                env.update(_returned_sizes(formal, given, known, wanted, ctx))
    env.update({ident: AnyType(TypeOfAny.special_form) for ident in linked & own.keys() - env.keys()})
    return sig.copy_modified(
        arg_types=[expand_type(tp, env) for tp in sig.arg_types],
        ret_type=expand_type(sig.ret_type, env),
        variables=[v for v in sig.variables if v.id not in env],
    )


def _returned_sizes(
    formal: CallableType, given: LambdaExpr, params: list[Type], wanted: set[TypeVarId],
    ctx: FunctionSigContext | MethodSigContext,
) -> dict[TypeVarId, Type]:
    """What the lambda `given` returns for each size of `wanted` in the return of `formal`, for these parameters."""
    checker = cast(TypeChecker, ctx.api)
    context = formal.copy_modified(arg_types=params, ret_type=AnyType(TypeOfAny.special_form))
    deferred = checker.current_node_deferred
    with checker.msg.filter_errors(), checker.local_type_map:
        made = get_proper_type(checker.get_expression_type(given, context))
    checker.current_node_deferred = deferred
    declared = _parts_or_unpack(formal.ret_type)
    found = _parts_or_unpack(made.ret_type) if isinstance(made, CallableType) else None
    if declared is None or found is None or len(declared[0]) != len(found[0]):
        return {}
    whole = ctx.api.named_generic_type(INT_FULLNAME, [])
    return {
        dim.id: LiteralType(size, whole) if isinstance(size, int) else size
        for dim, size in zip(declared[0], found[0])
        if isinstance(dim, TypeVarType) and dim.id in wanted and isinstance(size, (int, TypeVarType))
    }


def _loose_bindings(
    sig: CallableType, bindings: dict[str, int | Type | PolyForm], ctx: FunctionSigContext | MethodSigContext
) -> dict[str, Type]:
    """`Any` for each name of the callee that an array argument gives an `int` or `Any` size.

    `_callsite_expr_bindings` reads only arguments with named or literal
    sizes, so `fill(d, s)` with `d: F64[int]` bound nothing, and a
    formula over that name was `Never` (issue 415).
    """
    own_ids = {v.id for v in sig.variables}
    out: dict[str, Type] = {}
    for j, formal in enumerate(sig.arg_types):
        if j >= len(ctx.args) or len(ctx.args[j]) != 1:
            continue
        fparts = _parts_or_unpack(_strip_optional(formal))
        actual = get_proper_type(expression_type(ctx.api, ctx.args[j][0]))
        if fparts is None or not (
            isinstance(actual, Instance) and _is_array_class(actual.type.fullname) and len(actual.args) == 2
        ):
            continue
        shape = get_proper_type(actual.args[0])
        if not isinstance(shape, TupleType) or len(shape.items) != len(fparts[0]):
            continue
        for fdim, item in zip(fparts[0], shape.items):
            if (
                isinstance(fdim, TypeVarType)
                and fdim.id in own_ids
                and _form_of(fdim) is None
                and fdim.fullname not in bindings
                and (_is_plain_int(item) or isinstance(get_proper_type(item), AnyType))
            ):
                out[fdim.fullname] = AnyType(TypeOfAny.special_form)
    return out


def _is_int_bound(tv: TypeVarType) -> bool:
    upper = get_proper_type(tv.upper_bound)
    return isinstance(upper, Instance) and upper.type.fullname == INT_FULLNAME


def _substitute_size(
    sig: CallableType,
    dim: TypeVarType,
    bindings: dict[str, int | Type | PolyForm],
    ctx: FunctionSigContext | MethodSigContext,
    seen: frozenset[TypeAliasType],
) -> Type | None:
    """One size of a return outside an array, in the caller's terms (None when nothing changed)."""
    try:
        shape = TupleType([dim], ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)]))
        array = ctx.api.named_generic_type(NDARRAY_FULLNAME, [shape, AnyType(TypeOfAny.special_form)])
        sub = get_proper_type(_substitute_return_exprs(sig.copy_modified(ret_type=array), bindings, ctx, seen))
    except Exception:
        _swallowed(ctx, "_substitute_size")
        return None
    if not isinstance(sub, Instance) or len(sub.args) != 2:
        return None
    items = get_proper_type(sub.args[0])
    if not isinstance(items, TupleType) or len(items.items) != 1:
        return None
    return items.items[0]


def _receiver_names(ctx: FunctionSigContext | MethodSigContext) -> set[str]:
    """Names in the class arguments of a method call's receiver.

    `_subst_method_sig` has put the arguments in, so in the signature
    these names are the caller's.
    """
    if not isinstance(ctx, MethodSigContext):
        return set()
    receiver = get_proper_type(ctx.type)
    if isinstance(receiver, TupleType):
        receiver = receiver.partial_fallback
    if not isinstance(receiver, Instance):
        return set()
    return {name for tv in _iter_tvarlikes(receiver) for name in _form_names(tv)}


def _is_local(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> bool:
    """Whether the callee is defined in a function.

    Its fullname then has no module. One in a method is named after the
    class, and a method of a local class has `@line` in its name.
    """
    fullname = getattr(sig.definition, "fullname", None) or ""
    if not fullname or "." not in fullname or "@" in fullname:
        return bool(fullname)
    modules = getattr(ctx.api, "modules", None)
    return not getattr(sig.definition, "info", None) and bool(modules) and fullname.rpartition(".")[0] not in modules


def _enclosing_names(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> set[str]:
    """Names the scope of the callee binds: its class's, or for a local function the caller's.

    A function defined at the top of a module or in a class binds a
    name its parameters do not mention only through its class; one
    defined in a function (its fullname is not qualified, or a local
    class's carries `@line`) also sees the names of the functions
    around it, which hold the call too.
    """
    definition = sig.definition
    if definition is not None and not _is_local(sig, ctx):
        info = getattr(definition, "info", None)
        return {tv.fullname for tv in getattr(getattr(info, "defn", None), "type_vars", None) or []}
    scope = getattr(ctx.api, "scope", None)
    func = scope.current_function() if scope is not None else None
    return _signature_names(scope, func) if func is not None else set()


def outer_sizes(sig: CallableType, ctx: FunctionSigContext | MethodSigContext, value: bool = False) -> set[str]:
    """The sizes that only the return of a local function names and a function around it binds, by fullname.

    `def resid(b: F64[D]) -> F64[N]` inside `fit(x: F64[N, D])`: its `N`
    is the `N` of `fit`, one size for every call. A name that a
    parameter mentions takes its size from the argument. With `value`
    (a parameter `f: Callable[[F64[D]], F64[N]]`) all sizes are the caller's.
    """
    owner = getattr(sig.definition, "fullname", None)
    stack = getattr(getattr(ctx.api, "scope", None), "stack", None) or []
    around = {getattr(item, "fullname", None) for item in stack[1:]} - {owner}
    if not around or not value and not _is_local(sig, ctx):
        return set()
    solved = set() if value else {
        name for tp in sig.arg_types for tv in _iter_tvarlikes(tp) for name in (tv.fullname, *_form_names(tv))
    }
    outer: set[str] = set()
    formulas: list[TypeVarType] = []
    for tv in (tv for tp in [*(sig.arg_types if value else ()), sig.ret_type] for tv in _iter_tvarlikes(tp)):
        if not isinstance(tv, TypeVarType) or tv.fullname in solved or not _is_int_bound(tv):
            continue
        if tv.fullname.startswith(_EXPR_PREFIX):
            formulas.append(tv)
        elif _normalize_ns(tv.id.namespace) in around:
            outer.add(tv.fullname)
    bound = outer | (_enclosing_names(sig, ctx) - solved - {v.fullname for v in sig.variables})
    return outer | {tv.fullname for tv in formulas if _form_names(tv) <= bound}


def without_shadowed(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> CallableType:
    """A local function's `sig` without a variable that no type of it has: its `N` is that of the function around it."""
    if not _is_local(sig, ctx):
        return sig
    used = {tv.id: tv.fullname for tp in [*sig.arg_types, sig.ret_type] for tv in get_all_type_vars(tp)}
    kept = [v for v in sig.variables if v.id in used or v.fullname not in used.values()]
    return sig if len(kept) == len(sig.variables) else sig.copy_modified(variables=kept)


def _callers_names(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> set[str]:
    """Names in the signature that are the caller's, so not for the call to solve.

    Those in the receiver's arguments, and for a local callee those of
    the functions around it, which hold the call too.
    """
    names = _receiver_names(ctx) | (_enclosing_names(sig, ctx) if _is_local(sig, ctx) else set())
    return names - {v.fullname for v in sig.variables}


def _settle_any_bound(sig: CallableType, bindings: dict[str, int | Type | PolyForm]) -> CallableType:
    """`sig` with every size the call bound to `Any` written as `Any`.

    An argument of unknown rank binds the sizes of its formal to `Any`
    (see `_callsite_expr_bindings`). Left as variables, mypy solves them
    again from every argument, by a join of the lower bounds in the
    order of a set of types. With `Any`, a caller's name and a literal
    among the bounds the join is `Any` in one order and `object` in
    another, so the same call was an error (`Value of type variable "T"
    cannot be "object"`) in some runs and clean in others (issue 284).
    Written as `Any` in the formals and the return, and dropped from the
    variables, the size is not solved a second time.
    """
    env: dict[TypeVarId, Type] = {}
    for v in sig.variables:
        if not isinstance(v, TypeVarType):
            continue
        bound = bindings.get(v.fullname)
        if isinstance(bound, Type) and isinstance(get_proper_type(bound), AnyType):
            env[v.id] = AnyType(TypeOfAny.explicit)
    if not env:
        return sig
    return sig.copy_modified(
        arg_types=[expand_type(tp, env) for tp in sig.arg_types],
        ret_type=expand_type(sig.ret_type, env),
        variables=[v for v in sig.variables if v.id not in env],
    )


def _sizes_in_containers(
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
        for expr in exprs:
            if expr in starred or isinstance(expr, LambdaExpr):
                continue
            actual = get_proper_type(_quiet_type(ctx, expr))
            if isinstance(actual, Overloaded) or isinstance(actual, CallableType) and actual.variables:
                continue  # its names are its own
            named = {tv.fullname for tv in get_all_type_vars(actual)}
            for constraint in infer_constraints(formal, actual, SUPERTYPE_OF):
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


def _callsite_expr_bindings(
    sig: CallableType,
    formals: list[tuple[int, list[tuple[int, TypeVarType]]]],
    ctx: FunctionSigContext | MethodSigContext,
) -> dict[str, int | Type | PolyForm]:
    """Callee var fullname -> actual dim for expression returns (issue #32).

    Plain formal dims bind directly to the actual dim object (preserving the
    caller's TypeVar id, which also dodges the #43 stale-object leak).
    Expr formal dims in one name, c*M + k, solve M from the actual's linear
    form: an int, one of the caller's variables, or a linear form in them
    (M+1 vs N+3 gives M = N+2). A name no formal dim can solve stays out
    of the result, and `_substitute_return_exprs` makes the return dims
    that need it unknown.
    """
    from numty_plugin import _resolve_dim
    bindings: dict[str, int | Type | PolyForm] = {}
    own_ids = {v.id for v in sig.variables}
    outside = _callers_names(sig, ctx)
    later: list[tuple[PolyForm, int | Type, int, int]] = []

    def solve(form_f: PolyForm, adim: int | Type, i: int, dim: int, m_full: str, shown: PolyForm) -> None:
        """Bind `M` of `c*M + k` from the actual size `adim`, where that divides exactly.

        `c` and `k` may be forms over names already bound (`C*D` with `C`
        bound is `C*M`). Anything else leaves M unbound, and the return
        dims that need it become unknown. `shown` is the formal as written.
        """
        if m_full in bindings:
            return
        split = _linear_in(form_f, m_full)
        if split is None:
            return
        coef, rest = split
        scale = _sf.as_constant(coef)
        if scale is not None and scale <= 0:
            return
        fa = _resolve_dim(adim)
        if fa is None or _form_has_unknown(fa):
            return
        solved = _sf.exact_div(_sf.sub(fa, rest), coef)
        value = _sf.as_constant(fa)
        if value is not None and scale is not None:
            fixed = None if solved is None else _sf.as_constant(solved)
            if fixed is None or fixed < 0:
                # A fixed size no value of M can produce.
                said = _expr_str(shown) if shown == form_f else f"{_expr_str(shown)} = {_expr_str(form_f)}"
                ctx.api.fail(
                    f"call-site shape conflict: no size '{_short_var(m_full)}' "
                    f"makes {said} equal {value} "
                    f"({_arg_phrase(_formal_name(sig, i))}, axis {dim})",
                    ctx.context,
                    code=NUMTY_CALLSITE,
                )
                return
            bindings[m_full] = fixed
            return
        if solved is None:
            return
        a_full = _as_name(solved)
        if a_full is None:
            bindings[m_full] = solved
            return
        # M is one of the caller's own names: bind its object,
        # so the result is that variable and not a lookalike.
        found: Type | None = None
        if isinstance(adim, TypeVarType):
            if adim.fullname == a_full:
                found = adim
            else:
                found = _lookup_ns(
                    _expr_constituents.get(adim.fullname, {}), _ns_of_ctx(ctx), a_full
                )
        if found is None:
            found = _lookup_ns(_seen_vars, _ns_of_ctx(ctx), a_full)
        bindings[m_full] = found if found is not None else solved

    for i, positions in formals:
        if i >= len(ctx.args):
            continue
        actuals = ctx.args[i]
        if len(actuals) != 1:
            continue
        try:
            actual_tp = expression_type(ctx.api, actuals[0])
        except Exception:
            _swallowed(ctx, "_callsite_expr_bindings")
            continue
        # An `int` axis next to names (`F64[N, int]`) still binds the
        # names: `N` of `drop(a, m) -> F64["N-M", K]` (issue 581).
        parts = _parts_or_unpack(actual_tp) or _parts_with_int(actual_tp)
        if parts is None:
            continue
        adims, _ = parts
        axes = _actual_axes(sig.arg_types[i], adims)
        for dim, tvar in positions:
            if dim not in axes:
                continue
            # For *Ts formals the unpack itself sits in the dims list;
            # a formal Ts never binds like a sized dim (issue #185).
            adim = adims[axes[dim]]
            if not isinstance(adim, int) and isinstance(
                get_proper_type(adim), UnpackType
            ):
                continue
            if _is_plain_int(adim):
                # An `int` axis binds nothing: a later argument may bind
                # the name (`combine(x: F64[M, int], y: F64[L])`).
                continue
            try:
                form_f = _form_of(tvar)
                if tvar.id not in own_ids:
                    # Not the call's to bind (issue 356): a size the receiver
                    # (`c: C[N]`) or the enclosing scope already fixed. It
                    # stays itself; a different argument is mypy's error.
                    if form_f is None:
                        bindings.setdefault(tvar.fullname, tvar)
                    continue
                if form_f is None:
                    # Plain formal: direct bind (first wins).
                    if tvar.fullname not in bindings:
                        bindings[tvar.fullname] = adim
                    continue
                # Expr formal in one name, c*M + k: the actual A gives
                # M = (A - k) / c whenever that divides exactly
                # (M+1 vs K+1, M+1 vs 6, M+1 vs N+3, 2*M vs 2*N+4).
                # A product, a division or a max (`C*D`, issue 582) waits
                # for the other arguments to bind all of its names but one.
                if all(name in outside for name in _names(form_f)):
                    continue
                named = _scaled_name(form_f)
                if named is None:
                    later.append((form_f, adim, i, dim))
                    continue
                solve(form_f, adim, i, dim, named[0], form_f)
            except Exception:
                _swallowed(ctx, "_callsite_expr_bindings")
                continue
    # A size formal (`maxn: M`) binds its name to the argument's size, a
    # caller's name or a literal (issue 356): `-> F64["M+1"]` is then put
    # in the caller's terms as for an array argument.
    for i, formal in enumerate(sig.arg_types):
        tvar = get_proper_type(formal)
        if (
            i >= len(ctx.args)
            or len(ctx.args[i]) != 1
            or not isinstance(tvar, TypeVarType)
            or tvar.id not in own_ids
            or tvar.fullname in bindings
            # `Stack[T]` given 1 is a `Stack[int]`: `T` is no size.
            or not _is_int_bound(tvar)
        ):
            continue
        try:
            size = _dim_value(expression_type(ctx.api, ctx.args[i][0]))
        except Exception:
            _swallowed(ctx, "_callsite_expr_bindings")
            continue
        if isinstance(size, (int, TypeVarType)) and not isinstance(size, bool):
            bindings[tvar.fullname] = size
    try:
        bindings.update(_sizes_in_containers(sig, bindings, ctx))
    except Exception:
        _swallowed(ctx, "_callsite_expr_bindings")
    # A formula of more than one name binds the last one left, once the
    # rest are bound (issue 582): `C*D` given 12 with `C` bound to 3 is
    # `3*D`, so `D` is 4, and given `C*D` with `C` bound to `C` it is
    # `D`. Nothing is solved from a name inside a division or a max.
    for form_f, adim, i, dim in later:
        try:
            values: dict[str, int | PolyForm] = {}
            for name in _names(form_f):
                b = bindings.get(name, _sf.atom(name) if name in outside else None)
                fb = b if isinstance(b, (int, PolyForm)) else _resolve_dim(b) if b is not None else None
                if fb is not None and not _form_has_unknown(fb):
                    values[name] = fb
            left = [name for name in _names(form_f) if name not in values]
            if values and len(left) == 1:
                solve(_substitute(form_f, values), adim, i, dim, left[0], form_f)
        except Exception:
            _swallowed(ctx, "_callsite_expr_bindings")
    # Unknown-rank actuals (plain NDArray) never infer: bind the
    # formal's still-unbound tvars to Any so the result keeps its rank
    # instead of collapsing to Never (issue #62) and stays compatible
    # with declared dims in returns (issue #218: ?U is rigid and fails
    # [return-value] against int/TypeVar, Any is compatible).
    for i, positions in formals:
        if i >= len(ctx.args):
            continue
        actuals = ctx.args[i]
        if len(actuals) != 1:
            continue
        try:
            actual_tp = expression_type(ctx.api, actuals[0])
        except Exception:
            _swallowed(ctx, "_callsite_expr_bindings")
            continue
        proper_actual = get_proper_type(actual_tp)
        if not (
            _has_unknown_shape(actual_tp)
            or isinstance(proper_actual, AnyType)
            # A *Ts transpose bails to bare Any (issue #185): like an
            # unknown rank, it must not leave the return as the caller's
            # own names (which would read as exact and wrong).
            or (
                isinstance(proper_actual, Instance)
                and _is_array_class(proper_actual.type.fullname)
                and len(proper_actual.args) == 2
                and isinstance(get_proper_type(proper_actual.args[0]), AnyType)
            )
        ):
            continue
        for dim, tvar in positions:
            if tvar.fullname not in bindings:
                try:
                    # A size the call does not bind stays itself (issue 356).
                    bindings[tvar.fullname] = AnyType(TypeOfAny.explicit) if tvar.id in own_ids else tvar
                except Exception:
                    _swallowed(ctx, "_callsite_expr_bindings")
                    continue
        # Issue 218 (Floating with _S): positions misses TypeVars nested
        # inside a whole-shape alias (Floating[tuple[T]]). For unknown
        # actuals, bind any other formal TypeVar still unbound to Any so
        # tuple/Box returns do not collapse to Never/[var-annotated].
        try:
            formal_tp = sig.arg_types[i] if i < len(sig.arg_types) else None
            if formal_tp is not None:
                for tv in _iter_tvarlikes(formal_tp):
                    if isinstance(tv, TypeVarType) and tv.fullname not in bindings:
                        try:
                            bindings[tv.fullname] = AnyType(TypeOfAny.explicit) if tv.id in own_ids else tv
                        except Exception:
                            _swallowed(ctx, "_callsite_expr_bindings")
                            continue
        except Exception:
            _swallowed(ctx, "_callsite_expr_bindings")
            continue
    return bindings


def _nt_int_bindings(
    sig: CallableType,
    bindings: dict[str, int | Type | PolyForm],
    ctx: FunctionSigContext | MethodSigContext,
) -> set[str]:
    """Callee size names bound to plain `int` by size or array arguments (for NamedTuple formulas)."""
    own_ids = {v.id for v in sig.variables}
    out: set[str] = set()
    for i, formal in enumerate(sig.arg_types):
        if i >= len(ctx.args) or len(ctx.args[i]) != 1:
            continue
        tvar = get_proper_type(formal)
        try:
            actual = expression_type(ctx.api, ctx.args[i][0])
        except Exception:
            _swallowed(ctx, "_nt_int_bindings")
            continue
        if isinstance(tvar, TypeVarType) and tvar.id in own_ids and tvar.fullname not in bindings:
            if _is_plain_int(actual):
                out.add(tvar.fullname)
            continue
        fparts = _parts_or_unpack(_strip_optional(formal))
        aparts = _parts_with_int(actual)
        if fparts is None or aparts is None or len(fparts[0]) != len(aparts[0]):
            continue
        for fdim, adim in zip(fparts[0], aparts[0]):
            if (
                isinstance(fdim, TypeVarType)
                and fdim.id in own_ids
                and _form_of(fdim) is None
                and fdim.fullname not in bindings
                and _is_plain_int(adim)
            ):
                out.add(fdim.fullname)
    return out


def _subst_nt_formula_item(
    sig: CallableType,
    item: Type,
    bindings: dict[str, int | Type | PolyForm],
    int_bindings: set[str],
    ctx: FunctionSigContext | MethodSigContext,
    seen: frozenset[TypeAliasType],
) -> Type | None:
    """Substitute formula dims inside a generic NamedTuple field, keeping plain fields untouched."""
    if not any(tv.fullname.startswith(_EXPR_PREFIX) for tv in _iter_tvarlikes(item)):
        return None
    target = item
    proper = get_proper_type(item)
    if (
        int_bindings
        and isinstance(proper, Instance)
        and _is_array_class(proper.type.fullname)
        and len(proper.args) == 2
    ):
        shape = get_proper_type(proper.args[0])
        if isinstance(shape, TupleType):
            int_tp = ctx.api.named_generic_type(INT_FULLNAME, [])
            new_dims: list[Type] = []
            replaced = False
            for d in shape.items:
                dp = get_proper_type(d)
                form = _form_of(dp) if isinstance(dp, TypeVarType) else None
                if form is not None and any(n in int_bindings for n in _names(form)):
                    new_dims.append(int_tp)
                    replaced = True
                else:
                    new_dims.append(d)
            if replaced:
                has_any = any(isinstance(get_proper_type(d), AnyType) for d in new_dims)
                fb = (
                    ctx.api.named_generic_type(TUPLE_FULLNAME, [AnyType(TypeOfAny.explicit) if has_any else int_tp])
                )
                target = proper.copy_modified(args=[shape.copy_modified(items=new_dims, fallback=fb), proper.args[1]])
    try:
        sub = _substitute_return_exprs(sig.copy_modified(ret_type=target), bindings, ctx, seen)
    except Exception:
        _swallowed(ctx, "_subst_nt_formula_item")
        sub = None
    if sub is not None:
        return sub
    return None if target is item else target


def _is_plain_int(d: int | Type) -> bool:
    if isinstance(d, int):
        return False
    proper = get_proper_type(d)
    return isinstance(proper, Instance) and proper.type.fullname == INT_FULLNAME and proper.last_known_value is None


def _parts_with_int(tp: Type) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of an array whose shape mixes names with plain `int` axes (`F64[R, int]`), else None.

    An `int` axis is kept as the type it is. Without this, the return
    `F64[R, int]` of a function that chooses `R` was left to mypy, which
    has nothing to bind `R` to and made it `Never` (issue 332).
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return None
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType):
        return None
    dims: list[int | Type] = []
    for item in shape.items:
        if _is_plain_int(item):
            dims.append(item)
            continue
        value = _dim_value(item)
        if value is None:
            return None
        dims.append(value)
    if not any(isinstance(d, TypeVarType) for d in dims):
        return None
    return dims, proper.args[1]


def _context_sizes(ctx: FunctionSigContext | MethodSigContext, sig: CallableType) -> frozenset[TypeVarId]:
    """The size names of the callee's return that the type the call is checked against fixes (issue 580).

    `b: Box[K] = Box()`, `Box[K] | None`, `Box[Box[K]]` and `KBase[K]`
    for a `KSub()` give the callee's name the declared `K`. A name is
    left out where the declared type gives it two different sizes
    (`Pair[N, M]` for `-> Pair[K, K]`), or one that is no size of its
    bound: mypy would solve it to `Never` and accept the call, where a
    fresh size per name keeps the mismatch reported.
    """
    try:
        stack = getattr(getattr(ctx.api, "expr_checker", None), "type_context", None)
        context = stack[-1] if stack else None
        if context is None:
            return frozenset()
        own = {
            v.id: v
            for v in sig.variables
            if isinstance(v, TypeVarType)
            and not v.values
            and not v.fullname.startswith(_EXPR_PREFIX)
            and _is_int_bound(v)
        }
        if not own:
            return frozenset()
        found: dict[TypeVarId, Type] = {}
        clash: set[TypeVarId] = set()

        def match(ret: Type, want: Type, depth: int) -> None:
            if depth > 20:
                return
            have = get_proper_type(ret)
            if isinstance(have, TypeVarType) and have.id in own:
                old = found.get(have.id)
                if old is None:
                    found[have.id] = want
                elif not is_same_type(old, want):
                    clash.add(have.id)
                return
            if isinstance(have, Instance):
                wanted = get_proper_type(want)
                members = wanted.items if isinstance(wanted, UnionType) else [wanted]
                hits = [
                    m
                    for m in (get_proper_type(member) for member in members)
                    if isinstance(m, Instance) and m.type in have.type.mro
                ]
                if len(hits) != 1:
                    return
                mapped = map_instance_to_supertype(have, hits[0].type)
                if len(mapped.args) == len(hits[0].args):
                    for a, b in zip(mapped.args, hits[0].args):
                        match(a, b, depth + 1)
            elif isinstance(have, TupleType):
                wanted = get_proper_type(want)
                if isinstance(wanted, TupleType) and len(wanted.items) == len(have.items):
                    for a, b in zip(have.items, wanted.items):
                        match(a, b, depth + 1)

        # The call's whole return: a recursion into `Box[Box[K]]` holds
        # the inner `Box[K]` alone in `sig`.
        whole = getattr(ctx, "default_signature", None)
        match(whole.ret_type if isinstance(whole, CallableType) else sig.ret_type, context, 0)
        return frozenset(
            vid
            for vid, size in found.items()
            if vid not in clash and is_subtype(size, own[vid].upper_bound)
            and not isinstance(get_proper_type(size), AnyType)
        )
    except Exception:
        _swallowed(ctx, "_context_sizes")
        return frozenset()


def _substitute_return_exprs(
    sig: CallableType,
    bindings: dict[str, int | Type | PolyForm],
    ctx: FunctionSigContext | MethodSigContext,
    _seen: frozenset[TypeAliasType] = frozenset(),
) -> Type | None:
    """Return type with callee expr vars substituted by call bindings.

    Returns the new return Type, or None when nothing changed / unsupported.
    Plain vars use the actual object directly (caller's id); new expr forms
    reuse the form-keyed global id so an inferred N+1 is the same variable
    as an annotated I64["N+1"].

    A return dim that needs a callee name the call did not bind is
    unknown. Left alone, a plain one is `Never` to mypy, and one inside
    a formula would read as the caller's variable of the same name:
    `-> F64["N+M"]` with only M bound is not the caller's `N` plus
    anything. The exception is a dim that is itself a formal dim
    (`x: F64["N+1"]) -> F64["N+1"]`), which mypy infers on its own.

    A recursive alias (issue 243) expands forever via get_proper_type,
    so each alias is expanded once per path (cf. _iter_tvarlikes, #164).
    """
    from numty_plugin import _resolve_dim, _fresh_unknown
    # Issue 243: `-> JSON` with a recursive alias recursed until
    # RecursionError ([numty-internal] on calls that involve no array).
    # Each alias is unwrapped once per path; anything already seen stops.
    try:
        rt = sig.ret_type
        if isinstance(rt, TypeAliasType):
            if rt in _seen:
                return None
            _seen = _seen | {rt}
    except Exception:
        _swallowed(ctx, "_substitute_return_exprs")
        pass
    # Dims mypy infers by itself: every variable a formal mentions,
    # wherever it sits (`x: F64["N+1"]`, `xs: dict[str, F64[N, M]]`), also
    # through a `Callable[..., K]` or a `type[K]` (issue 357).
    inferred: set[str] = set()
    for formal in sig.arg_types:
        try:
            inferred.update(
                tv.fullname for tv in get_all_type_vars(formal) if isinstance(tv, TypeVarType)
            )
        except Exception:
            _swallowed(ctx, "_substitute_return_exprs")
            return None
    # Names a formal mentions only inside a formula (`x: F64["2*N"]`).
    in_formula: set[str] = set()
    for formal in sig.arg_types:
        try:
            for tv in get_all_type_vars(formal):
                form = _form_of(tv) if isinstance(tv, TypeVarType) else None
                if form is not None:
                    in_formula.update(_names(form))
        except Exception:
            _swallowed(ctx, "_substitute_return_exprs")
    try:
        ret_parts = _parts_or_unpack(sig.ret_type)
        if ret_parts is None:
            ret_parts = _parts_with_int(sig.ret_type)
    except Exception:
        _swallowed(ctx, "_substitute_return_exprs")
        return None
    if ret_parts is None:
        # Issues 218/222: tuple/Optional/generic returns recurse per leaf
        # instead of bailing with Never/[var-annotated]. Each ndarray leaf
        # reuses this same function via a sig copy so formula solving,
        # Any-compat for unknown actuals, and ?U minting stay identical.
        try:
            proper_ret = get_proper_type(sig.ret_type)
        except Exception:
            _swallowed(ctx, "_substitute_return_exprs")
            return None
        if (
            isinstance(proper_ret, TypeVarType)
            and not proper_ret.fullname.startswith(_EXPR_PREFIX)
            and proper_ret.fullname not in bindings
            and proper_ret.fullname not in inferred
            and proper_ret.fullname not in in_formula
            and proper_ret.id in {v.id for v in sig.variables}
            # A `Callable` value's names are its holder's (issue #35).
            and sig.definition is not None
            and not proper_ret.values
            and _is_int_bound(proper_ret)
        ):
            # A bare name of the return alone (`-> tuple[K, F64[K]]`):
            # the size the call chose, as in an array position (issue 357).
            return _fresh_own_size(ctx, proper_ret.name, proper_ret.fullname)
        if isinstance(proper_ret, TupleType):
            # Issues 244/220: a generic NamedTuple value is a TupleType
            # whose fallback is the NamedTuple Instance. Substituting field
            # dims while leaving the fallback breaks identity (Block[int,F]
            # vs Block[int,F]). Pre-PR241 bailed here (mypy default,
            # correct); only unknown-shape actuals (issue 218, bindings to
            # Any) still substitute, with items AND fallback kept consistent
            # (issue 245: Box[Any], not Box[Never]).
            try:
                fb = get_proper_type(getattr(proper_ret, "partial_fallback", None))
                fb_info = fb.type if isinstance(fb, Instance) else None
                is_nt_tuple = fb_info is not None and (
                    getattr(fb_info, "is_named_tuple", False)
                    or getattr(fb_info, "tuple_type", None) is not None
                    or getattr(fb_info, "typeddict_type", None) is not None
                )
            except Exception:
                _swallowed(ctx, "_substitute_return_exprs")
                is_nt_tuple = False
            if is_nt_tuple:
                try:
                    fb_args = list(fb.args) if isinstance(fb, Instance) else []
                except Exception:
                    _swallowed(ctx, "_substitute_return_exprs")
                    fb_args = []
                needs_any = False
                for farg in fb_args:
                    fap = get_proper_type(farg)
                    if isinstance(fap, TypeVarType) and fap.fullname in bindings:
                        fb_b = bindings[fap.fullname]
                        if isinstance(fb_b, AnyType):
                            needs_any = True
                            break
                        if isinstance(fb_b, Type):
                            try:
                                if isinstance(get_proper_type(fb_b), AnyType):
                                    needs_any = True
                                    break
                            except Exception:
                                _swallowed(ctx, "_substitute_return_exprs")
                                pass
                if not needs_any:
                    if not any(
                        tv.fullname.startswith(_EXPR_PREFIX)
                        for item in proper_ret.items
                        for tv in _iter_tvarlikes(item)
                    ):
                        return None
                    int_bindings = _nt_int_bindings(sig, bindings, ctx)
                    new_items_f: list[Type] = []
                    changed_f = False
                    for item in proper_ret.items:
                        sub_f = _subst_nt_formula_item(sig, item, bindings, int_bindings, ctx, _seen)
                        if sub_f is None:
                            new_items_f.append(item)
                        else:
                            new_items_f.append(sub_f)
                            changed_f = True
                    if not changed_f:
                        return None
                    try:
                        return proper_ret.copy_modified(items=new_items_f)
                    except Exception:
                        _swallowed(ctx, "_substitute_return_exprs")
                        return TupleType(
                            new_items_f, proper_ret.partial_fallback,
                            line=proper_ret.line, column=proper_ret.column,
                        )
                new_items_nt: list[Type] = []
                changed_nt = False
                for item in proper_ret.items:
                    try:
                        sub_sig_nt = sig.copy_modified(ret_type=item)
                    except Exception:
                        _swallowed(ctx, "_substitute_return_exprs")
                        return None
                    sub_nt = _substitute_return_exprs(sub_sig_nt, bindings, ctx, _seen)
                    if sub_nt is None:
                        new_items_nt.append(item)
                    else:
                        new_items_nt.append(sub_nt)
                        changed_nt = True
                try:
                    sub_fb_sig = sig.copy_modified(ret_type=fb)
                except Exception:
                    _swallowed(ctx, "_substitute_return_exprs")
                    return None
                new_fb = _substitute_return_exprs(sub_fb_sig, bindings, ctx, _seen)
                if new_fb is None:
                    return None
                new_fb_inst = get_proper_type(new_fb)
                if not isinstance(new_fb_inst, Instance):
                    return None
                if not changed_nt and new_fb_inst == fb:
                    return None
                try:
                    return TupleType(
                        new_items_nt, new_fb_inst, line=proper_ret.line,
                        column=proper_ret.column, implicit=proper_ret.implicit,
                    )
                except Exception:
                    _swallowed(ctx, "_substitute_return_exprs")
                    return None
            new_items = []
            changed_t = False
            for item in proper_ret.items:
                try:
                    sub_sig = sig.copy_modified(ret_type=item)
                except Exception:
                    _swallowed(ctx, "_substitute_return_exprs")
                    return None
                sub = _substitute_return_exprs(sub_sig, bindings, ctx, _seen)
                if sub is None:
                    new_items.append(item)
                else:
                    new_items.append(sub)
                    changed_t = True
            if not changed_t:
                return None
            try:
                return proper_ret.copy_modified(items=new_items)
            except Exception:
                _swallowed(ctx, "_substitute_return_exprs")
                return TupleType(
                    new_items, proper_ret.partial_fallback,
                    line=proper_ret.line, column=proper_ret.column,
                )
        if isinstance(proper_ret, TypedDictType):
            given = _nt_int_bindings(sig, bindings, ctx)
            put = {
                key: _subst_nt_formula_item(sig, item, bindings, given, ctx, _seen) or item
                for key, item in proper_ret.items.items()
            }
            changed_d = any(put[key] is not item for key, item in proper_ret.items.items())
            return proper_ret.copy_modified(item_types=list(put.values())) if changed_d else None
        if isinstance(proper_ret, UnionType):
            # Optional[X] / X | Y: substitute each member, keep Nones.
            members = list(proper_ret.items)
            new_members = []
            changed_u = False
            for item in members:
                if isinstance(get_proper_type(item), NoneType):
                    new_members.append(item)
                    continue
                try:
                    sub_sig_u = sig.copy_modified(ret_type=item)
                except Exception:
                    _swallowed(ctx, "_substitute_return_exprs")
                    return None
                sub_u = _substitute_return_exprs(sub_sig_u, bindings, ctx, _seen)
                if sub_u is None:
                    new_members.append(item)
                else:
                    new_members.append(sub_u)
                    changed_u = True
            if not changed_u:
                return None
            try:
                return UnionType.make_union(new_members)
            except Exception:
                _swallowed(ctx, "_substitute_return_exprs")
                return None
        if isinstance(proper_ret, Instance) and not _is_array_class(proper_ret.type.fullname):
            # Issue 224: generic NamedTuple/TypedDict construction takes its
            # dim from the return context (Frames[int]), not the argument.
            # Leave those for mypy; substituting would force Frames[N].
            # Exception: unknown (Any) actuals (issue 218) must still
            # substitute to Any to avoid Never/[var-annotated].
            try:
                info_nt = proper_ret.type
                is_nt = getattr(info_nt, "is_named_tuple", False)
                has_tt = getattr(info_nt, "tuple_type", None) is not None
                has_td = getattr(info_nt, "typeddict_type", None) is not None
                if is_nt or has_tt or has_td:
                    needs_any = False
                    for arg in proper_ret.args:
                        ap_nt = get_proper_type(arg)
                        if isinstance(ap_nt, TypeVarType) and ap_nt.fullname in bindings:
                            b_nt = bindings[ap_nt.fullname]
                            if isinstance(b_nt, AnyType):
                                needs_any = True
                                break
                            if isinstance(b_nt, Type):
                                try:
                                    if isinstance(get_proper_type(b_nt), AnyType):
                                        needs_any = True
                                        break
                                except Exception:
                                    _swallowed(ctx, "_substitute_return_exprs")
                                    pass
                    if not needs_any:
                        return None
            except Exception:
                _swallowed(ctx, "_substitute_return_exprs")
                pass
            # Generic class e.g. Box[T]: substitute args via bindings.
            # Unknown actuals give Any (compatible), ints become Literals.
            if not proper_ret.args:
                return None
            try:
                int_fb = ctx.api.named_generic_type(INT_FULLNAME, [])
            except Exception:
                _swallowed(ctx, "_substitute_return_exprs")
                int_fb = None
            new_args = []
            changed_a = False
            declared = _context_sizes(ctx, sig)
            for arg in proper_ret.args:
                ap = get_proper_type(arg)
                if (
                    isinstance(ap, TypeVarType)
                    and ap.id in declared
                    and ap.fullname not in bindings
                    and ap.fullname not in inferred
                ):
                    # `b: Box[K] = Box()`: no argument fixes the class's
                    # size name, and the type the call is checked
                    # against gives it one size. mypy solves the name
                    # from that type, as it does without the plugin; a
                    # fresh size there would not be the declared `K`
                    # (issue 580).
                    new_args.append(arg)
                    continue
                if isinstance(ap, TypeVarType) and ap.fullname in bindings:
                    b = bindings[ap.fullname]
                    if isinstance(b, int):
                        if int_fb is None:
                            return None
                        new_args.append(LiteralType(b, int_fb, line=ap.line, column=ap.column))
                        changed_a = True
                        continue
                    if isinstance(b, PolyForm):
                        new_args.append(AnyType(TypeOfAny.explicit))
                        changed_a = True
                        continue
                    if b is arg:
                        new_args.append(arg)
                    else:
                        new_args.append(b)
                        changed_a = True
                    continue
                if isinstance(ap, TypeVarType) and ap.fullname.startswith(_EXPR_PREFIX):
                    # A formula type argument (`-> Model[N, "N-1"]`, issue
                    # 358): solved as the one size of an array would be.
                    sized = _substitute_size(sig, ap, bindings, ctx, _seen)
                    if sized is not None:
                        new_args.append(sized)
                        changed_a = True
                        continue
                # Nested ndarray inside generic arg: recurse.
                try:
                    sub_sig_a = sig.copy_modified(ret_type=arg)
                except Exception:
                    _swallowed(ctx, "_substitute_return_exprs")
                    return None
                sub_a = _substitute_return_exprs(sub_sig_a, bindings, ctx, _seen)
                if sub_a is None:
                    new_args.append(arg)
                else:
                    new_args.append(sub_a)
                    changed_a = True
            if not changed_a:
                return None
            try:
                return proper_ret.copy_modified(args=new_args)
            except Exception:
                _swallowed(ctx, "_substitute_return_exprs")
                return Instance(proper_ret.type, new_args, line=proper_ret.line, column=proper_ret.column)
        return None
    rdims, _dtype = ret_parts
    new_dims: list[int | Type] = []
    changed = False
    own_ids = {v.id for v in sig.variables}
    enclosing = _enclosing_names(sig, ctx)
    outside = _callers_names(sig, ctx)
    # For building new expr vars we need constituent objects by fullname.
    # Caller-ns first (Phase 4 Phase 1 namespaced B keys), then any-ns.
    obj_by_fullname: dict[str, TypeVarType] = {}
    for v in bindings.values():
        if isinstance(v, TypeVarType):
            obj_by_fullname.setdefault(v.fullname, v)
    _ns = _ns_of_ctx(ctx)
    for consts in _expr_constituents.values():
        for (_n, _f), _v in consts.items():
            if _n == _ns:
                obj_by_fullname.setdefault(_f, _v)
    for (_n, _f), _v in _seen_vars.items():
        if _n == _ns:
            obj_by_fullname.setdefault(_f, _v)
    for consts in _expr_constituents.values():
        for (_n, _f), _v in consts.items():
            obj_by_fullname.setdefault(_f, _v)
    for (_n, _f), _v in _seen_vars.items():
        obj_by_fullname.setdefault(_f, _v)
    # One unknown for each size that the whole return names: the arrays of
    # `tuple[F64["N+1"], F64["M+1"]]` have two.
    whole = getattr(ctx.default_signature, "ret_type", sig.ret_type)
    sizes = [tv.fullname for tv in _iter_tvarlikes(whole)]

    def unknown(dim: TypeVarType) -> TypeVarType:
        at = sizes.index(dim.fullname) if dim.fullname in sizes else len(sizes)
        return _fresh_unknown(ctx, "callsite-return", at)

    for d in rdims:
        try:
            if isinstance(d, int):
                new_dims.append(d)
                continue
            if isinstance(get_proper_type(d), UnpackType):
                # A *Ts segment passes through untouched (issue #185).
                new_dims.append(d)
                continue
            if _is_plain_int(d):
                # An `int` axis is no name to bind (issue 332).
                new_dims.append(d)
                continue
            if not isinstance(d, TypeVarType):
                return None
            form_early = _form_of(d)
            if form_early is None:
                bound = bindings.get(d.fullname)
                if bound is None:
                    if d.fullname in inferred or d.id not in own_ids:
                        # Not this call's to bind (issue 274): a size of
                        # the receiver's class, already written in the
                        # caller's terms. Made unknown here, the items of
                        # a returned NamedTuple no longer matched its
                        # fallback (`Block[P, Any]` is not `Block[P, Any]`).
                        new_dims.append(d)
                    elif d.fullname in in_formula:
                        # A formal names it inside a formula the call
                        # could not solve (`2*N` given an odd size).
                        new_dims.append(unknown(d))
                        changed = True
                    else:
                        # A name of the return alone: one size per call
                        # and name, shared by every position (issue 307).
                        new_dims.append(_fresh_own_size(ctx, d.name, d.fullname))
                        changed = True
                    continue
                if not isinstance(bound, PolyForm):
                    # Plain return var: direct substitution preserves caller id.
                    new_dims.append(bound)
                    changed = True
                    continue
                form_r = _sf.atom(d.fullname)
            elif d.fullname in inferred:
                # The dim is a formal dim as it stands (`x: F64["N+1"])
                # -> F64["N+1"]`): mypy binds it from the argument.
                new_dims.append(d)
                continue
            else:
                form_r = form_early
            for cfull in _names(form_r):
                if cfull in bindings:
                    continue
                if cfull in outside:
                    bindings = {**bindings, cfull: _sf.atom(cfull)}
                    continue
                if cfull in inferred or cfull in in_formula or cfull.startswith(_EXPR_PREFIX):
                    continue
                if sig.definition is not None and cfull not in enclosing:
                    # A name of the return alone inside a formula
                    # (`-> F64["K+1"]`): the size the call chose for
                    # `K`, shared with the positions declared `K`
                    # (issue 357).
                    own = _fresh_own_size(ctx, cfull.rsplit(".", 1)[-1], cfull)
                    bindings = {**bindings, cfull: own}
                    obj_by_fullname[own.fullname] = own
            if any(cfull not in bindings for cfull in _names(form_r)):
                # A name the call did not bind: mypy's own answer if
                # the whole dim is a formal dim, else nothing is known.
                if d.fullname in inferred:
                    new_dims.append(d)
                else:
                    new_dims.append(unknown(d))
                    changed = True
                continue
            values: dict[str, int | PolyForm] = {}
            for cfull in _names(form_r):
                b = bindings[cfull]
                fb = b if isinstance(b, (int, PolyForm)) else _resolve_dim(b)
                if fb is not None:
                    values[cfull] = fb
            if len(values) < len(_names(form_r)):
                # A name bound to something that is no size.
                new_dims.append(unknown(d))
                changed = True
                continue
            new_form = _joined(_substitute(form_r, values))
            fixed = _sf.as_constant(new_form)
            if fixed is not None:
                new_dims.append(fixed)
                changed = True
                continue
            only_full = _as_name(new_form)
            if only_full is not None:
                # Single var: the caller's object, or nothing.
                obj = obj_by_fullname.get(only_full)
                if obj is None:
                    obj = unknown(d)
                new_dims.append(obj)
                changed = True
                continue
            new_fullname = f"__numty_expr__.{new_form!r}"
            vid = _expr_id(new_fullname)
            _expr_forms[new_fullname] = new_form
            upper = getattr(d, "upper_bound", None)
            if upper is None:
                return None
            new_obj = TypeVarType(
                name=_expr_str(new_form),
                fullname=new_fullname,
                id=vid,
                values=[],
                upper_bound=upper,
                default=AnyType(TypeOfAny.from_omitted_generics),
                line=getattr(d, "line", 0),
                column=getattr(d, "column", 0),
            )
            # Constituents for later diff() of this inferred expr.
            try:
                const_map: dict[tuple[str, str], TypeVarType] = {}
                for cfull in _names(new_form):
                    o = obj_by_fullname.get(cfull)
                    if o is not None:
                        const_map[(_ns_of_ctx(ctx), cfull)] = o
                if const_map:
                    _expr_constituents.setdefault(new_fullname, {}).update(
                        const_map
                    )
            except Exception:
                _swallowed(ctx, "_substitute_return_exprs")
                pass
            new_dims.append(new_obj)
            changed = True
        except Exception:
            _swallowed(ctx, "_substitute_return_exprs")
            return None
    if not changed:
        return None
    # Rebuild the ndarray return with the new dims.
    try:
        proper = get_proper_type(sig.ret_type)
        if not isinstance(proper, Instance) or len(proper.args) != 2:
            return None
        shape = get_proper_type(proper.args[0])
        if not isinstance(shape, TupleType):
            return None
        if len(shape.items) != len(new_dims):
            return None
        new_items: list[Type] = []
        for old_item, new_d in zip(shape.items, new_dims):
            if isinstance(new_d, int):
                old_proper = get_proper_type(old_item)
                if isinstance(old_proper, LiteralType):
                    if old_proper.value == new_d:
                        new_items.append(old_item)
                    else:
                        new_items.append(
                            LiteralType(
                                new_d, old_proper.fallback, line=old_proper.line, column=old_proper.column
                            )
                        )
                elif isinstance(old_proper, TypeVarType) and isinstance(
                    get_proper_type(old_proper.upper_bound), Instance
                ):
                    fb = get_proper_type(old_proper.upper_bound)
                    assert isinstance(fb, Instance)
                    new_items.append(
                        LiteralType(new_d, fb, line=old_proper.line, column=old_proper.column)
                    )
                else:
                    # Int from a plain bound var: reuse its Literal fallback
                    # when the bound object carries one, else bail.
                    made: Type | None = None
                    for v in bindings.values():
                        if isinstance(v, (int, PolyForm)):
                            continue
                        vp = get_proper_type(v)
                        if isinstance(vp, LiteralType):
                            made = LiteralType(
                                new_d, vp.fallback, line=vp.line, column=vp.column
                            )
                            break
                    if made is None:
                        return None
                    new_items.append(made)
            else:
                if new_d is old_item:
                    new_items.append(old_item)
                else:
                    new_items.append(new_d)
        try:
            new_shape = shape.copy_modified(items=new_items)
        except Exception:
            _swallowed(ctx, "_substitute_return_exprs")
            new_shape = TupleType(new_items, shape.partial_fallback, line=shape.line, column=shape.column)
        try:
            return proper.copy_modified(args=[new_shape, proper.args[1]])
        except Exception:
            _swallowed(ctx, "_substitute_return_exprs")
            return Instance(proper.type, [new_shape, proper.args[1]], line=proper.line, column=proper.column)
    except Exception:
        _swallowed(ctx, "_substitute_return_exprs")
        return None


# Functions whose shape argument is read whole (issue 411), by position.
TS_SHAPE_FUNCTIONS = {
    "numpy._core.multiarray.zeros": 0,
    "numpy._core.multiarray.empty": 0,
    "numpy._core.numeric.ones": 0,
    "numpy._core.numeric.full": 0,
    "numpy._core.fromnumeric.reshape": 1,
}


def _relax_free_unpack(ctx: FunctionSigContext | MethodSigContext, position: int) -> FunctionLike | None:
    """The signature for a shape that holds a bare `tuple[*Ts]` (issue 411), else None.

    `shape: tuple[*Ts]` keeps the TypeVarTuple's `tuple[object, ...]`
    bound, so `np.zeros(shape + (k, k))` broke the stubs' `tuple[int,
    ...]` bound on the shape (`[type-var]`) and `x.reshape(shape + (k,))`
    their `Sequence[SupportsIndex]` (`[arg-type]`), though every member
    of a shape is an int. For such a call both are widened to accept
    it; the function hook gives the result as for any other shape.
    """
    sig = ctx.default_signature
    call = ctx.context
    if not isinstance(sig, CallableType) or not isinstance(call, CallExpr) or len(call.args) <= position:
        return None
    if call.arg_kinds[position] != ARG_POS:
        return None
    expr = call.args[position]
    if isinstance(expr, IntExpr) or (
        isinstance(expr, TupleExpr) and not any(isinstance(item, StarExpr) for item in expr.items)
    ):
        return None
    if not _free_unpack(expression_type(ctx.api, expr)):
        return None
    loose = AnyType(TypeOfAny.special_form)
    any_tuple = ctx.api.named_generic_type(TUPLE_FULLNAME, [loose])
    variables = [
        v.copy_modified(upper_bound=any_tuple) if isinstance(v, TypeVarType) and _is_int_tuple(v.upper_bound) else v
        for v in sig.variables
    ]

    def index_sequence(tp: Type) -> bool:
        proper = get_proper_type(tp)
        if not (isinstance(proper, Instance) and proper.type.fullname == "typing.Sequence" and proper.args):
            return False
        item = get_proper_type(proper.args[0])
        return isinstance(item, Instance) and item.type.fullname == "typing.SupportsIndex"

    arg_types = [loose if index_sequence(tp) else tp for tp in sig.arg_types]
    return sig.copy_modified(variables=variables, arg_types=arg_types)


def ts_shape_signature_hook(ctx: FunctionSigContext, position: int) -> FunctionLike:
    """`_relax_free_unpack` for the functions of TS_SHAPE_FUNCTIONS."""
    try:
        return _relax_free_unpack(ctx, position) or ctx.default_signature
    except Exception:
        _swallowed(ctx, "ts_shape_signature_hook")
        return ctx.default_signature
