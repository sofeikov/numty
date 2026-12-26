"""_callsite.py — call-site changes to a signature that need the shape readers
of `_reshape` (the first call-site code is in `_types`). Top-level imports go
to earlier layers only (order in tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, cast

from mypy.argmap import map_actuals_to_formals
from mypy.checkexpr import has_uninhabited_component
from mypy.errorcodes import ARG_TYPE
from mypy.expandtype import expand_type_by_instance
from mypy.maptype import map_instance_to_supertype
from mypy.nodes import (
    ARG_NAMED, ARG_NAMED_OPT, ARG_OPT, ARG_POS, CallExpr, Context, Decorator, FuncDef, NameExpr, Node,
    OverloadedFuncDef, RefExpr, TypeInfo,
)
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext, MethodSigContext
from mypy.subtypes import is_same_type
from mypy.typeops import get_all_type_vars, make_simplified_union
from mypy.types import (
    AnyType, CallableType, Instance, NoneType, Overloaded, TupleType, Type, TypeAliasType, TypeOfAny, TypeType,
    TypeVarId, TypeVarTupleType, TypeVarType, UninhabitedType, UnionType, UnpackType, flatten_nested_unions,
    get_proper_type,
)

from ._library import LIB, is_array_class as _is_array_class
from ._errors import NUMTY_AXIS, NUMTY_CALLSITE, NUMTY_NAMES, _swallowed
from ._exprs import _expr_str, _form_of, _iter_tvarlikes, _short_var
from shaperules import forms as _sf
from ._forms import _names, _substitute
from shaperules.forms import PolyForm

from ._forms import _form_has_unknown, _forms_provably_ne, _scaled_name
from ._guards import _never_above, _site_facts
from ._heads import _index_recorded_exceeds
from ._indexing import _recorded_for_operand
from ._memo import expression_type
from ._types import (
    INT_FULLNAME, _differ_as, _dim_str, _dim_value, _dims_provably_ne, _dims_str, _fixed_shape, _has_unpack,
    _info_mentions_array, _mentions_ndarray, _named_sizes_differ, _names_enabled, _ndarray_parts, _parts_or_unpack,
    _report_mask_names, _report_names, _shape_note_str,
)
from ._callbind import (
    ActualOverrides, _actual_axes, _actual_type, _arg_phrase, _formal_name, _is_int_bound, _ranked_member,
    _shape_tvar_formals, _strip_optional, _where,
)
from ._reshape import _is_plain_int, _known_rank_parts, _ndarrays_in, _scalar_key
from ._reshape import _is_numpy_scalar

if TYPE_CHECKING:
    from mypy.checker import TypeChecker


def _is_int_instance(tp: Type) -> bool:
    proper = get_proper_type(tp)
    return isinstance(proper, Instance) and proper.type.fullname == INT_FULLNAME and not proper.args


def _container_args(inst: Instance) -> list[Type] | None:
    """Type arguments of a container of arrays with `int` sizes as `Any`, else None."""
    info = inst.type
    if _is_array_class(info.fullname) or not inst.args or not _info_mentions_array(info):
        return None
    tvars = info.defn.type_vars
    if len(tvars) != len(inst.args):
        return None
    out: list[Type] = []
    changed = False
    for tvar, arg in zip(tvars, inst.args):
        # A size position: the class variable is bounded by `int`.
        if isinstance(tvar, TypeVarType) and _is_int_instance(tvar.upper_bound) and _is_int_instance(arg):
            out.append(AnyType(TypeOfAny.explicit))
            changed = True
        else:
            out.append(arg)
    return out if changed else None


def _int_sizes_accept_any(tp: Type, depth: int = 0) -> Type:
    """A formal with `int` in a container's size position written as `Any`.

    `rows: I64[int]` takes an array of any size, named or literal: the
    shape of an ndarray is covariant. `box: Box[int]`, for a NamedTuple
    or a class `Box(Generic[F])` of arrays, did not take `Box[F]` or
    `Box[Literal[1]]`, because a class is invariant in its parameters
    (issue 279). `int` in a size means that the size is not followed,
    so at a call it is written as `Any`, which every size fits.
    """
    if depth > 6:
        return tp
    proper = get_proper_type(tp)
    if isinstance(proper, UnionType):
        items = [_int_sizes_accept_any(item, depth + 1) for item in proper.items]
        if all(new is old for new, old in zip(items, proper.items)):
            return tp
        return UnionType(items, proper.line, proper.column)
    if isinstance(proper, TupleType):
        # A NamedTuple value: the fallback carries the class arguments,
        # and the items are the fields with those arguments put in. Both
        # change, or `list[Box[int]]` (invariant) still refuses the items.
        args = _container_args(proper.partial_fallback)
        if args is None:
            return tp
        fallback = proper.partial_fallback.copy_modified(args=args)
        fields = fallback.type.tuple_type
        if fields is None:
            return proper.copy_modified(fallback=fallback)
        expanded = get_proper_type(expand_type_by_instance(fields, fallback))
        if not isinstance(expanded, TupleType) or len(expanded.items) != len(proper.items):
            return proper.copy_modified(fallback=fallback)
        return proper.copy_modified(items=expanded.items, fallback=fallback)
    if isinstance(proper, Instance) and proper.args:
        args = _container_args(proper)
        base = proper.args if args is None else args
        inner = [_int_sizes_accept_any(arg, depth + 1) for arg in base]
        if args is None and all(new is old for new, old in zip(inner, proper.args)):
            return tp
        return proper.copy_modified(args=inner)
    return tp


def _relax_dynamic_formals(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> CallableType:
    """`sig` for a call whose arguments have sizes that are not followed.

    Two changes, both for containers of arrays (issue 279):

    - `int` in a container's size position accepts any size (see
      `_int_sizes_accept_any`).
    - `def pair(flags: F64[int, S], box: Box[S])` called with
      `np.zeros((n, n))` and a `Box[S]`: the array solved `S` as `int`,
      and the container, invariant in `S`, was then refused (`Cannot
      infer value of type parameter "S"`). A size of the array argument
      that is `int` or `Any` says nothing about `S`, so that position of
      that formal is written as `Any` and the container binds `S`. This
      is done only when a formal that is not an array names `S` too:
      with arrays alone mypy's answer was already right.
    """
    try:
        arg_types = [_int_sizes_accept_any(tp) for tp in sig.arg_types]
        outside: set[str] = set()
        for tp in sig.arg_types:
            if _parts_or_unpack(_strip_optional(tp)) is None:
                outside.update(tv.fullname for tv in _iter_tvarlikes(tp) if isinstance(tv, TypeVarType))
        if outside and len(ctx.args) == len(arg_types):
            for i, tp in enumerate(arg_types):
                # The formal's shape is read as written: `_shape_tvar_formals`
                # leaves out a formal with an `int` size next to the name.
                formal = get_proper_type(_strip_optional(tp))
                if (
                    len(ctx.args[i]) != 1
                    or not isinstance(formal, Instance)
                    or not _is_array_class(formal.type.fullname)
                    or len(formal.args) != 2
                ):
                    continue
                shape = get_proper_type(formal.args[0])
                if not isinstance(shape, TupleType):
                    continue
                actual = _known_rank_parts(expression_type(ctx.api, ctx.args[i][0]))
                if actual is None or len(shape.items) != len(actual[0]):
                    continue
                items = list(shape.items)
                for dim, (item, adim) in enumerate(zip(shape.items, actual[0])):
                    tvar = get_proper_type(item)
                    if (
                        isinstance(tvar, TypeVarType)
                        and tvar.fullname in outside
                        and not isinstance(adim, int)
                        and (_is_plain_int(adim) or isinstance(get_proper_type(adim), AnyType))
                    ):
                        items[dim] = AnyType(TypeOfAny.explicit)
                if any(new is not old for new, old in zip(items, shape.items)):
                    arg_types[i] = formal.copy_modified(args=[shape.copy_modified(items=items), formal.args[1]])
        if all(new is old for new, old in zip(arg_types, sig.arg_types)):
            return sig
        return sig.copy_modified(arg_types=arg_types)
    except Exception:
        _swallowed(ctx, "_relax_dynamic_formals")
        return sig


def _report_call_site_names(
    sig: CallableType,
    ctx: FunctionSigContext | MethodSigContext,
    overrides: ActualOverrides | None = None,
) -> None:
    """The `[numty-names]` report at a call (issue 280, reused by 288).

    `score(ids: I64[K], d: F64[P, K])` called with an `I64[N]` and an
    `F64[N, P]` binds `K` to the caller's `N` and to its `P`. The
    callee's names are being solved here, so two of them may be one
    size; one of them cannot be two of the caller's names. The first
    array argument that names the size is compared with the later ones.
    Selection counts (issue 288) are compared the same way.
    """
    try:
        if len(ctx.args) != len(sig.arg_types):
            return
        first: dict[str, tuple[str, int, Type]] = {}

        # A name the call binds: one of the callee's variables. A name of
        # the caller's (a `Callable[[F64[N]], ...]` parameter, a receiver's
        # class argument) is not bound here, and an argument of another
        # size is mypy's own `[arg-type]` error (issue 363).
        own = {v.id for v in sig.variables}

        def check(tvar: TypeVarType, name: str, dim: int, adim: Type) -> None:
            if tvar.id not in own:
                return
            seen = first.setdefault(tvar.fullname, (name, dim, adim))
            if seen[2] is adim:
                return
            if _dims_provably_ne(seen[2], adim):
                # One name of the callee bound to two sizes that no
                # values make equal (`N` and `N-1`): an error by
                # default, like the literal case of issue #53.
                ctx.api.fail(
                    f"call-site shape conflict for '{tvar.name}': "
                    f"{_dim_str(seen[2])} ({_arg_phrase(seen[0])}, {_where(seen[1])}) vs "
                    f"{_dim_str(adim)} ({_arg_phrase(name)}, {_where(dim)})",
                    ctx.context,
                    code=NUMTY_CALLSITE,
                )
                return
            where = (
                f"call-site binding of '{tvar.name}' ({_arg_phrase(seen[0])}, {_where(seen[1])}, "
                f"and {_arg_phrase(name)}, {_where(dim)})"
            )
            _report_names(ctx, seen[2], adim, where)
            _report_mask_names(ctx, seen[2], adim, where)

        formals = dict(_shape_tvar_formals(sig))
        for i, (formal, kind) in enumerate(zip(sig.arg_types, sig.arg_kinds)):
            if kind not in (ARG_POS, ARG_OPT, ARG_NAMED, ARG_NAMED_OPT) or len(ctx.args[i]) != 1:
                continue
            actual = _parts_or_unpack(_actual_type(ctx, ctx.args[i][0], overrides))
            if actual is None:
                continue
            positions = formals.get(i)
            if positions is None:
                # A union formal binds through its member of the actual's
                # rank (`rowcov: F64[N, N] | F64[N] | float`, issue 415).
                member = _ranked_member(formal, actual[0])
                mparts = _parts_or_unpack(member) if member is not None else None
                if member is None or mparts is None:
                    continue
                formal = member
                positions = [(d, t) for d, t in enumerate(mparts[0]) if isinstance(t, TypeVarType)]
            name = _formal_name(sig, i)
            axes = _actual_axes(formal, actual[0])
            for dim, tvar in positions:
                if dim not in axes:
                    continue
                adim = actual[0][axes[dim]]
                if isinstance(adim, int):
                    continue
                check(tvar, name, axes[dim], adim)
        _report_run_bindings(sig, ctx, own, overrides)
        _report_formula_bindings(sig, ctx, overrides)
    except Exception:
        _swallowed(ctx, "_report_call_site_names")


def _run_of(formal: Type, adims: list[int | Type]) -> tuple[TypeVarTupleType, int, list[int | Type]] | None:
    """The `*Ts` of a formal, where its run starts, and the sizes an actual of fixed rank gives it, else None."""
    parts = _parts_or_unpack(_strip_optional(formal))
    if parts is None or _has_unpack(adims):
        return None
    fdims = parts[0]
    found = [k for k, d in enumerate(fdims) if not isinstance(d, int) and isinstance(get_proper_type(d), UnpackType)]
    if len(found) != 1:
        return None
    k = found[0]
    item = fdims[k]
    unpack = get_proper_type(item) if not isinstance(item, int) else None
    if not isinstance(unpack, UnpackType):
        return None
    tvt = get_proper_type(unpack.type)
    after = len(fdims) - k - 1
    if not isinstance(tvt, TypeVarTupleType) or len(adims) < k + after:
        return None
    return tvt, k, list(adims[k : len(adims) - after])


def _report_run_bindings(
    sig: CallableType,
    ctx: FunctionSigContext | MethodSigContext,
    own: AbstractSet[object],
    overrides: ActualOverrides | None,
) -> None:
    """Two arguments that give one `*Ts` of the callee different runs (issue 581).

    `same(x: F64[*Ts], y: F64[*Ts])` with a `(C, M)` and an `(N,)` array:
    no `Ts` is both, and mypy joins the two. Runs of different lengths
    are a conflict; of one length, they are compared size by size, as
    a name bound twice is.
    """
    first: dict[object, tuple[str, int, list[int | Type]]] = {}
    for i, (formal, kind) in enumerate(zip(sig.arg_types, sig.arg_kinds)):
        if kind not in (ARG_POS, ARG_OPT, ARG_NAMED, ARG_NAMED_OPT) or len(ctx.args[i]) != 1:
            continue
        actual_tp = _actual_type(ctx, ctx.args[i][0], overrides)
        # An `int` axis (`F64[C, int]`) still has a place in the run.
        actual = _parts_or_unpack(actual_tp) or _known_rank_parts(actual_tp)
        found = _run_of(formal, list(actual[0])) if actual is not None else None
        if found is None or found[0].id not in own:
            continue
        tvt, start, run = found
        name = _formal_name(sig, i)
        seen = first.setdefault(tvt.fullname, (name, start, run))
        if seen[2] is run:
            continue
        shown = f"*{tvt.name}"
        if len(seen[2]) != len(run):
            ctx.api.fail(
                f"call-site shape conflict for '{shown}': "
                f"{_dims_str(seen[2])} ({_arg_phrase(seen[0])}) vs {_dims_str(run)} ({_arg_phrase(name)}): "
                "runs of different lengths",
                ctx.context,
                code=NUMTY_CALLSITE,
            )
            continue
        for j, (x, y) in enumerate(zip(seen[2], run)):
            if isinstance(x, int) and isinstance(y, int):
                # Literal sizes are issue #53's element-wise check.
                continue
            if x is y or _is_plain_int(x) or _is_plain_int(y):
                continue
            if _dims_provably_ne(x, y):
                ctx.api.fail(
                    f"call-site shape conflict for '{shown}': "
                    f"{_dim_str(x)} ({_arg_phrase(seen[0])}, {_where(seen[1] + j)}) vs "
                    f"{_dim_str(y)} ({_arg_phrase(name)}, {_where(start + j)})",
                    ctx.context,
                    code=NUMTY_CALLSITE,
                )
                break
            where = (
                f"call-site binding of '{shown}' ({_arg_phrase(seen[0])}, {_where(seen[1] + j)}, "
                f"and {_arg_phrase(name)}, {_where(start + j)})"
            )
            _report_names(ctx, x, y, where)
            _report_mask_names(ctx, x, y, where)


def _sized_positions(formal: Type, actual: Type) -> list[tuple[int, TypeVarType, int | Type]]:
    """(axis, the formal's size, the actual's size) of one argument.

    An array formal gives its axes; a user class's type arguments
    (`m: Model[N, "N+1"]`) are written as negative axes (`_where`).
    """
    parts = _parts_or_unpack(formal)
    if parts is None:
        stripped = _strip_optional(formal)
        parts = _parts_or_unpack(stripped) if stripped is not formal else None
    if parts is None:
        # The member of a union formal of the actual's rank (issue 415).
        have = _parts_or_unpack(actual)
        member = _ranked_member(formal, have[0]) if have is not None else None
        if member is not None:
            formal = member
            parts = _parts_or_unpack(member)
    if parts is not None:
        have = _parts_or_unpack(actual)
        if have is None or (len(have[0]) != len(parts[0]) and not _has_unpack(parts[0])):
            return []
        axes = _actual_axes(formal, have[0])
        out: list[tuple[int, TypeVarType, int | Type]] = []
        for dim, tvar in enumerate(parts[0]):
            if not isinstance(tvar, TypeVarType) or dim not in axes:
                continue
            adim = have[0][axes[dim]]
            if isinstance(adim, int) or not isinstance(get_proper_type(adim), UnpackType):
                out.append((axes[dim], tvar, adim))
        return out
    inst = get_proper_type(_strip_optional(formal))
    have_inst = get_proper_type(actual)
    if (
        not isinstance(inst, Instance)
        or _is_array_class(inst.type.fullname)
        or not inst.args
        or not isinstance(have_inst, Instance)
        or inst.type not in have_inst.type.mro
    ):
        return []
    mapped = map_instance_to_supertype(have_inst, inst.type)
    out: list[tuple[int, TypeVarType, int | Type]] = []
    for index, (farg, aarg) in enumerate(zip(inst.args, mapped.args)):
        tvar = get_proper_type(farg)
        if not isinstance(tvar, TypeVarType):
            continue
        size = _dim_value(aarg)
        out.append((-1 - index, tvar, size if isinstance(size, int) and not isinstance(size, bool) else aarg))
    return out


def _place(arg: str, where: str | None) -> str:
    """`argument 'w', axis 0`, or `argument 'c'` for a size argument."""
    return _arg_phrase(arg) if where is None else f"{_arg_phrase(arg)}, {where}"


def _report_formula_bindings(
    sig: CallableType,
    ctx: FunctionSigContext | MethodSigContext,
    overrides: ActualOverrides | None = None,
) -> None:
    """A formula parameter against the size another parameter gives its name (issue 358).

    `def g(a: F64[N], b: F64["N+1"])` called with an `F64[5]` and an
    `F64[4]`, or `wide(m: Model[N, "N+1"])` with a `Model[K, K]`: mypy
    solves the formula as a name of its own, so nothing refused the
    call. Positions are read in order: a plain one binds its name, a
    formula over one unbound name solves it (`N+1` given 6 is 5), and
    any later position over bound names is compared. Two plain ones are
    the call-site check's; a formula that no size solves is
    `_callsite_expr_bindings`'s.
    """
    from numty_plugin import _resolve_dim
    own = {v.fullname for v in sig.variables}
    own_ids = {v.id for v in sig.variables}
    # name -> (its value, the expression that gave it, the size there,
    # argument, where in it, whether that position was the plain name)
    bound: dict[str, tuple[PolyForm, str, int | Type, str, str | None, bool]] = {}
    found: list[tuple[str, str | None, int | Type, PolyForm, PolyForm, bool]] = []
    for i, (tp, kind) in enumerate(zip(sig.arg_types, sig.arg_kinds)):
        if kind not in (ARG_POS, ARG_OPT, ARG_NAMED, ARG_NAMED_OPT) or len(ctx.args[i]) != 1:
            continue
        actual = _actual_type(ctx, ctx.args[i][0], overrides)
        fname = _formal_name(sig, i)
        scalar = get_proper_type(tp)
        if isinstance(scalar, TypeVarType) and scalar.id in own_ids:
            # A size formal (`c: C`) gives its name the argument's value (issue 582).
            value = _dim_value(actual)
            if isinstance(value, (int, TypeVarType)) and not isinstance(value, bool):
                fa = _resolve_dim(value)
                if fa is not None and not _form_has_unknown(fa):
                    found.append((fname, None, value, fa, _sf.atom(scalar.fullname), True))
            continue
        positions = [
            (_where(axis), tvar, adim) for axis, tvar, adim in _sized_positions(tp, actual)
        ]
        for where, tvar, adim in positions:
            fa = _resolve_dim(adim)
            if fa is None or _form_has_unknown(fa):
                continue
            form = _form_of(tvar)
            plain = form is None
            if form is None:
                if tvar.id not in own_ids:
                    continue
                form = _sf.atom(tvar.fullname)
            found.append((fname, where, adim, fa, form, plain))
    # A formula no one size solves (`C*D`, `N//2+1`, `max(M, N)`) binds
    # nothing, so it is compared after every position that does, wherever
    # it stands (issue 582).
    found.sort(key=lambda item: _scaled_name(item[4]) is None)
    for fname, where, adim, fa, form, plain in found:
        names = _names(form)
        if not names or any(n not in own for n in names):
            continue
        if any(n not in bound for n in names):
            named = _scaled_name(form)
            if named is not None and named[1] > 0:
                # Solve the one name: (A - k) / c, when that divides exactly.
                name, scale = named
                value = _sf.exact_div(_sf.sub(fa, _sf.const(_sf.constant(form))), _sf.const(scale))
                fixed = None if value is None else _sf.as_constant(value)
                if value is not None and (fixed is None or fixed >= 0):
                    bound[name] = (value, _expr_str(form), adim, fname, where, plain)
            continue
        if plain and bound[names[0]][5]:
            # Two plain positions: the call-site check's.
            continue
        expected = _substitute(form, {n: bound[n][0] for n in names})
        if not _forms_provably_ne(expected, fa):
            continue
        givens = []
        for n in names:
            src_expr, src_dim, src_arg, src_where, _ = bound[n][1:]
            given = src_expr if _dim_str(src_dim) == src_expr else f"{src_expr} = {_dim_str(src_dim)}"
            givens.append(f"{given} ({_place(src_arg, src_where)})")
        # The caller's name may print as the callee's (`N` for `N`).
        want, said = _expr_str(form), _expr_str(expected)
        makes = f"gives {said}" if want == said else f"makes {want} equal {said}"
        ctx.api.fail(
            f"call-site shape conflict for '{_expr_str(form) if len(names) > 1 else _short_var(names[0])}': "
            f"{' and '.join(givens)} {makes}, "
            f"not {_dim_str(adim)} ({_place(fname, where)})",
            ctx.context,
            code=NUMTY_CALLSITE,
        )
        return


def _index_formal_recorded(ann: object | None) -> int | str | None:
    """The recorded size spelled in an Index[...] formal, else None.

    Bare names stay strings (compared by name: the callee's scope is
    not available here); ints stay ints (always silent at a call);
    linear forms and anything computed stay silent. Never raises.
    """
    try:
        if ann is None:
            return None
        name = getattr(ann, "name", None)
        if not isinstance(name, str):
            return None
        if name != "Index" and not name.endswith(".Index"):
            return None
        args = getattr(ann, "args", ()) or ()
        if not args:
            return None
        first = args[0]
        if type(first).__name__ == "UnboundType":
            sub = getattr(first, "args", ()) or ()
            fname = getattr(first, "name", None)
            if sub or not isinstance(fname, str):
                return None
            return fname if fname.isidentifier() else None
        if isinstance(first, bool):
            return None
        if isinstance(first, int):
            return first
        return None
    except Exception:
        _swallowed(None, "_index_formal_recorded")
        return None


def _sizes_given(sig: CallableType, ctx: FunctionSigContext, name: str) -> list[int | Type]:
    """The sizes that the arrays of a call give the callee's size `name`."""
    given: list[int | Type] = []
    for i, formal in enumerate(sig.arg_types):
        if i >= len(ctx.args) or len(ctx.args[i]) != 1:
            continue
        sizes = _sized_positions(formal, expression_type(ctx.api, ctx.args[i][0]))
        given += [size for _, tvar, size in sizes if tvar.name == name]
    return given


def _positions_fit(recorded: Type | str, axis: int | Type) -> bool:
    """Whether positions on `recorded` are not known to be of another size than `axis`, or to run past it."""
    if isinstance(recorded, str):
        return not isinstance(axis, TypeVarType) or axis.name == recorded
    if _index_recorded_exceeds(recorded, axis):
        return False
    return not _named_sizes_differ(recorded, axis) or _never_above(recorded, axis, _site_facts())


def _report_index_call_site(sig: CallableType, ctx: FunctionSigContext) -> None:
    """Opt-in positions check at a call (issues #285/#286).

    An actual recorded as positions on one size passed where the
    formal declares `Index` on another is reportable: `read(m,
    m.argmin(axis=0))` is silent where `read` expects positions on P,
    while `read(m, np.argsort(t))` (positions on N) is an error with
    the numty-names code. Positions that certainly run past the axis
    (`read(x[1:], np.argsort(x))`) are an error, as in
    `x[1:][np.argsort(x)]`. Same-module plain functions only (the
    formal's annotation is read off the callee's own node); methods,
    cross-module calls, overloads and keyword arguments stay silent.
    Ints on either side stay silent. Never raises.
    """
    try:
        from mypy.types import TypeVarType as _TVT

        call = ctx.context
        if not isinstance(call, CallExpr):
            return
        callee = getattr(call, "callee", None)
        if not isinstance(callee, NameExpr):
            return
        node = getattr(callee, "node", None)
        if type(node).__name__ != "FuncDef":
            return
        tree = getattr(ctx.api, "tree", None)
        module = getattr(tree, "fullname", "") or ""
        if not module:
            return
        callee_full = getattr(node, "fullname", "") or ""
        if not callee_full.startswith(module + "."):
            return
        formals = getattr(node, "arguments", []) or []
        if not formals:
            return
        if not any(
            isinstance(getattr(f, "type_annotation", None), object)
            and getattr(getattr(f, "type_annotation", None), "name", "") in ("Index",)
            or (
                isinstance(getattr(getattr(f, "type_annotation", None), "name", ""), str)
                and getattr(getattr(f, "type_annotation", None), "name", "").endswith(".Index")
            )
            for f in formals
        ):
            return
        kinds = list(getattr(call, "arg_kinds", None) or [])
        args = getattr(ctx, "args", None) or []
        for i, formal in enumerate(formals):
            if i >= len(args) or i >= len(kinds):
                break
            if kinds[i] != ARG_POS or len(args[i]) != 1:
                continue
            formal_rec = _index_formal_recorded(getattr(formal, "type_annotation", None))
            if formal_rec is None or isinstance(formal_rec, bool):
                continue
            if isinstance(formal_rec, int):
                continue
            actual_expr = args[i][0]
            try:
                actual_tp = expression_type(ctx.api, actual_expr)
            except Exception:
                _swallowed(ctx, "_report_index_call_site")
                continue
            parts = _ndarray_parts(actual_tp)
            if parts is None or len(parts[0]) != 1:
                continue
            found = _recorded_for_operand(ctx, None, actual_expr, list(parts[0]))
            if found is None:
                continue
            actual_rec = found[0]
            if isinstance(actual_rec, int):
                continue
            certain = found[1] and not (LIB.jax or LIB.mlx)
            if isinstance(actual_rec, str):
                aname: str | None = actual_rec if actual_rec.isidentifier() else None
            elif isinstance(actual_rec, _TVT):
                aname = actual_rec.name
            else:
                continue
            if not aname:
                continue
            # The formal's `P` is a size of the caller where another argument has it.
            axes = _sizes_given(sig, ctx, formal_rec)
            if not axes and aname == formal_rec:
                continue
            if any(_positions_fit(actual_rec, axis) for axis in axes):
                continue
            wanted = _dim_str(axes[0]) if axes else formal_rec
            argname = getattr(getattr(formal, "variable", None), "name", None) or "?"
            certain = certain and bool(axes) and not isinstance(actual_rec, str) and all(
                _index_recorded_exceeds(actual_rec, axis) for axis in axes
            )
            if not certain and not _names_enabled(ctx):
                continue
            try:
                ctx.api.fail(
                    f"index positions on argument '{argname}': " + (
                        f"positions on {aname} run past the axis of size {wanted}" if certain
                        else f"{aname} and {wanted} are {_differ_as(aname, wanted)}"
                    ),
                    ctx.context,
                    code=NUMTY_AXIS if certain else NUMTY_NAMES,
                )
            except Exception:
                _swallowed(ctx, "_report_index_call_site")
                return
    except Exception:
        _swallowed(ctx, "_report_index_call_site")


def minmax_function_hook(ctx: FunctionContext) -> Type:
    """`max(a, b)` / `min(a, b)` of numbers where one is a numpy scalar of unknown width.

    `max(t.max() - t.min(), 1e-9)` with `t` of a family dtype: a
    `floating[Any]` is not a `float` to mypy (only `np.float64` is), so
    the builtin's answer is `SupportsDunderLT[Any] | SupportsDunderGT[Any]`
    and the division that follows has no matching overload (issue 277).
    The call returns one of its arguments, so the answer here is the
    union of their types. Every other call keeps the builtin's answer.
    """
    try:
        default = get_proper_type(ctx.default_return_type)
        if not isinstance(default, UnionType) or not all(
            isinstance(item := get_proper_type(member), Instance)
            and item.type.fullname.startswith("_typeshed.SupportsDunder")
            for member in default.items
        ):
            return ctx.default_return_type
        # The actuals are grouped by formal (`max(arg1, arg2, *args, key=)`).
        if any(kind != ARG_POS for group in ctx.arg_kinds for kind in group):
            return ctx.default_return_type
        types = [tp for group in ctx.arg_types for tp in group]
        if len(types) < 2:
            return ctx.default_return_type
        if not all(_scalar_key(tp) is not None or _is_numpy_scalar(tp) for tp in types):
            return ctx.default_return_type
        return make_simplified_union(types)
    except Exception:
        _swallowed(ctx, "minmax_function_hook")
        return ctx.default_return_type


FOLDS = frozenset({"builtins.sum", "math.prod", "functools.reduce", "itertools.accumulate"})
# The operators of two integers that give an integer; their stubs return Any.
_INT_OPERATORS = frozenset(
    f"_operator.{name}" for name in ("add", "and_", "floordiv", "lshift", "mod", "mul", "or_", "rshift", "sub", "xor")
)


def folded_sizes_hook(ctx: FunctionContext, *, fullname: str) -> Type:
    """`sum`, `math.prod`, `reduce` and `accumulate` of sizes: an `int`, not the size of one item.

    The stubs give the type of an item, so `sum(len(a) for a in xs)` of
    `xs: list[F64[N]]` was `N`, and `np.zeros` of it an `(N,)` array. A
    fold with a function that has a type (`max`, a lambda, a `def`) is
    solved by mypy: it is a size when the function gives one of its
    items. A function that returns Any solves nothing, so the size is an
    `int` for an operator of integers and unknown for any other.
    """
    try:
        whole: Type = ctx.api.named_generic_type(INT_FULLNAME, [])
        at = {"functools.reduce": 0, "itertools.accumulate": 1}.get(fullname)
        if at is not None and at < len(ctx.args) and ctx.args[at]:
            function = ctx.args[at][0]
            known = isinstance(function, RefExpr) and function.fullname in _INT_OPERATORS
            if not known and not isinstance(get_proper_type(ctx.arg_types[at][0]), NoneType):
                if not _returns_any(ctx.arg_types[at][0]):
                    return ctx.default_return_type
                whole = AnyType(TypeOfAny.special_form)
        default = get_proper_type(ctx.default_return_type)
        if isinstance(default, Instance) and default.type.fullname == "itertools.accumulate":
            items = [_folded_size(arg, whole) for arg in default.args]
            if all(item is None for item in items):
                return default
            return default.copy_modified(args=[item or arg for item, arg in zip(items, default.args)])
        return _folded_size(default, whole) or ctx.default_return_type
    except Exception:
        _swallowed(ctx, "folded_sizes_hook")
        return ctx.default_return_type


def _returns_any(tp: Type) -> bool:
    """Whether a call of `tp` gives a value of no known type (a NumPy ufunc does)."""
    function = get_proper_type(tp)
    if isinstance(function, Instance) and not function.type.fullname.startswith("numpy."):
        call = function.type.get_method("__call__")
        function = get_proper_type(call.type) if call is not None and call.type is not None else function
    if isinstance(function, Overloaded):
        return any(_returns_any(item) for item in function.items)
    if isinstance(function, CallableType):
        return isinstance(get_proper_type(function.ret_type), AnyType)
    return True


def _folded_size(tp: Type, whole: Type) -> Type | None:
    """`tp` with `whole` in place of its sizes, or None where it holds no size.

    `sum` adds `Literal[0]` and `math.prod` `Literal[1]` for an empty
    argument. Next to an item that is no size (an array) it stays.
    """
    proper = get_proper_type(tp)
    members = list(proper.items) if isinstance(proper, UnionType) else [proper]

    def is_size(member: Type) -> bool:
        value = _dim_value(member)
        return isinstance(value, int) or (isinstance(value, TypeVarType) and _is_int_bound(value))

    rest = [m for m in members if not is_size(m)]
    if len(rest) == len(members) or (rest and all(_dim_value(m) in (0, 1) for m in members if m not in rest)):
        return None
    return make_simplified_union([whole, *rest])


def _overloaded_method(ctx: MethodSigContext, fullname: str) -> bool:
    """Whether the method called on the receiver is overloaded (issue 355).

    `a.predict(p, X)` names no node, so the callee check of a free
    function misses it: the hook then ran on each item mypy tried and
    reported the conflicts of an item it did not select.
    """
    proper = get_proper_type(ctx.type)
    if isinstance(proper, TypeType):
        proper = get_proper_type(proper.item)
    if not isinstance(proper, Instance):
        return False
    return isinstance(proper.type.get_method(fullname.rpartition(".")[2]), OverloadedFuncDef)


# Issue 416: a call to an overloaded function or method that matches no
# item. mypy then checks the call once more against the first item whose
# erased form fits, reports that item's [arg-type] error and gives the
# call that item's return type. The operator or return around the call
# fails on that type too, so one mistake printed as three errors. The
# call's type is Any instead: mypy's own error stands, the echoes go.
#
# mypy tries each item inside an error filter (ErrorWatcher) of its own
# and runs that last check outside them, so a return hook that sees the
# same filters as the signature hook did (which runs once per evaluation
# of the call, before any item is tried) is that last check. Keyed by the
# CallExpr: (the call, the filters then, the errors recorded then, whether
# the innermost filter had seen an error then). Only the file being checked
# is kept, so a daemon does not hold every call it has seen.
_OVERLOAD_STARTS: dict[int, tuple[CallExpr, tuple[object, ...], int, bool]] = {}
_OVERLOAD_STARTS_FILE: list[str | None] = [None]


def overloaded_with_arrays(node: object) -> bool:
    """Whether `node` is an overloaded definition with an ndarray in an item."""
    if not isinstance(node, OverloadedFuncDef):
        return False
    tp = get_proper_type(node.type)
    if not isinstance(tp, Overloaded):
        return False
    return any(_mentions_ndarray(t) for item in tp.items for t in [*item.arg_types, item.ret_type])


def _watchers(ctx: FunctionSigContext | MethodSigContext | FunctionContext | MethodContext) -> tuple[object, ...]:
    return tuple(ctx.api.msg.errors._watchers)


def _recorded_errors(ctx: FunctionSigContext | MethodSigContext | FunctionContext | MethodContext) -> int:
    """Errors (not notes) recorded so far in the file being checked."""
    errors = ctx.api.msg.errors
    return sum(1 for info in errors.error_info_map.get(errors.file, ()) if info.severity == "error")


def record_overload_start(ctx: FunctionSigContext | MethodSigContext) -> None:
    """Remember the error state as a call to an overloaded callee starts."""
    try:
        call = ctx.context
        if isinstance(call, CallExpr):
            file = ctx.api.msg.errors.file
            if _OVERLOAD_STARTS_FILE[0] != file:
                _OVERLOAD_STARTS.clear()
                _OVERLOAD_STARTS_FILE[0] = file
            watchers = _watchers(ctx)
            flagged = bool(watchers) and ctx.api.msg.errors._watchers[-1].has_new_errors()
            _OVERLOAD_STARTS[id(call)] = (call, watchers, _recorded_errors(ctx), flagged)
    except Exception:
        _swallowed(ctx, "record_overload_start")


def _failed_overload_call(ctx: FunctionContext | MethodContext) -> bool:
    """Whether this is mypy's last check of a call that matched no item, with an error."""
    start = _OVERLOAD_STARTS.get(id(ctx.context))
    if start is None or start[0] is not ctx.context:
        return False
    _, watchers, recorded, flagged = start
    now = ctx.api.msg.errors._watchers
    if len(now) != len(watchers) or any(a is not b for a, b in zip(now, watchers)):
        return False
    if now and not flagged and now[-1].has_new_errors():
        return True
    return _recorded_errors(ctx) > recorded


def failed_overload_hook(
    ctx: FunctionContext | MethodContext,
    *,
    node: OverloadedFuncDef,
    hook: Callable[..., Type] | None = None,
) -> Type:
    """Any for a call that matched no overload item and got an error (issue 416)."""
    try:
        if _failed_overload_call(ctx):
            _note_closest_overload(ctx, node)
            return AnyType(TypeOfAny.from_error)
    except Exception:
        _swallowed(ctx, "failed_overload_hook")
    return hook(ctx) if hook is not None else ctx.default_return_type


def _overload_items(ctx: FunctionContext | MethodContext, node: OverloadedFuncDef) -> list[CallableType]:
    """The items of `node` as the call sees them: no self, the receiver's type arguments in."""
    tp = get_proper_type(node.type)
    if not isinstance(tp, Overloaded):
        return []
    items = list(tp.items)
    if not isinstance(ctx, MethodContext) or node.is_static:
        return items
    receiver = get_proper_type(ctx.type)
    if isinstance(receiver, TypeType):
        receiver = get_proper_type(receiver.item)
    if not isinstance(receiver, Instance) or node.info is None or not node.info.fullname:
        return []
    mapped = map_instance_to_supertype(receiver, node.info)
    out: list[CallableType] = []
    for item in items:
        if not item.arg_types:
            return []
        bound = expand_type_by_instance(
            item.copy_modified(
                arg_types=item.arg_types[1:], arg_kinds=item.arg_kinds[1:], arg_names=item.arg_names[1:]
            ),
            mapped,
        )
        if not isinstance(bound, CallableType):
            return []
        out.append(bound)
    return out


def _shape_fits(actual: TupleType, formal: TupleType, own: set[object]) -> bool:
    """Whether `actual` fits `formal`, the item's own type variables bound as they go."""
    bound: dict[object, Type] = {}
    for a, f in zip(actual.items, formal.items):
        proper = get_proper_type(f)
        if isinstance(proper, TypeVarType) and proper.id in own:
            if proper.id in bound and not is_same_type(bound[proper.id], a):
                return False
            bound.setdefault(proper.id, a)
        elif not is_same_type(a, f):
            return False
    return True


def _note_closest_overload(ctx: FunctionContext | MethodContext, node: OverloadedFuncDef) -> None:
    """Note the one item whose parameter has the argument's rank, when its shape differs.

    mypy's error names the first item that fits by erased types; the item
    with the argument's rank is the one the call is closest to. Only an
    array argument of fixed rank, passed by position or keyword, and only
    when exactly one item takes that rank there.
    """
    call = ctx.context
    if not isinstance(call, CallExpr):
        return
    items = _overload_items(ctx, node)
    if not items:
        return
    types = {id(e): t for exprs, ts in zip(ctx.args, ctx.arg_types) for e, t in zip(exprs, ts)}
    if any(id(e) not in types for e in call.args):
        return
    mapped = [
        map_actuals_to_formals(
            call.arg_kinds, call.arg_names, item.arg_kinds, item.arg_names, lambda i: types[id(call.args[i])]
        )
        for item in items
    ]
    name = f'"{node.name}"'
    if isinstance(ctx, MethodContext) and node.info is not None and node.info.fullname:
        name += f' of "{node.info.name}"'
    for i, arg in enumerate(call.args):
        if call.arg_kinds[i] not in (ARG_POS, ARG_NAMED):
            continue
        actual = _fixed_shape(types[id(arg)])
        if actual is None:
            continue
        same_rank: list[tuple[CallableType, int, TupleType]] = []
        for item, formal_to_actual in zip(items, mapped):
            formal = next((k for k, actuals in enumerate(formal_to_actual) if i in actuals), None)
            if formal is None:
                continue
            declared = _fixed_shape(item.arg_types[formal])
            if declared is not None and len(declared.items) == len(actual.items):
                same_rank.append((item, formal, declared))
        if len(same_rank) != 1:
            continue
        item, formal, declared = same_rank[0]
        if _shape_fits(actual, declared, {v.id for v in item.variables}):
            continue
        param = item.arg_names[formal]
        where = f'parameter "{param}"' if param else f"parameter {formal + 1}"
        message = (
            f"the overload of {name} that takes rank {len(actual.items)} declares {where} with shape "
            f"{_shape_note_str(declared)}; the argument has shape {_shape_note_str(actual)}"
        )
        at = Context()
        if arg.end_line == arg.line and arg.end_column is not None:
            at.set_line(arg.line, arg.end_column)
        else:
            at.set_line(arg.line, arg.column + 1)
        cast("TypeChecker", ctx.api).note(message, at, code=ARG_TYPE)


def _as_written(part: Type, written: Type) -> Type | None:
    """`written`, when `part` is it with some size names solved to `Never`, else None."""
    a, b = get_proper_type(part), get_proper_type(written)
    if isinstance(a, UninhabitedType):
        return written if isinstance(b, TypeVarType) and _is_int_bound(b) else None
    if isinstance(a, Instance) and isinstance(b, Instance) and a.type is b.type:
        pairs = list(zip(a.args, b.args)) if len(a.args) == len(b.args) else None
    elif isinstance(a, (TupleType, UnionType)) and isinstance(b, (TupleType, UnionType)) and type(a) is type(b):
        pairs = list(zip(a.items, b.items)) if len(a.items) == len(b.items) else None
    else:
        return written if a == b else None
    if pairs is None or any(_as_written(x, y) is None for x, y in pairs):
        return None
    return written


def _with_written_sizes(tp: Type, written: Type) -> Type:
    """`tp` with each part that is `written` with sizes solved to `Never` made `written`."""
    if not has_uninhabited_component(tp):
        return tp
    found = _as_written(tp, written)
    if found is not None:
        return found
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        return proper.copy_modified(items=[_with_written_sizes(item, written) for item in proper.items])
    if isinstance(proper, UnionType):
        return UnionType([_with_written_sizes(item, written) for item in proper.items], proper.line, proper.column)
    if isinstance(proper, Instance) and not _is_array_class(proper.type.fullname):
        return proper.copy_modified(args=[_with_written_sizes(arg, written) for arg in proper.args])
    return tp


def keep_returned_sizes(made: CallableType, function: Type) -> CallableType:
    """`made`, what a decorator returns for `function`, with the sizes of the result that mypy could not solve.

    `def widths(edges: F64["N+1"]) -> F64[N]` under a decorator typed
    `(Callable[P, T]) -> Callable[P, T]`: no parameter names `N` alone,
    so mypy finds nothing for it and writes `Never` in the result. The
    name is put back, and a call solves it from the formula, as a call
    of the function without the decorator does.
    """
    written = get_proper_type(function)
    if not isinstance(written, CallableType) or not has_uninhabited_component(made.ret_type):
        return made
    ret = _with_written_sizes(made.ret_type, written.ret_type)
    if ret is made.ret_type:
        return made
    have = {v.fullname for v in made.variables}
    own = [v for v in written.variables if v.fullname not in have]
    named = {tv.fullname for tv in _iter_tvarlikes(ret)}
    return made.copy_modified(ret_type=ret, variables=[*made.variables, *(v for v in own if v.fullname in named)])


def decorator_hook(ctx: FunctionContext) -> Type:
    """`timed(f)`, for a user's `timed` that returns a function with the parameters of `f`."""
    made = get_proper_type(ctx.default_return_type)
    if not isinstance(made, CallableType):
        return ctx.default_return_type
    for group in ctx.arg_types:
        for given in group:
            made = keep_returned_sizes(made, given)
    return without_never(made)


def without_never(tp: Type) -> Type:
    """`tp` with `Any` for each size of an array that mypy found nothing for.

    `map(center, parts)`, with `center: (F64["n d"]) -> F64["n d"]` and
    `parts: list[np.ndarray]`: the arrays have no rank, so no size is
    given for `n`, and mypy writes `Never` and asks for an annotation.
    """
    if isinstance(tp, TypeAliasType) and tp.is_recursive or not has_uninhabited_component(tp):
        return tp
    proper = get_proper_type(tp)
    if isinstance(proper, Instance) and _is_array_class(proper.type.fullname) and proper.args:
        shape = get_proper_type(proper.args[0])
        if not isinstance(shape, TupleType):
            return tp
        unknown = AnyType(TypeOfAny.special_form)
        items = [unknown if isinstance(get_proper_type(item), UninhabitedType) else item for item in shape.items]
        return proper.copy_modified(args=[shape.copy_modified(items=items), *proper.args[1:]])
    if isinstance(proper, Instance):
        return proper.copy_modified(args=[without_never(arg) for arg in proper.args])
    if isinstance(proper, TupleType):
        return proper.copy_modified(items=[without_never(item) for item in proper.items])
    if isinstance(proper, UnionType):
        return UnionType([without_never(item) for item in proper.items], proper.line, proper.column)
    if isinstance(proper, CallableType):
        return proper.copy_modified(
            arg_types=[without_never(arg) for arg in proper.arg_types], ret_type=without_never(proper.ret_type)
        )
    return tp


def open_left_out_sizes(sig: CallableType, ctx: FunctionSigContext | MethodSigContext) -> CallableType:
    """`sig` with `Any` as the size that no argument of the call gives: the `K` of a `b: F64[N, K] | None = None`.

    A size of a parameter that is given an array of another rank stays
    `Never`: the error says so.
    """
    returned = {
        tv.id for array in _ndarrays_in(sig.ret_type) for tv in _iter_tvarlikes(array) if isinstance(tv, TypeVarType)
    }
    sizes = {v.id for v in sig.variables if isinstance(v, TypeVarType) and _is_int_bound(v)}
    ranked: set[TypeVarId] = set()
    for formal, exprs in zip(sig.arg_types, ctx.args):
        names = sizes.intersection(tv.id for tv in _iter_tvarlikes(formal))
        if names and any(_fixed_shape(expression_type(ctx.api, expr)) is not None for expr in exprs):
            ranked |= names
    defaults: dict[TypeVarId, Type] = {
        **dict.fromkeys(sizes & returned, AnyType(TypeOfAny.special_form)),
        **dict.fromkeys(ranked, AnyType(TypeOfAny.from_omitted_generics)),
    }
    return sig.copy_modified(variables=[
        v.copy_modified(default=defaults[v.id]) if v.id in defaults and isinstance(v, TypeVarType) else v
        for v in sig.variables
    ]) if defaults else sig


def takes_a_function(node: Node | None) -> bool:
    """Whether a function, or a class where it is called, has a parameter that is a function with type variables."""
    if isinstance(node, TypeInfo):
        return any(takes_a_function(node.get_method(name)) for name in ("__init__", "__new__"))
    tp = get_proper_type(node.type) if isinstance(node, (FuncDef, Decorator, OverloadedFuncDef)) else None
    if isinstance(node, Decorator):
        tp = get_proper_type(node.var.type)
    items = tp.items if isinstance(tp, Overloaded) else [tp] if isinstance(tp, CallableType) else []
    return any(
        isinstance(member, CallableType) and bool(get_all_type_vars(member))
        for item in items for formal in item.arg_types
        for member in map(get_proper_type, flatten_nested_unions([formal]))
    )


def solved_sizes_hook(ctx: FunctionContext | MethodContext, hook: Callable[..., Type] | None) -> Type:
    """The result of a call that is given a function, as `hook` or mypy has it, `without_never`."""
    return without_never(ctx.default_return_type if hook is None else hook(ctx))
