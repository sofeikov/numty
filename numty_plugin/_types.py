"""_types.py — pure algebra/fold/shape (Phase 5, #199). Owns NDARRAY_FULLNAME
etc. (Phase 5, #199). Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS). A function-local facade import is used only
for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeIs, cast

from mypy.errorcodes import ARG_TYPE
from mypy.nodes import (
    ARG_NAMED, ARG_NAMED_OPT, ARG_OPT, ARG_POS, CallExpr, Context, Expression, IndexExpr, IntExpr,
    ListExpr, MemberExpr, NameExpr, OperatorAssignmentStmt, OpExpr, SliceExpr, StarExpr, TupleExpr, TypeInfo,
    UnaryExpr, Var,
)
from mypy.literals import literal_hash
from mypy.messages import callable_name
from mypy.operators import op_methods_to_symbols
from mypy.plugin import AttributeContext, FunctionContext, FunctionSigContext, MethodContext, MethodSigContext
from mypy.types import (
    AnyType, CallableType, Instance, LiteralType, NoneType, TupleType, Type, TypeOfAny, TypeVarId,
    TypeVarTupleType, TypeVarType, UninhabitedType, UnionType, UnpackType, get_proper_type,
)

if TYPE_CHECKING:
    from mypy.checker import TypeChecker

from ._errors import NUMTY_NAMES, NUMTY_SHAPE, _code_enabled, _swallowed
from shaperules import forms as _sf
from ._forms import _ANY_TIME, _as_name, _at_any_time, _extreme, _masks_in, _names, _one_mask, _substitute
from shaperules.forms import PolyForm

from ._forms import (
    _DYNAMIC_MARK, _form_has_clash, _form_has_site_unknown, _form_has_unknown, _forms_never_equal, _forms_provably_eq,
    _forms_provably_ne, _is_rewritten_fullname, _is_unknown_fullname, _linear_coeffs,
)
from ._memo import expression_type
from ._rules import Dim, Run, _compared, _run
from ._exprs import (
    _expr_constituents, _expr_str, _expr_var, _form_of, _normalize_ns, _ns_of_ctx, _seen_vars,
)
from ._bindings import _mask_var_key, _single_rvalue_of
from ._library import NDARRAY_FULLNAME  # noqa: F401 (its importers take it from here)
from ._library import LIB, is_array_class as _is_array_class
from ._guards import _equal_there, _site_facts
from ._unknowns import _fresh_mask_count, _held_origin, _is_single_site, _unknown_names, fallback_any

INT_FULLNAME = "builtins.int"
TUPLE_FULLNAME = "builtins.tuple"
FLOAT64_FULLNAME = "numpy.float64"
DTYPE_FULLNAME = "numpy.dtype"
STR_FULLNAME = "builtins.str"

# Familiar-style heads (defined in numty/__init__.py) and the numpy scalar each one
# stands for. Bool maps to numpy.bool, matching _DTYPE_STRINGS below.
def _int_value(tp: Type) -> int | None:
    """A known axis size, or None when symbolic or unknown."""
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType):
        value = proper.value
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    if isinstance(proper, Instance):
        if proper.type.fullname == INT_FULLNAME and proper.last_known_value is not None:
            return _int_value(proper.last_known_value)
    return None


def _dim_value(tp: Type) -> int | Type | None:
    """A known axis size: int literal, symbolic TypeVar, or None."""
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType):
        value = proper.value
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    if isinstance(proper, Instance):
        if proper.type.fullname == INT_FULLNAME and proper.last_known_value is not None:
            return _dim_value(proper.last_known_value)
    if isinstance(proper, TypeVarType):
        return proper
    return None


def _union_dim_int(tp: Type) -> Instance | None:
    """`int` for an axis that is a union of sizes (`int | M`, issue 408), else None.

    `n = 1 if c else B.shape[1]` is `int | M` to mypy. Such an axis is one
    size of several, read as a plain `int`, so the other axes of the
    shape are kept as they are for an axis of dynamic size.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, UnionType):
        return None
    found: Instance | None = None
    for item in proper.items:
        member = get_proper_type(item)
        if isinstance(member, LiteralType):
            member = member.fallback
        elif isinstance(member, TypeVarType):
            member = get_proper_type(member.upper_bound)
        if not (isinstance(member, Instance) and member.type.fullname == INT_FULLNAME):
            return None
        found = found or member.copy_modified(last_known_value=None)
    return found


def _same_tvar_scope(a: TypeVarType, b: TypeVarType) -> bool:
    """False when two TypeVars with the same fullname come from distinct binding scopes (#560)."""
    ns_a = _normalize_ns(getattr(a.id, "namespace", "") or "")
    ns_b = _normalize_ns(getattr(b.id, "namespace", "") or "")
    if ns_a and ns_b and ns_a != ns_b:
        return False
    return True


def _dim_eq(a: int | Type, b: int | Type) -> bool:
    """Provably-equal dims: same ints, same TypeVar, or same canonical form.

    Expression variables resolve through the registry, so N*2 built at two
    sites compares equal; anything unresolvable falls back to False.
    ?U unknowns never prove equal, not even to themselves (issue #63):
    one mask site serves every comprehension element, so sharing ?U0
    would claim false (3, 3) matmuls. The result bails instead.
    Two TypeVars sharing a fullname from distinct function/method scopes
    never compare equal (#560). Two formulas spelled apart are equal
    where shaperules proves it: `N//2 + (N+1)//2` is `N` (issue 595).
    """
    from numty_plugin import _resolve_dim
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, TypeVarType) and isinstance(b, TypeVarType):
        if a.fullname == b.fullname:
            if _is_unknown_fullname(a.fullname):
                return False
            return _same_tvar_scope(a, b)
    fa = _resolve_dim(a)
    fb = _resolve_dim(b)
    if fa is not None and fb is not None:
        if fa == fb:
            if _form_has_unknown(fa):
                return False
            return True
        return _forms_provably_eq(fa, fb)
    return False


def _dims_provably_ne(a: int | Type, b: int | Type, nonzero: bool = False) -> bool:
    """Provably-unequal dims: no sizes at all make them equal.

    `N` vs `N-1`, `N+1` vs `N`, `M+2` vs `M` can never be equal (the
    equality would require `0 == nonzero`), and neither can
    `N//2+1` vs `N//2`, nor `N*N` vs `2*N+1`, which no whole `N` solves
    (issue 595). Anything else (different vars `N` vs `M`, unknowns)
    might be equal at runtime, so it stays unprovable (issue #56: no
    false errors). Used by broadcast/matmul/
    stack to flag real off-by-one bugs from `np.diff` / `N+1` offsets
    (issue #32) instead of bailing to a silent `?U`.

    `nonzero=True` also counts pairs that are equal only on an empty
    axis (`2*N` vs `N`, see `_forms_provably_ne`). Only reshape asks
    for that.
    """
    from numty_plugin import _resolve_dim
    if _dim_eq(a, b):
        return False
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    fa = _resolve_dim(a)
    fb = _resolve_dim(b)
    return _forms_provably_ne(fa, fb, nonzero) or _forms_never_equal(fa, fb, nonzero)


def _named_sizes_differ(a: int | Type, b: int | Type) -> bool:
    """Two sizes spelled over names, neither with an unknown, that are not the same size.

    `N` against `M`, `N+1` against `M`. A literal, an `int`, an `Any`
    and an unknown (`?U`) never count: nothing is known about them. A
    pair that is provably unequal (`N` against `N-1`) is an error
    already, under the code of its check. `N*N` against `2*N+1` counts:
    no `N` makes them equal, but a broadcast takes either one at 1, so
    it is no error there.
    """
    from numty_plugin import _resolve_dim
    if not isinstance(a, TypeVarType) or not isinstance(b, TypeVarType):
        return False
    if _dim_eq(a, b):
        return False
    fa = _resolve_dim(a)
    fb = _resolve_dim(b)
    if fa is None or fb is None or _form_has_unknown(fa) or _form_has_unknown(fb):
        return False
    return not _forms_provably_ne(fa, fb)


def _named_size(d: int | Type) -> bool:
    """A size spelled over names alone: no literal, `int`, `Any` or unknown."""
    from numty_plugin import _resolve_dim
    if not isinstance(d, TypeVarType):
        return False
    form = _resolve_dim(d)
    return form is not None and not _form_has_unknown(form)


def _count_of_one_mask(
    ctx: FunctionContext | MethodContext, x: int | Type, y: int | Type
) -> int | Type | None:
    """The size for two counts of one mask that a write may stand between, or one formula over them, else None.

    It proves nothing in the plugin. mypy has one type for all the counts
    of a mask, so `r = r - y[keep]` is taken where `r = x[keep]` is.
    """
    from numty_plugin import _resolve_dim
    if not (isinstance(x, TypeVarType) and isinstance(y, TypeVarType)):
        return None
    a, b = _resolve_dim(x), _resolve_dim(y)
    if a is None or b is None or not any(".maskcount_" in name for name in _names(a)):
        return None
    counts = {name: _sf.atom(_one_mask(name)) for name in (*_names(a), *_names(b)) if ".maskcount_" in name}
    if _substitute(a, counts) != _substitute(b, counts):
        return None
    if a == b and not any(map(_is_rewritten_fullname, _names(a))):
        return None
    late = {name: _at_any_time(name) for name in _names(a) if ".maskcount_" in name}
    for name, any_time in late.items():
        _unknown_names.setdefault(any_time, _unknown_names.get(name, "?U"))
    if x.fullname in late:
        return x.copy_modified(fullname=late[x.fullname])
    held = {any_time: _fresh_mask_count(ctx, any_time.split(".maskcount_", 1)[1]) for any_time in late.values()}
    only = _as_name(a)
    if only is not None:
        return held[late[only]]
    size = _expr_var(ctx, "count", 0, _substitute(a, {name: _sf.atom(late[name]) for name in late}))
    # A later `?U-1` plus 1 is the count itself.
    known = _expr_constituents.setdefault(size.fullname, {})
    known.update({(_ns_of_ctx(ctx), name): count for name, count in held.items()})
    return size


def _kept_name(x: int | Type, y: int | Type) -> int | Type | None:
    """The named side of a pair of sizes that must match, when the other is not known (issue 333).

    Where two sizes meet and a valid call needs them equal (a join's
    other axes) or equal up to a 1 (a broadcast), a size over names
    against a plain `int`, an `Any` or an unknown (`?U`, `?U+2`) is the
    name. None for anything else: a literal, two names, two unknowns.
    """
    from numty_plugin import _resolve_dim
    for named, other in ((x, y), (y, x)):
        if not _named_size(named) or isinstance(other, int):
            continue
        proper = get_proper_type(other)
        if isinstance(proper, AnyType) or (isinstance(proper, Instance) and proper.type.fullname == INT_FULLNAME):
            return named
        if isinstance(other, TypeVarType):
            form = _resolve_dim(other)
            # Not an unknown from two different names: that one stays
            # unknown, so the pairing's doubt reaches the result.
            if form is None or (_form_has_unknown(form) and not _form_has_clash(form)):
                return named
    return None


def _clash_dim(dim: int | Type) -> bool:
    """Whether a size mentions an unknown minted where two different names met."""
    from numty_plugin import _resolve_dim
    if isinstance(dim, int) or not isinstance(dim, TypeVarType):
        return False
    form = _resolve_dim(dim)
    return form is not None and _form_has_clash(form)


def _names_enabled(ctx: FunctionContext | MethodContext | FunctionSigContext | MethodSigContext) -> bool:
    """Whether `numty-names` is on for the module being checked (issue 327).

    On by default; `disable_error_code = numty-names`, the command-line
    flag, a per-module section or a `# mypy:` comment turns it off.
    """
    return _code_enabled(getattr(ctx.api, "options", None), NUMTY_NAMES)


def _named_pair_in(a: Sequence[int | Type], b: Sequence[int | Type]) -> bool:
    """Whether the broadcast of two shapes pairs two different named sizes."""
    return any(_named_sizes_differ(x, y) for x, y in zip(reversed(a), reversed(b)))


def _differ_as(a: str, b: str) -> str:
    """How a names report ends: `N and M are different names`.

    A side that is a formula (`N*N`, `N+1`) is not a name, so the pair
    is `different sizes` (issue 416). An unknown (`?U@12`, `?c.E`) is
    a name.
    """
    formula = any(c in "+-*/() " for c in a + b)
    return "different sizes" if formula else "different names"


def _report_names(
    ctx: FunctionContext | MethodContext | FunctionSigContext | MethodSigContext,
    a: int | Type,
    b: int | Type,
    where: str,
) -> None:
    """The `[numty-names]` report for a pair of different named sizes (issues 280, 327).

    Called where a check finds two sizes that must be equal and cannot
    prove them equal or unequal. Nothing is emitted with the code
    disabled (`disable_error_code = numty-names`): mypy counts a message
    of a disabled code as a failure of the overload it is checking, so
    `v + w` would get mypy's own `[operator]` error. The result of the
    check is the same either way.

    Two names a test makes equal (`if n == m:`, or `if n == 1 and m ==
    1:`, issues 404, 596) are one size there and are not reported.
    """
    if _names_enabled(ctx) and _named_sizes_differ(a, b) and not _equal_there(a, b, _site_facts()):
        sa, sb = _dim_str(a), _dim_str(b)
        ctx.api.fail(
            f"{where}: {sa} and {sb} are {_differ_as(sa, sb)}",
            ctx.context,
            code=NUMTY_NAMES,
        )


def _is_mask_count_dim(d: int | Type) -> str | None:
    """The mask-count identity of a selection count, else None (issue 288).

    Mask counts mint as unknowns (`__numty_unknown__.maskcount_...`), so
    the default checks treat them like any unknown: silent and unifying.
    The size a call chose for a name of its return alone (issue 307,
    `.ownsize_`) is the same kind of size.
    For the `[numty-names]` report they are sizes of their own: `?U_keep` against
    a named size, or against another mask's count, is a different-names
    pair, while the same mask variable is the same size.
    """
    if isinstance(d, TypeVarType) and (".maskcount_" in d.fullname or ".ownsize_" in d.fullname):
        return d.fullname
    return None


# A free return name -> the unknowns that took it in the body, a mask
# count by its mask (see `_returns._name_born_sizes`): `sel = x[keep]`, returned as `F64[K]`,
# is `(K,)`, and `K` is the count of `keep`.
_OWN_NAME_OF: dict[TypeVarId, set[str]] = {}


def _same_own_size(a: int | Type, b: int | Type) -> bool:
    """One selection count, or one size a call chose, on both sides (issues 288, 307).

    Also one site unknown minted outside a loop or a comprehension
    (issue 352): `q` and `r` of one `np.linalg.qr` share their size.

    Also a free name against the unknown that took it: `sel * y[keep]`
    with `sel = x[keep]` named `K` is one count on both sides. A write
    into `keep` is no difference here: the two sizes may be equal, and
    the operation needs them to be.
    """
    if not isinstance(a, TypeVarType) or not isinstance(b, TypeVarType):
        return False
    ia = _is_mask_count_dim(a)
    ib = _is_mask_count_dim(b)
    if ia is not None and ia == ib:
        return True
    if _one_mask(b.fullname) in _OWN_NAME_OF.get(a.id, ()) or _one_mask(a.fullname) in _OWN_NAME_OF.get(b.id, ()):
        return True
    # One site unknown minted where it runs once (issue 352): `q @ r`.
    return a.fullname == b.fullname and _is_single_site(a)


def _rule_size(d: int | Type, held: dict[object, int | Type], sizing: bool = False) -> Dim | Run:
    """A dim of the plugin's as a size for a shaperules rule that compares sizes.

    A literal is itself and a named size or a formula over names is its
    canonical form, so the rule proves what the plugin's own algebra
    proves (`N` is `N`, `N+1` is never `N`). An unknown minted at a call
    site, a plain `int` and `Any` each go in as a name of their own:
    nothing is proven from them. A `*Ts` is its run of axes. `held`
    remembers the object behind each size, for `_rule_dim` to bring the
    answer back.

    With `sizing` the caller takes a size from the answer and no refusal:
    then the count of a mask that is written goes in as itself, so
    `x[keep][1:]` before a write into `keep` and after it is one formula,
    which a local can hold in turn.
    """
    from numty_plugin import _resolve_dim
    if isinstance(d, int) and d >= 0:
        return d
    if isinstance(d, UnpackType):
        run = _run(d)
        held[run] = d
        return run
    # A negative literal is no size (see `_carry`): a name of its own.
    form = _resolve_dim(d) if isinstance(d, TypeVarType) else None
    if form is not None and _form_has_site_unknown(form, sizing):
        form = None
    size = _compared(form)
    if isinstance(size, int):
        return size
    held.setdefault(size, d)
    return size


def _rule_dim(size: object, held: dict[object, int | Type]) -> int | Type:
    """A size of a rule's answer as the plugin's dim: see `_rule_size`."""
    return size if isinstance(size, int) else held[size]


def _rule_back(
    ctx: FunctionContext | MethodContext, op: str, index: int, size: object, held: dict[object, int | Type]
) -> int | Type:
    """A size of a rule's answer as the plugin's dim, a size the rule computed included.

    A size given to the rule is its own object (`_rule_dim`). A form the
    rule computed, `K*N` for a tile of `(N,)` by `k: K`, is materialized.
    A name the plugin gave a size the rule may not reason from
    (`_compared`) is that size's own form again, so a mask count padded
    is the count plus the widths; a size with no form (a plain `int`)
    makes the answer an unknown, as `ANY` does.
    """
    from numty_plugin import _materialize_dim, _fresh_unknown, _resolve_dim
    if isinstance(size, int):
        return size
    if size in held:
        return held[size]
    if not isinstance(size, PolyForm):
        return _fresh_unknown(ctx, op, index)
    values: dict[str, int | PolyForm] = {}
    for name in _names(size):
        if "#" not in name:
            continue
        own = held.get(_sf.atom(name))
        form = _resolve_dim(own) if own is not None and not isinstance(own, int) else None
        if form is None:
            return _fresh_unknown(ctx, op, index)
        values[name] = form
    return _materialize_dim(ctx, op, index, _substitute(size, values) if values else size)


def _mask_counts_differ(a: int | Type, b: int | Type) -> bool:
    """Whether two dims are different selection counts under `[numty-names]` (issue 288).

    A mask count against a named size, or two different masks' counts,
    must be equal where they meet (broadcast, assignment, call) and are
    reported with the code on. The same mask variable is the same count.
    Generic unknowns, literals, `int` and `Any` never count, and neither
    does a generic unknown that an attribute holds (`self.x = x[keep]`
    and `self.y = y[keep]` may have one size). It counts only against
    the same attribute of another object: `p.sel` and `q.sel`.
    """
    from numty_plugin import _resolve_dim
    if _same_own_size(a, b):
        return False
    if _held_origin(a) != _held_origin(b):
        return False
    ma = _is_mask_count_dim(a)
    mb = _is_mask_count_dim(b)
    if ma is not None and mb is not None:
        if ma == mb:
            return False
        # One size against itself plus a constant (`?K-1` and `?K-2`) is
        # not two names (issue 328): a mismatch, or `_unknown_offset`'s.
        fa, fb = _resolve_dim(a), _resolve_dim(b)
        if fa is None or fb is None:
            return True
        # Nor are the counts of one mask before and after a write into it
        # (`keep[i] = False`): how far apart they are is not known.
        return _sf.as_constant(_sf.sub(fa, fb)) is None and not _masks_in(fa) & _masks_in(fb)
    other: int | Type | None = None
    if ma is not None:
        other = b
    elif mb is not None:
        other = a
    else:
        return False
    if not isinstance(other, TypeVarType):
        return False
    if _is_unknown_fullname(other.fullname) and _is_mask_count_dim(other) is None:
        return False
    if _dim_eq(a, b) or _dims_provably_ne(a, b):
        return False
    fa = _resolve_dim(a)
    fb = _resolve_dim(b)
    if fa is None or fb is None:
        return False
    named_form = fb if ma is not None else fa
    if _form_has_unknown(named_form):
        return False
    return True


def _mask_pair_in(a: Sequence[int | Type], b: Sequence[int | Type]) -> bool:
    """Whether the broadcast of two shapes pairs a reportable mask count (issue 288).

    Or one unknown against itself plus a constant (`_unknown_offset`):
    `_report_mask_names` reports both (issue 328).
    """
    return any(
        _mask_counts_differ(x, y) or _unknown_offset(x, y) != 0 for x, y in zip(reversed(a), reversed(b))
    )


def _report_mask_names(
    ctx: FunctionContext | MethodContext | FunctionSigContext | MethodSigContext,
    a: int | Type,
    b: int | Type,
    where: str,
) -> None:
    """The `[numty-names]` report for a selection count (issue 288).

    Same emission rule as `_report_names`: nothing with the code off, so
    the names-off mode stays silent and no `[operator]` duplicate appears.
    """
    if not _names_enabled(ctx):
        return
    if _mask_counts_differ(a, b):
        ctx.api.fail(
            f"{where}: {_dim_str(a)} and {_dim_str(b)} are different names",
            ctx.context,
            code=NUMTY_NAMES,
        )
        return
    apart = _unknown_offset(a, b)
    if apart:
        ctx.api.fail(
            f"{where}: {_dim_str(a)} and {_dim_str(b)} are {abs(apart)} apart",
            ctx.context,
            code=NUMTY_NAMES,
        )


def _unknown_offset(a: int | Type, b: int | Type) -> int:
    """`a - b` when both are one formula over unknowns up to a constant, else 0.

    `?U` against `?U-1` (`gap = np.diff(c)`, then `np.r_[np.inf, gap]`
    against `gap`). An unknown is named after its source site, and one
    site can stand for several sizes (the items of a comprehension), so
    this is not a proof and is only reported under `[numty-names]`.
    """
    from numty_plugin import _resolve_dim
    if not isinstance(a, TypeVarType) or not isinstance(b, TypeVarType):
        return 0
    fa = _resolve_dim(a)
    fb = _resolve_dim(b)
    if fa is None or fb is None or _sf.as_constant(fa) is not None or not _form_has_unknown(fa):
        return 0
    if any(_ANY_TIME in name for name in _names(fa)):
        # A write can stand between any two uses of the mask.
        return 0
    return _sf.as_constant(_sf.sub(fa, fb)) or 0


def _dim_str(d: int | Type) -> str:
    if isinstance(d, int):
        return str(d)
    if isinstance(d, UnpackType):
        inner = d.type
        name = getattr(inner, "name", None)
        return f"*{name}" if isinstance(name, str) else "*Ts"
    if isinstance(d, TypeVarType):
        form = _form_of(d)
        if form is not None:
            return _expr_str(form)
    name = getattr(d, "name", None)
    return str(name) if isinstance(name, str) else "?"


def _dims_str(dims: Sequence[int | Type]) -> str:
    """Shape for messages: tuple-style, symbolic dims by name."""
    inner = ", ".join(_dim_str(d) for d in dims)
    if len(dims) == 1:
        inner += ","
    return f"({inner})"


INTP_MAX = 2**63 - 1


def _dims_fit_intp(ctx: FunctionContext | MethodContext, dims: list[int | Type]) -> bool:
    """numpy stores dims as intp: a larger literal dim always raises, and so does a negative one."""
    for d in dims:
        if isinstance(d, int) and d < 0:
            ctx.api.fail(
                f"negative dimensions are not allowed (shape {_dims_str(list(dims))})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return False
        if isinstance(d, int) and d > INTP_MAX:
            ctx.api.fail(
                f"dimension {d} exceeds the maximum allowed dimension "
                f"{INTP_MAX} (shape {_dims_str(list(dims))})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return False
    return True


def _dim_add_const(
    ctx: FunctionContext | MethodContext, op: str, index: int, a: int | Type, b: int
) -> int | Type:
    """a + b for a constant b: its form, else a fresh unknown."""
    from numty_plugin import _resolve_dim, _materialize_dim, _fresh_unknown
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    fa = _resolve_dim(a)
    if fa is None:
        return _fresh_unknown(ctx, op, index)
    return _materialize_dim(ctx, op, index, _sf.add(fa, _sf.const(b)), prefer=a)


def _is_plain_int_dim(d: int | Type) -> bool:
    if isinstance(d, int):
        return False
    proper = get_proper_type(d)
    return isinstance(proper, Instance) and proper.type.fullname == INT_FULLNAME and proper.last_known_value is None


def _dim_add2(
    ctx: FunctionContext | MethodContext,
    op: str,
    index: int,
    a: int | Type,
    b: int | Type,
) -> int | Type:
    """a + b: its form, else a fresh unknown (tagged dynamic when combining known and `int`)."""
    from numty_plugin import _resolve_dim, _materialize_dim, _fresh_unknown
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    fa = _resolve_dim(a)
    fb = _resolve_dim(b)
    if fa is None or fb is None:
        dynamic = (
            _is_plain_int_dim(a) and (_is_plain_int_dim(b) or (fb is not None and not _form_has_unknown(fb)))
        ) or (_is_plain_int_dim(b) and fa is not None and not _form_has_unknown(fa))
        return _fresh_unknown(ctx, op + _DYNAMIC_MARK if dynamic else op, index)
    return _materialize_dim(ctx, op, index, _sf.add(fa, fb))


def _dim_mul_const(
    ctx: FunctionContext | MethodContext, op: str, index: int, a: int | Type, c: int
) -> int | Type:
    """a * c for a constant c: its form, else unknown."""
    from numty_plugin import _resolve_dim, _materialize_dim, _fresh_unknown
    if isinstance(a, int):
        return a * c
    if c == 1:
        return a
    if c == 0:
        return 0
    fa = _resolve_dim(a)
    if fa is None:
        return _fresh_unknown(ctx, op, index)
    return _materialize_dim(ctx, op, index, _sf.scale(fa, c))


def _dim_div(
    ctx: FunctionContext | MethodContext,
    op: str,
    index: int,
    a: int | Type,
    div: int,
    plus: int,
) -> int | Type:
    """a // div + plus: `forms.floor_div`, which keeps what divides exactly outside the floor.

    `(2*N+1)//2` is `N` and `(N+3)//2` is `(N+1)//2+1`, so equal dims built
    in different orders compare equal. A negative divisor is unknown.
    """
    from numty_plugin import _resolve_dim, _materialize_dim, _fresh_unknown
    if div == 0:
        return _fresh_unknown(ctx, op, index)
    fa = _resolve_dim(a)
    if fa is None:
        return _fresh_unknown(ctx, op, index)
    value = _sf.as_constant(fa)
    if value is not None:
        return value // div + plus
    if div < 0:
        return _fresh_unknown(ctx, op, index)
    return _materialize_dim(ctx, op, index, _sf.add(_sf.floor_div(fa, div), _sf.const(plus)), prefer=a)


def _mul_dims(
    ctx: FunctionContext | MethodContext, op: str, index: int, dims: list[int | Type]
) -> int | Type:
    """Product of dims: its form, else a fresh unknown."""
    from numty_plugin import _materialize_dim, _fresh_unknown
    total = _linear_product(dims)
    if total is None:
        return _fresh_unknown(ctx, op, index)
    return _materialize_dim(ctx, op, index, total)


def _is_bare_name_dim(d: int | Type) -> bool:
    """An int, or one declared size name: no formula and no unknown."""
    from numty_plugin import _resolve_dim
    if isinstance(d, int):
        return True
    form = _resolve_dim(d)
    return form is not None and _as_name(form) is not None and not _form_has_unknown(form)


def _linear_product(dims: Sequence[int | Type]) -> PolyForm | None:
    """Canonical total product of the dims (a sum of products included), else None."""
    from numty_plugin import _resolve_dim
    acc = _sf.const(1)
    for d in dims:
        f = _resolve_dim(d)
        if f is None:
            return None
        acc = _sf.mul(acc, f)
    return acc


def _reshape_total_form(dims: Sequence[int | Type]) -> PolyForm | None:
    """Total elements for reshape legality: single dim resolves directly
    (so N+1, N+2 sums are comparable), multi-dim uses the pure-product
    canonical form; None when unrepresentable (issue #63)."""
    from numty_plugin import _resolve_dim
    if len(dims) == 1:
        return _resolve_dim(dims[0])
    return _linear_product(dims)


def _check_dim_eq(
    ctx: FunctionContext | MethodContext, x: int | Type, y: int | Type, message: str
) -> bool:
    """Provable dim equality for a solver check: True to proceed.

    Fails with message when both dims are ints that differ; bails out
    silently when symbolic dims cannot be proven equal.
    """
    if _dim_eq(x, y):
        return True
    if isinstance(x, int) and isinstance(y, int):
        ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    return False


def _shape_dims(tp: Type) -> list[int | Type] | None:
    """Dims of a shape tuple (literals and TypeVars), or None if unknown."""
    proper = get_proper_type(tp)
    if not isinstance(proper, TupleType):
        return None
    values: list[int | Type | None] = [_dim_value(item) for item in proper.items]
    if any(v is None for v in values):
        return None
    return [v for v in values if v is not None]


def _shape_dims_unpack(tp: Type) -> tuple[list[int | Type], UnpackType, list[int | Type]] | None:
    """Split a *Ts shape into (known prefix, unpack, known suffix).

    Only a single unpack with otherwise known dims (int literals and
    TypeVars) qualifies; anything else bails with None.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, TupleType):
        return None
    prefix: list[int | Type] = []
    suffix: list[int | Type] = []
    unpack: UnpackType | None = None
    seen = False
    for item in proper.items:
        if isinstance(item, UnpackType):
            if seen:
                return None
            seen = True
            unpack = item
            continue
        value = _dim_value(item)
        if value is None:
            return None
        (suffix if seen else prefix).append(value)
    if unpack is None:
        return None
    return prefix, unpack, suffix


def _fold_int(expr: Expression) -> int | None:
    """Value of a static int expression, or None when not provable.

    Handles literals, unary -/+, + - * // % ** over foldable operands, and
    names whose type is a known literal (Final, Literal-annotated). Plain
    variables and parameters are opaque: their value is gone from the type
    before the hook ever sees it.
    """
    if isinstance(expr, IntExpr):
        if isinstance(expr.value, bool):
            return None
        return expr.value if isinstance(expr.value, int) else None
    if isinstance(expr, UnaryExpr) and expr.op in ("-", "+"):
        value = _fold_int(expr.expr)
        if value is None:
            return None
        return -value if expr.op == "-" else value
    if isinstance(expr, OpExpr) and expr.op in ("+", "-", "*", "//", "%", "**"):
        left = _fold_int(expr.left)
        right = _fold_int(expr.right)
        if left is None or right is None:
            return None
        if expr.op in ("//", "%") and right == 0:
            return None
        if expr.op == "**":
            # Huge powers would hang or OOM the type checker, but sizes up
            # to 2**64 are cheap (at most 64 multiplications of small
            # numbers) and real: np.zeros((2**40, 0)) must keep its literal
            # so a Literal-demanding formal still matches (issue #233).
            # Larger results fail loudly downstream via _dims_fit_intp.
            if right < 0 or right > 64:
                return None
            if abs(left) > 1 << 64:
                return None
        try:
            if expr.op == "+":
                return left + right
            if expr.op == "-":
                return left - right
            if expr.op == "*":
                return left * right
            if expr.op == "//":
                return left // right
            if expr.op == "%":
                return left % right
            return left**right
        except (ArithmeticError, ValueError):
            return None
    if isinstance(expr, NameExpr):
        node = expr.node
        if isinstance(node, Var) and node.type is not None:
            return _int_value(node.type)
    if isinstance(expr, MemberExpr):
        # Enum members (PlayerFeat.x) carry their int value in the
        # member's type; anything else bails out. The member node
        # itself is often unset, so resolve through the enum base.
        node = expr.node
        if isinstance(node, Var) and node.type is not None:
            return _int_value(node.type)
        base = expr.expr
        if isinstance(base, NameExpr) and isinstance(base.node, TypeInfo):
            info = base.node
            if info.is_enum and expr.name in info.names:
                member = info.names[expr.name].node
                if isinstance(member, Var) and member.type is not None:
                    return _int_value(member.type)
        return None
    if (
        isinstance(expr, CallExpr)
        and isinstance(expr.callee, NameExpr)
        and expr.callee.name == "len"
        and len(expr.args) == 1
        and expr.arg_kinds[0] == ARG_POS
        and not isinstance(expr.args[0], StarExpr)
    ):
        fn = expr.callee.node
        if fn is None or getattr(fn, "fullname", "") != "builtins.len":
            return None
        return _fold_len_arg(expr.args[0])
    return None


def _fold_len_arg(arg: Expression) -> int | None:
    """len() of a Final/param array's first literal dim, or an int enum."""
    if not isinstance(arg, NameExpr):
        return None
    node = arg.node
    if isinstance(node, Var) and node.type is not None:
        parts = _ndarray_parts(node.type)
        if parts is not None and parts[0] and isinstance(parts[0][0], int):
            return parts[0][0]
        return None
    if isinstance(node, TypeInfo) and node.is_enum:
        return _enum_member_count(node)
    return None


def _fold_shape_expr(expr: Expression) -> list[int] | None:
    """Dims from a shape expression: tuple/list of foldable ints, else None."""
    if isinstance(expr, (TupleExpr, ListExpr)):
        values: list[int] = []
        for item in expr.items:
            value = _fold_int(item)
            if value is None:
                return None
            values.append(value)
        return values
    if isinstance(expr, StarExpr):
        return None
    value = _fold_int(expr)
    return [value] if value is not None else None


def _ndarray_parts(tp: Type) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of a known-rank ndarray type, else None.

    Dims mix int literals and symbolic TypeVars; anything else bails.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance):
        return None
    if not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return None
    dims = _shape_dims(proper.args[0])
    return (dims, proper.args[1]) if dims is not None else None


def _parts_or_unpack(tp: Type) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype), preserving a *Ts shape as an Unpack item.

    Same-shape consumers thread the dims through untouched; anything
    rank-sensitive must keep using _ndarray_parts and bail out.
    """
    parts = _ndarray_parts(tp)
    if parts is not None:
        return parts
    split = _unpack_shape(tp)
    if split is None:
        return None
    (prefix, unpack, suffix), dtype = split
    return prefix + [unpack] + suffix, dtype


def _dtype_of_array(ctx: FunctionContext | MethodContext, expr: Expression | None) -> Type | None:
    """The dtype of `x` for the expression `x.dtype`, else None.

    torch and MLX type it as their one class of dtypes, which does not
    say which one it is. NumPy's stubs do say it, so there it is None.
    """
    if not LIB.carriers or not isinstance(expr, MemberExpr) or expr.name != "dtype":
        return None
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    owner = get_proper_type(lookup(expr.expr)) if lookup is not None else None
    if not isinstance(owner, Instance) or len(owner.args) != 2 or not _is_array_class(owner.type.fullname):
        return None
    return owner.args[1]


def _has_unpack(dims: Sequence[int | Type]) -> bool:
    """Whether a dims list carries a *Ts unpack item."""
    return any(isinstance(d, UnpackType) for d in dims)


def _union_members(tp: Type) -> list[Type] | None:
    """Array members of a union type, else None.

    Only pure unions of ndarray types distribute: anything else
    (non-unions, unions with None/scalars) stays out, and the caller
    keeps today's behavior for it. Members may themselves carry *Ts;
    the unpack-aware paths handle those.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, UnionType):
        return None
    members = []
    for item in proper.items:
        item_proper = get_proper_type(item)
        if not isinstance(item_proper, Instance):
            return None
        if not _is_array_class(item_proper.type.fullname) or len(item_proper.args) != 2:
            return None
        members.append(item)
    if len(members) < 2:
        return None
    return members


_PY_SCALARS = frozenset({"builtins.int", "builtins.float", "builtins.complex", "builtins.bool"})


def _is_scalar_member(tp: Type) -> bool:
    """A Python number (`int`, `float`, a literal of one) or a NumPy scalar."""
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    if not isinstance(proper, Instance):
        return False
    return proper.type.fullname in _PY_SCALARS or proper.type.has_base("numpy.generic")


def _scalar_union_members(tp: Type) -> list[Type] | None:
    """Members of a union of numbers, or of arrays and numbers, else None.

    Issue 331. `F64[M] | float` and `float | int`: a union with at least
    one Python or NumPy scalar member and nothing but arrays and scalars
    otherwise. A pure union of arrays is `_union_members`. An `Any`
    member counts as a scalar (issue 354): `F64[5, 1] | Any` checks its
    array member, the `Any` one solves to the stubs' answer.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, UnionType):
        return None
    members: list[Type] = []
    scalar = False
    for item in proper.items:
        item_proper = get_proper_type(item)
        if _is_scalar_member(item_proper) or isinstance(item_proper, AnyType):
            scalar = True
        elif not (
            isinstance(item_proper, Instance)
            and _is_array_class(item_proper.type.fullname)
            and len(item_proper.args) == 2
        ):
            return None
        members.append(item)
    return members if scalar and len(members) >= 2 else None


def _optional_members(tp: Type) -> list[Type] | None:
    """Members of a union of arrays and `None` (`F64[N] | None`), else None.

    Issue 331: an optional array argument (`weights`, sklearn's
    `sample_weight=None`) distributes per member like a union of arrays.
    Only the call sites that know what `None` means there use it; the
    `None` member stays in the list for them.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, UnionType):
        return None
    members: list[Type] = []
    seen_none = False
    for item in proper.items:
        item_proper = get_proper_type(item)
        if isinstance(item_proper, NoneType):
            if seen_none:
                continue
            seen_none = True
        elif not (
            isinstance(item_proper, Instance)
            and _is_array_class(item_proper.type.fullname)
            and len(item_proper.args) == 2
        ):
            return None
        members.append(item)
    return members if len(members) >= 2 else None


def _distribute_pairings(types: list[Type]) -> list[list[Type]] | None:
    """Per-operand member lists when union distribution applies.

    Returns one member list per operand position: the union's members
    where that operand is a pure array union, else the single type.
    Requires at least one union and equal member counts everywhere
    (members pair index-wise, which is exact for co-derived unions —
    the overwhelmingly common source of multi-union operands).
    Anything else yields None and the caller keeps today's behavior.
    """
    member_lists: list[list[Type]] = []
    count = 0
    mixed = [m for m in (_scalar_union_members(tp) for tp in types) if m is not None]
    if mixed:
        # Issue 331: a union of arrays and scalars (`F64[M] | float`, a
        # `float | int` threshold) distributes per member too, when it is
        # the only union among the operands: nothing says how its members
        # pair with another union's.
        if len(mixed) != 1 or any(_union_members(tp) is not None for tp in types):
            return None
        return [_scalar_union_members(tp) or [tp] for tp in types]
    for tp in types:
        members = _union_members(tp)
        if members is None:
            member_lists.append([tp])
        else:
            if count == 0:
                count = len(members)
            elif len(members) != count:
                return None
            member_lists.append(members)
    if count == 0:
        return None
    return member_lists


def _in_loop_body(ctx: FunctionContext | MethodContext) -> bool:
    """Whether the call is checked inside the body of a `for` or `while` loop.

    mypy checks a loop body again while the types it binds change, and
    stops after a few passes. A union that a call grows by a member on
    every pass (`out = np.concatenate([out, row])`) is then cut off at
    the last pass, not widened: the joins that grow a size do not
    distribute there (issue 331).
    """
    binder = getattr(ctx.api, "binder", None)
    return bool(getattr(binder, "break_frames", None))


def _target_is_union(ctx: MethodContext) -> bool:
    """Whether the target of an in-place operator is a union, checked per member by mypy."""
    stmt = ctx.context
    if not isinstance(stmt, OperatorAssignmentStmt):
        return False
    if not isinstance(stmt.lvalue, (NameExpr, MemberExpr)):
        return False
    try:
        return isinstance(get_proper_type(expression_type(ctx.api, stmt.lvalue)), UnionType)
    except Exception:
        _swallowed(ctx, "_target_is_union")
        return True


def shape_attribute_hook(ctx: AttributeContext) -> Type:
    # A union's members keep a literal size as a literal where the members
    # differ (issue 354): mypy joins the members' shapes, and `int`
    # carrying 0 would absorb `N` (`tuple[N, N] | tuple[0?, 0?]` is
    # `tuple[0?, 0?]`), or carrying 3 would absorb 4. An axis where every
    # member has one int keeps the widening form, so `k = u.shape[1]`
    # still widens to `int`.
    members = _union_members(ctx.type)
    if members is not None:
        shapes = [_parts_or_unpack(member) for member in members]
        sizes: dict[int, set[int | None]] = {}
        for shape in shapes:
            for axis, v in enumerate(shape[0] if shape is not None else ()):
                sizes.setdefault(axis, set()).add(v if isinstance(v, int) else None)
        literal = {axis for axis, seen in sizes.items() if len(seen) != 1 or None in seen}
        return _shape_read(ctx, _union_results([_shape_type(ctx, member, literal) for member in members]))
    return _shape_read(ctx, _shape_type(ctx, ctx.type))


def _shape_read(ctx: AttributeContext, shape: Type) -> Type:
    """`shape`, with what mypy's `==` made of the named sizes in it taken back.

    After `if x.shape != y.shape: raise ValueError` mypy narrows both
    shapes to what they have in common: `Never` for two size variables.
    Two names are two sizes that may be equal (the test is read by
    `_guards`), so the sizes stay as they are declared, or as the names
    asked for here where the test makes them equal. A narrowing to a
    literal, of a plain `int`, or of `x.shape[0]` alone to the size of
    `y.shape[0]`, says something true and stays.
    """
    try:
        binder = getattr(ctx.api, "binder", None)
        key = literal_hash(ctx.context) if isinstance(ctx.context, MemberExpr) else None
        if binder is None or key is None:
            return shape
        declared = _tuple_members(shape)
        for part in (key, *binder.dependencies.get(key, ())):
            found = binder._get(part)
            if found is None:
                continue
            if part != key:
                lost = isinstance(get_proper_type(found.type), UninhabitedType)
            else:
                lost = any(
                    _size_lost(size, [tup.items[i] for tup in declared if len(tup.items) == len(now.items)])
                    for now in _tuple_members(found.type) for i, size in enumerate(now.items)
                )
            if lost:
                binder._cleanse_key(part)
                if part == key:
                    shape = _sizes_asked_for(ctx, shape)
    except Exception:
        _swallowed(ctx, "_shape_read")
    return shape


def _sizes_asked_for(ctx: AttributeContext, shape: Type) -> Type:
    """`shape` in the names of the tuple mypy checks it against, where a test makes them equal: `return x.shape`."""
    stack = getattr(getattr(ctx.api, "expr_checker", None), "type_context", None)
    want = get_proper_type(stack[-1]) if stack and stack[-1] is not None else None
    have = get_proper_type(shape)
    if not isinstance(want, TupleType) or not isinstance(have, TupleType) or len(want.items) != len(have.items):
        return shape
    facts = _site_facts()
    return have.copy_modified(items=[
        w if isinstance(w, TypeVarType) and not w.id.is_meta_var() and _equal_there(h, w, facts) else item
        for h, w, item in zip(map(get_proper_type, have.items), map(get_proper_type, want.items), have.items)
    ])


def _tuple_members(tp: Type) -> list[TupleType]:
    """The tuples of a tuple type, or of a union of them."""
    proper = get_proper_type(tp)
    members = [get_proper_type(item) for item in proper.items] if isinstance(proper, UnionType) else [proper]
    return [member for member in members if isinstance(member, TupleType)]


def _size_lost(now: Type, declared: list[Type]) -> bool:
    """Whether a narrowed size is `Never`, or a name where the declared sizes are other names."""
    now = get_proper_type(now)
    if isinstance(now, UninhabitedType):
        return True
    names = [name.id for name in map(get_proper_type, declared) if isinstance(name, TypeVarType)]
    return isinstance(now, TypeVarType) and bool(names) and len(names) == len(declared) and now.id not in names


def _shape_type(ctx: AttributeContext, tp: Type, literal: set[int] | None = None) -> Type:
    parts = _parts_or_unpack(tp)
    if parts is None:
        # mypy's Any for a call with several matching overloads is not
        # Any to its next overload check: `np.zeros(b.shape)` would take
        # the first overload, of one size, and answer 1-D.
        if isinstance(get_proper_type(ctx.default_attr_type), AnyType):
            return ctx.api.named_generic_type(TUPLE_FULLNAME, [AnyType(TypeOfAny.explicit)])
        return ctx.default_attr_type
    dims, _ = parts
    int_fallback = ctx.api.named_generic_type("builtins.int", [])
    items: list[Type] = []
    for axis, v in enumerate(dims):
        if isinstance(v, int) and literal is not None and axis in literal:
            items.append(LiteralType(v, fallback=int_fallback))
        elif isinstance(v, int):
            # mypy's widening form: a plain int carrying its literal
            # value. Fresh locals widen to int (so `k = x.shape[0]; k -= 1`
            # checks), while _int_value/_dim_value still read the value
            # back for direct uses like reshape(x.shape[0], 3) (issue #62).
            items.append(
                int_fallback.copy_modified(
                    last_known_value=LiteralType(v, fallback=int_fallback)
                )
            )
        else:
            items.append(v)
    fallback = ctx.api.named_generic_type(
        TUPLE_FULLNAME, [fallback_any()]
    )
    return TupleType(items, fallback)


def _union_results(results: list[Type]) -> Type:
    """Union of per-member results (collapses when they coincide)."""
    if len(results) == 1:
        return results[0]
    return UnionType.make_union(results)


def _distribute_solve(types: list[Type], solve: Callable[..., Type]) -> Type | None:
    """Solve per union pairing, unioning results; None when no union.

    `solve` takes one type per operand position. Union members pair
    index-wise (see _distribute_pairings) while single-type positions
    broadcast across every combination; per-pair bails join the union
    as the stub's default, exactly as honest as solving alone.
    """
    pairings = _distribute_pairings(types)
    if pairings is None:
        return None
    width = max(len(members) for members in pairings)
    full = [members if len(members) == width else members * width for members in pairings]
    # An `Any` member (issue 354) gives Any, not the stubs' array that
    # would absorb the other members' results.
    results: list[Type] = []
    for combo in zip(*full):
        anys = [m for m in map(get_proper_type, combo) if isinstance(m, AnyType)]
        results.append(AnyType(TypeOfAny.from_another_any, source_any=anys[0]) if anys else solve(*combo))
    return _union_results(results)


def _split_flat(
    dims: list[int | Type],
) -> tuple[list[int | Type], UnpackType, list[int | Type]] | None:
    """Split a flat dims list at its single unpack, else None."""
    found = [i for i, d in enumerate(dims) if isinstance(d, UnpackType)]
    if len(found) != 1:
        return None
    item = dims[found[0]]
    assert isinstance(item, UnpackType)
    return dims[: found[0]], item, dims[found[0] + 1 :]


def _fixed_shape(tp: Type) -> TupleType | None:
    """The shape tuple of an ndarray type of fixed rank (no *Ts), else None."""
    proper = get_proper_type(tp)
    if (
        not isinstance(proper, Instance)
        or not _is_array_class(proper.type.fullname)
        or len(proper.args) != 2
    ):
        return None
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType):
        return None
    if any(isinstance(get_proper_type(i), UnpackType) for i in shape.items):
        return None
    return shape


def _shape_note_str(shape: TupleType) -> str:
    """Shape for notes: declared names, literals, and plain `int` dims."""
    parts: list[str] = []
    for item in shape.items:
        value = _dim_value(item)
        if value is not None:
            parts.append(_dim_str(value))
        else:
            proper = get_proper_type(item)
            parts.append(proper.type.name if isinstance(proper, Instance) else "?")
    inner = ", ".join(parts)
    return f"({inner},)" if len(parts) == 1 else f"({inner})"


def _rank_mismatch_notes(
    ctx: FunctionSigContext | MethodSigContext, sig: CallableType
) -> list[tuple[str, Context]]:
    """Notes naming the declared shape for each wrong-rank array argument.

    A shape tuple of another length gives mypy's inference no
    constraints, so a dim TypeVar seen only there solves to Never and
    the arg-type error reads `expected "ndarray[tuple[Never], ...]"`
    (#35). mypy's error stands; the note says what the parameter
    declares (`(A,)`) next to what was passed. Only formals that are
    fixed-rank arrays with a dim TypeVar qualify (union members too,
    when every non-None member misses the actual's rank), and only
    actuals of known rank, so the note only lands on a call that the
    rank alone already rejects. Overload items are left out: there
    the error is "No overload variant", not per argument.
    """
    # Overload items reach this as @overload Decorators (or FuncDefs).
    if getattr(sig.definition, "is_overload", False):
        return []
    if len(ctx.args) != len(sig.arg_types):
        return []
    # Only explicit calls: an operator, index or `in` reaches its dunder
    # through this hook too, but mypy reports those under other codes
    # ([operator], [index], [assignment]), which the note's arg-type would
    # not match. Explicit `x.__add__(y)` calls get the operator wording too.
    call = ctx.context
    if not isinstance(call, CallExpr):
        return []
    callee = callable_name(sig)
    if callee is None or _reported_as_operator(callee):
        return []
    notes: list[tuple[str, Context]] = []
    for i, (formal, kind) in enumerate(zip(sig.arg_types, sig.arg_kinds)):
        if kind not in (ARG_POS, ARG_OPT, ARG_NAMED, ARG_NAMED_OPT):
            continue
        if len(ctx.args[i]) != 1:
            continue
        # Only plain positional or keyword actuals: a *args/**kwargs
        # actual spreads its elements, it is not the array itself.
        arg_index = next(
            (j for j, e in enumerate(call.args) if e is ctx.args[i][0]), None
        )
        if arg_index is None or call.arg_kinds[arg_index] not in (ARG_POS, ARG_NAMED):
            continue
        proper = get_proper_type(formal)
        members = proper.relevant_items() if isinstance(proper, UnionType) else [proper]
        members = [m for m in members if not isinstance(get_proper_type(m), NoneType)]
        shapes = [_fixed_shape(m) for m in members]
        if not shapes or any(s is None for s in shapes):
            continue
        declared = [s for s in shapes if s is not None]
        if not any(
            isinstance(get_proper_type(d), TypeVarType) for s in declared for d in s.items
        ):
            continue
        actual = _fixed_shape(expression_type(ctx.api, ctx.args[i][0]))
        if actual is None or any(len(s.items) == len(actual.items) for s in declared):
            continue
        name = sig.arg_names[i]
        param = f'parameter "{name}"' if name else f"parameter {i + 1}"
        wanted = " or ".join(_shape_note_str(s) for s in declared)
        ranks = f"rank {len(actual.items)}"
        if len(declared) == 1:
            ranks += f", not {len(declared[0].items)}"
        notes.append(
            (
                f"{callee} declares {param} with shape {wanted}; "
                f"the argument has shape {_shape_note_str(actual)} ({ranks})",
                ctx.args[i][0],
            )
        )
    return notes


# Methods whose bad arguments mypy words as operator/index errors, even
# when called explicitly (MessageBuilder.incompatible_argument): those
# carry [index], [assignment] or [operator], never arg-type.
_OPERATOR_DUNDERS = frozenset(
    ["__getitem__", "__setitem__"]
    + [m for op in op_methods_to_symbols for m in (op, "__r" + op[2:])]
)


def _reported_as_operator(callee: str) -> bool:
    """Whether `callee` (callable_name text) is a method in _OPERATOR_DUNDERS."""
    return any(callee.startswith(f'"{m}" of') for m in _OPERATOR_DUNDERS)


def _mentions_ndarray(tp: Type, depth: int = 0) -> bool:
    """Whether `tp` mentions numpy.ndarray (True when nested too deep to tell).

    Hand-rolled: mypy's TypeQuery visitors are compiled classes, which a
    plugin cannot subclass.
    """
    if depth > 8:
        return True
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        if _is_array_class(proper.type.fullname):
            return True
        parts: list[Type] = list(proper.args)
    elif isinstance(proper, (UnionType, TupleType)):
        parts = list(proper.items)
    elif isinstance(proper, CallableType):
        parts = [*proper.arg_types, proper.ret_type]
    elif isinstance(proper, UnpackType):
        parts = [proper.type]
    else:
        return False
    return any(_mentions_ndarray(part, depth + 1) for part in parts)


def _info_mentions_array(info: TypeInfo) -> bool:
    """Whether a generic class carries array shapes in its fields/bases."""
    try:
        for base in info.bases:
            if _mentions_ndarray(base):
                return True
        for name in info.names:
            try:
                sym = info.names[name]
            except Exception:
                _swallowed(None, "_info_mentions_array")
                continue
            node = sym.node
            tp = getattr(node, "type", None)
            if tp is not None and _mentions_ndarray(tp):
                return True
    except Exception:
        _swallowed(None, "_info_mentions_array")
        return False
    return False


def _note_rank_mismatches(ctx: FunctionSigContext | MethodSigContext, sig: Type) -> None:
    """Emit _rank_mismatch_notes, each printed after mypy's arg-type error.

    Signature hooks run before mypy checks the arguments, and messages
    at one position keep emission order, so each note goes on the
    argument's first line but past its first column (at its end when
    it fits on that line): mypy sorts it after the error, which sits at
    the argument's start (another note at that argument, such as a
    reveal_type, can still print between them). The note shares that
    error's code, so `ignore[arg-type]` and `--disable-error-code
    arg-type` silence both.
    """
    try:
        if not isinstance(sig, CallableType):
            return
        for message, arg in _rank_mismatch_notes(ctx, sig):
            where = Context()
            if arg.end_line == arg.line and arg.end_column is not None:
                where.set_line(arg.line, arg.end_column)
            else:
                where.set_line(arg.line, arg.column + 1)
            # `note` is on the concrete checker, not on the plugin interface.
            cast("TypeChecker", ctx.api).note(message, where, code=ARG_TYPE)
    except Exception:
        _swallowed(ctx, "_note_rank_mismatches")
        return


def _ndarray_type(
    ctx: FunctionContext | MethodContext | AttributeContext,
    dims: Sequence[int | Type],
    dtype: Type,
) -> Instance:
    checker = ctx.api
    int_instance = checker.named_generic_type(INT_FULLNAME, [])
    items: list[Type] = [
        LiteralType(v, fallback=int_instance) if isinstance(v, int) else v for v in dims
    ]
    # A plain `int` dim (a builder's dynamic axis, see _builder_shape)
    # takes mypy's own tuple[int] fallback: with tuple[Any] the stubs'
    # overloads see Any and ops the plugin leaves to them (np.flip, .T,
    # astype, ...) collapse to ndarray[Any, Any].
    plain_int = any(
        isinstance(i, Instance) and i.type.fullname == INT_FULLNAME for i in items
    )
    element: Type = int_instance if plain_int else fallback_any()
    tuple_fallback = checker.named_generic_type(TUPLE_FULLNAME, [element])
    return checker.named_generic_type(NDARRAY_FULLNAME, [TupleType(items, tuple_fallback), dtype])


def _unread_sizes(ctx: FunctionContext | MethodContext, dims: Sequence[int | Type], dtype: Type) -> Instance:
    """An array of the rank of `dims`, every size `Any`: the call changes an axis numty cannot read.

    The stubs answer the input's own shape for such a call, a wrong exact
    claim. `Any` and not `?U`: it fits a declared name in an assignment.
    """
    unknown = AnyType(TypeOfAny.explicit)
    if _has_unpack(dims):
        shape = ctx.api.named_generic_type(TUPLE_FULLNAME, [unknown])
        return ctx.api.named_generic_type(NDARRAY_FULLNAME, [shape, dtype])
    return _ndarray_type(ctx, [unknown for _ in dims], dtype)


def _axes_moved(ctx: FunctionContext | MethodContext, dims: Sequence[int | Type], dtype: Type) -> Instance:
    """The array after its axes moved in an order numty cannot read; equal sizes are the same in any order."""
    if dims and not _has_unpack(dims) and all(d == dims[0] or _dim_eq(d, dims[0]) for d in dims):
        return _ndarray_type(ctx, dims, dtype)
    return _unread_sizes(ctx, dims, dtype)


def _single_shape_arg(ctx: FunctionContext | MethodContext) -> Type | None:
    """The shape argument (first positional) of a call, else None.

    Extra named arguments (dtype=, order=, ...) are ignored here and
    handled by the caller's own formal lookups.
    """
    for kinds, types in zip(ctx.arg_kinds, ctx.arg_types):
        for kind, tp in zip(kinds, types):
            if kind == ARG_POS:
                return tp
    return None


def _single_shape_expr(ctx: FunctionContext | MethodContext) -> Expression | None:
    """The shape argument expression (first positional), else None."""
    for kinds, exprs in zip(ctx.arg_kinds, ctx.args):
        for kind, expr in zip(kinds, exprs):
            if kind == ARG_POS:
                return expr
    return None


def _shape_from_arg(tp: Type, expr: Expression | None) -> list[int | Type] | None:
    """Dims from an argument: fold the expression first, types as fallback."""
    if expr is not None:
        dims = _fold_shape_expr(expr)
        if dims is not None:
            return [*dims]
    shape = get_proper_type(tp)
    if isinstance(shape, TupleType):
        return _shape_dims(shape)
    single = _int_value(tp)
    return [single] if single is not None else None


def _int_shape_from_arg(tp: Type, expr: Expression | None) -> list[int] | None:
    """Like _shape_from_arg, for axis, index and count lists.

    These callers compute with the entries as integers. A symbolic
    entry (a TypeVar from the tuple type) is not usable there, so the
    result is None and the caller bails.
    """
    dims = _shape_from_arg(tp, expr)
    if dims is None:
        return None
    out: list[int] = []
    for d in dims:
        if not isinstance(d, int):
            return None
        out.append(d)
    return out


def _reshape_list_target(
    ctx: FunctionContext | MethodContext, pairs: list[tuple[Type, Expression | None]]
) -> list[tuple[Type, Expression | None]]:
    """`pairs` with a list target (`reshape(H, [d, n])`) read as a tuple.

    mypy types `[d, n]` as `list[int]`, which drops the sizes; numpy reads
    the list exactly like the tuple `(d, n)` (issue 353). Each item is
    read from its own expression: a literal, a size name, a formula.
    """
    if not pairs or not isinstance(pairs[0][1], ListExpr):
        return pairs
    items_expr = pairs[0][1].items
    if not items_expr or any(isinstance(item, StarExpr) for item in items_expr):
        return pairs
    int_instance = ctx.api.named_generic_type(INT_FULLNAME, [])
    items: list[Type] = []
    for index, item in enumerate(items_expr):
        dim = _fold_dim_expr(ctx, item, index)
        if isinstance(dim, int):
            items.append(LiteralType(dim, fallback=int_instance))
        elif dim is not None:
            items.append(dim)
        else:
            items.append(int_instance)
    fallback = ctx.api.named_generic_type("builtins.tuple", [int_instance])
    return [(TupleType(items, fallback=fallback), None), *pairs[1:]]


def _is_unsized_tuple(tp: Type) -> bool:
    """A tuple of unknown length (`tuple[Any, ...]`, `tuple[int, ...]`).

    A `*Ts` shape (`tuple[N, *Ts]`) is not one: the stubs bind it.
    """
    proper = get_proper_type(tp)
    if isinstance(proper, Instance):
        return proper.type.fullname == "builtins.tuple"
    if isinstance(proper, TupleType):
        return any(
            isinstance(item, UnpackType) and _is_unsized_tuple(item.type)
            for item in proper.items
        )
    return False


def _reshape_kept_axes(
    dims_old: list[int | Type], raw: list[int | TypeVarType]
) -> list[int | Type] | None:
    """The target with its -1 solved from the input's own axes, else None.

    `np.reshape(a, (a.shape[0], -1))`: the sizes around the -1 are the
    input's leading and trailing axes, whatever their form (`n-1`,
    `?stop-?start`), so the -1 is the one input axis between them
    (issue 353). Only a single axis left over is spelled; more would be
    a product the algebra may not hold.
    """
    j = raw.index(-1)
    head, tail = raw[:j], raw[j + 1:]
    if len(head) + len(tail) + 1 != len(dims_old):
        return None
    if not all(_dim_eq(a, b) for a, b in zip(head, dims_old)):
        return None
    if not all(_dim_eq(a, b) for a, b in zip(tail, dims_old[len(dims_old) - len(tail):])):
        return None
    return [*head, dims_old[j], *tail]


def _builder_fold_dim_expr(
    ctx: FunctionContext | MethodContext, expr: Expression, index: int
) -> int | Type | None:
    """_fold_dim_expr without per-scope side effects (issue #186).

    Form ids are shared on purpose (an inferred `N+1` must be the same
    variable as an annotated one), but the constituent objects (`N` in
    `N+1`) are per-function: overwriting them with the builder site's
    objects makes a later `x[1:]` in another function return the wrong
    `N` (`N@edges` vs `N@trimmed`). Snapshot and restore those two
    registries around the fold.
    """
    seen_snapshot = dict(_seen_vars)
    const_snapshot = {k: dict(v) for k, v in _expr_constituents.items()}
    try:
        return _fold_dim_expr(ctx, expr, index)
    finally:
        _seen_vars.clear()
        _seen_vars.update(seen_snapshot)
        _expr_constituents.clear()
        _expr_constituents.update(const_snapshot)


def _builder_dim_add_const(
    ctx: FunctionContext | MethodContext, dim: int | Type, const: int
) -> int | Type:
    """dim + const, side-effect free like _builder_fold_dim_expr (issue #298)."""
    seen_snapshot = dict(_seen_vars)
    const_snapshot = {k: dict(v) for k, v in _expr_constituents.items()}
    try:
        return _dim_add_const(ctx, "arange", 0, dim, const)
    finally:
        _seen_vars.clear()
        _seen_vars.update(seen_snapshot)
        _expr_constituents.clear()
        _expr_constituents.update(const_snapshot)


def _enum_member_count(info) -> int | None:
    """Member count of an int enum, deduped by value (aliases share one).

    Anything non-conforming bails: only all-int-literal members give a
    provable count, which is exactly the runtime len() of the class.
    """
    names = getattr(info, "enum_members", None)
    if not isinstance(names, list):
        return None
    values: set[int] = set()
    for name in names:
        node = info.names[name].node if name in info.names else None
        if not isinstance(node, Var):
            return None
        value = _int_value(node.type) if node.type is not None else None
        if value is None:
            return None
        values.add(value)
    return len(values)


def _is_extreme_call(expr: Expression | None) -> TypeIs[CallExpr]:
    """Whether `expr` is a call of the builtin `max` or `min` on two or more plain arguments."""
    return _extreme_call(expr) is not None


def _extremes_fold(ctx: FunctionContext | MethodContext, expr: Expression | None) -> bool:
    """Whether a shape has a `max` or `min` call in it, alone or as an item, and each is one size.

    mypy types `max(len(x), 3)` as `N | Literal[3]`, two sizes where the
    call is one, and tries an overload with each. So the call is read.
    """
    calls = [part for part in (expr.items if isinstance(expr, TupleExpr) else [expr]) if _is_extreme_call(part)]
    return bool(calls) and all(
        isinstance(_builder_fold_dim_expr(ctx, call, i), (int, TypeVarType)) for i, call in enumerate(calls)
    )


def _extreme_call(expr: Expression | None) -> str | None:
    """"max" or "min" for a call of the builtin on two or more plain arguments, else None."""
    if not (
        isinstance(expr, CallExpr)
        and isinstance(expr.callee, NameExpr)
        and expr.callee.fullname in ("builtins.max", "builtins.min")
        and len(expr.args) >= 2
        and all(kind == ARG_POS for kind in expr.arg_kinds)
    ):
        return None
    return expr.callee.name


def _extreme_dim(ctx: FunctionContext | MethodContext, kind: str, dims: list[int | Type | None]) -> int | Type | None:
    """The larger (`kind` "max") or smaller of sizes, as one size (issue 582); None when one is no size.

    `max(m, n)` of sizes `M` and `N` is `max(M, N)`, a size of its own
    that the arguments' names make: a slice `[:m]` of it is `(M,)`, as
    of any axis, and a call puts its arguments' sizes in.
    """
    from numty_plugin import _materialize_dim, _resolve_dim
    forms: list[PolyForm] = []
    for dim in dims:
        form = None if dim is None else _resolve_dim(dim)
        if form is None or _form_has_unknown(form):
            return None
        forms.append(form)
    found = _extreme(kind, forms)
    return None if found is None else _materialize_dim(ctx, kind, 0, found)


def _fold_dim_expr(
    ctx: FunctionContext | MethodContext, expr: Expression, index: int, depth: int = 0
) -> int | Type | None:
    """A size written as arithmetic over known sizes, else None.

    `a.shape[0] * a.shape[1]`, `n + 1`, `2 * a.shape[0]`, `n // 2`:
    mypy types all of these `int`, which loses the size. The operands
    are read from their own types (a literal, or a shape variable) and
    combined with the dim algebra (a sum times a sum multiplies out).
    """
    from numty_plugin import _resolve_dim, _materialize_dim, _fresh_unknown
    value = _fold_int(expr)
    if value is not None:
        return value
    if depth > 4:
        return None
    if isinstance(expr, OpExpr) and expr.op in ("+", "-", "*", "//"):
        left = _fold_dim_expr(ctx, expr.left, index, depth + 1)
        right = _fold_dim_expr(ctx, expr.right, index, depth + 1)
        if left is None or right is None:
            return None
        op = "shape-arith"
        if expr.op == "+":
            return _dim_add2(ctx, op, index, left, right)
        if expr.op == "-":
            if isinstance(right, int):
                return _dim_add_const(ctx, op, index, left, -right)
            return _dim_add2(ctx, op, index, left, _dim_mul_const(ctx, op, index, right, -1))
        if expr.op == "*":
            if isinstance(right, int):
                return _dim_mul_const(ctx, op, index, left, right)
            if isinstance(left, int):
                return _dim_mul_const(ctx, op, index, right, left)
            fa, fb = _resolve_dim(left), _resolve_dim(right)
            if fa is not None and fb is not None:
                return _materialize_dim(ctx, op, index, _sf.mul(fa, fb))
            return _fresh_unknown(ctx, op, index)
        if not isinstance(right, int) or right <= 0:
            return None
        if isinstance(left, int):
            return left // right
        return _dim_div(ctx, op, index, left, right, 0)
    kind = _extreme_call(expr)
    if kind is not None:
        assert isinstance(expr, CallExpr)
        return _extreme_dim(ctx, kind, [_fold_dim_expr(ctx, a, index, depth + 1) for a in expr.args])
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    tp = lookup(expr) if lookup is not None else None
    if tp is None:
        return None
    dim = _dim_value(tp)
    if isinstance(dim, (int, TypeVarType)):
        return dim
    proper = get_proper_type(tp)
    if isinstance(expr, NameExpr) and isinstance(proper, Instance) and proper.type.fullname == INT_FULLNAME:
        # `m = x.shape[0] + 1; np.zeros(m)` (issue 359): a local bound
        # once spells the size its value spells. Nothing is minted for
        # a name whose value is no size (`np.zeros(n)` stays `int`). A
        # product stays `int` too: such a local is often given a name of
        # its own in the return (`kp = k * p` declared `F64["kp kp"]`),
        # which a size spelled with the signature's names cannot take.
        rvalue = _single_rvalue_of(ctx, expr)
        if rvalue is not None:
            folded = _fold_dim_expr(ctx, rvalue, index, depth + 1)
            form = None if folded is None or isinstance(folded, int) else _resolve_dim(folded)
            if form is None or _linear_coeffs(form) is not None:
                return folded
    return None


def _int_expr_dim(ctx: MethodContext | FunctionContext, expr: Expression | None, depth: int = 0) -> int | Type | None:
    """An `int` expression as a size: a literal, a named size, or a formula over `int` variables.

    `len(x)` and `x.shape[i]` read the size of `x`. A variable bound
    once by `n = <expr>` reads that expression; any other variable
    bound once (a parameter, a loop variable) is the unknown `?name`.
    `+`, `-` and a literal factor combine them. Anything else is None.
    """
    from numty_plugin import _materialize_dim, _resolve_dim
    from ._unknowns import _fresh_int_symbol

    if expr is None or depth > 4:
        return None
    value = _fold_int(expr)
    if value is not None:
        return value

    def combine(left: int | Type | None, right: int | Type | None, sign: int) -> int | Type | None:
        if left is None or right is None:
            return None
        fl, fr = _resolve_dim(left), _resolve_dim(right)
        if fl is None or fr is None:
            return None
        return _materialize_dim(ctx, "slice", 0, _sf.add(fl, _sf.scale(fr, sign)))

    if isinstance(expr, OpExpr) and expr.op in ("+", "-"):
        left = _int_expr_dim(ctx, expr.left, depth + 1)
        return combine(left, _int_expr_dim(ctx, expr.right, depth + 1), 1 if expr.op == "+" else -1)
    if isinstance(expr, OpExpr) and expr.op == "*":
        for factor, other in ((expr.left, expr.right), (expr.right, expr.left)):
            k = _fold_int(factor)
            if k is not None:
                return combine(0, _int_expr_dim(ctx, other, depth + 1), k)
        return None
    kind = _extreme_call(expr)
    if kind is not None:
        assert isinstance(expr, CallExpr)
        return _extreme_dim(ctx, kind, [_int_expr_dim(ctx, a, depth + 1) for a in expr.args])
    if isinstance(expr, CallExpr):
        callee = expr.callee
        if isinstance(callee, NameExpr) and callee.fullname == "builtins.len" and len(expr.args) == 1:
            parts = _ndarray_parts(expression_type(ctx.api, expr.args[0]))
            if parts is not None and parts[0] and isinstance(parts[0][0], (int, TypeVarType)):
                return parts[0][0]
        return None
    tp = get_proper_type(expression_type(ctx.api, expr))
    if isinstance(tp, TypeVarType):
        return tp  # `x.shape[i]`: a named size or a formula
    if not isinstance(expr, NameExpr) or not isinstance(tp, Instance) or tp.type.fullname != INT_FULLNAME:
        return None
    if tp.last_known_value is not None and isinstance(tp.last_known_value.value, int):
        return tp.last_known_value.value
    key = _mask_var_key(ctx, expr)
    if key is None:
        return None
    rvalue = _single_rvalue_of(ctx, expr)
    if rvalue is not None:
        inner = _int_expr_dim(ctx, rvalue, depth + 1)
        if inner is not None:
            return inner
    return _fresh_int_symbol(ctx, expr.name, key)


def _has_unknown_shape(tp: Type) -> bool:
    """An ndarray whose shape is tuple[Any, ...] or Any (NDArray, bare ndarray)."""
    proper = get_proper_type(tp)
    if not (
        isinstance(proper, Instance)
        and _is_array_class(proper.type.fullname)
        and len(proper.args) == 2
    ):
        return False
    shape = get_proper_type(proper.args[0])
    if isinstance(shape, AnyType):
        return True
    return (
        isinstance(shape, Instance)
        and shape.type.fullname == "builtins.tuple"
        and isinstance(get_proper_type(shape.args[0]), AnyType)
    )


def _free_unpack(tp: Type) -> bool:
    """Whether a tuple type holds a `*Ts` still bounded at `tuple[object, ...]` (issue 411).

    A TypeVarTuple is bounded at `tuple[object, ...]`. numty's array
    annotations bound the `*Ts` they hold at `tuple[int, ...]`; a bare
    `shape: tuple[*Ts]` keeps the declared bound.
    """
    proper = get_proper_type(tp)
    if not isinstance(proper, TupleType):
        return False
    for item in proper.items:
        if isinstance(item, UnpackType):
            tvt = get_proper_type(item.type)
            if isinstance(tvt, TypeVarTupleType) and not _is_int_tuple(tvt.upper_bound):
                return True
    return False


def _is_int_tuple(tp: Type) -> bool:
    """Whether a type is `tuple[int, ...]`."""
    proper = get_proper_type(tp)
    if not (isinstance(proper, Instance) and proper.type.fullname == TUPLE_FULLNAME and len(proper.args) == 1):
        return False
    item = get_proper_type(proper.args[0])
    return isinstance(item, Instance) and item.type.fullname == INT_FULLNAME


def _stepped_slice_in(expr: Expression | None) -> bool:
    """Whether a shape expression slices with a step, or is not there.

    mypy types `x.shape[::-1]` of `(*Ts, 3)` as `(3, *Ts)`, which keeps
    the order inside `*Ts`; numpy reverses it too.
    """
    if expr is None:
        return True
    if isinstance(expr, OpExpr):
        return _stepped_slice_in(expr.left) or _stepped_slice_in(expr.right)
    if isinstance(expr, TupleExpr):
        return any(_stepped_slice_in(item.expr if isinstance(item, StarExpr) else item) for item in expr.items)
    if isinstance(expr, IndexExpr):
        return (isinstance(expr.index, SliceExpr) and expr.index.stride is not None) or _stepped_slice_in(expr.base)
    return False


def _tuple_unpack_dims(tp: Type, expr: Expression | None) -> list[int | Type] | None:
    """The sizes of a shape tuple holding one `*Ts` (`shape + (k,)`), else None (issue 411)."""
    proper = get_proper_type(tp)
    if not isinstance(proper, TupleType) or _stepped_slice_in(expr):
        return None
    dims: list[int | Type] = []
    for item in proper.items:
        if isinstance(item, UnpackType) and isinstance(get_proper_type(item.type), TypeVarTupleType):
            dims.append(item)
            continue
        dim = _dim_value(item)
        if dim is None or (isinstance(dim, int) and dim < 0):
            return None
        dims.append(dim)
    return dims if sum(isinstance(d, UnpackType) for d in dims) == 1 else None


def _reshape_to_unpack(
    ctx: FunctionContext | MethodContext, old: Type, pairs: list[tuple[Type, Expression | None]]
) -> Type | None:
    """`x.reshape(shape + (k,))` with `shape: tuple[*Ts]`: the target, `(*Ts, K)` (issue 411), else None.

    numpy reads the target as the shape of the result, so it holds
    whenever the call runs; the total size is not checked.
    """
    if len(pairs) != 1:
        return None
    target = _tuple_unpack_dims(*pairs[0])
    proper = get_proper_type(old)
    if target is None or not (
        isinstance(proper, Instance) and _is_array_class(proper.type.fullname) and len(proper.args) == 2
    ):
        return None
    return _ndarray_type(ctx, target, proper.args[1])


def _unpack_shape(tp: Type) -> tuple[tuple[list[int | Type], UnpackType, list[int | Type]], Type] | None:
    """A (*prefix, *Ts, *suffix) ndarray shape with its dtype, else None."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance):
        return None
    if not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return None
    split = _shape_dims_unpack(proper.args[0])
    if split is None:
        return None
    return split, proper.args[1]
