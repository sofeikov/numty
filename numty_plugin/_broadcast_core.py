"""Core broadcast solvers: merge dim lists under numpy broadcasting.

Used by the matmul hooks and by the operator/ufunc hooks in _broadcast.
Split from _broadcast so that _matmul can import it at top level.
"""
from __future__ import annotations

from mypy.plugin import FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, Type, TypeOfAny, TypeVarType, UninhabitedType, get_proper_type,
)
from mypy.subtypes import is_same_type

from collections.abc import Sequence

from ._library import is_array_class as _is_array_class
from ._errors import NUMTY_BROADCAST, NUMTY_NAMES, _swallowed
from ._rules import Doubt, Known, Refused, Run, Unknown, _run, _sr
from ._types import (
    _clash_dim, _dim_str, _kept_name, _named_sizes_differ, _names_enabled, _report_mask_names, _report_names,
    _rule_dim, _rule_size,
)
from shaperules import AnyDim, dims as _sd, forms as _sf
from shaperules.forms import PolyForm


def _never_equal_pair(sizes: tuple[object, ...]) -> bool:
    """Whether a broadcast refusal's pair of sizes can never be equal, by its terms alone (N vs N-1).

    `N*N` is never `N+1` either, which takes a proof over the whole
    numbers. That pair stays a `[numty-names]` report (issue 595): at
    N = 1 the sizes are 1 and 2, and the broadcast runs.
    """
    if len(sizes) != 2:
        return False
    a, b = sizes
    if not isinstance(a, (int, str, PolyForm, AnyDim)) or not isinstance(b, (int, str, PolyForm, AnyDim)):
        return False
    a, b = _sd.dim(a), _sd.dim(b)
    if isinstance(a, PolyForm) and isinstance(b, PolyForm):
        return _sf.provably_ne(a, b)
    return _sd.unequal(a, b)


from ._forms import _UNKNOWN_PREFIX, _at_any_time, _forms_provably_ne, _is_rewritten_fullname, _one_mask
from ._guards import _asked, _one_there, _site_facts
from ._unknowns import _unknown_names
from ._joint import _broadcast_conflict
from ._bindings import _same_operand
from ._repairs import _message_count, _operand_exprs, _repair_note
from ._dtypes import _NO_LOOP, _promote_strong, _promote_weak, _result_type, _ufunc_dtype
from ._types import (
    DTYPE_FULLNAME, NDARRAY_FULLNAME, _dim_eq, _distribute_solve, _has_unpack,
    _named_size, _ndarray_parts, _ndarray_type, _parts_or_unpack, _same_own_size, _split_flat,
)
from ._reshape import (
    _any_rank_type, _construct_datetime_dtype, _construct_dtype, _datetime_kind, _dims_str, _dtype_fullname,
    _known_rank_parts, _promote_dtypes,
)
from ._builders import _default_dtype, _given_other_axes, _loose_dtype_name, _scalar_spec
from ._reshape import _is_numpy_scalar
from ._linalg import _scalar_family


_KIND_RANK = {"b": 0, "i": 1, "u": 1, "f": 2, "c": 3}
_WEAK_KIND = {
    "builtins.bool": "b",
    "builtins.int": "i",
    "builtins.float": "f",
    "builtins.complex": "c",
}


def _array_dtype(tp: Type) -> Type | None:
    """The dtype of an ndarray type (whatever its shape), or a dtype[...] itself."""
    proper = get_proper_type(tp)
    if isinstance(proper, TypeVarType):
        # A dtype that is a TypeVar as a whole: ndarray[S, DT].
        bound = get_proper_type(proper.upper_bound)
        if isinstance(bound, Instance) and bound.type.fullname == DTYPE_FULLNAME:
            return tp
        return None
    if not isinstance(proper, Instance):
        return None
    if _is_array_class(proper.type.fullname) and len(proper.args) == 2:
        return proper.args[1]
    if proper.type.fullname == DTYPE_FULLNAME:
        return tp
    return None


def _bound_dtype(dtype: Type) -> Type:
    """dtype[T] with a TypeVar T replaced by its upper bound, else dtype.

    `dtype[ST]` with `ST` bound to np.floating has the floating kind, so
    the kind rules apply to it and the result can stay `dtype[ST]`.
    """
    proper = get_proper_type(dtype)
    if isinstance(proper, Instance) and len(proper.args) == 1:
        element = get_proper_type(proper.args[0])
        if isinstance(element, TypeVarType):
            return proper.copy_modified(args=[element.upper_bound])
    return dtype


def _is_object_dtype(dtype: Type) -> bool:
    proper = get_proper_type(dtype)
    if not isinstance(proper, Instance) or not proper.args:
        return False
    element = get_proper_type(proper.args[0])
    return isinstance(element, Instance) and element.type.fullname == "numpy.object_"


def _is_bare_integer(dtype: Type) -> bool:
    """dtype[np.integer]: the signedness and the width are unknown."""
    proper = get_proper_type(dtype)
    if not (isinstance(proper, Instance) and proper.args):
        return False
    inner = get_proper_type(proper.args[0])
    return isinstance(inner, Instance) and inner.type.fullname == "numpy.integer"


def _is_abstract_floating(dtype: Type) -> bool:
    """dtype[floating[Any]]: a float dtype with no known width."""
    proper = get_proper_type(dtype)
    if not isinstance(proper, Instance) or not proper.args:
        return False
    element = get_proper_type(proper.args[0])
    return (
        isinstance(element, Instance)
        and element.type.fullname == "numpy.floating"
        and _loose_dtype_name(dtype) is None
    )


def _abstract_floating(ctx: FunctionContext | MethodContext) -> Type | None:
    """dtype[floating[Any]], else None when it cannot be built."""
    try:
        element = ctx.api.named_generic_type("numpy.floating", [AnyType(TypeOfAny.explicit)])
        return ctx.api.named_generic_type(DTYPE_FULLNAME, [element])
    except Exception:
        _swallowed(ctx, "_abstract_floating")
        return None


def _broadcast_clash(a: list[int | Type], b: list[int | Type], k: int) -> str:
    """The message for two shapes that never broadcast at trailing axis k."""
    x, y = a[-k - 1], b[-k - 1]
    return (
        f"broadcast shapes disagree at trailing axis {k}: "
        f"{_dim_str(x)} vs {_dim_str(y)}{_given_other_axes(x, y)} (shapes {_dims_str(a)} vs {_dims_str(b)})"
    )


def _clashing_pair(column: Sequence[int | Type]) -> tuple[int | Type, int | Type]:
    """Two different sizes of a broadcast axis, for a refusal that names none.

    The rule refuses `(N, N+2)` with `(2, 2)` on both axes together: each
    axis alone fits some `N`, so its refusal has the axis and no sizes.
    """
    sizes = [d for d in column if not (isinstance(d, int) and d == 1)]
    first = sizes[0]
    return first, next((d for d in sizes[1:] if not _dim_eq(first, d)), first)


def _settle_broadcast(
    ctx: FunctionContext | MethodContext | None,
    partial: Sequence[object],
    a: list[int | Type],
    b: list[int | Type],
    held: dict[object, int | Type],
) -> tuple[list[int | Type] | None, str | None]:
    """A broadcast the rule left in doubt, settled by the plugin's policy.

    `partial` is shaperules' answer for the broadcast of `a` and `b`:
    the proven size at each axis, and a `Doubt` at each axis it could
    not decide. Read from the last axis, as the shapes align, so the
    first clash met is the one reported.

    Returns:
        (dims, None); (None, message) for sizes that never fit; (None,
        None) to bail when there is no context to mint an unknown in.
    """
    out: list[int | Type] = [0] * len(partial)
    for k, part in enumerate(reversed(partial)):
        if not isinstance(part, Doubt):
            out[-k - 1] = _rule_dim(part, held)
            continue
        if isinstance(part.likely, Refused) and _never_equal_pair(part.likely.refusal.sizes):
            # Never equal (N vs N-1 from np.diff, issue #32): they fit
            # only when one of them is 1, and that is an error to show,
            # unless a test has fixed one of them at 1 (issue 404).
            one = _side_at_one(ctx, a[-k - 1], b[-k - 1])
            if one is None:
                return None, _broadcast_clash(a, b, k)
            out[-k - 1] = one
            continue
        if ctx is None:
            return None, None
        out[-k - 1] = _doubtful_axis(ctx, a[-k - 1], b[-k - 1], k, a, b)
    return out, None


def _doubtful_axis(
    ctx: FunctionContext | MethodContext,
    x: int | Type,
    y: int | Type,
    k: int,
    a: list[int | Type],
    b: list[int | Type],
    listing: str | None = None,
) -> int | Type:
    """The size of a broadcast axis the rule could not decide: the plugin's policy.

    Two different names are the `[numty-names]` report. A name against
    a size nothing is known of is the name (issue 333). Anything else,
    a literal against a name among them (issue #138), is a fresh unknown.
    Where a test has fixed one side at 1 (`if C.shape[1] == 1:`, issue
    404), the axis is the other side.
    """
    from numty_plugin import _fresh_unknown
    one = _side_at_one(ctx, x, y)
    if one is not None:
        return one
    if _one_value(ctx, x, y):
        return x
    shown = listing if listing is not None else f"{_dims_str(a)} vs {_dims_str(b)}"
    where = f"broadcast at trailing axis {k} (shapes {shown})"
    _report_names(ctx, x, y, where)
    _report_mask_names(ctx, x, y, where)
    kept = _kept_name(x, y)
    if kept is not None:
        return kept
    count = _count_of_one_mask(x, y)
    if count is not None:
        return count
    clash = _named_sizes_differ(x, y) or _clash_dim(x) or _clash_dim(y)
    return _fresh_unknown(ctx, "clash" if clash else "bcast", k)


def _count_of_one_mask(x: int | Type, y: int | Type) -> TypeVarType | None:
    """The count for two counts of one mask that a write may stand between, else None.

    It proves nothing in the plugin. mypy has one type for all the counts
    of a mask, so `r = r - y[keep]` is taken where `r = x[keep]` is.
    """
    if not (isinstance(x, TypeVarType) and isinstance(y, TypeVarType)):
        return None
    if not (x.fullname.startswith(_UNKNOWN_PREFIX) and ".maskcount_" in x.fullname):
        return None
    if _one_mask(x.fullname) != _one_mask(y.fullname):
        return None
    if x.fullname == y.fullname and not _is_rewritten_fullname(x.fullname):
        return None
    name = _at_any_time(x.fullname)
    _unknown_names.setdefault(name, x.name)
    return x.copy_modified(fullname=name)


def _one_value(ctx: FunctionContext | MethodContext, x: int | Type, y: int | Type) -> bool:
    """Whether a broadcast pair is one size because both operands are one value (issue 581).

    An unknown never proves equal to itself (issue #63: one site can
    stand for several sizes), but `x + x` reads one array twice: the
    same unknown, or the same formula over one (`(N-?m,)`), is one size
    there.
    """
    # A size (a name, an unknown or a formula): an `Any` or `int` axis is
    # no size, and stays a fresh unknown as before.
    if not (isinstance(x, TypeVarType) and isinstance(y, TypeVarType) and x.fullname == y.fullname):
        return False
    exprs = _operand_exprs(ctx)
    return exprs is not None and _same_operand(exprs[0], exprs[1])


def _side_at_one(ctx: FunctionContext | MethodContext | None, x: int | Type, y: int | Type) -> int | Type | None:
    """The other side of a broadcast pair where a test fixes one side at 1 (issue 404), else None."""
    if ctx is None:
        return None
    facts = _site_facts()
    if _one_there(x, facts):
        return y
    if _one_there(y, facts):
        return x
    return None


def _run_place(shape: Sequence[int | Type], run: Run) -> int | None:
    """The number of sizes after `run` in a shape, None when the shape does not hold it."""
    split = _split_flat(list(shape))
    if split is None or _run(split[1]) != run:
        return None
    return len(split[2])


def _doubt_side(size: object, k: int, shapes: Sequence[Sequence[int | Type]], held: dict[object, int | Type]) -> str:
    """A size of a doubt at trailing axis k, as a message names it: an axis of a run by its place in the run."""
    if not isinstance(size, Run):
        return _dim_str(_rule_dim(size, held))
    for shape in shapes:
        after = _run_place(shape, size)
        if after is not None and after <= k:
            place = "the last axis" if k == after else f"axis {after - k - 1}"
            return f"{place} of {_dim_str(held[size])}"
    return f"an axis of {_dim_str(held[size])}"


def _report_run_doubts(
    ctx: FunctionContext | MethodContext,
    doubts: Sequence[Doubt],
    shapes: Sequence[Sequence[int | Type]],
    held: dict[object, int | Type],
    listing: str,
) -> None:
    """The `[numty-names]` report for a broadcast over `*Ts` whose result has no known rank (issue 411).

    A function generic in `*Ts` has to work for every batch shape, as
    one generic in N and K has to work when they differ. So `*Ts` met
    at other axes (`(*Ts,)` against `(*Ts, K)`), `*Ts` against another
    TypeVarTuple, and an axis of `*Ts` against a named size are
    reported, as two different names are. An axis of `*Ts` against a
    literal or an unknown is not, as a name against one is not (issue
    #138), unless `*Ts` also meets itself. A doubt between two sizes is
    the pair's own report. Nothing is reported with the code disabled.
    """
    if not _names_enabled(ctx):
        return
    for doubt in doubts:
        if doubt.axis is None or len(doubt.sizes) < 2:
            continue
        k = -doubt.axis - 1
        x, y = doubt.sizes[0], doubt.sizes[1]
        where = f"broadcast at trailing axis {k} (shapes {listing})"
        runs = [size for size in (x, y) if isinstance(size, Run)]
        if not runs:
            dx, dy = _rule_dim(x, held), _rule_dim(y, held)
            _report_names(ctx, dx, dy, where)
            _report_mask_names(ctx, dx, dy, where)
            continue
        if any(run.name is None for run in runs):
            # An unpacked `tuple[int, ...]`: nothing is known of it.
            continue
        run = runs[0]
        places = {place for shape in shapes if (place := _run_place(shape, run)) is not None}
        other = None if len(runs) == 2 else _rule_dim(x if y is run else y, held)
        if (len(runs) == 2 and x == y) or (len(places) > 1 and not (other is not None and _named_size(other))):
            off = max(places) - min(places)
            message = f"{_dim_str(held[run])} meets itself {off} {'axis' if off == 1 else 'axes'} off"
        elif len(runs) == 2 or (other is not None and _named_size(other)):
            message = f"{_doubt_side(x, k, shapes, held)} and {_doubt_side(y, k, shapes, held)} are different names"
        else:
            continue
        ctx.api.fail(f"{where}: {message}", ctx.context, code=NUMTY_NAMES)


def _broadcast_columns(
    ctx: FunctionContext | MethodContext, shapes: list[list[int | Type]], op: str
) -> list[int | Type] | None:
    """Broadcast three or more shapes, each axis read across all of them.

    The rule is shaperules' `broadcast`. A pairwise merge forgets what
    an earlier pair met: `2` with `N+1` is an unknown, and that unknown
    with another `N+1` is the name, so `np.where(c, x, y)` of `(M, 2)`,
    `(N+1,)` and `(N+1,)` came out `(M, N+1)` where numpy gives
    `(M, 2)`. And two literals that never fit could hide behind a name
    met first (issue #183). The rule sees the whole column.

    For a column it could not decide, the plugin's policy for a pair
    (`_doubtful_axis`) is applied along the column, and a column with a
    literal other than 1 in it gets no name: it is an unknown, as a
    literal against a name is for two operands (issue #138).
    """
    from numty_plugin import _fresh_unknown
    held: dict[object, int | Type] = {}
    answer = _asked(_sr.broadcast, *(tuple(_rule_size(d, held) for d in shape) for shape in shapes))
    listing = ", ".join(_dims_str(shape) for shape in shapes)

    def clash(k: int, sizes: tuple[object, ...]) -> None:
        if len(sizes) == 2:
            x, y = (_rule_dim(size, held) for size in sizes)
        else:
            x, y = _clashing_pair([shape[-k - 1] for shape in shapes if len(shape) > k])
        ctx.api.fail(
            f"{op} shapes disagree: broadcast shapes disagree at trailing axis {k}: "
            f"{_dim_str(x)} vs {_dim_str(y)}{_given_other_axes(x, y)} (shapes {listing})",
            ctx.context,
            code=NUMTY_BROADCAST,
        )

    if isinstance(answer, Known):
        return [_rule_dim(size, held) for size in answer.value]
    if isinstance(answer, Refused):
        axis = answer.refusal.axis
        if axis is None and not answer.refusal.sizes:
            asked = [tuple(_rule_size(d, held) for d in shape) for shape in shapes]
            ctx.api.fail(
                f"{op} shapes disagree: broadcast shapes disagree: "
                f"{_broadcast_conflict(_sr.broadcast, shapes, asked)} (shapes {listing})",
                ctx.context,
                code=NUMTY_BROADCAST,
            )
            return None
        if axis is None:
            x, y = (_rule_dim(size, held) for size in answer.refusal.sizes)
            ctx.api.fail(
                f"{op} shapes disagree: broadcast shapes disagree before the batch axes: "
                f"{_dim_str(x)} vs {_dim_str(y)} (shapes {listing})",
                ctx.context,
                code=NUMTY_BROADCAST,
            )
            return None
        clash(-axis - 1, answer.refusal.sizes)
        return None
    if answer.partial is None:
        # A `*Ts` met at other axes: the rank of the result is not known.
        _report_run_doubts(ctx, answer.doubts, shapes, held, listing)
        return None
    out: list[int | Type] = [0] * len(answer.partial)
    for k, part in enumerate(reversed(answer.partial)):
        if not isinstance(part, Doubt):
            out[-k - 1] = _rule_dim(part, held)
            continue
        column = [shape[-k - 1] for shape in shapes if len(shape) > k]
        column = [d for d in column if not (isinstance(d, int) and d == 1)]
        if isinstance(part.likely, Refused) and _never_equal_pair(part.likely.refusal.sizes):
            # Sizes a test fixed at 1 (issue 404) leave the others.
            facts = _site_facts()
            rest = [d for d in column if not _one_there(d, facts)]
            if len(rest) == len(column) or any(not _dim_eq(rest[0], d) for d in rest[1:]):
                clash(k, part.likely.refusal.sizes)
                return None
            out[-k - 1] = rest[0] if rest else column[0]
            continue
        settled = column[0]
        for other in column[1:]:
            if _dim_eq(settled, other) or _same_own_size(settled, other):
                continue
            settled = _doubtful_axis(ctx, settled, other, k, [], [], listing)
        if any(isinstance(d, int) for d in column) and _named_size(settled):
            settled = _fresh_unknown(ctx, "bcast", k)
        out[-k - 1] = settled
    return out


def _fallback_dtype(
    ctx: FunctionContext | MethodContext,
    operands: list[Type],
    *,
    true_div: bool = False,
) -> Type:
    """Result dtype when an operand dtype is abstract (issue #248).

    `operands` are the operand types: arrays (or their dtype[...]),
    numpy scalars and Python scalars. The answer follows numpy promotion on the dtype kinds
    (bool < integer < floating < complex) and is dtype[Any] when the
    kinds do not decide it. It never returns an operand dtype that numpy
    does not give: `intp / 2` is float64, `integer + float64` is float64,
    `bool * floating` is floating.

    The answer depends on the operand types only, so it is the same in
    every overload trial (issues #217, #229).
    """
    from ._linalg import _dtype_base, _kind_of

    try:
        any_dtype: Type = ctx.api.named_generic_type(DTYPE_FULLNAME, [AnyType(TypeOfAny.explicit)])
    except Exception:
        _swallowed(ctx, "_fallback_dtype")
        return ctx.default_return_type

    # (kind, name or None, dtype type or None) per array / numpy scalar.
    strong: list[tuple[str, str | None, Type | None]] = []
    weak: list[tuple[str, str]] = []
    # Array dtypes with no numeric kind: a TypeVar, object_, str_,
    # datetime64, timedelta64, np.number, a union.
    other: list[Type] = []
    for tp in operands:
        dtype = _array_dtype(tp) or _datetime_scalar_dtype(ctx, tp)
        if dtype is not None:
            base = _dtype_base(_bound_dtype(dtype))
            if base is None or base not in _KIND_RANK:
                other.append(dtype)
            else:
                strong.append((base, _loose_dtype_name(dtype), dtype))
            continue
        key = _scalar_spec(tp)
        if key is None:
            # A numpy scalar with no width (`floating[Any]`, issue
            # 277): its family is its kind, and it has no name.
            family = _scalar_family(tp)
            if family is None or family not in _KIND_RANK:
                return any_dtype
            strong.append((family, None, None))
            continue
        if key[0] == "weak":
            weak_kind = _WEAK_KIND.get(key[1])
            if weak_kind is None:
                return any_dtype
            weak.append((weak_kind, key[1]))
        else:
            strong_kind = _kind_of(key[1])
            if strong_kind is None:
                return any_dtype
            strong.append((strong_kind, key[1], None))
    for kind, _, _ in strong:
        if kind not in _KIND_RANK:
            return any_dtype
    if other:
        # An object array gives an object array with every other operand.
        for dtype in other:
            if _is_object_dtype(dtype):
                return dtype
        if not all(is_same_type(other[0], dtype) for dtype in other[1:]):
            return any_dtype
        if _datetime_kind(other[0]) is not None:
            # timedelta64 with numbers stays timedelta64 (td * 2, td / 2.0,
            # td * f64), and datetime64 + int stays datetime64. Two
            # timedelta64 operands divide to float64.
            if true_div and len(other) > 1:
                # Two timedelta64 operands divide to float64 (issue #267).
                if not strong and not weak and all(_datetime_kind(d) == "m" for d in other):
                    built = _construct_dtype(ctx, "numpy.float64")
                    return built if built is not None else any_dtype
                return any_dtype
            if all(_KIND_RANK[kind] <= 2 for kind, _, _ in strong):
                return other[0]
            return any_dtype
        # A TypeVar dtype, str_, np.number: only with itself and Python
        # scalars, and not for a true division (an integer dtype would
        # become float64). This keeps `def f(x: ndarray[S, DT]) ->
        # ndarray[S, DT]: return x * k` valid.
        return other[0] if not strong and not true_div else any_dtype
    if not strong:
        return any_dtype

    def _named(name: str) -> Type:
        # Reuse an operand dtype (exact name first, then np.intp for
        # int64) so the result keeps the operand's own spelling.
        for exact in (True, False):
            for _, _, dtype in strong:
                if dtype is None:
                    continue
                got = _dtype_fullname(dtype) if exact else _loose_dtype_name(dtype)
                if got == name:
                    return dtype
        built = _construct_dtype(ctx, name)
        return built if built is not None else any_dtype

    strong_top = max(_KIND_RANK[kind] for kind, _, _ in strong)
    weak_top = max((_KIND_RANK[kind] for kind, _ in weak), default=-1)
    # True division of bool/integer operands is float64 for every width.
    if true_div and max(strong_top, weak_top) <= 1:
        return _named("numpy.float64")

    if all(name is not None for _, name, _ in strong):
        # Every array dtype is known: numpy.result_type of them all at
        # once, the Python scalars with them (NEP 50).
        found = _result_type(
            [("strong", name) for _, name, _ in strong if name is not None] + [("weak", name) for _, name in weak]
        )
        return any_dtype if found is None else _named(found)

    # At least one abstract dtype (np.integer, np.floating): decide on kinds.
    if weak_top > strong_top:
        # A Python float with bool/integer arrays is float64.
        if weak_top == 2:
            return _named("numpy.float64")
        return any_dtype
    tops = [(name, dtype) for kind, name, dtype in strong if _KIND_RANK[kind] == strong_top]
    lower_integer = any(_KIND_RANK[kind] == 1 for kind, _, _ in strong) and strong_top > 1
    lower_floating = any(_KIND_RANK[kind] == 2 for kind, _, _ in strong) and strong_top > 2
    top_dtypes = [dtype for _, dtype in tops if dtype is not None]
    same = (
        len(top_dtypes) == len(tops)
        and all(is_same_type(top_dtypes[0], dtype) for dtype in top_dtypes[1:])
    )
    if strong_top == 2:
        # An integer operand can widen a float16/float32 result, but
        # never a float64 one.
        if all(name == "numpy.float64" for name, _ in tops):
            return _named("numpy.float64")
        if same and not lower_integer:
            return top_dtypes[0]
        for _, dtype in tops:
            if dtype is not None and _is_abstract_floating(dtype):
                return dtype
        floating = _abstract_floating(ctx)
        return floating if floating is not None else any_dtype
    if strong_top == 3:
        # A float of unknown width or a longdouble can widen complex128.
        narrow_floats = all(
            name in ("numpy.float16", "numpy.float32", "numpy.float64")
            for kind, name, _ in strong
            if _KIND_RANK[kind] == 2
        )
        if narrow_floats and all(name == "numpy.complex128" for name, _ in tops):
            return _named("numpy.complex128")
        if same and not lower_integer and not lower_floating:
            return top_dtypes[0]
        return any_dtype
    # Integer (signedness may be unknown) or bool on top: only identical
    # dtypes have a known result. Two `np.integer` operands are not
    # identical dtypes (issue #267): int64 with uint64 is float64.
    if same and (len(tops) == 1 or not _is_bare_integer(top_dtypes[0])):
        return top_dtypes[0]
    return any_dtype


def _whole_shape_operands(
    types: list[Type],
) -> tuple[TypeVarType, list[Type]] | None:
    """(shared shape var, array-operand dtypes) for whole-shape operands.

    Every ndarray operand must carry the same whole-shape TypeVar
    (issue #229); scalars are skipped via _scalar_spec.
    Anything else (regular shapes, mixed vars, non-arrays) bails with
    None and the caller keeps today's behavior.
    """
    var: TypeVarType | None = None
    dtypes: list[Type] = []
    for tp in types:
        if _scalar_spec(tp) is not None:
            continue
        whole = _whole_shape_var(tp)
        if whole is None:
            return None
        if var is None:
            var = whole[0]
        elif var.fullname != whole[0].fullname:
            return None
        dtypes.append(whole[1])
    if var is None:
        return None
    return var, dtypes


def _whole_shape_var(tp: Type) -> tuple[TypeVarType, Type] | None:
    """(shape TypeVar, dtype) for ndarray[_S, ...], else None (issue #229).

    Numpy's own "any shape, kept" spelling: the whole shape is one TypeVar
    bound to tuple[int, ...]. Elementwise ops keep _S; two operands with
    the same _S broadcast to _S.
    """
    proper = get_proper_type(tp)
    if (
        not isinstance(proper, Instance)
        or not _is_array_class(proper.type.fullname)
        or len(proper.args) != 2
    ):
        return None
    shape = get_proper_type(proper.args[0])
    if isinstance(shape, TypeVarType):
        return shape, proper.args[1]
    return None


def _whole_shape_type(ctx: FunctionContext | MethodContext, var: TypeVarType, dtype: Type) -> Type:
    """ndarray[_S, dtype] preserving the whole-shape TypeVar identity."""
    try:
        return ctx.api.named_generic_type(NDARRAY_FULLNAME, [var, dtype])
    except Exception:
        _swallowed(ctx, "_whole_shape_type")
        return ctx.default_return_type


def _solve_broadcast_scalar(
    ctx: FunctionContext | MethodContext, dims: list[int | Type], dtype: Type, other: Type
) -> Type:
    """Array/scalar promotion keeping the array dims, or default."""
    # Numpy scalars (np.int64(3), x.max()) are strong (issue #61).
    key = _scalar_spec(other)
    if key is None:
        if _is_numpy_scalar(other):
            # A numpy scalar with no width (`t.min()` of an array
            # with a family dtype, issue 277): still a scalar, so the
            # array dims are kept, and the dtype follows the kinds.
            return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [dtype, other]))
        return ctx.default_return_type
    strong = _dtype_fullname(dtype)
    if strong is None:
        # Issue #217: an abstract dtype (floating, Any, TypeVar, union)
        # is not a reason to drop the shape. A scalar is neutral for
        # broadcasting, so keep the array dims. Issue #248: the dtype
        # follows the kinds (integer * 0.5 is float64), not the array.
        return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [dtype, other]))
    kind, scalar_name = key
    name = (
        _promote_weak(scalar_name, strong)
        if kind == "weak"
        else _promote_strong(scalar_name, strong)
    )
    if name is None:
        return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [dtype, other]))
    if name == strong:
        return _ndarray_type(ctx, dims, dtype)
    promoted = _construct_dtype(ctx, name)
    if promoted is None:
        return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [dtype, other]))
    return _ndarray_type(ctx, dims, promoted)


def _scalar_bound(tp: Type) -> Type:
    """A scalar of a dtype TypeVar (`PT` bound by `np.inexact`) as its bound, which numty solves (issue 362)."""
    proper = get_proper_type(tp)
    if isinstance(proper, TypeVarType):
        bound = get_proper_type(proper.upper_bound)
        if isinstance(bound, Instance) and any(base.fullname == "numpy.generic" for base in bound.type.mro):
            return bound
    return tp


def _op_dtype_name(op: str | None, dta: Type, dtb: Type) -> str | None:
    """The dtype fullname two array operands give under a ufunc, else None.

    Read from numpy's table for the ufunc when the solver is told which
    one it is solving and both dtypes are known exactly: the table is
    what numpy does, and promotion is the rule most of its rows follow.
    Promotion answers for an unknown ufunc, and where the table has
    nothing (a dtype outside the fourteen, a refused pair, which the
    caller reports before it gets here).
    """
    if op is not None:
        na, nb = _dtype_fullname(dta), _dtype_fullname(dtb)
        if na is not None and nb is not None:
            found = _ufunc_dtype(op, [("strong", na), ("strong", nb)])
            if found is not None and found != _NO_LOOP:
                return found
    return _promote_dtypes(dta, dtb)


def _datetime_scalar_dtype(ctx: FunctionContext | MethodContext, tp: Type) -> Type | None:
    """dtype[datetime64] or dtype[timedelta64] of such a numpy scalar, else None."""
    proper = get_proper_type(tp)
    if isinstance(proper, Instance) and proper.type.fullname in ("numpy.datetime64", "numpy.timedelta64"):
        return _construct_datetime_dtype(ctx, "M" if proper.type.fullname == "numpy.datetime64" else "m")
    return None


def _solve_broadcast(
    ctx: FunctionContext | MethodContext, left: Type, right: Type, op: str | None = None
) -> Type:
    left, right = _scalar_bound(left), _scalar_bound(right)
    # A datetime64 or timedelta64 scalar with an array is a 0-d array of
    # its dtype, so the array rules for the op decide (d - d[0] is m8).
    pair = [left, right]
    for i, tp in enumerate(pair):
        dtype = _datetime_scalar_dtype(ctx, tp)
        if dtype is not None and _array_dtype(pair[1 - i]) is not None:
            pair[i] = _ndarray_type(ctx, [], dtype)
    left, right = pair
    dist = _distribute_solve([left, right], lambda l, r: _broadcast_types(ctx, l, r, op))
    if dist is not None:
        return dist
    return _broadcast_types(ctx, left, right, op)


def _broadcast_types(
    ctx: FunctionContext | MethodContext, left: Type, right: Type, op: str | None = None
) -> Type:
    from numty_plugin import _broadcast_result
    # Issue #229: whole-shape TypeVars (ndarray[_S, ...]) keep _S for
    # elementwise ops. Same _S on both sides broadcasts to _S; _S with a
    # scalar keeps _S. Anything else with _S bails (rank unknown).
    wa = _whole_shape_var(left)
    wb = _whole_shape_var(right)
    if wa is not None or wb is not None:
        if wa is not None and wb is not None:
            if wa[0].fullname == wb[0].fullname:
                name = _op_dtype_name(op, wa[1], wb[1])
                if name is None:
                    return _whole_shape_type(ctx, wa[0], _fallback_dtype(ctx, [left, right]))
                if name == _dtype_fullname(wa[1]):
                    return _whole_shape_type(ctx, wa[0], wa[1])
                if name == _dtype_fullname(wb[1]):
                    return _whole_shape_type(ctx, wa[0], wb[1])
                dtype = _construct_dtype(ctx, name)
                if dtype is None:
                    return _whole_shape_type(ctx, wa[0], _fallback_dtype(ctx, [left, right]))
                return _whole_shape_type(ctx, wa[0], dtype)
            return ctx.default_return_type
        if wa is not None and wb is None:
            var, dtype = wa
            other = right
        elif wb is not None and wa is None:
            var, dtype = wb
            other = left
        else:
            return ctx.default_return_type
        # Scalar is neutral for shape: keep _S (dtype via promotion when
        # resolvable, else the array dtype).
        key = _scalar_spec(other)
        if key is None:
            return ctx.default_return_type
        strong = _dtype_fullname(dtype)
        if strong is None:
            return _whole_shape_type(ctx, var, _fallback_dtype(ctx, [left, right]))
        kind, scalar_name = key
        pname = (
            _promote_weak(scalar_name, strong)
            if kind == "weak"
            else _promote_strong(scalar_name, strong)
        )
        if pname is None:
            return _whole_shape_type(ctx, var, _fallback_dtype(ctx, [left, right]))
        if pname == strong:
            return _whole_shape_type(ctx, var, dtype)
        promoted = _construct_dtype(ctx, pname)
        if promoted is None:
            return _whole_shape_type(ctx, var, _fallback_dtype(ctx, [left, right]))
        return _whole_shape_type(ctx, var, promoted)
    # A known rank, `int` or `Any` axes (issues #227, #249), or `*Ts`
    # (issue 411): the rule takes them all.
    a = _broadcast_operand(left)
    b = _broadcast_operand(right)
    if (a is None) != (b is None):
        # An array of no known rank (`ndarray[tuple[Any, ...], ...]`,
        # `ndarray[Any, Any]`) with an array of a known one: no rank, and
        # the dtype the operands promote to, the same in every overload
        # trial. The stubs' answer differs from one trial to the next,
        # and mypy then erases it to `ndarray[Any, Any]`, which a later
        # operation reads as the other operand's dtype (issue 580).
        dtype_a = _no_rank_dtype(left) if a is None else a[1]
        dtype_b = _no_rank_dtype(right) if b is None else b[1]
        if dtype_a is not None and dtype_b is not None and not _no_loop(op, dtype_a, dtype_b):
            dtype = _broadcast_dtype(ctx, op, left, right, dtype_a, dtype_b)
            if dtype is not None:
                return _any_rank_type(ctx, dtype)
    if a is None or b is None:
        if a is not None:
            return _solve_broadcast_scalar(ctx, a[0], a[1], right)
        if b is not None:
            return _solve_broadcast_scalar(ctx, b[0], b[1], left)
        return ctx.default_return_type
    (dims_a, dtype_a), (dims_b, dtype_b) = a, b
    # Issue #217: the broadcast check does not depend on the dtype, so
    # solve the shape first. A promotion failure keeps the solved shape
    # with the stub dtype instead of dropping both.
    before = _message_count(ctx)
    dims, message = _broadcast_result(dims_a, dims_b, ctx)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_BROADCAST)
    _repair_note(ctx, "broadcast", [dims_a, dims_b], _operand_exprs(ctx), before)
    if message is not None:
        return ctx.default_return_type
    if dims is None and not (_has_unpack(dims_a) or _has_unpack(dims_b)):
        return ctx.default_return_type
    dtype = _broadcast_dtype(ctx, op, left, right, dtype_a, dtype_b)
    if dtype is None:
        return ctx.default_return_type
    if dims is None:
        # `*Ts` met at other axes: no rank, the dtype kept (issue 411).
        return _any_rank_type(ctx, dtype)
    return _ndarray_type(ctx, dims, dtype)


def _no_loop(op: str | None, dta: Type, dtb: Type) -> bool:
    """Whether numpy's table has no loop of the ufunc `op` for two arrays of these dtypes."""
    na, nb = _dtype_fullname(dta), _dtype_fullname(dtb)
    if op is None or na is None or nb is None:
        return False
    return _ufunc_dtype(op, [("strong", na), ("strong", nb)]) == _NO_LOOP


def _any_or_int(tp: Type) -> bool:
    """Whether a size is `Any` or a plain `int`."""
    proper = get_proper_type(tp)
    return isinstance(proper, AnyType) or (
        isinstance(proper, Instance) and proper.type.fullname == "builtins.int" and proper.last_known_value is None
    )


def _no_rank_dtype(tp: Type) -> Type | None:
    """The dtype of an array whose shape gives no rank (`tuple[Any, ...]`, `tuple[int, ...]`, `Any`), else None."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or not _is_array_class(proper.type.fullname) or len(proper.args) != 2:
        return None
    shape = get_proper_type(proper.args[0])
    if isinstance(shape, AnyType):
        return proper.args[1]
    if (
        isinstance(shape, Instance)
        and shape.type.fullname == "builtins.tuple"
        and len(shape.args) == 1
        and _any_or_int(shape.args[0])
    ):
        return proper.args[1]
    return None


def _broadcast_operand(tp: Type) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of an array operand of a broadcast: a known rank, `int` or `Any` axes, or `*Ts`."""
    return _ndarray_parts(tp) or _known_rank_parts(tp) or _parts_or_unpack(tp)


def _rank_in_doubt(left: Type, right: Type) -> bool:
    """Whether two arrays over `*Ts` broadcast to a result of no known rank (issue 411)."""
    a, b = _parts_or_unpack(left), _parts_or_unpack(right)
    return a is not None and b is not None and _rank_in_doubt_dims(a[0], b[0])


def _rank_in_doubt_dims(a: list[int | Type], b: list[int | Type]) -> bool:
    """`_rank_in_doubt` of two shapes."""
    if not (_has_unpack(a) or _has_unpack(b)):
        return False
    held: dict[object, int | Type] = {}
    answer = _sr.broadcast(tuple(_rule_size(d, held) for d in a), tuple(_rule_size(d, held) for d in b))
    return isinstance(answer, Unknown) and answer.partial is None


def _broadcast_dtype(
    ctx: FunctionContext | MethodContext, op: str | None, left: Type, right: Type, dtype_a: Type, dtype_b: Type
) -> Type | None:
    """The dtype of an element-wise result of two arrays; None to keep the stubs' answer."""
    name = _op_dtype_name(op, dtype_a, dtype_b)
    if name is None:
        # Datetime family add/subtract (issue #144): promotion has no
        # entry, so the kinds decide the dtype. Only M+m, m+M, m+m, M-m,
        # M-M, m-m are valid; anything else with a datetime operand (M+M,
        # m-M, datetime with a numeric dtype) bails so invalid loops stay
        # errors. Two timedelta64 operands floor-divide to int64 and keep
        # timedelta64 under remainder. The op rides in from the
        # method/ufunc caller; unknown callers bail.
        ka, kb = _datetime_kind(dtype_a), _datetime_kind(dtype_b)
        if (op in ("add", "subtract") and (ka is not None or kb is not None)) or (
            op in ("floor_divide", "remainder") and ka == kb == "m"
        ):
            out_kind = {
                ("M", "m", "add"): "M",
                ("m", "M", "add"): "M",
                ("m", "m", "add"): "m",
                ("M", "m", "subtract"): "M",
                ("M", "M", "subtract"): "m",
                ("m", "m", "subtract"): "m",
                ("m", "m", "floor_divide"): "i",
                ("m", "m", "remainder"): "m",
            }.get((ka, kb, op))
            if out_kind is None or isinstance(get_proper_type(ctx.default_return_type), UninhabitedType):
                return None
            # np.subtract's stubs answer dtype[Any]: the kinds decide it.
            if out_kind == "i":
                out_dtype = _construct_dtype(ctx, "numpy.int64")
            else:
                out_dtype = _construct_datetime_dtype(ctx, out_kind)
            return out_dtype or _default_dtype(ctx)
        # Trial-invariant keep-dims dtype (issue #217): the stub's answer
        # varies per overload trial while the operands do not, so derive
        # the dtype from the operand kinds (issue #248), else dtype[Any].
        return _fallback_dtype(ctx, [left, right])
    if name == _dtype_fullname(dtype_a):
        return dtype_a
    if name == _dtype_fullname(dtype_b):
        return dtype_b
    return _construct_dtype(ctx, name) or _default_dtype(ctx)


def _inplace_never_fits(lhs_dims: list[int | Type], rhs_dims: list[int | Type]) -> bool:
    """Whether no sizes make `rhs` broadcast into `lhs` unchanged (issue 329).

    The result of `lhs <op>= rhs` must be `lhs` itself, so each value axis
    is the target's size or 1. Two symbolic cases are errors the broadcast
    rule does not see: a value size over names that grows a literal-1
    target axis (`(N, 1, M) *= (N, N, 1)`: it fits only when N is 1, as
    `4` into `1` does not), and literal value sizes that set one target
    size to two values (`(d, d) += (2, 3)`: d would be 2 and 3). A literal
    against one symbolic size alone, an `int`, an `Any` and an unknown
    (`?U`) never count: some size fits them.
    """
    from numty_plugin import _resolve_dim
    pinned: list[tuple[object, int]] = []
    for l, r in zip(reversed(lhs_dims), reversed(rhs_dims)):
        if isinstance(r, int) and r == 1:
            continue
        if _dim_eq(l, r) or _same_own_size(l, r):
            continue
        if isinstance(l, int) and l == 1 and _named_size(r):
            return True
        if isinstance(r, int) and _named_size(l):
            pinned.append((_resolve_dim(l), r))
    for i, (fa, ka) in enumerate(pinned):
        for fb, kb in pinned[i + 1:]:
            # fa == ka and fb == kb at once: fa-ka and fb-kb both zero.
            if _forms_provably_ne(_shift_form(fa, -ka), _shift_form(fb, -kb)):
                return True
    return False


def _shift_form(form: object, k: int) -> object:
    """`form + k` for a form, else None."""
    if isinstance(form, PolyForm):
        return _sf.add(form, _sf.const(k))
    return None


def _inplace_shown_dim(l: int | Type, r: int | Type) -> int | Type:
    """One axis of the in-place result as the message shows it."""
    if (isinstance(r, int) and r == 1) or _dim_eq(l, r):
        return l
    if isinstance(l, int) and l == 1:
        return r
    return r if isinstance(r, int) else l
