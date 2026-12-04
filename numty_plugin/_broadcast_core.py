"""Core broadcast solvers: merge dim lists under numpy broadcasting.

Used by the matmul hooks and by the operator/ufunc hooks in _broadcast.
Split from _broadcast so that _matmul can import it at top level.
"""
from __future__ import annotations

from mypy.plugin import FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, Type, TypeOfAny, TypeVarTupleType, TypeVarType, UninhabitedType, UnpackType,
    get_proper_type,
)
from mypy.subtypes import is_same_type

from collections.abc import Sequence

from ._errors import NUMTY_BROADCAST, NUMTY_NAMES, _swallowed
from ._rules import Doubt, Known, Refused, _sr
from ._types import (
    _clash_dim, _dim_str, _kept_name, _named_sizes_differ, _names_enabled, _report_mask_names, _report_names,
    _rule_dim, _rule_size,
)
from ._forms import _DivForm, _forms_provably_ne, _LinForm
from ._dtypes import _NO_LOOP, _promote_many, _promote_strong, _promote_weak, _ufunc_dtype
from ._types import (
    DTYPE_FULLNAME, NDARRAY_FULLNAME, _dim_eq, _dims_provably_ne, _distribute_solve,
    _named_size, _ndarray_parts, _ndarray_type, _same_own_size, _unpack_shape,
)
from ._reshape import (
    _any_rank_type, _construct_datetime_dtype, _construct_dtype, _datetime_kind, _dims_str, _dtype_fullname,
    _known_rank_parts, _promote_dtypes, _scalar_key,
)
from ._builders import _default_dtype, _scalar_ret_name, _scalar_spec
from ._reshape import _is_numpy_scalar
from ._linalg import _scalar_family


_KIND_RANK = {"b": 0, "i": 1, "u": 1, "f": 2, "c": 3}
_WEAK_KIND = {
    "builtins.bool": "b",
    "builtins.int": "i",
    "builtins.float": "f",
    "builtins.complex": "c",
}


def _loose_dtype_name(dtype: Type) -> str | None:
    """Canonical dtype name; np.intp reads as its 64-bit member (issue #223)."""
    name = _dtype_fullname(dtype)
    if name is not None:
        return name
    proper = get_proper_type(dtype)
    if (
        isinstance(proper, Instance)
        and proper.type.fullname == DTYPE_FULLNAME
        and proper.args
    ):
        return _scalar_ret_name(proper.args[0])
    return None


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
    if proper.type.fullname == NDARRAY_FULLNAME and len(proper.args) == 2:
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
        f"{_dim_str(x)} vs {_dim_str(y)} (shapes {_dims_str(a)} vs {_dims_str(b)})"
    )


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
        if isinstance(part.likely, Refused):
            # Never equal (N vs N-1 from np.diff, issue #32): they fit
            # only when one of them is 1, and that is an error to show.
            return None, _broadcast_clash(a, b, k)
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
    """
    from numty_plugin import _fresh_unknown
    shown = listing if listing is not None else f"{_dims_str(a)} vs {_dims_str(b)}"
    where = f"broadcast at trailing axis {k} (shapes {shown})"
    _report_names(ctx, x, y, where)
    _report_mask_names(ctx, x, y, where)
    kept = _kept_name(x, y)
    if kept is not None:
        return kept
    clash = _named_sizes_differ(x, y) or _clash_dim(x) or _clash_dim(y)
    return _fresh_unknown(ctx, "clash" if clash else "bcast", k)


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
    answer = _sr.broadcast(*(tuple(_rule_size(d, held) for d in shape) for shape in shapes))
    listing = ", ".join(_dims_str(shape) for shape in shapes)

    def clash(k: int, sizes: tuple[object, ...]) -> None:
        x, y = (_rule_dim(size, held) for size in sizes)
        ctx.api.fail(
            f"{op} shapes disagree: broadcast shapes disagree at trailing axis {k}: "
            f"{_dim_str(x)} vs {_dim_str(y)} (shapes {listing})",
            ctx.context,
            code=NUMTY_BROADCAST,
        )

    if isinstance(answer, Known):
        return [_rule_dim(size, held) for size in answer.value]
    if isinstance(answer, Refused):
        axis = answer.refusal.axis
        assert axis is not None
        clash(-axis - 1, answer.refusal.sizes)
        return None
    assert answer.partial is not None
    out: list[int | Type] = [0] * len(answer.partial)
    for k, part in enumerate(reversed(answer.partial)):
        if not isinstance(part, Doubt):
            out[-k - 1] = _rule_dim(part, held)
            continue
        if isinstance(part.likely, Refused):
            clash(k, part.likely.refusal.sizes)
            return None
        column = [shape[-k - 1] for shape in shapes if len(shape) > k]
        column = [d for d in column if not (isinstance(d, int) and d == 1)]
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
    from ._broadcast import _combine_specs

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
        # Every array dtype is known: normal numpy promotion, arrays and
        # numpy scalars first, Python scalars last.
        current: tuple[str, str] | None = None
        strong_names = [name for _, name, _ in strong if name is not None]
        if len(strong_names) > 2:
            # All at once, as numpy promotes them: a fold over pairs is
            # wider for some mixes (int8, uint8, float16).
            joined = _promote_many(strong_names)
            if joined is None:
                return any_dtype
            strong_names = [joined]
        for spec in [("strong", name) for name in strong_names] + [
            ("weak", name) for _, name in weak
        ]:
            if current is None:
                current = spec
                continue
            combined = _combine_specs(current, spec)
            if combined is None:
                return any_dtype
            current = ("strong", combined)
        if current is None:
            return any_dtype
        return _named(current[1])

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
        or proper.type.fullname != NDARRAY_FULLNAME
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


def _same_unpack(a: UnpackType, b: UnpackType) -> bool:
    """Both unpacks draw from the same TypeVarTuple declaration."""
    t1 = get_proper_type(a.type)
    t2 = get_proper_type(b.type)
    return (
        isinstance(t1, TypeVarTupleType)
        and isinstance(t2, TypeVarTupleType)
        and t1.fullname == t2.fullname
    )


def _merge_known_pair(
    x: int | Type, y: int | Type, axis: str, full: str
) -> tuple[int | Type | None, str | None]:
    """One pairwise broadcast step: (merged dim, None), or (None, msg).

    (None, None) bails out silently; (None, msg) records a provable
    int clash — or a provably-unequal linear pair (N vs N-1, issue
    #32) — for the caller to fail with.
    """
    if _dim_eq(x, y):
        return x, None
    if isinstance(x, int) and x == 1:
        return y, None
    if isinstance(y, int) and y == 1:
        return x, None
    if isinstance(x, int) and isinstance(y, int):
        return None, (
            f"broadcast shapes disagree at {axis}: {x} vs {y} (shapes {full})"
        )
    if _dims_provably_ne(x, y):
        return None, (
            f"broadcast shapes disagree at {axis}: {_dim_str(x)} vs {_dim_str(y)} (shapes {full})"
        )
    return None, None


def _merge_unpack_dims(
    p1: list[int | Type],
    u1: UnpackType,
    s1: list[int | Type],
    p2: list[int | Type],
    u2: UnpackType,
    s2: list[int | Type],
) -> tuple[list[int | Type] | None, str | None]:
    """Broadcast two (*prefix, *Ts, *suffix) shapes, or None to bail.

    The unpacks must draw from the same TypeVarTuple (equal unknown
    length, so they consume each other); suffixes must match in count
    (extras would align against *Ts); prefixes right-align with leading
    extras passing through, exactly like standard broadcasting.
    Returns (dims, None), (None, msg) on a provable clash, or
    (None, None) to bail out silently.
    """
    if not _same_unpack(u1, u2):
        return None, None
    full = f"{_dims_str(p1 + [u1] + s1)} vs {_dims_str(p2 + [u2] + s2)}"
    suf: list[int | Type] = []
    for k, (x, y) in enumerate(zip(reversed(s1), reversed(s2))):
        merged, message = _merge_known_pair(x, y, f"trailing axis {k}", full)
        if message is not None or merged is None:
            return None, message
        suf.append(merged)
    if len(s1) != len(s2):
        return None, None
    suf.reverse()
    shared = min(len(p1), len(p2))
    pre: list[int | Type] = []
    for k, (x, y) in enumerate(zip(reversed(p1), reversed(p2))):
        axis = f"axis {len(p1) - 1 - k}" if len(p1) == len(p2) else "leading dims"
        merged, message = _merge_known_pair(x, y, axis, full)
        if message is not None or merged is None:
            return None, message
        pre.append(merged)
    pre.reverse()
    dims = p1[: len(p1) - shared] + p2[: len(p2) - shared] + pre + [u1] + suf
    return dims, None


def _split_at_unpack(dims: Sequence[int | Type]) -> tuple[UnpackType, list[int | Type]] | None:
    """The one `*Ts` of a shape and the sizes after it, else None."""
    at = [k for k, d in enumerate(dims) if isinstance(d, UnpackType)]
    if len(at) != 1:
        return None
    unpack = dims[at[0]]
    assert isinstance(unpack, UnpackType)
    return unpack, list(dims[at[0] + 1:])


def _shifted_unpack(a: Sequence[int | Type], b: Sequence[int | Type]) -> bool:
    """Whether two shapes hold one TypeVarTuple with different counts of sizes after it (issue 411)."""
    sa, sb = _split_at_unpack(a), _split_at_unpack(b)
    return sa is not None and sb is not None and _same_unpack(sa[0], sb[0]) and len(sa[1]) != len(sb[1])


def _unpack_dims(tp: Type) -> list[int | Type] | None:
    """The sizes of an array type holding `*Ts`, else None."""
    split = _unpack_shape(tp)
    if split is None:
        return None
    (prefix, unpack, suffix), _ = split
    return prefix + [unpack] + suffix


def _shifted_unpack_pair(left: Type, right: Type) -> bool:
    """`_shifted_unpack` of two array types."""
    a, b = _unpack_dims(left), _unpack_dims(right)
    return a is not None and b is not None and _shifted_unpack(a, b)


def _report_shifted_unpack(
    ctx: FunctionContext | MethodContext, a: Sequence[int | Type], b: Sequence[int | Type]
) -> bool:
    """The `[numty-names]` report for `(*Ts,)` against `(*Ts, K)` (issue 411); True for such a pair.

    Right-aligned, the extra axes after `*Ts` on one side meet the end
    of `*Ts` on the other, and `*Ts` meets itself that many axes off.
    numpy runs it only for some batch shapes (none, or one whose last
    size is K or 1). A function generic in `*Ts` has to work for every
    batch shape, as one generic in N and K has to work when they
    differ, so this is the report for `(B,)` against `(B, K)`. The rank
    of the result is unknown to the caller either way.
    """
    if not _shifted_unpack(a, b):
        return False
    if not _names_enabled(ctx):
        return True
    sa, sb = _split_at_unpack(a), _split_at_unpack(b)
    assert sa is not None and sb is not None
    unpack, short = sa if len(sa[1]) < len(sb[1]) else sb
    longer = sb[1] if len(sa[1]) < len(sb[1]) else sa[1]
    off = len(longer) - len(short)
    extra = longer[off - 1]
    shapes = f"(shapes {_dims_str(list(a))} vs {_dims_str(list(b))})"
    if isinstance(extra, int):
        axes = "axis" if off == 1 else "axes"
        message = (
            f"broadcast at trailing axis {len(short) + off} {shapes}: "
            f"{_dim_str(unpack)} meets itself {off} {axes} off"
        )
    else:
        message = (
            f"broadcast at trailing axis {len(short)} {shapes}: "
            f"the last axis of {_dim_str(unpack)} and {_dim_str(extra)} are different names"
        )
    ctx.api.fail(message, ctx.context, code=NUMTY_NAMES)
    return True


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


def _solve_broadcast_unpack(
    ctx: FunctionContext | MethodContext,
    left: Type,
    right: Type,
    a: tuple[list[int | Type], Type] | None,
    b: tuple[list[int | Type], Type] | None,
) -> Type:
    """Broadcast where _ndarray_parts bailed on at least one side."""
    sa = _unpack_shape(left) if a is None else None
    sb = _unpack_shape(right) if b is None else None
    if sa is None and sb is None:
        # Either side may be the array (issue #144): np.power(2, i32)
        # arrives scalar-left, while operators arrive array-left.
        if a is not None:
            return _solve_broadcast_scalar(ctx, a[0], a[1], right)
        if b is not None:
            return _solve_broadcast_scalar(ctx, b[0], b[1], left)
        return ctx.default_return_type
    if sa is not None and sb is not None:
        (p1, u1, s1), dtype_a = sa
        (p2, u2, s2), dtype_b = sb
        dims, message = _merge_unpack_dims(p1, u1, s1, p2, u2, s2)
        if message is not None:
            ctx.api.fail(message, ctx.context, code=NUMTY_BROADCAST)
            return ctx.default_return_type
        name = _promote_dtypes(dtype_a, dtype_b)
        if name is None:
            dtype = _default_dtype(ctx)
        elif name == _dtype_fullname(dtype_a):
            dtype = dtype_a
        elif name == _dtype_fullname(dtype_b):
            dtype = dtype_b
        else:
            dtype = _construct_dtype(ctx, name) or _default_dtype(ctx)
        if dims is None:
            if _report_shifted_unpack(ctx, p1 + [u1] + s1, p2 + [u2] + s2):
                return _any_rank_type(ctx, dtype)
            return ctx.default_return_type
        return _ndarray_type(ctx, dims, dtype)
    sel, other = (sa, right) if sa is not None else (sb, left)
    assert sel is not None
    (prefix, unpack, suffix), dtype_u = sel
    if _scalar_key(other) is not None:
        return _solve_broadcast_scalar(ctx, prefix + [unpack] + suffix, dtype_u, other)
    ob = _ndarray_parts(other)
    if ob is not None and ob[0] == []:
        name = _promote_dtypes(dtype_u, ob[1])
        if name is None:
            return _ndarray_type(ctx, prefix + [unpack] + suffix, _default_dtype(ctx))
        if name == _dtype_fullname(dtype_u):
            return _ndarray_type(ctx, prefix + [unpack] + suffix, dtype_u)
        if name == _dtype_fullname(ob[1]):
            return _ndarray_type(ctx, prefix + [unpack] + suffix, ob[1])
        dtype = _construct_dtype(ctx, name)
        if dtype is None:
            return _ndarray_type(ctx, prefix + [unpack] + suffix, _default_dtype(ctx))
        return _ndarray_type(ctx, prefix + [unpack] + suffix, dtype)
    return ctx.default_return_type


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
    a = _ndarray_parts(left)
    b = _ndarray_parts(right)
    if a is None or b is None:
        # Issues #227/#229: int dims (F64[int], F64[int, 3]) keep rank via
        # _known_rank_parts: solve with ctx so unprovable pairs mint ?U
        # instead of bailing to Any, while provable clashes still fail
        # loudly. Issue #249: an `Any` dim (tuple[Any]) keeps the rank in
        # the same way. Shapes of unknown rank and unpacks bail as before.
        from numty_plugin import _broadcast_result as _br

        ma = _known_rank_parts(left) if a is None else None
        mb = _known_rank_parts(right) if b is None else None
        aa = ma if ma is not None else a
        bb = mb if mb is not None else b
        if aa is not None and bb is not None:
            dims, msg = _br(list(aa[0]), list(bb[0]), ctx)
            if msg is not None:
                ctx.api.fail(msg, ctx.context, code=NUMTY_BROADCAST)
                return ctx.default_return_type
            if dims is None:
                return _solve_broadcast_unpack(ctx, left, right, a, b)
            name = _op_dtype_name(op, aa[1], bb[1])
            if name is None:
                return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [left, right]))
            if name == _dtype_fullname(aa[1]):
                return _ndarray_type(ctx, dims, aa[1])
            if name == _dtype_fullname(bb[1]):
                return _ndarray_type(ctx, dims, bb[1])
            dtype = _construct_dtype(ctx, name)
            if dtype is None:
                return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [left, right]))
            return _ndarray_type(ctx, dims, dtype)
        if ma is not None and _scalar_spec(right) is not None:
            return _solve_broadcast_scalar(ctx, list(ma[0]), ma[1], right)
        if mb is not None and _scalar_spec(left) is not None:
            return _solve_broadcast_scalar(ctx, list(mb[0]), mb[1], left)
        return _solve_broadcast_unpack(ctx, left, right, a, b)
    dims_a, dtype_a = a
    dims_b, dtype_b = b
    # Issue #217: the broadcast check does not depend on the dtype, so
    # solve the shape first. A promotion failure keeps the solved shape
    # with the stub dtype instead of dropping both.
    dims, message = _broadcast_result(dims_a, dims_b, ctx)
    if message is not None:
        ctx.api.fail(message, ctx.context, code=NUMTY_BROADCAST)
        return ctx.default_return_type
    if dims is None:
        return ctx.default_return_type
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
                return ctx.default_return_type
            # np.subtract's stubs answer dtype[Any]: the kinds decide it.
            if out_kind == "i":
                out_dtype = _construct_dtype(ctx, "numpy.int64")
            else:
                out_dtype = _construct_datetime_dtype(ctx, out_kind)
            return _ndarray_type(ctx, dims, out_dtype or _default_dtype(ctx))
        # Trial-invariant keep-dims dtype (issue #217): the stub's answer
        # varies per overload trial while the operands do not, so derive
        # the dtype from the operand kinds (issue #248), else dtype[Any].
        return _ndarray_type(ctx, dims, _fallback_dtype(ctx, [left, right]))
    if name == _dtype_fullname(dtype_a):
        return _ndarray_type(ctx, dims, dtype_a)
    if name == _dtype_fullname(dtype_b):
        return _ndarray_type(ctx, dims, dtype_b)
    dtype = _construct_dtype(ctx, name)
    if dtype is None:
        return _ndarray_type(ctx, dims, _default_dtype(ctx))
    return _ndarray_type(ctx, dims, dtype)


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
    """`form + k` for a linear or floored-division form, else None."""
    if isinstance(form, _LinForm):
        return form._replace(const=form.const + k)
    if isinstance(form, _DivForm):
        return form._replace(plus=form.plus + k)
    return None


def _inplace_shown_dim(l: int | Type, r: int | Type) -> int | Type:
    """One axis of the in-place result as the message shows it."""
    if (isinstance(r, int) and r == 1) or _dim_eq(l, r):
        return l
    if isinstance(l, int) and l == 1:
        return r
    return r if isinstance(r, int) else l
