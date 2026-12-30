"""_reshape.py — reshape/transpose/swap/moveaxis. (Phase 5, #199). Top-level
imports go to earlier layers only (order in tests/test_layout.py, _LAYERS).
A function-local facade import is used only for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence

from mypy.nodes import (
    ARG_POS, ARG_STAR, ARG_STAR2, ArgKind, Expression, ListExpr, NameExpr, OpExpr, StarExpr, TupleExpr,
)
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, NoneType, TupleType, Type, TypeAliasType, TypeOfAny, TypeVarType, UnionType,
    UnpackType, get_proper_type,
)

from ._library import LIB
from ._library import is_array_class as _is_array_class
from ._errors import NUMTY_AXIS, NUMTY_SHAPE, _swallowed
from ._dtypes import (
    _DTYPE_INFO, _GENERIC_KIND, _NAME_OF_KIND_SIZE, _WEAK_SCALARS, _nbit_tag_bits, _promote_many, _promote_strong,
)
from shaperules import forms as _sf
from shaperules.forms import Floor, PolyForm
from shaperules.outcome import UnsupportedArgument

from ._forms import _form_has_floor, _form_has_unknown
from ._guards import (
    _NO_FACTS, _any_below_zero, _asked, _nonempty_facts, _one_there, _site_facts, _there, _unequal_there,
)
from ._rules import (
    AnyDim, Dim, Known, Outcome, Refusal, Refused, Run, Shape, Unknown, _AxisSequence, _axis_argument, _carry, _names,
    _normalized_axis, _rule_dims, _sr,
)
from ._exprs import _expr_str

from ._types import (
    _int_value, _dim_value, _dim_eq, _dim_str, _dims_str, _is_bare_name_dim, _linear_product, _reshape_total_form,
    _fold_int,
    _ndarray_parts, _ndarray_type, _shape_from_arg, _int_shape_from_arg, NDARRAY_FULLNAME,
    INT_FULLNAME, DTYPE_FULLNAME, STR_FULLNAME, TUPLE_FULLNAME,
)
from ._types import (
    _axes_moved, _has_unpack, _parts_or_unpack, _rule_size, _unpack_shape,
    _distribute_solve, _union_members,
    _is_extreme_call, _fold_dim_expr, _has_unknown_shape,
    _is_unsized_tuple, _reshape_kept_axes, _reshape_list_target, _reshape_to_unpack, _union_dim_int,
)
from ._dtypes import (
    _DTYPE_BASE, _NBIT_MODULES, _NBIT_TAG_BY_BYTES,
)


def _reshape_new_dims(
    pairs: list[tuple[Type, Expression | None]],
) -> list[int | TypeVarType] | None:
    """Target dims from leading positional reshape args, else None to bail.

    Accepts one tuple (reshape((2, 4))), one int (reshape(6)), or several
    ints (reshape(2, 4)); symbolic TypeVars pass through. Expressions fold
    first (Final names, arithmetic), types are the fallback. A positional
    order= string (np.reshape(a, shape, "F")) ends the scan; anything else
    unknown bails out.
    """
    if not pairs:
        return None
    first_tp, first_expr = pairs[0]
    # A tuple-typed value (`W.shape`, issue 333) is a whole shape too.
    if isinstance(first_expr, (TupleExpr, ListExpr)) or isinstance(get_proper_type(first_tp), TupleType):
        got = _shape_from_arg(first_tp, first_expr)
        if got is None or any(
            not isinstance(d, int) and not isinstance(d, TypeVarType) for d in got
        ):
            return None
        return [d for d in got if isinstance(d, int) or isinstance(d, TypeVarType)]
    dims: list[int | TypeVarType] = []
    for tp, expr in pairs:
        proper = get_proper_type(tp)
        if isinstance(proper, Instance) and proper.type.fullname == STR_FULLNAME:
            break
        value = _fold_int(expr) if expr is not None else None
        if value is None:
            dim = _dim_value(tp)
            value = dim if isinstance(dim, (int, TypeVarType)) else None
        if value is None or isinstance(value, bool):
            return None
        dims.append(value)
    return dims or None


def _solve_reshape_unpack(
    ctx: FunctionContext | MethodContext,
    prefix: list[int | Type],
    unpack: UnpackType,
    suffix: list[int | Type],
    dtype: Type,
    raw: list[int | TypeVarType],
) -> Type:
    """Reshape a (*prefix, *Ts, *suffix) shape (issue #48).

    `raw` is the whole new shape: numpy reads the target as exactly
    that, so the result is `raw` itself (correct whenever the call
    succeeds at runtime) — `*Ts` is never put back in. Anything else
    unprovable bails, except a total-size clash on purely int sizes,
    which no `*Ts` can absorb and which fails loudly.
    """
    old = prefix + [unpack] + suffix
    if -1 in raw:
        # -1 would absorb the unknown *Ts product.
        return ctx.default_return_type
    if any(not isinstance(d, int) for d in prefix + suffix):
        # Symbolic known runs: the target holds by construction when the
        # call is legal, and legality itself stays unchecked.
        return _ndarray_type(ctx, list(raw), dtype)
    if any(not isinstance(d, int) for d in raw):
        return _ndarray_type(ctx, list(raw), dtype)
    known = 1
    for d in prefix + suffix:
        assert isinstance(d, int)
        known *= d
    total = 1
    for d in raw:
        assert isinstance(d, int)
        total *= d
    if known != 0 and total != 0 and total % known != 0:
        ctx.api.fail(
            f"reshape changes total size: {total} is not a multiple of "
            f"known size {known} (shapes {_dims_str(old)} vs {tuple(raw)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    if known == 0 and total != 0:
        ctx.api.fail(
            f"reshape changes total size: 0 -> {total} "
            f"(shapes {_dims_str(old)} vs {tuple(raw)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return ctx.default_return_type
    return _ndarray_type(ctx, list(raw), dtype)


def _reshape_fold_arithmetic(
    ctx: FunctionContext | MethodContext, pairs: list[tuple[Type, Expression | None]]
) -> list[tuple[Type, Expression | None]]:
    """`pairs` with arithmetic target sizes replaced by the dim they spell.

    `x.reshape(x.shape[0] * x.shape[1], -1)` names its first size
    exactly; read as the plain `int` mypy gives it, the size is lost.
    """
    if not pairs:
        return pairs
    int_instance = ctx.api.named_generic_type(INT_FULLNAME, [])

    def folded(expr: Expression | None, index: int) -> Type | None:
        if not (isinstance(expr, OpExpr) or _is_extreme_call(expr)) or _fold_int(expr) is not None:
            return None
        dim = _fold_dim_expr(ctx, expr, index)
        if dim is None:
            return None
        return LiteralType(dim, fallback=int_instance) if isinstance(dim, int) else dim

    first_tp, first_expr = pairs[0]
    first = get_proper_type(first_tp)
    if isinstance(first_expr, TupleExpr):
        if not isinstance(first, TupleType) or len(first.items) != len(first_expr.items):
            return pairs
        if any(isinstance(item, StarExpr) for item in first_expr.items):
            return pairs
        items: list[Type] = []
        changed = False
        for index, (item_tp, item_expr) in enumerate(zip(first.items, first_expr.items)):
            new = folded(item_expr, index)
            if new is None:
                # The expression is dropped below, so keep what it folds to.
                literal = _fold_int(item_expr)
                if literal is not None:
                    new = LiteralType(literal, fallback=int_instance)
            else:
                changed = True
            items.append(new if new is not None else item_tp)
        if not changed:
            return pairs
        return [(first.copy_modified(items=items), None), *pairs[1:]]
    out = list(pairs)
    for index, (_, expr) in enumerate(pairs):
        new = folded(expr, index)
        if new is not None:
            out[index] = (new, None)
    return out


def _reshape_dynamic_dims(
    pairs: list[tuple[Type, Expression | None]],
) -> list[int | Type] | None:
    """Target dims of a reshape, plain `int` sizes as types, else None.

    reshape(n, 3), reshape((n, 3)) and reshape(x.shape) with n: int: the
    sizes the caller spells are the result's, whatever the input, so the
    literal ones are kept next to plain `int`s instead of the stubs'
    all-int answer (#34). Same argument forms as _reshape_new_dims, plus
    a tuple-typed shape value; None when anything is unproven.
    """
    if not pairs:
        return None
    first_tp, first_expr = pairs[0]
    first = get_proper_type(first_tp)
    entries: list[tuple[Type, Expression | None]]
    if isinstance(first_expr, TupleExpr):
        if not isinstance(first, TupleType) or len(first.items) != len(first_expr.items):
            return None
        entries = list(zip(first.items, first_expr.items))
    elif isinstance(first, TupleType):
        entries = [(item, None) for item in first.items]
    else:
        entries = []
        for tp, expr in pairs:
            proper = get_proper_type(tp)
            if isinstance(proper, Instance) and proper.type.fullname == STR_FULLNAME:
                break
            entries.append((tp, expr))
    dims: list[int | Type] = []
    for tp, expr in entries:
        if isinstance(expr, StarExpr) or isinstance(get_proper_type(tp), UnpackType):
            return None
        value = _fold_int(expr) if expr is not None else None
        dim = value if value is not None else _dim_value(tp)
        if dim is not None:
            dims.append(dim)
            continue
        plain = get_proper_type(tp)
        if not (isinstance(plain, Instance) and plain.type.fullname == INT_FULLNAME):
            return None
        dims.append(plain.copy_modified(last_known_value=None))
    return dims


def _solve_reshape_dynamic(
    ctx: FunctionContext | MethodContext, old: Type, dims: list[int | Type]
) -> Type:
    """The requested shape of a reshape that names a plain `int` size or
    whose input shape the exact paths cannot read (_solve_reshape).

    Holds by construction whenever the call is legal at runtime. Nothing
    is reported here, although some illegal calls are provable (a known
    total of 12 cannot reshape to (n, 5)); the exact paths miss those
    too. -1 next to only literal sizes is the input's size over theirs,
    a plain `int` like the input's dynamic dims ((n, 3) -> (-1, 3) is
    (int, 3)). Next to a plain `int` size it is a ratio the caller may
    know to be fixed ((n, 3) -> (n, -1) is (n, 3) again), so it is
    unknown (Any), which fits where a literal was expected, and so it
    is next to size names only. Plain `int`
    target sizes go unknown where they may stand for a literal the name
    was first bound with: on a mixed input's literal axes, and anywhere
    when the input has no literal axis to line them up with.
    """
    proper = get_proper_type(old)
    if not (
        isinstance(proper, Instance)
        and _is_array_class(proper.type.fullname)
        and len(proper.args) == 2
    ):
        # An operand numty does not track (`np.reshape(values, (-1, 3))`
        # of a list), where the stubs give the size `Literal[-1]`. Its
        # size is unknown: -1 is a plain `int` next to literal sizes only,
        # else unknown (Any), as for a tracked operand. The dtype is the stubs'.
        stubs = get_proper_type(ctx.default_return_type)
        ints = [d for d in dims if isinstance(d, int)]
        if not (
            isinstance(stubs, Instance) and _is_array_class(stubs.type.fullname) and len(stubs.args) == 2
        ) or any(d < -1 for d in ints) or ints.count(-1) > 1:
            return ctx.default_return_type
        literal = all(isinstance(d, int) for d in dims)
        size = ctx.api.named_generic_type(INT_FULLNAME, []) if literal else AnyType(TypeOfAny.explicit)
        return _ndarray_type(ctx, [size if d == -1 else d for d in dims], stubs.args[1])
    ints = [d for d in dims if isinstance(d, int)]
    if any(d < -1 for d in ints) or ints.count(-1) > 1:
        return ctx.default_return_type
    inferred: Type = ctx.api.named_generic_type(INT_FULLNAME, [])
    plain = any(_is_plain_int(d) for d in dims)
    if plain:
        inferred = AnyType(TypeOfAny.explicit)
    if not plain and not any(d >= 0 for d in ints) and -1 in ints:
        # reshape(-1), reshape(N, -1): the -1 is not readable here. Next
        # to a size name it is unknown (Any) as next to a plain `int`, so
        # the name still checks and the -1 fits a declared size (issue
        # 353); never the stubs' `Literal[-1]`.
        if len(dims) == 1:
            flat = ctx.api.named_generic_type(INT_FULLNAME, [])
            return _mixed_result(_ndarray_type(ctx, [flat], proper.args[1]), old)
        inferred = AnyType(TypeOfAny.explicit)
    out = [inferred if d == -1 else d for d in dims]
    if not _is_mixed_shape(proper):
        # No literal axis to line the sizes up with (x.ravel().reshape(n,
        # d), a 1-D source): any plain `int` size may be the literal the
        # name was first bound with, so it is unknown.
        out = [AnyType(TypeOfAny.explicit) if _is_plain_int(d) else d for d in out]
    # A plain `int` target size on an axis where a mixed input had a
    # literal ((n, 3) -> (-1, d)) may well be that literal: unknown, as
    # for contractions, so x = x.reshape(-1, d) keeps fitting x.
    return _mixed_result(_ndarray_type(ctx, out, proper.args[1]), old)


def _has_unknown_dim(dims: Sequence[int | Type]) -> bool:
    """Whether a size of `dims` holds an unknown (`?U`, `?U+2`)."""
    from numty_plugin import _resolve_dim
    return any(isinstance(d, TypeVarType) and _form_has_unknown(_resolve_dim(d)) for d in dims)


def _solve_reshape(
    ctx: FunctionContext | MethodContext, old: Type, pairs: list[tuple[Type, Expression | None]]
) -> Type:
    from numty_plugin import _materialize_dim, _fresh_unknown

    pairs = _reshape_list_target(ctx, pairs)
    to_unpack = _reshape_to_unpack(ctx, old, pairs)
    if to_unpack is not None:
        return to_unpack
    if pairs and _is_unsized_tuple(pairs[0][0]):
        # `reshape(b.shape)` with `b.shape` of unknown length (an
        # untracked operand, issue 353): the rank is unknown too. The
        # stubs bind it to `tuple[()]`, which a later `.shape[1]` refuses.
        proper = get_proper_type(old)
        dtype = (
            proper.args[1]
            if isinstance(proper, Instance) and _is_array_class(proper.type.fullname)
            and len(proper.args) == 2
            else AnyType(TypeOfAny.special_form)
        )
        return ctx.api.named_generic_type(
            NDARRAY_FULLNAME, [AnyType(TypeOfAny.special_form), dtype]
        )
    try:
        pairs = _reshape_fold_arithmetic(ctx, pairs)
    except Exception:
        _swallowed(ctx, "_reshape_fold_arithmetic")
    # A plain `int` target size, or an input whose shape the exact paths
    # below cannot read (mixed, all-int): keep the requested literals.
    dynamic = _reshape_dynamic_dims(pairs)
    if dynamic is not None and (
        any(_is_plain_int(d) for d in dynamic)
        or (_ndarray_parts(old) is None and _unpack_shape(old) is None)
    ):
        return _solve_reshape_dynamic(ctx, old, dynamic)
    parts = _ndarray_parts(old)
    if parts is None:
        split = _unpack_shape(old)
        if split is None:
            return ctx.default_return_type
        raw = _reshape_new_dims(pairs)
        if raw is None:
            return ctx.default_return_type
        if _bad_reshape_request(ctx, raw):
            return ctx.default_return_type
        (prefix, unpack, suffix), dtype = split
        return _solve_reshape_unpack(ctx, prefix, unpack, suffix, dtype, raw)
    dims_old, dtype = parts
    raw = _reshape_new_dims(pairs)
    if raw is None:
        return ctx.default_return_type
    if _bad_reshape_request(ctx, raw):
        return ctx.default_return_type
    raw_ints = [d for d in raw if isinstance(d, int)]
    # Conservation with symbolic sizes: totals proven different are an
    # error; any other target is the result.
    old_ints = [d for d in dims_old if isinstance(d, int)]
    old_vars = sorted(d.fullname for d in dims_old if isinstance(d, TypeVarType))
    if len(old_ints) + len(old_vars) != len(dims_old):
        return ctx.default_return_type
    new_vars = sorted(d.fullname for d in raw if isinstance(d, TypeVarType))
    size_old = 1
    for d in old_ints:
        size_old *= d
    dims_new: list[int | TypeVarType] | None
    raw_str = _dims_str(raw) if new_vars else f"{tuple(raw)}"
    if -1 in raw_ints:
        known = 1
        for d in raw_ints:
            if d != -1:
                known *= d
        # Exact division of the canonical total by the known divisor
        # (ints and symbolic dims alike): N*2/2, N*K/N=K, B*C*H*W/B=C*H*W.
        # Beats the ?U below whenever exactly divisible.
        # The division is shaperules' `reshape`, which gives -1 its size
        # when the element count divides exactly.
        quot = _reshape_inferred(dims_old, raw)
        if quot is not None:
            inferred = _materialize_dim(ctx, "reshape", 0, quot)
            return _ndarray_type(ctx, [inferred if d == -1 else d for d in raw], dtype)
        # The literal sizes alone can refuse it when every name of the
        # input is also asked for: 3 elements into `(3, 3, M, -1)` need
        # 9*M to divide 3, and `(6, N)` into `(4, N, K, -1)` needs 4*K to
        # divide 6. No size does that, and a size of 0 leaves -1 with no
        # one value. Checked before the generic rule refusal so these
        # keep their specific divisor message.
        literal_clash = (known == 0 or size_old % known != 0) and not (Counter(old_vars) - Counter(new_vars))
        if literal_clash:
            detail = (
                f"(shape {_dims_str(dims_old)} vs {raw_str})"
                if old_vars or new_vars
                else f"(shape {raw_str})"
            )
            ctx.api.fail(
                f"reshape cannot infer -1: total size {size_old} is not divisible "
                f"by {known} {detail}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        if (old_vars or new_vars) and isinstance(_reshape_answer(dims_old, raw), Refused):
            # The rule proves it for sizes over names: no size makes the
            # other sizes divide the number of elements. `P` elements
            # into `(2*P, -1)` is half an element a row, and for `P` of
            # 0 the -1 has no one value.
            ctx.api.fail(
                f"reshape cannot infer -1: the other sizes never divide the number of elements "
                f"(shapes {_dims_str(dims_old)} vs {raw_str})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        kept = _reshape_kept_axes(dims_old, raw)
        if kept is not None:
            return _ndarray_type(ctx, kept, dtype)
        if old_vars != new_vars:
            # The inferred dim would absorb a symbolic size (N * 50 is not
            # expressible): track it with a fresh unknown instead of
            # bailing. Requested ints stay (they hold by construction);
            # only the -1 is unknowable.
            return _ndarray_type(
                ctx,
                [_fresh_unknown(ctx, "reshape", j) if d == -1 else d for j, d in enumerate(raw)],
                dtype,
            )
        if known == 0 or size_old % known != 0:
            detail = (
                f"(shape {_dims_str(dims_old)} vs {raw_str})"
                if old_vars or new_vars
                else f"(shape {raw_str})"
            )
            ctx.api.fail(
                f"reshape cannot infer -1: total size {size_old} is not divisible "
                f"by {known} {detail}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        inferred = size_old // known
        dims_new = [inferred if d == -1 else d for d in raw]
    else:
        size_new = 1
        for d in raw_ints:
            size_new *= d
        old_form = _linear_product(dims_old)
        new_form = _linear_product(raw)
        forms_equal = (
            old_form is not None
            and new_form is not None
            and old_form == new_form
        )
        # Canonical equality only ever silences: N*2 vs 2*N is proven, and
        # every loud below also fired before (or shows the same numbers).
        # Comparing the literal factors alone only means something when
        # every other dim is a bare name: `2*N+2` carries a factor of 2
        # that (N+1, 2) spells as a literal, a division `D//8` one of 8
        # (handled by shaperules below), and an unknown may hide any.
        literal_only = all(_is_bare_name_dim(d) for d in [*dims_old, *raw])
        # A shape with an unknown size (`?U`, from an earlier reshape or a
        # mask) can hold any number of elements: its literal factors say
        # nothing about the total. `(2, ?U)` into `(P, N)` is what
        # `x.reshape(2, -1).reshape(x.shape)` asks, and it is valid.
        open_total = _has_unknown_dim(dims_old) or _has_unknown_dim(raw)
        no_floor = (
            old_form is not None
            and new_form is not None
            and not _form_has_floor(old_form)
            and not _form_has_floor(new_form)
        )
        never = size_new != size_old and not forms_equal and not open_total
        never = never and (literal_only or no_floor)
        # A test around the call can make the counts equal: `if n == 4:`.
        if never and not isinstance(_reshape_answer(dims_old, raw), Known):
            if old_form is not None and new_form is not None:
                ctx.api.fail(
                    f"reshape changes total size: {_expr_str(old_form)} -> "
                    f"{_expr_str(new_form)} "
                    f"(shapes {_dims_str(dims_old)} vs {raw_str})",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
            else:
                ctx.api.fail(
                    f"reshape changes total size: {size_old} -> {size_new} "
                    f"(shapes {_dims_str(dims_old)} vs {raw_str})",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
            return ctx.default_return_type
        old_total = _reshape_total_form(dims_old)
        new_total = _reshape_total_form(raw)
        if _reshape_never_fits(dims_old, raw):
            # The rule is shaperules' `reshape`: the element counts are
            # never equal, or equal only where a size is 0. `N+1` into
            # `N`, `N+2` into `N*1` from an off-by-pad (issue #63), and
            # `(N+1, M)` into `(N, M)`, whose counts are sums no form
            # spells (issue #137). No sizes make the call work, so it is
            # an error and not a request to track. The message shows the
            # counts where they have a form, else the one axis that
            # differs.
            if old_form is not None and new_form is not None:
                shown = f"{_expr_str(old_form)} -> {_expr_str(new_form)}"
            elif old_total is not None and new_total is not None:
                shown = f"{_expr_str(old_total)} -> {_expr_str(new_total)}"
            else:
                a_ne, b_ne = next((a, b) for a, b in zip(dims_old, raw) if not _dim_eq(a, b))
                shown = f"{_dim_str(a_ne)} -> {_dim_str(b_ne)}"
            ctx.api.fail(
                f"reshape changes total size: {shown} (shapes {_dims_str(dims_old)} vs {raw_str})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        # Totals the rule cannot prove equal or never equal (N vs M,
        # B*N*M vs N*M, N//2+1 vs N): numpy returns the requested shape
        # or raises, so the result is the requested shape (issue 413;
        # issue 137 gave up here when a total was not linear). Whether
        # the call is legal stays unchecked, never an error.
        dims_new = raw
    return _ndarray_type(ctx, dims_new, dtype)


def _bad_reshape_request(ctx: FunctionContext | MethodContext, raw: Sequence[int | Type]) -> bool:
    """Report a requested shape numpy refuses whatever the input: a size below -1, or two -1s."""
    raw_ints = [d for d in raw if isinstance(d, int)]
    if any(d < -1 for d in raw_ints):
        message = f"reshape has invalid dimension {min(raw_ints)}; only -1 may be negative (shape {_dims_str(raw)})"
    elif raw_ints.count(-1) > 1:
        message = f"reshape accepts only one -1 dimension (shape {_dims_str(raw)})"
    else:
        return False
    ctx.api.fail(message, ctx.context, code=NUMTY_SHAPE)
    return True


def _reshape_question(
    old: Sequence[int | Type], raw: Sequence[int | Type], sizing: bool = False
) -> tuple[Shape, tuple[Dim, ...]] | None:
    """The operand's sizes and the requested ones for `reshape`, a tuple as array-api-strict asks; -1 stays -1."""
    held: dict[object, int | Type] = {}
    operand = tuple(_rule_size(d, held, sizing) for d in old)
    asked: list[Dim] = []
    for d in raw:
        size = d if isinstance(d, int) and d == -1 else _rule_size(d, held, sizing)
        if isinstance(size, Run):  # a run of axes has no one size
            return None
        asked.append(size)
    return operand, tuple(asked)


def _reshape_answer(old: Sequence[int | Type], raw: Sequence[int | Type], sizing: bool = False) -> Outcome[Shape]:
    """shaperules' answer for a reshape of the plugin's sizes."""
    question = _reshape_question(old, raw, sizing)
    return Unknown("reshape does not take a run of axes") if question is None else _asked(_sr.reshape, *question)


def _reshape_inferred(dims_old: Sequence[int | Type], raw: Sequence[int | Type]) -> PolyForm | None:
    """The size -1 stands for, when the element count divides exactly, else None.

    `(N, 2)` into `(-1,)` is `2*N`; `(B, C, H, W)` into `(B, -1)` is
    `C*H*W`. The second is true unless `B` is 0, where -1 has no one
    value: the rule says so and gives the quotient as its likely
    reading, which is what a type checker wants. Where a test settles
    the quotient (`d % 4 == 0`, `d == h * k`), it is read the same way.
    """
    at = list(raw).index(-1)
    size = _inferred_size(_reshape_answer(dims_old, raw, sizing=True), at)
    question = _reshape_question(dims_old, raw) if size is None and _site_facts() != _NO_FACTS else None
    facts = _nonempty_facts(*question) if question is not None else None
    if question is None or facts is None:
        return size
    operand = tuple(_there(d, facts) if isinstance(d, PolyForm) else d for d in question[0])
    asked = tuple(_there(d, facts) if isinstance(d, PolyForm) else d for d in question[1])
    return _inferred_size(_sr.reshape(operand, asked, facts=facts), at)


def _inferred_size(answer: Outcome[Shape], at: int) -> PolyForm | None:
    """The exact size a reshape's answer has on axis `at`, by its likely reading in doubt, else None."""
    if isinstance(answer, Unknown):
        if not isinstance(answer.likely, Known):
            return None
        answer = answer.likely
    if not isinstance(answer, Known):
        return None
    size = answer.value[at]
    if isinstance(size, int):
        return _sf.const(size)
    if isinstance(size, (AnyDim, Run)) or any("#" in name for name in _names(size)):
        # No exact quotient, or one over a size nothing is known of.
        return None
    return size


def _reshape_never_fits(dims_old: Sequence[int | Type], raw: Sequence[int | Type]) -> bool:
    """Whether no sizes, or only an empty array, make a reshape with no -1 work."""
    question = _reshape_question(dims_old, raw)
    facts = _nonempty_facts(*question) if question is not None else None
    if question is None or facts is None or (_site_facts() != _NO_FACTS and _any_below_zero(question, facts)):
        return False
    # Exclude empty floor-divided axes too (e.g. `D//2` -> `D >= 2`), matching
    # the non-empty assumption for named axes. Only require `name >= atom.div`
    # when the Floor atom divides the entire axis (appears in every term).
    for shape in question:
        for dim in shape:
            if not isinstance(dim, PolyForm) or not dim.terms:
                continue
            shared = set(dim.terms[0][0])
            for mono, _ in dim.terms[1:]:
                shared.intersection_update(mono)
            for atom in shared:
                if isinstance(atom, Floor) and (name := _sf.as_name(atom.inner)) is not None:
                    high = facts.high(_sf.atom(name))
                    if high is None or high >= atom.div:
                        try:
                            facts = facts.at_least(name, atom.div)
                        except ValueError:
                            return False
    # Every name >= 1 (and every floor-divided axis >= 1) excludes empty arrays:
    # if the rule still refuses, no non-empty assignment can ever satisfy total_old == total_new.
    try:
        return isinstance(_sr.reshape(*question, facts=facts), Refused)
    except (ValueError, UnsupportedArgument):
        return False


def _actuals(ctx: FunctionContext | MethodContext) -> Iterator[tuple[ArgKind, Type, Expression]]:
    """Every actual as (kind, type, expression), in formal order."""
    for kinds, types, exprs in zip(ctx.arg_kinds, ctx.arg_types, ctx.args):
        yield from zip(kinds, types, exprs)


def _all_positionals(ctx: FunctionContext | MethodContext) -> list[tuple[Type, Expression | None]]:
    """Every positional actual in call order, each with its expression."""
    return [(tp, expr) for kind, tp, expr in _actuals(ctx) if kind == ARG_POS]


def _all_positionals_expanded(
    ctx: FunctionContext | MethodContext,
) -> list[tuple[Type, Expression | None]] | None:
    """Positionals with fixed `*tuple` stars expanded; None on dynamic unpack.

    An ARG_STAR whose type is a fixed-length TupleType contributes one
    entry per item (expression unknown, so None). Anything else unpacked
    (`*list`, `*variadic`, `**kwargs`) cannot be solved precisely: return
    None so the caller bails to the stubs instead of solving the wrong
    arity (issue #52).
    """
    out: list[tuple[Type, Expression | None]] = []
    seen_star: set[int] = set()
    for kind, tp, expr in _actuals(ctx):
        if kind == ARG_POS:
            out.append((tp, expr))
        elif kind == ARG_STAR:
            # One star actual can be bound to several formals when the
            # callee is overloaded (same expression object twice):
            # count it once.
            if id(expr) in seen_star:
                continue
            seen_star.add(id(expr))
            proper = get_proper_type(tp)
            if isinstance(proper, TupleType):
                # A starred display (`*(2, n * m)`) spells each item:
                # keep its expression, so a size written as arithmetic
                # is read as one, as it is without the star.
                written: list[Expression | None] = [None] * len(proper.items)
                if (
                    isinstance(expr, (TupleExpr, ListExpr))
                    and len(expr.items) == len(proper.items)
                    and not any(isinstance(item, StarExpr) for item in expr.items)
                ):
                    written = list(expr.items)
                out.extend(zip(proper.items, written))
            else:
                return None
        elif kind == ARG_STAR2:
            return None
    return out


def _formal_pair(
    ctx: FunctionContext | MethodContext, name: str
) -> tuple[Type, Expression | None] | None:
    """The actual (type, expression) bound to formal `name`, else None."""
    try:
        index = ctx.callee_arg_names.index(name)
    except ValueError:
        return None
    if index >= len(ctx.arg_types) or not ctx.arg_types[index]:
        return None
    exprs = ctx.args[index] if index < len(ctx.args) else []
    return ctx.arg_types[index][0], exprs[0] if exprs else None


def _bound_args(
    ctx: FunctionContext | MethodContext,
    first: str | None,
    names: Sequence[str],
    indices: Sequence[int | None],
    *,
    slots_first: bool = False,
) -> list[tuple[Type, Expression | None] | None] | None:
    """Optional actuals by formal name, else by positional slot.

    Entry i is the actual bound to formal names[i]; when every actual
    is positional and indices[i] is not None, a miss falls back to
    positional slot indices[i] (slots_first=True reads the slot only).
    None when keywords may hide behind erased formals: the call is not
    all-positional and formal `first` is unbound. first=None skips
    that check.
    """
    positional = _positionals_only(ctx)
    if not positional and first is not None and _formal_pair(ctx, first) is None:
        return None
    pos = _all_positionals(ctx) if positional else []
    out: list[tuple[Type, Expression | None] | None] = []
    for name, index in zip(names, indices, strict=True):
        pair = None if positional and slots_first else _formal_pair(ctx, name)
        if pair is None and positional and index is not None:
            pair = pos[index] if index < len(pos) else None
        out.append(pair)
    return out


def _fold_bool(expr: Expression) -> bool | None:
    if isinstance(expr, NameExpr) and expr.name in ("True", "False"):
        return expr.name == "True"
    return None


def _bool_value(tp: Type) -> bool | None:
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType) and isinstance(proper.value, bool):
        return proper.value
    if isinstance(proper, Instance) and proper.last_known_value is not None:
        return _bool_value(proper.last_known_value)
    return None


def _fold_flag(pair: tuple[Type, Expression | None] | None) -> bool | None:
    """Bool value of an optional flag argument, else None (absent/unknown)."""
    if pair is None:
        return None
    tp, expr = pair
    if expr is not None:
        value = _fold_bool(expr)
        if value is not None:
            return value
    return _bool_value(tp)


def _is_none_type(tp: Type) -> bool:
    return isinstance(get_proper_type(tp), NoneType)


def _parse_axis_arg(pair: tuple[Type, Expression | None] | None) -> list[int] | None | str:
    """'absent' when missing, 'none' for axis=None, dims on success, None to bail."""
    if pair is None:
        return "absent"
    tp, expr = pair
    if _is_none_type(tp):
        return "none"
    axes = _int_shape_from_arg(tp, expr)
    if axes is None:
        return None
    if isinstance(expr, (TupleExpr, ListExpr)) or isinstance(get_proper_type(tp), TupleType):
        # numpy reads `axis=(0,)` and `axis=0` differently for a 0-d array.
        return _AxisSequence(axes)
    return axes


def _normalize_axis(ax: int, ndim: int) -> int | None:
    return _normalized_axis(ax, ndim)


def _normalize_axis_0d(ax: int, ndim: int) -> int | None:
    """Like _normalize_axis, but numpy also accepts axis 0/-1 on 0-d
    input for reductions, cumsum, repeat and squeeze (issue #62)."""
    if ndim == 0 and ax in (0, -1):
        return 0
    return _normalize_axis(ax, ndim)


def _fail_axis(
    ctx: FunctionContext | MethodContext,
    what: str,
    ax: object,
    dims: Sequence[int | Type],
    ndim: int | None = None,
) -> None:
    """Report `{what} {ax}` out of range for the rank (numty-axis).

    `what` names the argument ("fft axis", "swapaxes axis1"); ndim
    defaults to len(dims), the shape the message shows.
    """
    ctx.api.fail(
        f"{what} {ax} is out of range for {len(dims) if ndim is None else ndim} "
        f"dimensions (shape {_dims_str(dims)})",
        ctx.context,
        code=NUMTY_AXIS,
    )


def _check_axis(
    ctx: FunctionContext | MethodContext,
    what: str,
    ax: int,
    dims: Sequence[int | Type],
    ndim: int | None = None,
    *,
    zero_d: bool = False,
) -> int | None:
    """The normalized axis, or None after an out-of-range error.

    zero_d also accepts axis 0/-1 on 0-d input (_normalize_axis_0d).
    """
    rank = len(dims) if ndim is None else ndim
    norm = _normalize_axis_0d(ax, rank) if zero_d else _normalize_axis(ax, rank)
    if norm is None:
        _fail_axis(ctx, what, ax, dims, ndim)
    return norm


def _fail_duplicate_axis(
    ctx: FunctionContext | MethodContext,
    op: str,
    ax: int,
    axes: Sequence[int],
    dims: Sequence[int | Type],
) -> None:
    """Report an axis named twice in `axes` (numty-axis)."""
    ctx.api.fail(
        f"{op} has duplicate axis {ax} in {tuple(axes)} (shape {_dims_str(dims)})",
        ctx.context,
        code=NUMTY_AXIS,
    )


def _fail_axis_refusal(
    ctx: FunctionContext | MethodContext,
    op: str,
    refusal: Refusal,
    axes: Sequence[int],
    dims: Sequence[int | Type],
    what: str | None = None,
) -> bool:
    """Report a rule's refusal about one axis, in the plugin's words.

    The rule (shaperules) says which axis is at fault and why; the
    message and the code are the plugin's. `what` names the argument
    when it is not "{op} axis" ("swapaxes axis1", "moveaxis source").

    Returns:
        Whether the refusal was one of the two reported here: an axis
        out of range, or an axis named twice.
    """
    if refusal.axis is None:
        return False
    if refusal.kind == "axis-out-of-range":
        _fail_axis(ctx, what or f"{op} axis", refusal.axis, dims)
        return True
    if refusal.kind == "axis-repeated":
        _fail_duplicate_axis(ctx, op, refusal.axis, axes, dims)
        return True
    return False


def _validate_axes(
    ctx: FunctionContext | MethodContext,
    op: str,
    axes: Sequence[int],
    dims: Sequence[int | Type],
    ndim: int | None = None,
    *,
    zero_d: bool = False,
    unique: bool = True,
) -> list[int] | None:
    """Every axis normalized, or None after the first loud error.

    Each axis must be in range ("{op} axis ..."); with unique, no two may
    name the same dim. unique=False leaves repeats to the caller.
    """
    normalized: list[int] = []
    for ax in axes:
        norm = _check_axis(ctx, f"{op} axis", ax, dims, ndim, zero_d=zero_d)
        if norm is None:
            return None
        if unique and norm in normalized:
            _fail_duplicate_axis(ctx, op, ax, axes, dims)
            return None
        normalized.append(norm)
    return normalized


def _nbit_bits(tp: Type, *, union: bool = False) -> int | None:
    """Bits of a bit-width tag type (_32Bit), else None.

    union=True reads a union of tags as its widest member: np.intp is
    signedinteger[_32Bit | _64Bit] (issue #223).
    """
    proper = get_proper_type(tp)
    if union and isinstance(proper, UnionType):
        widths = [_nbit_bits(item) for item in proper.relevant_items()]
        if not widths or None in widths:
            return None
        return max(w for w in widths if w is not None)
    if isinstance(proper, Instance):
        return _nbit_tag_bits(proper.type.fullname)
    return None


def _nbit_bytes(tp: Type) -> int | None:
    """Byte size of a bit-width tag (_32Bit class, literal, ...)."""
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType) and isinstance(proper.value, int):
        bits: int | None = proper.value
    else:
        bits = _nbit_bits(proper)
    if bits is None or bits not in (8, 16, 32, 64, 128):
        return None
    return bits // 8


def _dtype_kind_size(dtype: Type) -> tuple[str, int] | None:
    """(kind, bytes) for a concrete dtype, else None to bail.

    Bare scalars normalize (np.float32 -> floating[_32Bit]), so resolve
    through the bit-width tag as well as the direct fullnames.
    """
    proper = get_proper_type(dtype)
    if not isinstance(proper, Instance) or not proper.args:
        return None
    element = get_proper_type(proper.args[0])
    if not isinstance(element, Instance):
        return None
    direct = _DTYPE_INFO.get(element.type.fullname)
    if direct is not None:
        return direct
    base = _GENERIC_KIND.get(element.type.fullname)
    if base is None:
        return None
    if base == "c" and len(element.args) == 2:
        # complexfloating[_32Bit, _32Bit]: two identical width tags.
        sizes = [_nbit_bytes(a) for a in element.args]
        if len(sizes) != 2 or sizes[0] is None or sizes[0] != sizes[1]:
            return None
        assert sizes[0] is not None
        # 2x4-byte -> 8 bytes (complex64), 2x8-byte -> 16 (complex128).
        total = sizes[0] * 2
        if total not in (8, 16):
            return None
        return base, total
    if len(element.args) != 1:
        return None
    size = _nbit_bytes(element.args[0])
    if size is None:
        return None
    if (base == "f" and size not in (2, 4, 8)) or (base == "c" and size not in (8, 16)):
        return None
    if base in ("i", "u") and size not in (1, 2, 4, 8):
        return None
    return base, size


def _dtype_fullname(dtype: Type) -> str | None:
    """Canonical numpy dtype name (float32, int64, ...), else None."""
    ks = _dtype_kind_size(dtype)
    if ks is None:
        return None
    kind, size = ks
    if kind == "b":
        return "numpy.bool"
    return _NAME_OF_KIND_SIZE.get((kind, size))


REDUCTION_DTYPES = frozenset(
    {
        "numpy.float16",
        "numpy.float32",
        "numpy.float64",
        "numpy.longdouble",
        "numpy.complex64",
        "numpy.complex128",
        "numpy.clongdouble",
    }
)


def _solve_transpose(
    ctx: FunctionContext | MethodContext,
    dims: list[int | Type],
    dtype: Type,
    rest: list[tuple[Type, Expression | None]],
) -> Type:
    ndim = len(dims)
    axes: list[int]
    if not rest:
        axes = list(reversed(range(ndim)))
    elif len(rest) == 1:
        single = _int_shape_from_arg(rest[0][0], rest[0][1])
        if single is None:
            first_tp = rest[0][0]
            if _is_none_type(first_tp):
                axes = list(reversed(range(ndim)))
            else:
                return _axes_moved(ctx, dims, dtype)
        else:
            axes = single
    else:
        folded: list[int] = []
        for tp, expr in rest:
            value = _fold_int(expr) if expr is not None else None
            if value is None:
                value = _int_value(tp)
            if value is None:
                return _axes_moved(ctx, dims, dtype)
            folded.append(value)
        axes = folded
    return _apply_permutation(ctx, dims, dtype, axes)


def _apply_permutation(
    ctx: FunctionContext | MethodContext, dims: list[int | Type], dtype: Type, axes: list[int]
) -> Type:
    shape, held = _carry(dims)
    out = _rule_dims(_sr.transpose(shape, axes), held)
    if isinstance(out, Refusal):
        # An axis out of range is reported as such, also among too many
        # or too few axes; anything else is not a permutation.
        for ax in axes:
            if _check_axis(ctx, "transpose axis", ax, dims) is None:
                return ctx.default_return_type
        ctx.api.fail(
            f"transpose axes {tuple(axes)} are not a permutation of {len(dims)} "
            f"dimensions (shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_AXIS,
        )
        return ctx.default_return_type
    return _axes_moved(ctx, dims, dtype) if out is None else _ndarray_type(ctx, out, dtype)


def _solve_transpose_unpack(
    ctx: FunctionContext | MethodContext,
    prefix: list[int | Type],
    unpack: UnpackType,
    suffix: list[int | Type],
    dtype: Type,
    rest: list[tuple[Type, Expression | None]],
) -> Type:
    """Transpose a (*prefix, *Ts, *suffix) shape (issue #48).

    Reversing would also reverse *Ts itself, which no annotation can
    spell, so every *Ts transpose bails out instead of guessing.
    """
    # The stubs preserve the input shape, which is a wrong exact claim
    # once reversed (issue #185): bail to Any instead of the default.
    return AnyType(TypeOfAny.from_omitted_generics)


def _datetime_kind(dtype: Type) -> str | None:
    """'M' for datetime64, 'm' for timedelta64, else None (issue #144).

    Units are erased in the stubs (datetime64[Any]), so only the base
    matters; anything else bails like before.
    """
    proper = get_proper_type(dtype)
    if not isinstance(proper, Instance) or not proper.args:
        return None
    element = get_proper_type(proper.args[0])
    if not isinstance(element, Instance):
        return None
    if element.type.fullname == "numpy.datetime64":
        return "M"
    if element.type.fullname == "numpy.timedelta64":
        return "m"
    return None


def _construct_datetime_dtype(
    ctx: FunctionContext | MethodContext, kind: str
) -> Type | None:
    """dtype[datetime64] / dtype[timedelta64] with an Any unit, else None."""
    try:
        name = "numpy.datetime64" if kind == "M" else "numpy.timedelta64"
        element: Type = ctx.api.named_generic_type(
            name, [AnyType(TypeOfAny.explicit)]
        )
        return ctx.api.named_generic_type(DTYPE_FULLNAME, [element])
    except Exception:
        _swallowed(ctx, "_construct_datetime_dtype")
        return None

def _weak_name(tp: Type) -> str | None:
    """builtins scalar name for a Python scalar type, else None."""
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType):
        if isinstance(proper.value, bool):
            return "builtins.bool"
        if isinstance(proper.value, int):
            return "builtins.int"
        if isinstance(proper.value, float):
            return "builtins.float"
        if isinstance(proper.value, complex):
            return "builtins.complex"
        return None
    if isinstance(proper, Instance) and proper.type.fullname in _WEAK_SCALARS:
        return proper.type.fullname
    if isinstance(proper, TypeVarType):
        # Issue 325: a size TypeVar as a value (`X.shape[0]`, `len(X)`)
        # is an `int`; in arithmetic it is a Python int like `float(n)`
        # is a Python float, so the array keeps its shape.
        bound = get_proper_type(proper.upper_bound)
        if isinstance(bound, Instance) and bound.type.fullname == "builtins.int":
            return "builtins.int"
    return None


def _scalar_key(tp: Type) -> tuple[str, str] | None:
    """("weak", name) for Python scalars, ("strong", name) for numpy scalars."""
    weak = _weak_name(tp)
    if weak is not None:
        return ("weak", weak)
    proper = get_proper_type(tp)
    if isinstance(proper, Instance) and proper.type.fullname in _DTYPE_INFO:
        return ("strong", proper.type.fullname)
    return None


def _promote_dtypes(dta: Type, dtb: Type) -> str | None:
    """Promoted numpy dtype fullname for two dtype[...]s, else None."""
    na = _dtype_fullname(dta)
    nb = _dtype_fullname(dtb)
    if na is None or nb is None:
        return None
    if na == nb:
        return na
    return _promote_strong(na, nb)


def _promote_all(ctx: FunctionContext | MethodContext, dtypes: list[Type]) -> Type | None:
    """Promotion across many dtypes, all at once as numpy does it, else None to bail."""
    names: list[str] = []
    for dtype in dtypes:
        name = _dtype_fullname(dtype)
        if name is None:
            return None
        names.append(name)
    result = _promote_many(names)
    if result is None:
        return None
    for dtype in dtypes:
        if _dtype_fullname(dtype) == result:
            return dtype
    return _construct_dtype(ctx, result)


def _any_rank_type(ctx: FunctionContext | MethodContext, dtype: Type) -> Type:
    """`ndarray[tuple[Any, ...], dtype]`: the dtype without a rank."""
    shape = ctx.api.named_generic_type(TUPLE_FULLNAME, [AnyType(TypeOfAny.explicit)])
    return ctx.api.named_generic_type(NDARRAY_FULLNAME, [shape, dtype])


def _solve_squeeze(
    ctx: FunctionContext | MethodContext,
    dims: list[int | Type],
    dtype: Type,
    axis: list[int] | None | str,
    names: bool = True,
) -> Type:
    from numty_plugin import _resolve_dim
    if not isinstance(axis, list):
        if axis not in ("absent", "none"):
            return ctx.default_return_type
        if not names and any(not isinstance(d, int) for d in dims):
            return ctx.default_return_type
        # Literal 1s go; a size name is taken not to be 1, as np.cov
        # does (issue 351). An `int` or unknown size may be 1, so the
        # rank is open there: any rank, the input's dtype.
        if any(
            not isinstance(d, int)
            and (not isinstance(d, TypeVarType) or _form_has_unknown(_resolve_dim(d)))
            for d in dims
        ):
            return _any_rank_type(ctx, dtype)
        facts = _site_facts()
        return _ndarray_type(ctx, [d for d in dims if d != 1 and not _one_there(d, facts)], dtype)
    # Named axes: the rule is shaperules' `squeeze`.
    dropped = {_normalized_axis(ax, len(dims)) for ax in axis}
    facts = _site_facts()
    shape, held = _carry([1 if i in dropped and _one_there(d, facts) else d for i, d in enumerate(dims)])
    # A named size on a written axis has to be 1 for the call to run,
    # and the result is the input without that axis (issue 406). In
    # shaperules 0.18 `Unknown.likely` is `Refused` (generic sizes != 1)
    # while `cases` carries the unique `Known` shape under `axis == 1`.
    # A size that is never 1 by a test around the call is so for its name in `shape`.
    known = _NO_FACTS
    for i, (d, name) in enumerate(zip(dims, shape)):
        if i in dropped and isinstance(name, PolyForm) and _unequal_there(d, 1, facts):
            known = known.not_equal(name, 1)
    answer = _sr.squeeze(shape, _axis_argument(axis), facts=known)
    if isinstance(answer, Unknown) and answer.cases is not None:
        known_cases = [c.then for c in answer.cases.expanded() if isinstance(c.then, Known)]
        if len(known_cases) == 1:
            answer = known_cases[0]
    out = _rule_dims(answer, held)
    if isinstance(out, Refusal):
        if _fail_axis_refusal(ctx, "squeeze", out, axis, dims):
            return ctx.default_return_type
        if out.kind == "squeeze-size" and out.axis is not None:
            written = next(ax for ax in axis if _normalized_axis(ax, len(dims)) == out.axis)
            ctx.api.fail(
                f"squeeze axis {written} has size {_dim_str(dims[out.axis])}, not 1 "
                f"(shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
        return ctx.default_return_type
    if out is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, out, dtype)


def _solve_expand_dims(
    ctx: FunctionContext | MethodContext, dims: list[int | Type], dtype: Type, axis: list[int] | None | str
) -> Type:
    if not isinstance(axis, list):
        return ctx.default_return_type
    shape, held = _carry(dims)
    # torch's `unsqueeze` takes one int, and refuses a tuple of one.
    one = LIB.torch and len(axis) == 1 and not isinstance(axis, _AxisSequence)
    out = _rule_dims(_sr.expand_dims(shape, axis[0] if one else tuple(axis)), held)
    if isinstance(out, Refusal):
        if out.kind == "axis-out-of-range":
            # The axis counts in the result, which has the new axes too.
            ctx.api.fail(
                f"expand_dims axis {out.axis} is out of range for {len(dims)} dimensions "
                f"with {len(axis)} new axes (shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_AXIS,
            )
        else:
            _fail_axis_refusal(ctx, "expand_dims", out, axis, dims)
        return ctx.default_return_type
    if out is None:
        return ctx.default_return_type
    return _ndarray_type(ctx, out, dtype)


def reshape_method_hook(ctx: MethodContext) -> Type:
    pairs = _all_positionals_expanded(ctx)
    if pairs is None:
        return ctx.default_return_type
    return _solve_reshape(ctx, ctx.type, pairs)


def reshape_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals_expanded(ctx)
    if pairs is None:
        return ctx.default_return_type
    if len(pairs) < 2:
        shape_pair = _formal_pair(ctx, "shape")
        if shape_pair is not None and not _is_none_type(shape_pair[0]):
            pairs = pairs + [shape_pair]
    if len(pairs) < 2:
        # First positional may itself be spelled as a= keyword.
        first = _formal_pair(ctx, "a")
        if first is not None and pairs:
            pairs = [first] + pairs[1:]
        elif first is not None:
            pairs = [first]
        if len(pairs) < 2:
            return ctx.default_return_type
    return _solve_reshape(ctx, pairs[0][0], pairs[1:])


def transpose_method_hook(ctx: MethodContext) -> Type:
    pairs = _all_positionals_expanded(ctx)
    parts = _movable_parts(ctx.type)
    if parts is not None:
        dims, dtype = parts
        # `x.transpose(*axes)` of a list of axes is an order numty cannot read.
        return _axes_moved(ctx, dims, dtype) if pairs is None else _solve_transpose(ctx, dims, dtype, pairs)
    split = _unpack_shape(ctx.type)
    if split is None:
        return ctx.default_return_type
    (prefix, unpack, suffix), dtype = split
    return _solve_transpose_unpack(ctx, prefix, unpack, suffix, dtype, pairs or [])


def _list_of_arrays_parts(
    ctx: FunctionContext | MethodContext, tp: Type
) -> tuple[list[int | Type], Type] | None:
    """A `list[...]` of arrays of one shape, as `np.array` reads it (issue 421).

    One axis of unknown length in front of the item's shape.
    """
    from numty_plugin import _fresh_unknown
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or proper.type.fullname != "builtins.list" or len(proper.args) != 1:
        return None
    item = _ndarray_parts(proper.args[0])
    if item is None:
        return None
    return [_fresh_unknown(ctx, "transpose", 0), *item[0]], item[1]


def transpose_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals_expanded(ctx)
    if pairs is None:
        return ctx.default_return_type
    if not pairs:
        first = _formal_pair(ctx, "a")
        if first is None:
            return ctx.default_return_type
        pairs = [first]
    parts = _movable_parts(pairs[0][0]) or _list_of_arrays_parts(ctx, pairs[0][0])
    if parts is None:
        split = _unpack_shape(pairs[0][0])
        if split is None:
            if _has_unknown_shape(pairs[0][0]):
                # Transposing an unknown shape leaves it unknown. The
                # stubs' answer may instead be a shape mypy took from the
                # assignment's type context (t: A = np.transpose(
                # np.transpose(x))), which an outer transpose would then
                # reverse into a false error.
                return pairs[0][0]
            return ctx.default_return_type
        (prefix, unpack, suffix), dtype = split
        return _solve_transpose_unpack(ctx, prefix, unpack, suffix, dtype, pairs[1:])
    dims, dtype = parts
    rest = pairs[1:]
    if not rest:
        axes_pair = _formal_pair(ctx, "axes")
        if axes_pair is not None and not _is_none_type(axes_pair[0]):
            axes = _int_shape_from_arg(axes_pair[0], axes_pair[1])
            if axes is None:
                return ctx.default_return_type
            return _apply_permutation(ctx, dims, dtype, axes)
        return _apply_permutation(ctx, dims, dtype, list(reversed(range(len(dims)))))
    if len(rest) > 1:
        folded: list[int] = []
        for tp, expr in rest:
            value = _fold_int(expr) if expr is not None else None
            if value is None:
                value = _int_value(tp)
            if value is None:
                return ctx.default_return_type
            folded.append(value)
        return _apply_permutation(ctx, dims, dtype, folded)
    tp, expr = rest[0]
    if _is_none_type(tp):
        return _apply_permutation(ctx, dims, dtype, list(reversed(range(len(dims)))))
    if isinstance(expr, (TupleExpr, ListExpr)) or (
        expr is None and isinstance(get_proper_type(tp), TupleType)
    ):
        axes = _int_shape_from_arg(tp, expr)
        if axes is None:
            return ctx.default_return_type
        return _apply_permutation(ctx, dims, dtype, axes)
    return ctx.default_return_type


def _swapaxes_solve(
    ctx: FunctionContext | MethodContext,
    dims: list[int | Type],
    dtype: Type,
    axis1: int,
    axis2: int,
) -> Type:
    shape, held = _carry(dims)
    out = _rule_dims(_sr.swapaxes(shape, axis1, axis2), held)
    if isinstance(out, Refusal):
        first = _normalized_axis(axis1, len(dims)) is None
        _fail_axis_refusal(ctx, "swapaxes", out, [axis1, axis2], dims, "swapaxes axis1" if first else "swapaxes axis2")
        return ctx.default_return_type
    return _axes_moved(ctx, dims, dtype) if out is None else _ndarray_type(ctx, out, dtype)


def swapaxes_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) < 3 and not _picture_complete(ctx, "a"):
        return ctx.default_return_type
    found = [
        pairs[i] if len(pairs) > 2 else _formal_pair(ctx, name) or (pairs[i] if len(pairs) > i else None)
        for i, name in enumerate(("a", "axis1", "axis2"))
    ]
    parts = None if found[0] is None else _parts_or_unpack(found[0][0]) or _unknown_axis_parts(found[0][0])
    ax1, ax2 = _int_or_none(found[1]), _int_or_none(found[2])
    if parts is None or not isinstance(ax1, int) or not isinstance(ax2, int):
        return ctx.default_return_type
    return _swapaxes_solve(ctx, *parts, ax1, ax2)


def swapaxes_method_hook(ctx: MethodContext) -> Type:
    parts = _parts_or_unpack(ctx.type) or _unknown_axis_parts(ctx.type)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    axes = [_int_or_none(pair) for pair in _all_positionals(ctx)]
    if len(axes) != 2 or not isinstance(axes[0], int) or not isinstance(axes[1], int):
        return _axes_moved(ctx, dims, dtype)
    return _swapaxes_solve(ctx, dims, dtype, axes[0], axes[1])


def _parse_shape_like(pair: tuple[Type, Expression | None] | None) -> list[int] | None:
    if pair is None:
        return None
    return _int_shape_from_arg(pair[0], pair[1])


def _one_axis(pair: tuple[Type, Expression | None] | None, axes: list[int]) -> bool:
    """Whether an axes argument is one int, not a sequence of them."""
    if pair is None or len(axes) != 1:
        return False
    proper = get_proper_type(pair[0])
    if isinstance(proper, LiteralType):
        proper = proper.fallback
    return isinstance(proper, Instance) and proper.type.fullname == "builtins.int"


def moveaxis_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    # source and destination: formal names source, destination
    src_pair = _formal_pair(ctx, "source")
    dst_pair = _formal_pair(ctx, "destination")
    if src_pair is None and len(pairs) > 1:
        src_pair = pairs[1]
    if dst_pair is None and len(pairs) > 2:
        dst_pair = pairs[2]
    src_list = _parse_shape_like(src_pair)
    dst_list = _parse_shape_like(dst_pair)
    # One axis written as an int goes to the rule as one: MLX takes no sequence.
    one = (_one_axis(src_pair, src_list or []), _one_axis(dst_pair, dst_list or []))

    def solve(tp: Type) -> Type:
        return _moveaxis_one(ctx, tp, src_list, dst_list, one)

    tp = _members_with_axes(pairs[0][0], [*(src_list or []), *(dst_list or [])])
    return _distribute_solve([tp], solve) or solve(tp)


def _members_with_axes(tp: Type, axes: list[int]) -> Type:
    """A union without the members too short for `axes`, unless all are: the call raises for those alone.

    `np.moveaxis(v, 2, 0)` of an `(N, M, K) | (N, M)` array stands under a
    test of its rank, which may be one mypy does not narrow by (`v.ndim > 2`).
    """
    fitting: list[Type] = []
    for member in _union_members(tp) or []:
        parts = _parts_or_unpack(member) or _unknown_axis_parts(member)
        rank = None if parts is None or _has_unpack(parts[0]) else len(parts[0])
        if rank is None or all(-rank <= ax < rank for ax in axes):
            fitting.append(member)
    return UnionType.make_union(fitting) if fitting else tp


def _moveaxis_one(
    ctx: FunctionContext, tp: Type, src_list: list[int] | None, dst_list: list[int] | None, one: tuple[bool, bool]
) -> Type:
    parts = _parts_or_unpack(tp) or _unknown_axis_parts(tp)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    if src_list is None or dst_list is None:
        return _axes_moved(ctx, dims, dtype)
    shape, held = _carry(dims)
    src: int | tuple[int, ...] = src_list[0] if one[0] else tuple(src_list)
    dst: int | tuple[int, ...] = dst_list[0] if one[1] else tuple(dst_list)
    out = _rule_dims(_sr.moveaxis(shape, src, dst), held)
    if isinstance(out, Refusal):
        if out.kind == "moveaxis-one-axis":
            ctx.api.fail("MLX's moveaxis moves one axis: pass an int as source and destination", ctx.context,
                         code=NUMTY_AXIS)
            return ctx.default_return_type
        if out.kind == "axis-out-of-range":
            # Report the argument the axis came from: the rule reads the
            # sources first.
            in_source = any(_normalized_axis(ax, len(dims)) is None for ax in src_list)
            _fail_axis(ctx, "moveaxis source axis" if in_source else "moveaxis destination axis", out.axis, dims)
        else:
            ctx.api.fail(
                f"moveaxis source {tuple(src_list)} and destination {tuple(dst_list)} "
                f"must have same length and no duplicates",
                ctx.context,
                code=NUMTY_AXIS,
            )
        return ctx.default_return_type
    return _axes_moved(ctx, dims, dtype) if out is None else _ndarray_type(ctx, out, dtype)


def rollaxis_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    axis_pair = _formal_pair(ctx, "axis")
    if axis_pair is None and len(pairs) > 1:
        axis_pair = pairs[1]
    start_pair = _formal_pair(ctx, "start")
    if start_pair is None and len(pairs) > 2:
        start_pair = pairs[2]
    ax_val = _int_or_none(axis_pair)

    def solve(tp: Type) -> Type:
        return _rollaxis_one(ctx, tp, ax_val, start_pair)

    tp = _members_with_axes(pairs[0][0], [ax_val] if isinstance(ax_val, int) else [])
    return _distribute_solve([tp], solve) or solve(tp)


def _rollaxis_one(
    ctx: FunctionContext, tp: Type, ax_val: int | str | None, start_pair: tuple[Type, Expression | None] | None
) -> Type:
    parts = _parts_or_unpack(tp) or _unknown_axis_parts(tp)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    if not isinstance(ax_val, int) or _has_unpack(dims):
        return _axes_moved(ctx, dims, dtype)
    ndim = len(dims)
    norm_ax = _check_axis(ctx, "rollaxis axis", ax_val, dims, ndim)
    if norm_ax is None:
        return ctx.default_return_type
    if start_pair is None:
        start = 0
    else:
        s_val = _int_or_none(start_pair)
        if not isinstance(s_val, int):
            return _axes_moved(ctx, dims, dtype)
        start = s_val
    # start can be 0..ndim inclusive, normalized with ndim
    if start < 0:
        norm_start = start + ndim
    else:
        norm_start = start
    if not 0 <= norm_start <= ndim:
        _fail_axis(ctx, "rollaxis start", start, dims, ndim)
        return ctx.default_return_type
    # As numpy: remove the axis, then insert it at `start`, one place back past its own.
    remaining = [d for i, d in enumerate(dims) if i != norm_ax]
    ins = norm_start - 1 if norm_start > norm_ax else norm_start
    out = remaining[:ins] + [dims[norm_ax]] + remaining[ins:]
    return _ndarray_type(ctx, out, dtype)


def _matrix_transpose_solve(
    ctx: FunctionContext | MethodContext | AttributeContext, dims: list[int | Type], dtype: Type
) -> Type:
    default = ctx.default_attr_type if isinstance(ctx, AttributeContext) else ctx.default_return_type
    if len(dims) < 2 and not _has_unpack(dims):
        ctx.api.fail(
            f"matrix_transpose requires rank >= 2, got shape {_dims_str(dims)}",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return default
    # The last two axes swapped, also after a `*Ts` (issue 411).
    shape, held = _carry(dims)
    # The Array API has no `swapaxes`, so its rules answer none: moving the last axis one back is the same swap.
    out = _rule_dims(_sr.moveaxis(shape, -1, -2) if LIB.strict else _sr.swapaxes(shape, -2, -1), held)
    return _ndarray_type(ctx, out, dtype) if isinstance(out, list) else default


def matrix_transpose_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _parts_or_unpack(pairs[0][0]) or _unknown_axis_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    return _matrix_transpose_solve(ctx, dims, dtype)


def mt_attribute_hook(ctx: AttributeContext) -> Type:
    parts = _movable_parts(ctx.type) or _parts_or_unpack(ctx.type)
    if parts is None:
        return ctx.default_attr_type
    dims, dtype = parts
    return _matrix_transpose_solve(ctx, dims, dtype)


def permute_dims_function_hook(ctx: FunctionContext) -> Type:
    # permute_dims is alias to transpose: first arg array, second optional axes
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _movable_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    # axes as second positional or as the keyword
    axes_pair = _formal_pair(ctx, "axes")
    if axes_pair is None and len(pairs) > 1:
        axes_pair = pairs[1]
    if axes_pair is None or _is_none_type(axes_pair[0]):
        # No axes: reverse
        return _ndarray_type(ctx, list(reversed(dims)), dtype)
    axes = _int_shape_from_arg(axes_pair[0], axes_pair[1])
    if axes is None:
        return ctx.default_return_type
    return _apply_permutation(ctx, dims, dtype, axes)


def squeeze_method_hook(ctx: MethodContext) -> Type:
    parts = _ndarray_parts(ctx.type)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    # mypy calls the hook per member of a union receiver: `np.asarray(s).squeeze()`
    # of `float | F64[n] | F64[n, n]` (statsmodels) is narrowed on `.ndim`
    # afterwards, which numty does not follow, so a member keeps main's answer.
    callee = getattr(ctx.context, "callee", None)
    receiver = getattr(callee, "expr", None)
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    whole = lookup(receiver) if lookup is not None and isinstance(receiver, Expression) else None
    names = whole is None or not isinstance(get_proper_type(whole), UnionType)
    return _solve_squeeze(ctx, dims, dtype, _parse_axis_arg(_formal_pair(ctx, "axis")), names)


def squeeze_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    axis = _parse_axis_arg(_formal_pair(ctx, "axis"))

    def member(tp: Type) -> Type:
        parts = _ndarray_parts(tp)
        if parts is None:
            return ctx.default_return_type
        return _solve_squeeze(ctx, parts[0], parts[1], axis)

    # A union of arrays (`F64[N, N] | F64[N, 1]`) is squeezed per member,
    # as `s.squeeze()` is (issue 581): `(N, N) | (N,)`.
    if _union_members(pairs[0][0]) is not None:
        dist = _distribute_solve([pairs[0][0]], member)
        if dist is not None:
            return dist
    return member(pairs[0][0])


def expand_dims_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _parts_or_unpack(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    return _solve_expand_dims(ctx, dims, dtype, _parse_axis_arg(_formal_pair(ctx, "axis")))


def _mixed_result(result: Type, *operands: Type) -> Type:
    """A contraction's result over mixed operands, see _operand_parts.

    Its literal dims are solved and stay. A plain `int` dim lands where a
    mixed operand of the same rank had a literal only when it is another
    operand's dynamic size ((n, 3) by (3, k) is (n, k)), and nothing
    proves k is not 3: that dim goes unknown, as the stubs' answers do
    in _guard_mixed, so x = np.dot(x, w) keeps fitting x.
    """
    arrays = [a for t in operands for a in _ndarrays_in(t)]
    if not any(_is_mixed_shape(a) for a in arrays):
        return result
    return _widen_literal_dims(result, _literal_positions(arrays), literals=False)


def _positionals_only(ctx: FunctionContext | MethodContext) -> bool:
    """True when every actual is positional: nothing hides behind keywords."""
    return all(kind == ARG_POS for kinds in ctx.arg_kinds for kind in kinds)


def _picture_complete(ctx: FunctionContext | MethodContext, first: str) -> bool:
    """True when every actual is visible to the hook.

    Overload fallback erases formal names, so keyword actuals become
    unreadable; a mixed call under erasure bails instead of misreading.
    All-positional calls are always fully visible.
    """
    if _positionals_only(ctx):
        return True
    return _formal_pair(ctx, first) is not None


def _int_or_none(pair: tuple[Type, Expression | None] | None) -> int | None | str:
    """A folded int, None when absent/None, 'bail' when unprovable."""
    if pair is None:
        return None
    tp, expr = pair
    if _is_none_type(tp):
        return None
    value = _int_value(tp)
    if value is None and expr is not None:
        value = _fold_int(expr)
    return value if value is not None else "bail"


def _check_unique_axes(
    ctx: FunctionContext | MethodContext, dims: list[int | Type], axes: list[int], op: str
) -> bool:
    """True when the in-range axes name distinct dims, else a loud error."""
    seen: list[int] = []
    for ax in axes:
        norm = _normalize_axis(ax, len(dims))
        if norm is None:
            continue
        if norm in seen:
            _fail_duplicate_axis(ctx, op, ax, axes, dims)
            return False
        seen.append(norm)
    return True


def _ndarrays_in(tp: Type, seen: set[TypeAliasType] | None = None) -> Iterator[Instance]:
    """Every ndarray type in tp, through unions, tuples and generics.

    A recursive alias (JSON = dict[str, "JSON"] | list["JSON"] | int) is
    walked once: seen holds the ones already being expanded.
    """
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        # One set for the whole walk, shared by sibling branches too: an
        # alias met again anywhere (not only below itself) is skipped.
        # That only drops repeats, since an alias always expands to the
        # same ndarrays, and the callers ask whether one exists.
        seen = set() if seen is None else seen
        if tp in seen:
            return
        seen.add(tp)
    proper = get_proper_type(tp)
    if isinstance(proper, (UnionType, TupleType)):
        for item in proper.items:
            yield from _ndarrays_in(item, seen)
    elif isinstance(proper, Instance):
        if _is_array_class(proper.type.fullname):
            yield proper
        else:
            for arg in proper.args:
                yield from _ndarrays_in(arg, seen)


def _is_mixed_shape(arr: Instance) -> bool:
    """A shape with both a Literal dim and a plain `int` one (a builder's
    mixed result, see _builder_shape)."""
    shape = get_proper_type(arr.args[0]) if arr.args else None
    if not isinstance(shape, TupleType):
        return False
    items = [get_proper_type(i) for i in shape.items]
    return any(isinstance(i, LiteralType) for i in items) and any(
        isinstance(i, Instance) and i.type.fullname == INT_FULLNAME for i in items
    )


def _is_plain_int(d: int | Type) -> bool:
    """A plain `int` dim (dynamic size) from _mixed_parts."""
    return isinstance(d, Instance) and d.type.fullname == INT_FULLNAME


def _movable_parts(tp: Type) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) for ops that only move axes around (transposes).

    Those never read a size, so an axis of unknown size (`Any`, as a
    dynamic reshape leaves) moves like any other. Without this the
    stubs answer: `.T` and `transpose` return Self there, the shape
    unreversed.
    """
    parts = _ndarray_parts(tp) or _mixed_parts(tp)
    if parts is not None:
        return parts
    proper = get_proper_type(tp)
    if not (
        isinstance(proper, Instance)
        and _is_array_class(proper.type.fullname)
        and len(proper.args) == 2
    ):
        return None
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType):
        return None
    dims: list[int | Type] = []
    for item in shape.items:
        value = _dim_value(item)
        plain = get_proper_type(item)
        if value is not None:
            dims.append(value)
        elif isinstance(plain, Instance) and plain.type.fullname == INT_FULLNAME:
            dims.append(plain.copy_modified(last_known_value=None))
        elif isinstance(plain, AnyType):
            dims.append(plain)
        elif (whole := _union_dim_int(plain)) is not None:
            dims.append(whole)
        else:
            return None
    return dims, proper.args[1]


def _known_rank_parts(tp: Type) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of a shape with a dynamic (`int`) or unknown (`Any`) dim.

    For the broadcast of two arrays: the rank is known, so the result
    keeps it and each axis that is not provable becomes a fresh unknown
    (issue #227 for `int`, issue #249 for `Any`: a call of a shape-generic
    function with an unknown-shape argument gives `Any` dims, issue #218).
    """
    parts = _movable_parts(tp)
    if parts is None:
        return None
    for d in parts[0]:
        if isinstance(d, int):
            continue
        if _is_plain_int(d) or isinstance(get_proper_type(d), AnyType):
            return parts
    return None


def _unknown_axis_parts(tp: Type) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of a shape with an axis of unknown (`Any`) or dynamic (`int`) size.

    For ops that drop or move axes, or shift one axis's size, without
    reading the others. The stubs' answer there is wrong: Self for
    swapaxes and moveaxis (the shape unmoved), a signed dtype for `sum`
    of uint8, and on a mixed shape (int, 3) a literal left on the wrong
    axis. Each dim moves with its axis (issue #187), as for `.T`.
    """
    return _movable_parts(tp)


def _mixed_parts(tp: Type, partner: bool = False) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of a mixed-shape ndarray, plain `int` dims as types.

    Only for ops that move dims without reading them (transposes) or
    that only pass dims through and treat a plain `int` as matching
    anything (matmul/dot, see _matmul_inner): the rest of the solver
    keeps bailing on int dims via _ndarray_parts. partner also accepts
    a shape with no Literal dim, for the other operand of a mixed one.
    """
    proper = get_proper_type(tp)
    if not (
        isinstance(proper, Instance)
        and _is_array_class(proper.type.fullname)
        and len(proper.args) == 2
        and (partner or _is_mixed_shape(proper))
    ):
        return None
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType):
        return None
    dims: list[int | Type] = []
    for item in shape.items:
        value = _dim_value(item)
        plain = get_proper_type(item)
        if value is not None:
            dims.append(value)
        elif isinstance(plain, Instance) and plain.type.fullname == INT_FULLNAME:
            dims.append(plain.copy_modified(last_known_value=None))
        else:
            return None
    return dims, proper.args[1]


def _literal_positions(arrays: list[Instance]) -> dict[int, set[int]]:
    """Per rank, the axes where some mixed array has a Literal dim."""
    out: dict[int, set[int]] = {}
    for arr in arrays:
        if not _is_mixed_shape(arr):
            continue
        shape = get_proper_type(arr.args[0])
        assert isinstance(shape, TupleType)
        axes = out.setdefault(len(shape.items), set())
        axes.update(
            k for k, i in enumerate(shape.items) if isinstance(get_proper_type(i), LiteralType)
        )
    return out


def _widen_literal_dims(
    tp: Type, int_axes: dict[int, set[int]] | None = None, literals: bool = True
) -> Type:
    """tp with every Literal dim of its ndarray shapes made unknown (Any).

    Any rather than int: a widened dim must still fit wherever the
    literal was expected (np.diff(x, axis=0) returned as x's
    tuple[int, Literal[3]] type), since unknown is not an error. A
    plain `int` dim goes unknown too where int_axes (rank -> axes, see
    _literal_positions) says a mixed operand of the same rank had a
    literal there: np.resize(x, x.shape) answers tuple[int, int] for x's
    tuple[int, Literal[3]], which would not fit x again. A recursive
    alias is left as is: it cannot be rebuilt widened, and expanding it
    would not terminate. literals=False widens only those int dims, for
    a result the plugin solved itself (_mixed_result).
    """
    if isinstance(tp, TypeAliasType) and tp.is_recursive:
        return tp
    proper = get_proper_type(tp)
    if isinstance(proper, UnionType):
        return UnionType.make_union(
            [_widen_literal_dims(i, int_axes, literals) for i in proper.items]
        )
    if isinstance(proper, TupleType):
        return proper.copy_modified(
            items=[_widen_literal_dims(i, int_axes, literals) for i in proper.items]
        )
    if not isinstance(proper, Instance):
        return tp
    if _is_array_class(proper.type.fullname) and len(proper.args) == 2:
        shape = get_proper_type(proper.args[0])
        if isinstance(shape, TupleType):
            axes = (int_axes or {}).get(len(shape.items), set())
            items: list[Type] = [
                AnyType(TypeOfAny.explicit)
                if (literals and isinstance(i, LiteralType)) or (k in axes and _is_plain_int(i))
                else i
                for k, i in enumerate(map(get_proper_type, shape.items))
            ]
            shape = shape.copy_modified(items=items)
        return proper.copy_modified(args=[shape, proper.args[1]])
    return proper.copy_modified(
        args=[_widen_literal_dims(a, int_axes, literals) for a in proper.args]
    )


def _exact_element(
    ctx: FunctionContext | MethodContext, base: str, size: int
) -> Type | None:
    """base[_NBit] for a known byte size, else None when the tag won't load.

    Complex takes the component tag twice (complex64 is
    complexfloating[_32Bit, _32Bit]).
    """
    twice = base == "numpy.complexfloating"
    tag = _NBIT_TAG_BY_BYTES.get(size // 2 if twice else size)
    if tag is None:
        return None
    modules = getattr(ctx.api, "modules", None) or {}
    for module in _NBIT_MODULES:
        try:
            mod = modules.get(module)
            node = mod.names.get(tag) if mod is not None else None
            info = node.node if node is not None else None
            if info is None or not hasattr(info, "fullname"):
                continue
            bit = Instance(info, [])
            return ctx.api.named_generic_type(base, [bit, bit] if twice else [bit])
        except Exception:
            _swallowed(ctx, "_exact_element")
            continue
    return None


def _construct_dtype(ctx: FunctionContext | MethodContext, name: str) -> Type | None:
    """A dtype[...] Instance for a promotion result, else None to bail.

    Most numpy scalar names are type aliases, which named_generic_type
    rejects (it asserts on TypeAlias). Reusable inputs keep their exact
    dtype; anything else builds the base with the exact bit-width tag
    (falling back to Any bits when the stub-only tag class won't load).
    Never crashes: failure means bail.
    """
    try:
        if name in ("numpy.float64", "numpy.complex128"):
            element: Type = ctx.api.named_generic_type(name, [])
        elif name == "numpy.bool":
            element = ctx.api.named_generic_type(
                name, [ctx.api.named_generic_type("builtins.bool", [])]
            )
        else:
            base = _DTYPE_BASE.get(name)
            if base is None:
                return None
            element = _exact_element(ctx, base, _DTYPE_INFO[name][1])
            if element is None:
                any_arg = AnyType(TypeOfAny.explicit)
                try:
                    element = ctx.api.named_generic_type(base, [any_arg])
                except AssertionError:
                    element = ctx.api.named_generic_type(base, [any_arg, any_arg])
        return ctx.api.named_generic_type(DTYPE_FULLNAME, [element])
    except AssertionError:
        return None


def _is_numpy_scalar(tp: Type) -> bool:
    """A numpy scalar type of any width: `np.float32`, `floating[Any]`, `np.integer`."""
    proper = get_proper_type(tp)
    return isinstance(proper, Instance) and any(base.fullname == "numpy.generic" for base in proper.type.mro)


def _scalar_of_dtype(dtype: Type) -> Type | None:
    """The element type of a dtype[...], else None.

    This is the numpy scalar Instance of the dtype. For `object_` it is
    `Any`: an element of an object array is the Python object that the
    array holds, not an `np.object_` (issue #250, as in the numpy stubs).
    """
    proper = get_proper_type(dtype)
    if isinstance(proper, Instance) and proper.args:
        inner = get_proper_type(proper.args[0])
        if isinstance(inner, Instance):
            if inner.type.fullname == "numpy.object_":
                return AnyType(TypeOfAny.implementation_artifact)
            return inner
        if isinstance(inner, TypeVarType) and _is_numpy_scalar(inner.upper_bound):
            # `dtype[PT]`, PT bound by a numpy scalar type: an element is
            # a PT (issue 362).
            return inner
    return None
