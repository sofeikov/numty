"""numpy.einsum hooks (Phase 3, #197). Top-level imports go to earlier
layers only (tests/test_layout.py, _LAYERS). _parse_einsum_term is pure (local);
NUMTY_* come from _errors.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ._errors import NUMTY_AXIS, NUMTY_BROADCAST, NUMTY_SHAPE, _swallowed
from ._limits import MAX_EINSUM_SUBSCRIPTS, MAX_OPERANDS, MAX_RANK
from ._memo import expression_type
from ._types import (
    _dim_eq, _dim_str, _dims_provably_ne, _mask_counts_differ, _named_sizes_differ, _names_enabled,
    _ndarray_parts, _ndarray_type, _parts_or_unpack, _report_mask_names, _report_names,
)
from ._reshape import (
    _all_positionals_expanded, _dims_str, _formal_pair, _is_plain_int, _known_rank_parts, _promote_all,
    _scalar_of_dtype,
)

if TYPE_CHECKING:
    from mypy.errorcodes import ErrorCode
    from mypy.nodes import CallExpr, Expression, StrExpr
    from mypy.plugin import FunctionContext, FunctionSigContext
    from mypy.types import CallableType, FunctionLike, Type

# Runtime-only (bodies check isinstance / read arg kinds).
from mypy.nodes import ARG_NAMED, ARG_POS, ARG_STAR, CallExpr, StrExpr
from mypy.types import AnyType, CallableType, Type, TypeOfAny, TypeVarTupleType, UnpackType, get_proper_type


def _open_size(d: int | Type) -> bool:
    """A plain `int` or `Any` size: its value is not known (issue 413)."""
    return not isinstance(d, int) and (_is_plain_int(d) or isinstance(get_proper_type(d), AnyType))


def _parse_einsum_term(term: str) -> tuple[list[str], list[str], bool] | None:
    """(leading labels, trailing labels, has_ellipsis) for one operand.

    The ellipsis covers the middle dims; without one, leading holds every
    label and trailing is empty. None when malformed: bail, never error.
    """
    if term.count("...") > 1:
        return None
    if "..." in term:
        pre, post = term.split("...")
        if "." in pre or "." in post:
            return None
    else:
        if "." in term:
            return None
        pre, post = term, ""
    labels = list(pre + post)
    if any(c in ",->" or c.isspace() for c in labels):
        return None
    return list(pre), list(post), "..." in term


def einsum_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals_expanded(ctx)
    if pairs is None:
        return ctx.default_return_type
    if not pairs:
        return ctx.default_return_type
    _, eq_expr = pairs[0]
    if not isinstance(eq_expr, StrExpr):
        return ctx.default_return_type
    # An explicit dtype or out means the caller controls the result shape.
    if _formal_pair(ctx, "dtype") is not None:
        return ctx.default_return_type
    if _formal_pair(ctx, "out") is not None:
        return ctx.default_return_type
    parts: list[tuple[list[int | Type], Type]] = []
    for tp, _ in pairs[1:]:
        part = _ndarray_parts(tp) or _known_rank_parts(tp) or _parts_or_unpack(tp)
        if part is None:
            return ctx.default_return_type
        parts.append(part)
    out_dims, problem = _einsum_solve([dims for dims, _ in parts], eq_expr.value, ctx)
    if problem is not None:
        msg, code = problem
        ctx.api.fail(msg, ctx.context, code=code)
        return ctx.default_return_type
    if out_dims is None:
        return ctx.default_return_type
    dtype = _promote_all(ctx, [dtype for _, dtype in parts])
    if dtype is None:
        return ctx.default_return_type
    if not out_dims:
        # A full contraction (a trace, a dot of vectors) is a numpy scalar, as numpy returns it.
        scalar = _scalar_of_dtype(dtype)
        return scalar if scalar is not None else ctx.default_return_type
    return _ndarray_type(ctx, out_dims, dtype)


def _same_ts_dims(a: list[int | Type], b: list[int | Type]) -> bool:
    """Whether two lists of sizes are the same, `*Ts` matched by its TypeVarTuple."""
    def same(x: int | Type, y: int | Type) -> bool:
        if isinstance(x, UnpackType) and isinstance(y, UnpackType):
            tx, ty = get_proper_type(x.type), get_proper_type(y.type)
            return isinstance(tx, TypeVarTupleType) and isinstance(ty, TypeVarTupleType) and tx.fullname == ty.fullname
        return not isinstance(x, UnpackType) and not isinstance(y, UnpackType) and _dim_eq(x, y)
    return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))


def _einsum_solve(
    shapes: list[list[int | Type]],
    subscripts: str,
    ctx: FunctionContext | None,
) -> tuple[list[int | Type] | None, tuple[str, ErrorCode] | None]:
    """The result dims of an einsum, or the error it certainly raises.

    (dims, None) on success, (None, (message, code)) when the
    subscripts and shapes provably disagree, (None, None) to bail. With
    ctx None (the signature hook's dry run) nothing is reported or
    minted: an ellipsis broadcast that is not provable bails instead.
    """
    from numty_plugin import _broadcast_result
    if (
        len(subscripts) > MAX_EINSUM_SUBSCRIPTS
        or len(shapes) > MAX_OPERANDS
        or any(len(s) > MAX_RANK for s in shapes)
    ):
        return None, None
    equation = "".join(subscripts.split())
    if equation.count("->") > 1:
        return None, None
    explicit = "->" in equation
    lhs, rhs = equation.split("->") if explicit else (equation, None)
    terms = lhs.split(",")
    if len(terms) != len(shapes):
        return None, (
            f"einsum subscripts describe {len(terms)} operand(s) but "
            f"{len(shapes)} array(s) given",
            NUMTY_SHAPE,
        )
    label_size: dict[str, int | Type] = {}
    label_first_operand: dict[str, int] = {}
    label_first_dims: dict[str, list[int | Type]] = {}
    counts: dict[str, int] = {}
    ell_inputs: list[list[int | Type]] = []
    undecided = False
    for oi, (dims, term) in enumerate(zip(shapes, terms)):
        parsed = _parse_einsum_term(term)
        if parsed is None:
            return None, None
        pre, post, has_ell = parsed
        ts_at = [k for k, d in enumerate(dims) if isinstance(d, UnpackType)]
        if ts_at and not (has_ell and len(pre) <= ts_at[0] < len(dims) - len(post)):
            # `*Ts` is read only inside the ellipsis (issue 411).
            return None, None
        if has_ell:
            if len(dims) < len(pre) + len(post):
                return None, (
                    f"einsum subscript '{term}' needs at least "
                    f"{len(pre) + len(post)} dimensions but operand has "
                    f"shape {_dims_str(dims)}",
                    NUMTY_SHAPE,
                )
            head = dims[: len(pre)]
            tail = dims[len(dims) - len(post) :] if post else []
            ell_inputs.append(dims[len(pre) : len(dims) - len(post) if post else len(dims)])
            bound = list(zip(pre + post, head + tail))
        else:
            if len(pre) != len(dims):
                return None, (
                    f"einsum subscript '{term}' has {len(pre)} labels but "
                    f"operand has rank {len(dims)} (shape {_dims_str(dims)})",
                    NUMTY_SHAPE,
                )
            bound = list(zip(pre, dims))
        bound_labels_seen: set[str] = set()
        for label, size in bound:
            counts[label] = counts.get(label, 0) + 1
            known = label_size.get(label)
            if known is None:
                label_size[label] = size
                label_first_operand[label] = oi
                label_first_dims[label] = list(dims)
            elif _open_size(known) or _open_size(size):
                # An `int` axis (issue 413): never a conflict, and the
                # other labels are still compared. The label is the
                # literal it meets (the `int` is that or 1); against a
                # name either may be the 1, so the size is not known.
                keep = (
                    size == 1
                    or (isinstance(known, int) and known != 1)
                    or (_open_size(known) and not isinstance(size, int))
                )
                if not keep:
                    label_size[label] = size
            elif not _dim_eq(known, size):
                if (
                    isinstance(known, int)
                    and isinstance(size, int)
                    and (known == 1 or size == 1)
                    and label_first_operand[label] != oi
                    and label not in bound_labels_seen
                ):
                    # A size-1 label broadcasts across operands
                    # (issue #62): keep the larger size. A repeated
                    # label within one operand ('ii' with (1, 3))
                    # still conflicts, as it does in numpy.
                    label_size[label] = max(known, size)
                elif (
                    (known == 1 or size == 1)
                    and label_first_operand[label] != oi
                    and label not in bound_labels_seen
                ):
                    # The same against a size that is not a literal
                    # (issue 413): `n` over (B, N, M) and (1, M, K) is B.
                    if known == 1:
                        label_size[label] = size
                elif (isinstance(known, int) and isinstance(size, int)) or _dims_provably_ne(known, size):
                    first_dims = label_first_dims.get(label, [])
                    return None, (
                        f"einsum label '{label}' has conflicting sizes: "
                        f"{_dim_str(known)} vs {_dim_str(size)} "
                        f"(shapes {_dims_str(first_dims)} vs {_dims_str(dims)})",
                        NUMTY_SHAPE,
                    )
                else:
                    # Symbolic vs anything unprovable: bail out. Two
                    # different names on one label are the
                    # report (issue 326), as a matmul's inner pair is.
                    if ctx is not None:
                        first_dims = label_first_dims.get(label, [])
                        where = f"einsum label '{label}' (shapes {_dims_str(first_dims)} vs {_dims_str(dims)})"
                        _report_names(ctx, known, size, where)
                        _report_mask_names(ctx, known, size, where)
                    # The rest is still looked at: a later label or the
                    # ellipsis dims may never fit.
                    undecided = True
            bound_labels_seen.add(label)
    broadcast: list[int | Type] | None = None
    if any(isinstance(d, UnpackType) for edims in ell_inputs for d in edims):
        # Ellipsis dims holding `*Ts` (issue 411): the same dims in every
        # operand, `...` over `(*Ts, K)` and `(*Ts, K, K)`, else no answer.
        if not all(_same_ts_dims(ell_inputs[0], edims) for edims in ell_inputs[1:]):
            return None, None
        ell_inputs = ell_inputs[:1]
    for edims in ell_inputs:
        if broadcast is None:
            broadcast = edims
            continue
        out, cause = _broadcast_result(broadcast, edims, ctx)
        if cause is not None:
            return None, (f"einsum ellipsis dimensions cannot broadcast: {cause}", NUMTY_BROADCAST)
        if out is None:
            return None, None
        broadcast = out
    if undecided:
        return None, None
    ell_out = broadcast or []
    if not explicit:
        once = sorted(label for label, count in counts.items() if count == 1)
        out_dims = ell_out + [label_size[label] for label in once]
        return (None, None) if len(out_dims) > MAX_RANK else (out_dims, None)
    assert rhs is not None
    parsed = _parse_einsum_term(rhs)
    if parsed is None:
        return None, None
    pre, post, has_ell = parsed
    if not has_ell and ell_inputs:
        return None, (
            "einsum output omits the ellipsis dimensions present in the inputs",
            NUMTY_AXIS,
        )
    seen: set[str] = set()
    for label in pre + post:
        if label in seen:
            return None, (f"einsum output subscript '{label}' appears more than once", NUMTY_AXIS)
        seen.add(label)
        if label not in label_size:
            return None, (f"einsum output subscript '{label}' never appeared in an input", NUMTY_AXIS)
    out_dims = [label_size[label] for label in pre] + ell_out + [label_size[label] for label in post]
    return (None, None) if len(out_dims) > MAX_RANK else (out_dims, None)


def _widen_operands(sig: CallableType) -> CallableType:
    """sig with Any for *operands, so mypy's fallback adds no arg-type errors."""
    for i, kind in enumerate(sig.arg_kinds):
        if kind == ARG_STAR:
            new_arg_types = list(sig.arg_types)
            new_arg_types[i] = AnyType(TypeOfAny.explicit)
            return sig.copy_modified(arg_types=new_arg_types)
    return sig


def _einsum_names_clash(ctx: FunctionSigContext, operand_exprs: list[Expression], terms: list[str]) -> bool:
    """Whether the function hook makes the names report (issue 326).

    One label over two different names (`ij,jk` on (M, K) and (M, K)),
    with `numty-names` on; the labels around an ellipsis too (`...j`
    on `(*Ts, K)`, issue 411). Anything unreadable: no.
    """
    if not _names_enabled(ctx):
        return False
    label_size: dict[str, int | Type] = {}
    for expr, term in zip(operand_exprs, terms):
        tp = expression_type(ctx.api, expr)
        part = _ndarray_parts(tp) or _known_rank_parts(tp) or _parts_or_unpack(tp)
        parsed = _parse_einsum_term(term)
        if part is None or parsed is None:
            return False
        pre, post, has_ell = parsed
        dims = part[0]
        if len(dims) < len(pre) + len(post) or (not has_ell and len(pre) != len(dims)):
            return False
        bound = list(zip(pre, dims)) + list(zip(post, dims[len(dims) - len(post):]))
        if any(isinstance(size, UnpackType) for _, size in bound):
            return False
        for label, size in bound:
            known = label_size.setdefault(label, size)
            if _named_sizes_differ(known, size) or _mask_counts_differ(known, size):
                return True
    return False


def _einsum_signature_hook(ctx: FunctionSigContext) -> FunctionLike:
    """Widen *operands to Any when the call certainly errors (#148, #335).

    The function hook reports the error, then mypy's fallback (the bool
    overload) adds one mechanical arg-type follow-on per operand,
    correct operands included. When a dry run of the solver
    (`_einsum_solve` without a ctx) finds the error the function hook
    will report, return Any for *operands so the fallback's arg check
    succeeds and only the single numty error remains. Every other call
    keeps the default signature.
    """
    try:
        sig = ctx.default_signature
        if not isinstance(sig, CallableType):
            return ctx.default_signature
        call = ctx.context
        if not isinstance(call, CallExpr) or not call.args:
            return ctx.default_signature
        eq_expr = call.args[0]
        if not isinstance(eq_expr, StrExpr) or call.arg_kinds[0] != ARG_POS:
            return ctx.default_signature
        # Only plain positional operands, as the function hook solves them;
        # dtype= or out= make it bail, so they keep the default too.
        if any(k != ARG_POS for k in call.arg_kinds[1:] if k != ARG_NAMED):
            return ctx.default_signature
        if any(name in ("dtype", "out") for name in call.arg_names):
            return ctx.default_signature
        operand_exprs = [a for a, k in zip(call.args[1:], call.arg_kinds[1:]) if k == ARG_POS]
        shapes: list[list[int | Type]] = []
        for expr in operand_exprs:
            try:
                tp = expression_type(ctx.api, expr)
            except Exception:
                _swallowed(ctx, "_einsum_signature_hook")
                return ctx.default_signature
            part = _ndarray_parts(tp) or _known_rank_parts(tp) or _parts_or_unpack(tp)
            if part is None:
                return ctx.default_signature
            shapes.append(list(part[0]))
        _, problem = _einsum_solve(shapes, eq_expr.value, None)
        if problem is not None:
            return _widen_operands(sig)
        # The dry run bails on two different names; the function hook makes
        # the names report there (issue 326), so widen for it too.
        terms = "".join(eq_expr.value.split()).split("->")[0].split(",")
        if _einsum_names_clash(ctx, operand_exprs, terms):
            return _widen_operands(sig)
        return ctx.default_signature
    except Exception:
        _swallowed(ctx, "_einsum_signature_hook")
        return ctx.default_signature
