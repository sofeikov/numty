"""A note under a shape report: the small edit after which the call fits.

When a broadcast, a matrix product, a concatenate or a stack is reported
and the place the result goes declares a shape (a declared return, an
annotated local, a parameter), shaperules' `repairs` is asked which
small edit of the operands gives that shape: an axis of size 1 added,
two axes swapped, an axis moved, an axis of size 1 dropped, or the two
factors of a product exchanged. A repair it gives is proven for every
size of the names. The note writes the first one as code, when the
operands are written as names: `s[..., None] in place of s gives (*Ts,
K), the declared shape`.

Top-level imports go to earlier layers only (tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

from collections.abc import Sequence

from mypy.errors import ErrorInfo
from mypy.nodes import (
    CallExpr, ComparisonExpr, Expression, FuncItem, ListExpr, MemberExpr, MypyFile, NameExpr, OpExpr, TupleExpr, Var,
)
from mypy.plugin import FunctionContext, FunctionSigContext, MethodContext
from mypy.types import Instance, Type, UnionType, UnpackType, get_proper_type
from shaperules.outcome import UnsupportedArgument

from ._bindings import _walk_nodes
from ._guards import _site_facts
from ._library import LIB, NAMESPACE_FULLNAME
from ._rules import Dim, Run, _sr
from ._types import _dims_str, _named_size, _parts_or_unpack, _rule_size

_STANDARD_MODULES = frozenset({
    "array_api_strict", "array_api_compat.numpy", "array_api_compat.torch", "array_api_compat.cupy",
})


def _report_lists(ctx: FunctionContext | MethodContext) -> list[list[ErrorInfo]]:
    """The lists a new message can land in: the file's messages, then each held list, outermost first.

    mypy checks an operator or an overload with its messages held apart
    by a watcher, and adds the held ones when it keeps that check.
    """
    errors = ctx.api.msg.errors
    held = [w._filtered for w in getattr(errors, "_watchers", []) if getattr(w, "_filtered", None) is not None]
    return [errors.error_info_map.get(errors.file) or [], *held]


def _message_count(ctx: FunctionContext | MethodContext) -> tuple[int, ...]:
    """How many messages mypy holds, list by list: compared before and after a check, whether it reported one."""
    return tuple(len(found) for found in _report_lists(ctx))


def _newest_report(ctx: FunctionContext | MethodContext, before: tuple[int, ...]) -> ErrorInfo | None:
    """The newest message made since `before`, None when there is none."""
    lists = _report_lists(ctx)
    if len(lists) != len(before):
        return None
    for found, was in zip(reversed(lists), reversed(before)):
        if len(found) > was:
            return found[-1]
    return None


def _operand_exprs(ctx: FunctionContext | MethodContext | FunctionSigContext) -> list[Expression] | None:
    """The two operands of the operator or the call being checked, as written."""
    context = ctx.context
    if isinstance(context, OpExpr):
        return [context.left, context.right]
    if isinstance(context, ComparisonExpr) and len(context.operands) == 2:
        return list(context.operands)
    if isinstance(context, CallExpr) and len(context.args) >= 2:
        return list(context.args[:2])
    return None


def _item_exprs(ctx: FunctionContext | MethodContext) -> list[Expression] | None:
    """The items of the sequence a concatenate or a stack is given, as written."""
    context = ctx.context
    if isinstance(context, CallExpr) and context.args and isinstance(context.args[0], (ListExpr, TupleExpr)):
        return list(context.args[0].items)
    return None


def _operand_text(expr: Expression) -> str | None:
    """An operand as written, when it is a name or an attribute of one, else None."""
    if isinstance(expr, NameExpr):
        return expr.name
    if isinstance(expr, MemberExpr):
        base = _operand_text(expr.expr)
        return None if base is None else f"{base}.{expr.name}"
    return None


def is_namespace_type(tp: Type | None) -> bool:
    """Whether a type is `numty.array_api.Namespace`, or a union with it."""
    proper = get_proper_type(tp)
    if isinstance(proper, UnionType):
        return any(is_namespace_type(item) for item in proper.items)
    return isinstance(proper, Instance) and proper.type.fullname == NAMESPACE_FULLNAME


def namespace_name(scope: Sequence[object]) -> str | None:
    """The name code has for its Array API namespace, None when it shows none.

    Args:
        scope: The file and the functions around the code, outermost first.
    """
    for function in reversed(scope):
        if not isinstance(function, FuncItem):
            continue
        for argument in function.arguments:
            if is_namespace_type(argument.variable.type):
                return argument.variable.name
        for node in _walk_nodes(function):
            if isinstance(node, MemberExpr) and isinstance(node.expr, NameExpr):
                held = node.expr.node
                if is_namespace_type(held.type) if isinstance(held, Var) else (
                    isinstance(held, MypyFile) and held.fullname in _STANDARD_MODULES
                ):
                    return node.expr.name
    return None


def _edited(text: str, edit: _sr.Edit, xp: str | None) -> str | None:
    """An operand after one edit, as code of the library being checked.

    None for a function of an Array API namespace with no known name.
    """
    axes = edit.axes
    if LIB.strict:
        # The Array API has these as functions of `xp`, and takes a key that names every axis or has a `...`.
        if edit.kind == "add-axis" and axes[0] == -1:
            return f"{text}[..., None]"
        if xp is None:
            return None
        if edit.kind == "add-axis":
            return f"{xp}.expand_dims({text}, axis={axes[0]})"
        if edit.kind == "swap-axes":
            return f"{xp}.moveaxis({text}, ({axes[0]}, {axes[1]}), ({axes[1]}, {axes[0]}))"
        if edit.kind == "move-axis":
            return f"{xp}.moveaxis({text}, {axes[0]}, {axes[1]})"
        return f"{xp}.squeeze({text}, axis={axes[0]})"
    # torch and MLX take no NumPy array: `np.expand_dims` of a tensor raises.
    module = "jnp" if LIB.jax else "mx" if LIB.mlx else "np"
    if edit.kind == "add-axis":
        if axes[0] == -1:
            return f"{text}[..., None]"
        if axes[0] == 0:
            return f"{text}[None]"
        return f"{text}.unsqueeze({axes[0]})" if LIB.torch else f"{module}.expand_dims({text}, {axes[0]})"
    if edit.kind == "swap-axes":
        return f"{text}.swapaxes({axes[0]}, {axes[1]})"
    if edit.kind == "move-axis":
        if LIB.torch:
            return f"{text}.movedim({axes[0]}, {axes[1]})"
        return f"{module}.moveaxis({text}, {axes[0]}, {axes[1]})"
    return f"{text}.squeeze({axes[0]})"


def _expected_size(d: int | Type, held: dict[object, int | Type]) -> Dim | Run:
    """A size of the declared shape for `repairs`: what is not a literal or a name fits anything."""
    if isinstance(d, (int, UnpackType)) or _named_size(d):
        return _rule_size(d, held)
    return _sr.ANY


def _in_written_order(
    ctx: FunctionContext | MethodContext, dims: Sequence[Sequence[int | Type]], exprs: list[Expression]
) -> list[Expression] | None:
    """The operand expressions in the order of `dims`, or None when they cannot be paired.

    A reflected operator (`__radd__`) is checked with its operands the
    other way round from how they are written.
    """
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    if lookup is None or len(exprs) != len(dims):
        return None

    def shown(expr: Expression) -> str | None:
        tp = lookup(expr)
        parts = _parts_or_unpack(tp) if tp is not None else None
        return None if parts is None else _dims_str(list(parts[0]))

    written = [shown(expr) for expr in exprs]
    wanted = [_dims_str(list(shape)) for shape in dims]
    if written == wanted:
        return exprs
    if len(exprs) == 2 and written[::-1] == wanted:
        return exprs[::-1]
    return None


def _repair_note(
    ctx: FunctionContext | MethodContext,
    rule: str,
    dims: Sequence[Sequence[int | Type]],
    exprs: list[Expression] | None,
    before: tuple[int, ...],
    axis: int | None = 0,
) -> None:
    """Add the repair note under a report made since `before` (see the module docstring).

    Args:
        ctx: The hook's context; its type context is the declared shape.
        rule: The shaperules rule: broadcast, matmul, concatenate or stack.
        dims: The operands' sizes, in the order the rule takes them.
        exprs: The operands as written, None when they are not known.
        before: `_message_count` before the check.
        axis: The axis of a concatenate or a stack.
    """
    report = _newest_report(ctx, before)
    if exprs is None or report is None:
        return
    stack = getattr(getattr(ctx.api, "expr_checker", None), "type_context", None)
    declared = _parts_or_unpack(stack[-1]) if stack and stack[-1] is not None else None
    ordered = _in_written_order(ctx, dims, exprs) if declared is not None else None
    texts = [_operand_text(expr) for expr in ordered] if ordered is not None else []
    if declared is None or not texts or any(text is None for text in texts):
        return
    written = [text for text in texts if text is not None]
    held: dict[object, int | Type] = {}
    operands = [tuple(_rule_size(d, held) for d in shape) for shape in dims]
    expect = tuple(_expected_size(d, held) for d in declared[0])
    try:
        found = _sr.repairs(rule, operands, expect, axis=axis, facts=_site_facts())
    except (ValueError, UnsupportedArgument):
        return
    if not found or not found[0].edits:
        return
    edited = list(written)
    xp = namespace_name(getattr(getattr(ctx.api, "scope", None), "stack", ())) if LIB.strict else None
    for edit in found[0].edits:
        if edit.operand is not None:
            code = _edited(written[edit.operand], edit, xp)
            if code is None:
                return
            edited[edit.operand] = code
    if any(edit.kind == "exchange" for edit in found[0].edits):
        change = f"{edited[1]} @ {edited[0]}"
    else:
        change = " and ".join(f"{new} in place of {old}" for new, old in zip(edited, written) if new != old)
    # The note takes the report's code, so a `# type: ignore[code]` that
    # silences the report silences the note too.
    shape = _dims_str(list(declared[0]))
    ctx.api.msg.note(f"{change} gives {shape}, the declared shape", ctx.context, code=report.code)
