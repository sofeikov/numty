"""A Python number refused for its value beside an array (`numty-value`).

`int8_array + 1000` raises OverflowError under NumPy: the Python int
does not fit the type NumPy casts it to. torch wraps it and raises only
from 2**64; JAX raises past its default integer, int32 or int64 by its
mode. `int_array ** -1` raises under all three, and torch refuses some
exponents by their value (`int8_tensor ** 128`, `float16_tensor ** 1e300`).

shaperules answers these by the number's value: `ufunc_dtype("add",
"int8", 1000)` is a refusal. The value is read from the expression by
mypy's constant folding: a literal, a literal sum, power or shift
(`2**64`, `1 << 40`), a negative literal, or a `Final` name bound to one.
A number mypy types without a value (`n: int`) is not read, and nothing
is reported for it.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

from mypy.constant_fold import constant_fold_expr
from mypy.nodes import Expression, OperatorAssignmentStmt, OpExpr
from mypy.plugin import FunctionContext, MethodContext
from mypy.types import Type

from ._builders import _scalar_spec
from ._dtypes import _rule_name
from ._errors import NUMTY_VALUE, _past_overload_trial, _swallowed
from ._library import DTYPES as _rules
from ._reshape import _dtype_fullname, _known_rank_parts
from ._rules import Refused
from ._types import _parts_or_unpack

# The refusals of a Python number by its value.
_VALUE_KINDS = frozenset({"int-overflow", "int-value", "negative-power"})

# Each operator method: its ufunc, whether the method's receiver is the
# right operand, and the operator as written.
_OPERATOR_METHODS: dict[str, tuple[str, bool, str]] = {}
for _symbol, _ufunc, _forward, _reflected in (
    ("+", "add", "__add__", "__radd__"),
    ("-", "subtract", "__sub__", "__rsub__"),
    ("*", "multiply", "__mul__", "__rmul__"),
    ("/", "true_divide", "__truediv__", "__rtruediv__"),
    ("//", "floor_divide", "__floordiv__", "__rfloordiv__"),
    ("%", "remainder", "__mod__", "__rmod__"),
    ("**", "power", "__pow__", "__rpow__"),
    ("&", "bitwise_and", "__and__", "__rand__"),
    ("|", "bitwise_or", "__or__", "__ror__"),
    ("^", "bitwise_xor", "__xor__", "__rxor__"),
    ("<<", "left_shift", "__lshift__", "__rlshift__"),
    (">>", "right_shift", "__rshift__", "__rrshift__"),
):
    _OPERATOR_METHODS[_forward] = (_ufunc, False, _symbol)
    _OPERATOR_METHODS[_reflected] = (_ufunc, True, _symbol)
    _OPERATOR_METHODS["__i" + _forward[2:]] = (_ufunc, False, _symbol + "=")
for _symbol, _ufunc, _method in (
    ("==", "equal", "__eq__"), ("!=", "not_equal", "__ne__"), ("<", "less", "__lt__"),
    ("<=", "less_equal", "__le__"), (">", "greater", "__gt__"), (">=", "greater_equal", "__ge__"),
):
    _OPERATOR_METHODS[_method] = (_ufunc, False, _symbol)


def _module(ctx: FunctionContext | MethodContext) -> str:
    tree = getattr(ctx.api, "tree", None)
    name = getattr(tree, "fullname", None)
    return name if isinstance(name, str) else ""


def _number(ctx: FunctionContext | MethodContext, expr: Expression | None) -> int | float | complex | None:
    """The value of a Python number written as a constant, else None.

    A bool is not read: shaperules tabulates a Python bool by its type.
    """
    if expr is None:
        return None
    value = constant_fold_expr(expr, _module(ctx))
    if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
        return None
    return value


def _element_type(tp: Type) -> str | None:
    """The shaperules name of an array's or a numpy scalar's element type, else None."""
    part = _parts_or_unpack(tp) or _known_rank_parts(tp)
    if part is not None:
        fullname = _dtype_fullname(part[1])
    else:
        spec = _scalar_spec(tp)
        fullname = spec[1] if spec is not None and spec[0] == "strong" else None
    return None if fullname is None else _rule_name(fullname)


def _value_refused(
    ctx: FunctionContext | MethodContext,
    name: str,
    operands: Sequence[tuple[Type, Expression | None]],
    operator: str | None,
) -> bool:
    """Report a call refused for the value of a Python number in it; whether it was reported.

    `operands` are the inputs in the order the ufunc takes them, each a
    type and its expression. `operator` is the operator as written, or
    None for a call of the function.
    """
    asked: list[str | int | float | complex] = []
    numbers = 0
    for tp, expr in operands:
        value = _number(ctx, expr)
        if value is not None:
            asked.append(value)
            numbers += 1
            continue
        element = _element_type(tp)
        if element is None:
            return False
        asked.append(element)
    if numbers != 1:
        return False
    try:
        answer = _rules.ufunc_dtype(name, *asked, operator=operator is not None)
    except (TypeError, ValueError):
        # Not a ufunc of this many inputs, or a number the rules do not take.
        return False
    if not isinstance(answer, Refused) or answer.refusal.kind not in _VALUE_KINDS:
        return False
    refusal = answer.refusal
    reason = refusal.message.split(": ", 1)[-1]
    what = f"`{operator}`" if operator is not None else name
    # The report is about the value, not about which method or overload
    # item fits: it goes past mypy's trial, which would otherwise drop
    # the reflected method and report `Unsupported operand types`.
    with _past_overload_trial(ctx):
        ctx.api.fail(f"{what} raises {refusal.raises}: {reason}", ctx.context, code=NUMTY_VALUE)
    return True


def value_checked_hook(ctx: MethodContext, hook: Callable[[MethodContext], Type], name: str) -> Type:
    """An operator method, reported first when a Python number in it is refused for its value."""
    try:
        method = _OPERATOR_METHODS[name]
        # `__pow__` has a second parameter, `mod`, which an operator leaves empty.
        given = [len(group) for group in ctx.arg_types]
        if given and given[0] == 1 and not any(given[1:]) and len(ctx.args[0]) == 1:
            ufunc, reflected, symbol = method
            mine = (ctx.type, None)
            expr = ctx.args[0][0]
            if reflected and isinstance(ctx.context, OpExpr):
                # mypy hands the reflected method the left operand as a TempNode.
                expr = ctx.context.left
            other = (ctx.arg_types[0][0], expr)
            if isinstance(ctx.context, OperatorAssignmentStmt) and not symbol.endswith("="):
                # torch solves `x += y` by the method of `+`.
                symbol += "="
            operands = (other, mine) if reflected else (mine, other)
            if _value_refused(ctx, ufunc, operands, symbol):
                return ctx.default_return_type
    except Exception:
        _swallowed(ctx, "value_checked_hook")
    return hook(ctx)


def value_checked_method(name: str, hook: Callable[[MethodContext], Type] | None) -> Callable[..., Type] | None:
    """`hook`, checked by `value_checked_hook` when `name` is an operator method."""
    if hook is None or name not in _OPERATOR_METHODS:
        return hook

    def checked(ctx: MethodContext) -> Type:
        return value_checked_hook(ctx, hook, name)

    return checked
