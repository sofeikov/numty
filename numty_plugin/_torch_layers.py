"""_torch_layers.py — stateful torch.nn layer carriers (Part of #28, #558).

torch's stubs declare `nn.Linear(in_features, out_features)` with no
type parameters, so `self.hidden = nn.Linear(784, 128)` loses its sizes
at construction. This module gives such calls a phantom generic carrier
(`numty.torch.Linear[In, Out, DType, Bias]`, a `TYPE_CHECKING` subclass
of `torch.nn.Linear`) and solves calls and `.weight`/`.bias` reads on it.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mypy.nodes import Expression, TypeInfo
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, NoneType, TupleType, Type, TypeOfAny, TypeVarType, UnionType, UnpackType,
    get_proper_type,
)

from ._errors import NUMTY_NAMES, NUMTY_SHAPE, NUMTY_VALUE
from ._jax import TORCH, TORCH_MODULE, _carrier
from ._reshape import _construct_dtype, _dtype_fullname, _fold_bool, _is_none_type, _known_rank_parts
from ._torch import TorchRouter, _default, _foreign, _is_tensor, _own, dtype_argument, solved, unknown_hook
from ._types import (
    INT_FULLNAME, _dim_str, _dim_value, _dims_provably_ne, _dims_str, _distribute_solve, _fold_dim_expr,
    _int_value, _named_sizes_differ, _names_enabled, _parts_or_unpack,
)

__all__ = [
    "TORCH_CARRIER_PREFIX",
    "TORCH_LINEAR_FULLNAME",
    "TorchLayerRouter",
]

TORCH_CARRIER_PREFIX = TORCH_MODULE + "."
TORCH_LINEAR_FULLNAME = TORCH_MODULE + ".Linear"
_TORCH_NN_LINEAR = "torch.nn.modules.linear.Linear"
_TORCH_NN_PARAMETER = "torch.nn.parameter.Parameter"

_FLOAT_OR_COMPLEX_PREFIXES = ("numpy.float", "numpy.complex")


def _named_arg(
    ctx: FunctionContext | MethodContext, name: str, pos: int | None = None
) -> tuple[Type, Expression | None] | None:
    """Actual `(type, expr)` passed for formal `name` (or positional `pos`), else None."""
    for i, formal in enumerate(ctx.callee_arg_names):
        if formal == name and i < len(ctx.arg_types) and ctx.arg_types[i]:
            expr = ctx.args[i][0] if i < len(ctx.args) and ctx.args[i] else None
            return ctx.arg_types[i][0], expr
    if pos is not None and pos < len(ctx.arg_types) and ctx.arg_types[pos]:
        expr = ctx.args[pos][0] if pos < len(ctx.args) and ctx.args[pos] else None
        return ctx.arg_types[pos][0], expr
    return None


def _torch_carrier(api: Any, name: str, args: list[Type]) -> Instance | None:
    """`numty.torch.<name>[*args]`, or None when `numty.torch` is not in the build."""
    modules = getattr(api, "modules", None)
    module = modules.get(TORCH_MODULE) if modules is not None else None
    sym = module.names.get(name) if module is not None else None
    info = sym.node if sym is not None else None
    if not isinstance(info, TypeInfo):
        return None
    return Instance(info, args)


def _dim_type_arg(
    ctx: FunctionContext, pair: tuple[Type, Expression | None] | None, *, label: str, index: int
) -> tuple[Type, bool]:
    """Read a layer size argument into a carrier type arg (`Literal[n]`, `TypeVar`, or `int`).

    Returns `(type_arg, ok)`. When `ok` is False, a negative literal size
    was reported and the caller should bail.
    """
    int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
    if pair is None:
        return int_inst, True
    tp, expr = pair
    val = _int_value(tp)
    if val is None and expr is not None:
        folded = _fold_dim_expr(ctx, expr, index)
        if isinstance(folded, int):
            val = folded
        elif isinstance(folded, TypeVarType):
            return folded, True
    if val is not None:
        if val < 0:
            ctx.api.fail(
                f"Linear {label} must be non-negative, got {val}",
                ctx.context,
                code=NUMTY_VALUE,
            )
            return int_inst, False
        return LiteralType(val, fallback=int_inst), True
    proper = get_proper_type(tp)
    if isinstance(proper, TypeVarType):
        return proper, True
    return int_inst, True


def _bool_type_arg(ctx: FunctionContext, pair: tuple[Type, Expression | None] | None, *, default: bool) -> Type:
    """Read a bool constructor flag into `Literal[True]` / `Literal[False]` / `bool`."""
    bool_inst = ctx.api.named_generic_type("builtins.bool", [])
    if pair is None:
        return LiteralType(default, fallback=bool_inst)
    tp, expr = pair
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType) and isinstance(proper.value, bool):
        return LiteralType(proper.value, fallback=bool_inst)
    if expr is not None:
        folded = _fold_bool(expr)
        if folded is not None:
            return LiteralType(folded, fallback=bool_inst)
    return bool_inst


def _layer_dtype(ctx: FunctionContext, pair: tuple[Type, Expression | None] | None) -> Type | None:
    """Dtype for a floating/complex layer constructor; None to bail on unsupported dtype."""
    if pair is None or _is_none_type(pair[0]):
        return _construct_dtype(ctx, "numpy.float32")
    _, expr = pair
    name = dtype_argument(expr)
    if name is None:
        return AnyType(TypeOfAny.special_form)
    if not name.startswith(_FLOAT_OR_COMPLEX_PREFIXES):
        return None  # torch refuses non-float/complex weights in nn.Linear
    return _construct_dtype(ctx, name)


def _linear_init(ctx: FunctionContext) -> Type | None:
    """`nn.Linear(in_features, out_features, bias=..., dtype=...)` -> `numty.torch.Linear[...]`."""
    in_tp, ok_in = _dim_type_arg(ctx, _named_arg(ctx, "in_features", 0), label="in_features", index=0)
    out_tp, ok_out = _dim_type_arg(ctx, _named_arg(ctx, "out_features", 1), label="out_features", index=1)
    if not ok_in or not ok_out:
        return None
    dtype_tp = _layer_dtype(ctx, _named_arg(ctx, "dtype"))
    if dtype_tp is None:
        return None
    bias_tp = _bool_type_arg(ctx, _named_arg(ctx, "bias", 2), default=True)
    return _torch_carrier(ctx.api, "Linear", [in_tp, out_tp, dtype_tp, bias_tp])


def _linear_args(tp: Type) -> tuple[Type, Type, Type, Type] | None:
    """Extract `(In, Out, DType, Bias)` from a `numty.torch.Linear` receiver, else None."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or proper.type.fullname != TORCH_LINEAR_FULLNAME:
        return None
    if len(proper.args) != 4:
        return None
    return proper.args[0], proper.args[1], proper.args[2], proper.args[3]


def _dim_to_type(ctx: Any, dim: int | Type) -> Type:
    if isinstance(dim, int):
        int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
        return LiteralType(dim, fallback=int_inst)
    return dim


def _make_torch_tensor(ctx: Any, dims: list[int | Type], dtype: Type) -> Type | None:
    """Build `numty.torch.Tensor[tuple[*dims], dtype]`, preserving `int`/`Any`/`Unpack` dims."""
    items = [_dim_to_type(ctx, d) for d in dims]
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    shape_tp = TupleType(items, fallback=fallback)
    return _carrier(ctx.api, shape_tp, dtype, TORCH)


def _linear_apply(
    ctx: MethodContext, x_tp: Type, in_tp: Type, out_tp: Type, layer_dt: Type
) -> Type | None:
    """Apply `Linear[In, Out, DType]` to one tensor operand."""
    if not _is_tensor(x_tp):
        return None
    parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
    if parts is None:
        return None
    dims, x_dt = parts
    if not dims:
        ctx.api.fail("Linear input must be at least 1-D, got 0-D", ctx.context, code=NUMTY_SHAPE)
        return None
    last = dims[-1]
    if isinstance(last, UnpackType):
        return None  # trailing axis is inside *Ts, unknown
    in_dim = _dim_value(in_tp)
    last_val = last if isinstance(last, int) else _dim_value(last)
    if in_dim is not None and last_val is not None:
        if _dims_provably_ne(last_val, in_dim):
            ctx.api.fail(
                f"Linear expects last dimension {_dim_str(in_dim)}, got {_dim_str(last_val)} "
                f"(shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return None
        if _names_enabled(ctx) and _named_sizes_differ(last_val, in_dim):
            ctx.api.fail(
                f"Linear last dimension {_dim_str(last_val)} and {_dim_str(in_dim)} are different names "
                f"(shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_NAMES,
            )
            return None
    # PyTorch requires matching float/complex dtypes; bail without claiming on mismatch
    # (matches torch matmul convention and avoids false errors after in-place `.half()`/`.double()`).
    x_name = _dtype_fullname(x_dt)
    layer_name = _dtype_fullname(layer_dt)
    if x_name is not None and layer_name is not None and x_name != layer_name:
        return None
    if x_name is not None and not x_name.startswith(_FLOAT_OR_COMPLEX_PREFIXES):
        return None
    result_dt: Type
    if layer_name is not None:
        result_dt = layer_dt
    elif x_name is not None:
        result_dt = x_dt
    else:
        result_dt = AnyType(TypeOfAny.special_form)
    out_dim = _dim_value(out_tp)
    out_axis: int | Type = out_dim if out_dim is not None else get_proper_type(out_tp)
    return _make_torch_tensor(ctx, [*dims[:-1], out_axis], result_dt)


def _linear_call(ctx: MethodContext) -> Type | None:
    """`layer(x)` / `layer.forward(x)` on `numty.torch.Linear[In, Out, DType, Bias]`."""
    args = _linear_args(ctx.type)
    if args is None:
        return None
    in_tp, out_tp, layer_dt, _ = args
    given = _named_arg(ctx, "input", 0)
    if given is None:
        return None
    x_tp = given[0]
    if _foreign([x_tp]):
        return None
    dist = _distribute_solve([x_tp], lambda t: _linear_apply(ctx, t, in_tp, out_tp, layer_dt) or _default(ctx))
    if dist is not None:
        return dist
    return _linear_apply(ctx, x_tp, in_tp, out_tp, layer_dt)


def _axis_of(tp: Type) -> int | Type:
    dim = _dim_value(tp)
    return dim if dim is not None else get_proper_type(tp)


def _linear_weight(ctx: AttributeContext) -> Type | None:
    """`layer.weight` -> `numty.torch.Tensor[tuple[Out, In], DType]`."""
    args = _linear_args(ctx.type)
    if args is None:
        return None
    in_tp, out_tp, layer_dt, _ = args
    return _make_torch_tensor(ctx, [_axis_of(out_tp), _axis_of(in_tp)], layer_dt)


def _linear_bias(ctx: AttributeContext) -> Type | None:
    """`layer.bias` -> `Tensor[tuple[Out], DType]`, `None`, or their union."""
    args = _linear_args(ctx.type)
    if args is None:
        return None
    _, out_tp, layer_dt, bias_tp = args
    proper_bias = get_proper_type(bias_tp)
    if isinstance(proper_bias, LiteralType) and proper_bias.value is False:
        return NoneType()
    tensor = _make_torch_tensor(ctx, [_axis_of(out_tp)], layer_dt)
    if tensor is None:
        return None
    if isinstance(proper_bias, LiteralType) and proper_bias.value is True:
        return tensor
    return UnionType([tensor, NoneType()])


def _parameter_init(ctx: FunctionContext) -> Type | None:
    """`nn.Parameter(data=...)` -> `numty.torch.Parameter[Shape, DType]` preserving data's shape & dtype."""
    given = _named_arg(ctx, "data", 0)
    if given is None or _is_none_type(given[0]):
        return _torch_carrier(
            ctx.api, "Parameter", [AnyType(TypeOfAny.special_form), AnyType(TypeOfAny.special_form)]
        )
    proper = get_proper_type(given[0])
    if isinstance(proper, Instance) and _is_tensor(proper) and len(proper.args) == 2:
        return _torch_carrier(ctx.api, "Parameter", [proper.args[0], proper.args[1]])
    return _torch_carrier(
        ctx.api, "Parameter", [AnyType(TypeOfAny.special_form), AnyType(TypeOfAny.special_form)]
    )


class TorchLayerRouter(TorchRouter):
    """`TorchRouter` extended with stateful `torch.nn` layer carriers."""

    def function(self, fullname: str) -> Callable[..., Type] | None:
        if fullname == _TORCH_NN_LINEAR:
            return solved(_linear_init, bail=_default)
        if fullname == _TORCH_NN_PARAMETER:
            return solved(_parameter_init, bail=_default)
        return super().function(fullname)

    def method(self, fullname: str) -> Callable[..., Type] | None:
        if fullname in (f"{TORCH_LINEAR_FULLNAME}.__call__", f"{TORCH_LINEAR_FULLNAME}.forward"):
            return solved(_linear_call)
        return super().method(fullname)

    def attribute(self, fullname: str) -> Callable[..., Type] | None:
        if fullname in (f"{_TORCH_NN_LINEAR}.weight", f"{TORCH_LINEAR_FULLNAME}.weight"):
            return solved(_linear_weight, bail=unknown_hook)
        if fullname in (f"{_TORCH_NN_LINEAR}.bias", f"{TORCH_LINEAR_FULLNAME}.bias"):
            def _bias_bail(ctx: AttributeContext) -> Type:
                return _default(ctx) if _own(ctx) else unknown_hook(ctx)

            return solved(_linear_bias, bail=_bias_bail)
        return super().attribute(fullname)
