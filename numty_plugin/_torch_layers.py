"""_torch_layers.py — stateful torch.nn layer carriers (Part of #28, #558, #560, #561).

torch's stubs declare stateful layers (`nn.Linear`, `nn.Embedding`,
`nn.LayerNorm`, `nn.BatchNorm*`, `nn.GroupNorm`, `nn.Flatten`,
`nn.Softmax`, `nn.Parameter`, ...) with no type parameters. This module
gives their constructors phantom generic carriers (`numty.torch.<Layer>`)
and checks calls and `.weight`/`.bias` reads against the carried sizes.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mypy.nodes import CallExpr, Expression, ListExpr, MemberExpr, TupleExpr, TypeInfo
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, NoneType, TupleType, Type, TypeOfAny, TypeVarType, UnionType, UnpackType,
    get_proper_type,
)

from ._bindings import OTHER_BIAS, OTHER_DTYPE, OTHER_LAYER, SAME_LAYER, other_layer
from ._errors import NUMTY_AXIS, NUMTY_NAMES, NUMTY_SHAPE, NUMTY_VALUE, _quiet_type
from ._jax import TORCH, TORCH_MODULE, _carrier, unknown_parameter
from ._limits import MAX_LAYER_PARAM, MAX_SEQUENTIAL_LAYERS
from ._reshape import _construct_dtype, _dtype_fullname, _fold_bool, _is_none_type, _known_rank_parts
from ._spatial import spatial_out_dim
from ._torch import (
    _SAME_SHAPE_MODULES, TorchRouter, _default, _foreign, _is_tensor, _own, dtype_argument, solved, unknown_hook,
)
from ._types import (
    INT_FULLNAME, STR_FULLNAME, _dim_str, _dim_value, _dims_provably_ne, _dims_str, _distribute_solve,
    _fold_dim_expr, _int_value, _mul_dims, _named_sizes_differ, _names_enabled, _parts_or_unpack,
)

__all__ = [
    "TORCH_CARRIER_PREFIX",
    "TORCH_LINEAR_FULLNAME",
    "TorchLayerRouter",
]

TORCH_CARRIER_PREFIX = TORCH_MODULE + "."
TORCH_LINEAR_FULLNAME = TORCH_MODULE + ".Linear"
TORCH_EMBEDDING_FULLNAME = TORCH_MODULE + ".Embedding"
TORCH_LAYERNORM_FULLNAME = TORCH_MODULE + ".LayerNorm"
TORCH_BN1D_FULLNAME = TORCH_MODULE + ".BatchNorm1d"
TORCH_BN2D_FULLNAME = TORCH_MODULE + ".BatchNorm2d"
TORCH_BN3D_FULLNAME = TORCH_MODULE + ".BatchNorm3d"
TORCH_GROUPNORM_FULLNAME = TORCH_MODULE + ".GroupNorm"
TORCH_FLATTEN_FULLNAME = TORCH_MODULE + ".Flatten"
TORCH_SOFTMAX_FULLNAME = TORCH_MODULE + ".Softmax"
TORCH_LOGSOFTMAX_FULLNAME = TORCH_MODULE + ".LogSoftmax"
TORCH_CONV1D_FULLNAME = TORCH_MODULE + ".Conv1d"
TORCH_CONV2D_FULLNAME = TORCH_MODULE + ".Conv2d"
TORCH_CONV3D_FULLNAME = TORCH_MODULE + ".Conv3d"
TORCH_MAXPOOL1D_FULLNAME = TORCH_MODULE + ".MaxPool1d"
TORCH_MAXPOOL2D_FULLNAME = TORCH_MODULE + ".MaxPool2d"
TORCH_AVGPOOL1D_FULLNAME = TORCH_MODULE + ".AvgPool1d"
TORCH_AVGPOOL2D_FULLNAME = TORCH_MODULE + ".AvgPool2d"
TORCH_ADAPTIVE_AVGPOOL2D_FULLNAME = TORCH_MODULE + ".AdaptiveAvgPool2d"
TORCH_SEQUENTIAL_FULLNAME = TORCH_MODULE + ".Sequential"

_TORCH_NN_LINEAR = "torch.nn.modules.linear.Linear"
_TORCH_NN_PARAMETER = "torch.nn.parameter.Parameter"
_TORCH_NN_EMBEDDING = "torch.nn.modules.sparse.Embedding"
_TORCH_NN_LAYERNORM = "torch.nn.modules.normalization.LayerNorm"
_TORCH_NN_BN1D = "torch.nn.modules.batchnorm.BatchNorm1d"
_TORCH_NN_BN2D = "torch.nn.modules.batchnorm.BatchNorm2d"
_TORCH_NN_BN3D = "torch.nn.modules.batchnorm.BatchNorm3d"
_TORCH_NN_NORMBASE = "torch.nn.modules.batchnorm._NormBase"
_TORCH_NN_GROUPNORM = "torch.nn.modules.normalization.GroupNorm"
_TORCH_NN_FLATTEN = "torch.nn.modules.flatten.Flatten"
_TORCH_NN_SOFTMAX = "torch.nn.modules.activation.Softmax"
_TORCH_NN_LOGSOFTMAX = "torch.nn.modules.activation.LogSoftmax"
_TORCH_NN_CONV1D = "torch.nn.modules.conv.Conv1d"
_TORCH_NN_CONV2D = "torch.nn.modules.conv.Conv2d"
_TORCH_NN_CONV3D = "torch.nn.modules.conv.Conv3d"
_TORCH_NN_CONVND = "torch.nn.modules.conv._ConvNd"
_TORCH_NN_MAXPOOL1D = "torch.nn.modules.pooling.MaxPool1d"
_TORCH_NN_MAXPOOL2D = "torch.nn.modules.pooling.MaxPool2d"
_TORCH_NN_AVGPOOL1D = "torch.nn.modules.pooling.AvgPool1d"
_TORCH_NN_AVGPOOL2D = "torch.nn.modules.pooling.AvgPool2d"
_TORCH_NN_ADAPTIVE_AVGPOOL2D = "torch.nn.modules.pooling.AdaptiveAvgPool2d"
_TORCH_NN_SEQUENTIAL = "torch.nn.modules.container.Sequential"

_FLOAT_OR_COMPLEX_PREFIXES = ("numpy.float", "numpy.complex")
_FLOAT_PREFIX = "numpy.float"
_EMBEDDING_INDEX_DTYPES = frozenset({"numpy.int32", "numpy.int64"})


# ---------------------------------------------------------------------------
# Shared carrier & argument helpers
# ---------------------------------------------------------------------------


def _named_arg(
    ctx: FunctionContext | MethodContext, name: str, pos: int | None = None
) -> tuple[Type, Expression | None] | None:
    """Actual `(type, expr)` passed for formal `name` (or positional `pos`), else None."""
    for i, formal in enumerate(ctx.callee_arg_names):
        if formal == name and i < len(ctx.arg_types) and ctx.arg_types[i]:
            expr = ctx.args[i][0] if i < len(ctx.args) and ctx.args[i] else None
            return ctx.arg_types[i][0], expr
    for names, types, exprs in zip(ctx.arg_names, ctx.arg_types, ctx.args):
        if name in names:  # `layer(input=x)`: `__call__` of the stubs takes `**kwargs`
            return types[names.index(name)], exprs[names.index(name)]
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


def _carrier_args(tp: Type, fullname: str, arity: int) -> tuple[Type, ...] | None:
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or proper.type.fullname != fullname or len(proper.args) != arity:
        return None
    return tuple(proper.args)


def _dim_to_type(ctx: Any, dim: int | Type) -> Type:
    if isinstance(dim, int):
        int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
        return LiteralType(dim, fallback=int_inst)
    return dim


def _axis_of(tp: Type) -> int | Type:
    dim = _dim_value(tp)
    return dim if dim is not None else get_proper_type(tp)


def _make_torch_tensor(ctx: Any, dims: list[int | Type], dtype: Type) -> Type | None:
    """Build `numty.torch.Tensor[tuple[*dims], dtype]`, preserving `int`/`Any`/`Unpack` dims."""
    items = [_dim_to_type(ctx, d) for d in dims]
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    shape_tp = TupleType(items, fallback=fallback)
    return _carrier(ctx.api, shape_tp, dtype, TORCH)


def _dim_type_arg(
    ctx: FunctionContext,
    pair: tuple[Type, Expression | None] | None,
    *,
    layer: str,
    label: str,
    index: int,
    allow_negative: bool = False,
    min_value: int = 0,
    max_value: int | None = None,
) -> tuple[Type, bool]:
    """Read a layer size or axis argument into a carrier type arg (`Literal[n]`, `TypeVar`, or `int`)."""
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
        if max_value is not None and val > max_value:
            return int_inst, False
        if not allow_negative and val < min_value:
            kind = "positive" if min_value == 1 else "non-negative"
            ctx.api.fail(f"{layer} {label} must be {kind}, got {val}", ctx.context, code=NUMTY_VALUE)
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


def _layer_dtype(
    ctx: FunctionContext, pair: tuple[Type, Expression | None] | None, *, allow_complex: bool = True
) -> Type | None:
    """Dtype for a layer constructor; None to bail on unsupported dtype."""
    if pair is None or _is_none_type(pair[0]):
        return _construct_dtype(ctx, "numpy.float32")
    _, expr = pair
    name = dtype_argument(ctx, expr)
    if name is None:
        return AnyType(TypeOfAny.special_form)
    prefixes = _FLOAT_OR_COMPLEX_PREFIXES if allow_complex else (_FLOAT_PREFIX,)
    if not name.startswith(prefixes):
        return None
    return _construct_dtype(ctx, name)


def _check_matching_dtype(x_dt: Type, layer_dt: Type, *, allow_complex: bool = True) -> Type | None:
    """Return output dtype when input and layer dtypes are compatible, else None to bail."""
    x_name = _dtype_fullname(x_dt)
    layer_name = _dtype_fullname(layer_dt)
    prefixes = _FLOAT_OR_COMPLEX_PREFIXES if allow_complex else (_FLOAT_PREFIX,)
    if x_name is not None and not x_name.startswith(prefixes):
        return None
    if x_name is not None and layer_name is not None and x_name != layer_name:
        return None
    if layer_name is not None:
        return layer_dt
    if x_name is not None:
        return x_dt
    return AnyType(TypeOfAny.special_form)


def _check_axis_dim(
    ctx: MethodContext,
    actual: int | Type,
    expected_tp: Type,
    *,
    layer: str,
    axis_desc: str,
    dims: list[int | Type],
) -> bool:
    """Check one axis size against an expected carrier dim; returns False when an error was reported."""
    exp_dim = _dim_value(expected_tp)
    act_val = actual if isinstance(actual, int) else _dim_value(actual)
    if exp_dim is None or act_val is None:
        return True
    if _dims_provably_ne(act_val, exp_dim):
        ctx.api.fail(
            f"{layer} expects {axis_desc} {_dim_str(exp_dim)}, got {_dim_str(act_val)} (shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return False
    if _names_enabled(ctx) and _named_sizes_differ(act_val, exp_dim):
        ctx.api.fail(
            f"{layer} {axis_desc} {_dim_str(act_val)} and {_dim_str(exp_dim)} are different names "
            f"(shape {_dims_str(dims)})",
            ctx.context,
            code=NUMTY_NAMES,
        )
        return False
    return True


def _apply_unary_tensor(
    ctx: MethodContext, fn: Callable[[Type], Type | None], *, arg_name: str = "input"
) -> Type | None:
    given = _named_arg(ctx, arg_name, 0)
    if given is None or _foreign([given[0]]):
        return None
    x_tp = given[0]
    dist = _distribute_solve([x_tp], lambda t: fn(t) or _default(ctx))
    if dist is not None:
        return dist
    return fn(x_tp)


# ---------------------------------------------------------------------------
# nn.Linear & nn.Parameter
# ---------------------------------------------------------------------------


def _linear_init(ctx: FunctionContext) -> Type | None:
    """`nn.Linear(in_features, out_features, bias=..., dtype=...)` -> `numty.torch.Linear[...]`."""
    in_tp, ok_in = _dim_type_arg(ctx, _named_arg(ctx, "in_features", 0), layer="Linear", label="in_features", index=0)
    out_tp, ok_out = _dim_type_arg(
        ctx, _named_arg(ctx, "out_features", 1), layer="Linear", label="out_features", index=1
    )
    if not ok_in or not ok_out:
        return None
    dtype_tp = _layer_dtype(ctx, _named_arg(ctx, "dtype"))
    if dtype_tp is None:
        return None
    bias_tp = _bool_type_arg(ctx, _named_arg(ctx, "bias", 2), default=True)
    return _torch_carrier(ctx.api, "Linear", [in_tp, out_tp, dtype_tp, bias_tp])


def _linear_call(ctx: MethodContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_LINEAR_FULLNAME, 4)
    if args is None:
        return None
    in_tp, out_tp, layer_dt, _ = args

    def apply(x_tp: Type) -> Type | None:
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
            return None
        if not _check_axis_dim(ctx, last, in_tp, layer="Linear", axis_desc="last dimension", dims=dims):
            return None
        result_dt = _check_matching_dtype(x_dt, layer_dt)
        if result_dt is None:
            return None
        return _make_torch_tensor(ctx, [*dims[:-1], _axis_of(out_tp)], result_dt)

    return _apply_unary_tensor(ctx, apply)


def _is_false(flag_tp: Type) -> bool:
    flag = get_proper_type(flag_tp)
    return isinstance(flag, LiteralType) and flag.value is False


def _if_made(flag_tp: Type, tensor: Type | None) -> Type | None:
    """The `.weight` or `.bias` of a norm layer: `None` when the constructor's flag is False.

    With a flag of unknown value it is `tensor`, as the stubs say: code
    that reads it knows the flag.
    """
    return NoneType() if _is_false(flag_tp) else tensor


def _linear_weight(ctx: AttributeContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_LINEAR_FULLNAME, 4)
    if args is None:
        return None
    in_tp, out_tp, layer_dt, _ = args
    return _make_torch_tensor(ctx, [_axis_of(out_tp), _axis_of(in_tp)], layer_dt)


def _linear_bias(ctx: AttributeContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_LINEAR_FULLNAME, 4)
    if args is None:
        return None
    _, out_tp, layer_dt, bias_tp = args
    if _is_false(bias_tp):
        return NoneType()
    proper_bias = get_proper_type(bias_tp)
    tensor = _make_torch_tensor(ctx, [_axis_of(out_tp)], layer_dt)
    if tensor is None:
        return None
    if isinstance(proper_bias, AnyType) or isinstance(proper_bias, LiteralType) and proper_bias.value is True:
        return tensor  # `Any` for one of two layers (see `one_binding_hook`): code that reads it knows which
    return UnionType([tensor, NoneType()])


def _parameter_init(ctx: FunctionContext) -> Type | None:
    """`nn.Parameter(data=...)` -> `numty.torch.Parameter[Shape, DType]` preserving data's shape & dtype."""
    given = _named_arg(ctx, "data", 0)
    proper = None if given is None else get_proper_type(given[0])
    if not isinstance(proper, Instance) or not _is_tensor(proper) or len(proper.args) != 2 or (
        other_layer(ctx, makes_type=True) != SAME_LAYER
    ):
        return unknown_parameter(ctx.api)  # one of the parameters that a name gets may have another shape
    return _torch_carrier(ctx.api, "Parameter", [proper.args[0], proper.args[1]])


# ---------------------------------------------------------------------------
# nn.Embedding (#561)
# ---------------------------------------------------------------------------


def _embedding_init(ctx: FunctionContext) -> Type | None:
    num_tp, ok_n = _dim_type_arg(
        ctx, _named_arg(ctx, "num_embeddings", 0), layer="Embedding", label="num_embeddings", index=0
    )
    dim_tp, ok_d = _dim_type_arg(
        ctx, _named_arg(ctx, "embedding_dim", 1), layer="Embedding", label="embedding_dim", index=1
    )
    if not ok_n or not ok_d:
        return None
    dtype_tp = _layer_dtype(ctx, _named_arg(ctx, "dtype"))
    if dtype_tp is None:
        return None
    return _torch_carrier(ctx.api, "Embedding", [num_tp, dim_tp, dtype_tp])


def _embedding_call(ctx: MethodContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_EMBEDDING_FULLNAME, 3)
    if args is None:
        return None
    _, emb_dim_tp, layer_dt = args

    def apply(x_tp: Type) -> Type | None:
        if not _is_tensor(x_tp):
            return None
        parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
        if parts is None:
            return None
        dims, x_dt = parts
        x_name = _dtype_fullname(x_dt)
        if x_name is not None and x_name not in _EMBEDDING_INDEX_DTYPES:
            short = x_name.rpartition(".")[2]
            ctx.api.fail(
                f"Embedding indices must be int32 or int64, got {short}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return None
        return _make_torch_tensor(ctx, [*dims, _axis_of(emb_dim_tp)], layer_dt)

    return _apply_unary_tensor(ctx, apply)


def _embedding_weight(ctx: AttributeContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_EMBEDDING_FULLNAME, 3)
    if args is None:
        return None
    num_tp, emb_dim_tp, layer_dt = args
    return _make_torch_tensor(ctx, [_axis_of(num_tp), _axis_of(emb_dim_tp)], layer_dt)


# ---------------------------------------------------------------------------
# nn.LayerNorm (#561)
# ---------------------------------------------------------------------------


def _shape_tuple_arg(ctx: FunctionContext, pair: tuple[Type, Expression | None] | None) -> tuple[Type | None, bool]:
    """Read `normalized_shape` (`int` or `tuple[int, ...]` / `list[int]`) into `TupleType`."""
    if pair is None:
        return None, True
    tp, expr = pair
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    if isinstance(expr, (TupleExpr, ListExpr)):
        items: list[Type] = []
        lookup = getattr(ctx.api, "lookup_type_or_none", None)
        for i, elt in enumerate(expr.items):
            elt_tp = lookup(elt) if lookup is not None else AnyType(TypeOfAny.special_form)
            d_tp, ok = _dim_type_arg(
                ctx, (elt_tp or AnyType(TypeOfAny.special_form), elt),
                layer="LayerNorm", label="normalized_shape", index=i, min_value=1,
            )
            if not ok:
                return None, False
            items.append(d_tp)
        return (TupleType(items, fallback=fallback) if items else None), True
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        items = []
        for i, item in enumerate(proper.items):
            d_tp, ok = _dim_type_arg(
                ctx, (item, None), layer="LayerNorm", label="normalized_shape", index=i, min_value=1
            )
            if not ok:
                return None, False
            items.append(d_tp)
        return (TupleType(items, fallback=fallback) if items else None), True
    d_tp, ok = _dim_type_arg(ctx, pair, layer="LayerNorm", label="normalized_shape", index=0, min_value=1)
    if not ok:
        return None, False
    d_proper = get_proper_type(d_tp)
    if isinstance(d_proper, (LiteralType, TypeVarType)) or (
        isinstance(d_proper, Instance) and d_proper.type.fullname == INT_FULLNAME
    ):
        return TupleType([d_tp], fallback=fallback), True
    return None, True


def _layernorm_init(ctx: FunctionContext) -> Type | None:
    shape_tp, ok = _shape_tuple_arg(ctx, _named_arg(ctx, "normalized_shape", 0))
    if not ok:
        return None
    dtype_tp = _layer_dtype(ctx, _named_arg(ctx, "dtype"), allow_complex=False)
    if dtype_tp is None:
        return None
    if shape_tp is None:
        shape_tp = AnyType(TypeOfAny.special_form)
    affine_tp = _bool_type_arg(ctx, _named_arg(ctx, "elementwise_affine", 2), default=True)
    bias_tp = _bool_type_arg(ctx, _named_arg(ctx, "bias", 3), default=True)
    if _is_false(affine_tp):
        bias_tp = affine_tp
    return _torch_carrier(ctx.api, "LayerNorm", [shape_tp, dtype_tp, affine_tp, bias_tp])


def _layernorm_call(ctx: MethodContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_LAYERNORM_FULLNAME, 4)
    if args is None:
        return None
    norm_shape_tp, layer_dt, _, _ = args
    proper_norm = get_proper_type(norm_shape_tp)
    norm_items = list(proper_norm.items) if isinstance(proper_norm, TupleType) else None

    def apply(x_tp: Type) -> Type | None:
        if not _is_tensor(x_tp):
            return None
        parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
        if parts is None:
            return None
        dims, x_dt = parts
        if norm_items is not None:
            k = len(norm_items)
            has_unpack = any(isinstance(d, UnpackType) for d in dims)
            if not has_unpack and len(dims) < k:
                ctx.api.fail(
                    f"LayerNorm expects at least {k}-D input for normalized_shape "
                    f"({_dims_str([_axis_of(t) for t in norm_items])}), got {len(dims)}-D (shape {_dims_str(dims)})",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
                return None
            tail = dims[-k:] if len(dims) >= k else []
            if len(tail) == k and not any(isinstance(d, UnpackType) for d in tail):
                for offset, (act, exp) in enumerate(zip(tail, norm_items)):
                    axis_desc = "last dimension" if k == 1 else f"trailing axis {offset - k}"
                    if not _check_axis_dim(ctx, act, exp, layer="LayerNorm", axis_desc=axis_desc, dims=dims):
                        return None
        result_dt = _check_matching_dtype(x_dt, layer_dt, allow_complex=False)
        if result_dt is None:
            return None
        return _make_torch_tensor(ctx, list(dims), result_dt)

    return _apply_unary_tensor(ctx, apply)


def _layernorm_param(name: str) -> Callable[[AttributeContext], Type | None]:
    def attr(ctx: AttributeContext) -> Type | None:
        args = _carrier_args(ctx.type, TORCH_LAYERNORM_FULLNAME, 4)
        if args is None:
            return None
        norm_shape_tp, layer_dt, affine_tp, bias_tp = args
        proper_norm = get_proper_type(norm_shape_tp)
        made = _carrier(ctx.api, proper_norm, layer_dt, TORCH) if isinstance(proper_norm, TupleType) else None
        return _if_made(affine_tp if name == "weight" else bias_tp, made)

    return attr


# ---------------------------------------------------------------------------
# nn.BatchNorm1d / 2d / 3d & nn.GroupNorm (#561)
# ---------------------------------------------------------------------------


def _batchnorm_init(carrier_name: str) -> Callable[[FunctionContext], Type | None]:
    def init(ctx: FunctionContext) -> Type | None:
        c_tp, ok = _dim_type_arg(
            ctx, _named_arg(ctx, "num_features", 0), layer=carrier_name, label="num_features", index=0
        )
        if not ok:
            return None
        dtype_tp = _layer_dtype(ctx, _named_arg(ctx, "dtype"), allow_complex=False)
        if dtype_tp is None:
            return None
        affine_tp = _bool_type_arg(ctx, _named_arg(ctx, "affine", 3), default=True)
        return _torch_carrier(ctx.api, carrier_name, [c_tp, dtype_tp, affine_tp])

    return init


def _batchnorm_call(carrier_name: str, fullname: str, ranks: tuple[int, ...]) -> Callable[[MethodContext], Type | None]:
    def call(ctx: MethodContext) -> Type | None:
        args = _carrier_args(ctx.type, fullname, 3)
        if args is None:
            return None
        c_tp, layer_dt, _ = args

        def apply(x_tp: Type) -> Type | None:
            if not _is_tensor(x_tp):
                return None
            parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
            if parts is None:
                return None
            dims, x_dt = parts
            if any(isinstance(d, UnpackType) for d in dims):
                return None
            if len(dims) not in ranks:
                expected = " or ".join(f"{r}D" for r in ranks)
                ctx.api.fail(
                    f"{carrier_name} expects {expected} input, got {len(dims)}D (shape {_dims_str(dims)})",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
                return None
            if not _check_axis_dim(
                ctx, dims[1], c_tp, layer=carrier_name, axis_desc="channel dimension (axis 1)", dims=dims
            ):
                return None
            result_dt = _check_matching_dtype(x_dt, layer_dt, allow_complex=False)
            if result_dt is None:
                return None
            return _make_torch_tensor(ctx, list(dims), result_dt)

        return _apply_unary_tensor(ctx, apply)

    return call


def _batchnorm_param(fullname: str) -> Callable[[AttributeContext], Type | None]:
    def attr(ctx: AttributeContext) -> Type | None:
        args = _carrier_args(ctx.type, fullname, 3)
        if args is None:
            return None
        c_tp, layer_dt, affine_tp = args
        return _if_made(affine_tp, _make_torch_tensor(ctx, [_axis_of(c_tp)], layer_dt))

    return attr


def _normbase_param(ctx: AttributeContext) -> Type | None:
    """`.weight` / `.bias` declared on `torch.nn.modules.batchnorm._NormBase`."""
    for full in (TORCH_BN1D_FULLNAME, TORCH_BN2D_FULLNAME, TORCH_BN3D_FULLNAME):
        args = _carrier_args(ctx.type, full, 3)
        if args is not None:
            return _if_made(args[2], _make_torch_tensor(ctx, [_axis_of(args[0])], args[1]))
    return None


def _groupnorm_init(ctx: FunctionContext) -> Type | None:
    g_tp, ok_g = _dim_type_arg(
        ctx, _named_arg(ctx, "num_groups", 0), layer="GroupNorm", label="num_groups", index=0, min_value=1
    )
    c_tp, ok_c = _dim_type_arg(
        ctx, _named_arg(ctx, "num_channels", 1), layer="GroupNorm", label="num_channels", index=1, min_value=0
    )
    if not ok_g or not ok_c:
        return None
    g_val = _int_value(g_tp)
    c_val = _int_value(c_tp)
    if g_val is not None and c_val is not None and c_val % g_val != 0:
        ctx.api.fail(
            f"GroupNorm num_channels ({c_val}) must be divisible by num_groups ({g_val})",
            ctx.context,
            code=NUMTY_VALUE,
        )
        return None
    dtype_tp = _layer_dtype(ctx, _named_arg(ctx, "dtype"), allow_complex=False)
    if dtype_tp is None:
        return None
    affine_tp = _bool_type_arg(ctx, _named_arg(ctx, "affine", 3), default=True)
    return _torch_carrier(ctx.api, "GroupNorm", [g_tp, c_tp, dtype_tp, affine_tp])


def _groupnorm_call(ctx: MethodContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_GROUPNORM_FULLNAME, 4)
    if args is None:
        return None
    _, c_tp, layer_dt, _ = args

    def apply(x_tp: Type) -> Type | None:
        if not _is_tensor(x_tp):
            return None
        parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
        if parts is None:
            return None
        dims, x_dt = parts
        if any(isinstance(d, UnpackType) for d in dims):
            return None
        if len(dims) < 2:
            ctx.api.fail(
                f"GroupNorm expects at least 2D input, got {len(dims)}D (shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return None
        if not _check_axis_dim(
            ctx, dims[1], c_tp, layer="GroupNorm", axis_desc="channel dimension (axis 1)", dims=dims
        ):
            return None
        result_dt = _check_matching_dtype(x_dt, layer_dt, allow_complex=False)
        if result_dt is None:
            return None
        return _make_torch_tensor(ctx, list(dims), result_dt)

    return _apply_unary_tensor(ctx, apply)


def _groupnorm_param(ctx: AttributeContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_GROUPNORM_FULLNAME, 4)
    if args is None:
        return None
    _, c_tp, layer_dt, affine_tp = args
    return _if_made(affine_tp, _make_torch_tensor(ctx, [_axis_of(c_tp)], layer_dt))


# ---------------------------------------------------------------------------
# nn.Flatten (#561)
# ---------------------------------------------------------------------------


def _flatten_init(ctx: FunctionContext) -> Type | None:
    int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
    start_pair = _named_arg(ctx, "start_dim", 0)
    end_pair = _named_arg(ctx, "end_dim", 1)
    if start_pair is None:
        start_tp: Type = LiteralType(1, fallback=int_inst)
    else:
        start_tp, _ = _dim_type_arg(ctx, start_pair, layer="Flatten", label="start_dim", index=0, allow_negative=True)
    if end_pair is None:
        end_tp: Type = LiteralType(-1, fallback=int_inst)
    else:
        end_tp, _ = _dim_type_arg(ctx, end_pair, layer="Flatten", label="end_dim", index=1, allow_negative=True)
    return _torch_carrier(ctx.api, "Flatten", [start_tp, end_tp])


def _flatten_call(ctx: MethodContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_FLATTEN_FULLNAME, 2)
    if args is None:
        return None
    start_val = _int_value(args[0])
    end_val = _int_value(args[1])
    if start_val is None or end_val is None:
        return None

    def apply(x_tp: Type) -> Type | None:
        if not _is_tensor(x_tp):
            return None
        parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
        if parts is None:
            return None
        dims, x_dt = parts
        if any(isinstance(d, UnpackType) for d in dims):
            return None
        rank = len(dims)
        eff_rank = max(rank, 1)  # torch treats 0-d flatten(0, -1) as (1,), rejects start=1
        s = start_val + eff_rank if start_val < 0 else start_val
        e = end_val + eff_rank if end_val < 0 else end_val
        if not (0 <= s < eff_rank and 0 <= e < eff_rank):
            ctx.api.fail(
                f"Flatten dims {start_val} to {end_val} are out of range for {rank} dimensions",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return None
        if s > e:
            ctx.api.fail(
                f"Flatten start_dim ({start_val}) cannot be larger than end_dim ({end_val})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return None
        if rank == 0:
            return _make_torch_tensor(ctx, [1], x_dt)
        mid = dims[s : e + 1]
        int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
        if any(not isinstance(d, (int, TypeVarType)) for d in mid):
            merged: int | Type = int_inst
        else:
            merged = _mul_dims(ctx, "flatten", 0, mid)
        return _make_torch_tensor(ctx, [*dims[:s], merged, *dims[e + 1 :]], x_dt)

    return _apply_unary_tensor(ctx, apply)


# ---------------------------------------------------------------------------
# nn.Softmax & nn.LogSoftmax (#561)
# ---------------------------------------------------------------------------


def _softmax_init(carrier_name: str) -> Callable[[FunctionContext], Type | None]:
    def init(ctx: FunctionContext) -> Type | None:
        dim_pair = _named_arg(ctx, "dim", 0)
        if dim_pair is None or _is_none_type(dim_pair[0]):
            dim_tp: Type = AnyType(TypeOfAny.special_form)
        else:
            dim_tp, _ = _dim_type_arg(ctx, dim_pair, layer=carrier_name, label="dim", index=0, allow_negative=True)
        return _torch_carrier(ctx.api, carrier_name, [dim_tp])

    return init


def _softmax_call(carrier_name: str, fullname: str) -> Callable[[MethodContext], Type | None]:
    def call(ctx: MethodContext) -> Type | None:
        args = _carrier_args(ctx.type, fullname, 1)
        if args is None:
            return None
        dim_val = _int_value(args[0])

        def apply(x_tp: Type) -> Type | None:
            if not _is_tensor(x_tp):
                return None
            parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
            if parts is None:
                return None
            dims, x_dt = parts
            x_name = _dtype_fullname(x_dt)
            if x_name is not None and not x_name.startswith(_FLOAT_PREFIX):
                return None  # PyTorch softmax only has float kernels
            if dim_val is not None and not any(isinstance(d, UnpackType) for d in dims):
                rank = len(dims)
                eff_rank = max(rank, 1)
                if not (-eff_rank <= dim_val < eff_rank):
                    ctx.api.fail(
                        f"{carrier_name} dim {dim_val} is out of range for {rank} dimensions (shape {_dims_str(dims)})",
                        ctx.context,
                        code=NUMTY_AXIS,
                    )
                    return None
            return _make_torch_tensor(ctx, list(dims), x_dt)

        return _apply_unary_tensor(ctx, apply)

    return call


# ---------------------------------------------------------------------------
# nn.Conv1d / 2d / 3d, MaxPool1d / 2d, AvgPool1d / 2d, AdaptiveAvgPool2d (#562)
# ---------------------------------------------------------------------------


def _str_literal(tp: Type) -> str | None:
    proper = get_proper_type(tp)
    if isinstance(proper, LiteralType) and isinstance(proper.value, str):
        return proper.value
    if isinstance(proper, Instance) and proper.type.fullname == STR_FULLNAME and proper.last_known_value is not None:
        return _str_literal(proper.last_known_value)
    return None


def _ntuple_int_arg(
    ctx: FunctionContext,
    pair: tuple[Type, Expression | None] | None,
    ndim: int,
    *,
    default: int | None,
    layer: str,
    label: str,
    min_value: int = 1,
    max_value: int | None = None,
    allow_str_pad: bool = False,
) -> tuple[TupleType | None, bool]:
    """Read an int or N-tuple spatial hyperparameter into a fixed-length `TupleType`."""
    int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
    str_inst = ctx.api.named_generic_type(STR_FULLNAME, [])
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    if pair is None or _is_none_type(pair[0]):
        if default is None:
            return None, True
        lit = LiteralType(default, fallback=int_inst)
        return TupleType([lit] * ndim, fallback=fallback), True
    tp, expr = pair
    if allow_str_pad:
        sval = _str_literal(tp)
        if sval is None and expr is not None and getattr(expr, "value", None) in ("same", "valid"):
            sval = getattr(expr, "value")
        if sval in ("same", "valid"):
            lit_s = LiteralType(sval, fallback=str_inst)
            return TupleType([lit_s] * ndim, fallback=fallback), True
    if isinstance(expr, (TupleExpr, ListExpr)):
        if len(expr.items) != ndim:
            return None, True
        lookup = getattr(ctx.api, "lookup_type_or_none", None)
        items: list[Type] = []
        for i, elt in enumerate(expr.items):
            elt_tp = (lookup(elt) if lookup is not None else None) or AnyType(TypeOfAny.special_form)
            d_tp, ok = _dim_type_arg(
                ctx, (elt_tp, elt), layer=layer, label=label, index=i, min_value=min_value, max_value=max_value
            )
            if not ok:
                return None, False
            items.append(d_tp)
        return TupleType(items, fallback=fallback), True
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        if len(proper.items) != ndim:
            return None, True
        items = []
        for i, item in enumerate(proper.items):
            d_tp, ok = _dim_type_arg(
                ctx, (item, None), layer=layer, label=label, index=i, min_value=min_value, max_value=max_value
            )
            if not ok:
                return None, False
            items.append(d_tp)
        return TupleType(items, fallback=fallback), True
    d_tp, ok = _dim_type_arg(ctx, pair, layer=layer, label=label, index=0, min_value=min_value, max_value=max_value)
    if not ok:
        return None, False
    return TupleType([d_tp] * ndim, fallback=fallback), True


def _unpack_spatial_spec(spec_tp: Type, ndim: int) -> tuple[
    list[int | None], list[int | None], list[int | str | None], list[int | None]
] | None:
    """Decode `TupleType[KernelTuple, StrideTuple, PadTuple, DilTuple]`."""
    proper = get_proper_type(spec_tp)
    if not isinstance(proper, TupleType) or len(proper.items) != 4:
        return None
    parts: list[list[Any]] = []
    for idx, sub in enumerate(proper.items):
        p = get_proper_type(sub)
        if not isinstance(p, TupleType) or len(p.items) != ndim:
            return None
        vals: list[Any] = []
        for item in p.items:
            v = _int_value(item)
            if v is not None:
                vals.append(v)
            elif idx == 2:
                vals.append(_str_literal(item))
            else:
                vals.append(None)
        parts.append(vals)
    return parts[0], parts[1], parts[2], parts[3]


def _conv_init(carrier_name: str, ndim: int) -> Callable[[FunctionContext], Type | None]:
    def init(ctx: FunctionContext) -> Type | None:
        in_tp, ok_in = _dim_type_arg(
            ctx, _named_arg(ctx, "in_channels", 0), layer=carrier_name, label="in_channels", index=0, min_value=1
        )
        out_tp, ok_out = _dim_type_arg(
            ctx, _named_arg(ctx, "out_channels", 1), layer=carrier_name, label="out_channels", index=1, min_value=1
        )
        k_tup, ok_k = _ntuple_int_arg(
            ctx, _named_arg(ctx, "kernel_size", 2), ndim, default=None, layer=carrier_name, label="kernel_size",
            max_value=MAX_LAYER_PARAM,
        )
        s_tup, ok_s = _ntuple_int_arg(
            ctx, _named_arg(ctx, "stride", 3), ndim, default=1, layer=carrier_name, label="stride",
            max_value=MAX_LAYER_PARAM,
        )
        p_tup, ok_p = _ntuple_int_arg(
            ctx, _named_arg(ctx, "padding", 4), ndim, default=0, layer=carrier_name, label="padding",
            min_value=0, max_value=MAX_LAYER_PARAM, allow_str_pad=True,
        )
        d_tup, ok_d = _ntuple_int_arg(
            ctx, _named_arg(ctx, "dilation", 5), ndim, default=1, layer=carrier_name, label="dilation",
            max_value=MAX_LAYER_PARAM,
        )
        g_pair = _named_arg(ctx, "groups", 6)
        int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
        if g_pair is None:
            g_tp: Type = LiteralType(1, fallback=int_inst)
            ok_g = True
        else:
            g_tp, ok_g = _dim_type_arg(
                ctx, g_pair, layer=carrier_name, label="groups", index=6, min_value=1, max_value=MAX_LAYER_PARAM
            )
        if not (ok_in and ok_out and ok_k and ok_s and ok_p and ok_d and ok_g):
            return None
        g_val = _int_value(g_tp)
        in_val = _int_value(in_tp)
        out_val = _int_value(out_tp)
        if g_val is not None and in_val is not None and in_val % g_val != 0:
            ctx.api.fail(
                f"{carrier_name} in_channels ({in_val}) must be divisible by groups ({g_val})",
                ctx.context,
                code=NUMTY_VALUE,
            )
            return None
        if g_val is not None and out_val is not None and out_val % g_val != 0:
            ctx.api.fail(
                f"{carrier_name} out_channels ({out_val}) must be divisible by groups ({g_val})",
                ctx.context,
                code=NUMTY_VALUE,
            )
            return None
        if p_tup is not None and s_tup is not None:
            if any(_str_literal(pi) == "same" for pi in p_tup.items):
                if any((sv := _int_value(si)) is not None and sv != 1 for si in s_tup.items):
                    ctx.api.fail(
                        f"{carrier_name} padding='same' is not supported for strided convolutions",
                        ctx.context,
                        code=NUMTY_VALUE,
                    )
                    return None
        dtype_tp = _layer_dtype(ctx, _named_arg(ctx, "dtype"))
        if dtype_tp is None:
            return None
        bias_tp = _bool_type_arg(ctx, _named_arg(ctx, "bias", 7), default=True)
        fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
        spec_tp: Type = (
            TupleType([k_tup, s_tup, p_tup, d_tup], fallback=fallback)
            if (k_tup is not None and s_tup is not None and p_tup is not None and d_tup is not None)
            else AnyType(TypeOfAny.special_form)
        )
        return _torch_carrier(ctx.api, carrier_name, [in_tp, out_tp, spec_tp, g_tp, dtype_tp, bias_tp])

    return init


def _conv_call(carrier_name: str, fullname: str, ndim: int) -> Callable[[MethodContext], Type | None]:
    ranks = (ndim + 1, ndim + 2)

    def call(ctx: MethodContext) -> Type | None:
        args = _carrier_args(ctx.type, fullname, 6)
        if args is None:
            return None
        in_tp, out_tp, spec_tp, _, layer_dt, _ = args
        spec = _unpack_spatial_spec(spec_tp, ndim)

        def apply(x_tp: Type) -> Type | None:
            if not _is_tensor(x_tp):
                return None
            parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
            if parts is None:
                return None
            dims, x_dt = parts
            if any(isinstance(d, UnpackType) for d in dims):
                return None
            if len(dims) not in ranks:
                ctx.api.fail(
                    f"{carrier_name} expects {ranks[0]}D or {ranks[1]}D input, got {len(dims)}D "
                    f"(shape {_dims_str(dims)})",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
                return None
            has_batch = len(dims) == ndim + 2
            c_idx = 1 if has_batch else 0
            if not _check_axis_dim(
                ctx, dims[c_idx], in_tp, layer=carrier_name, axis_desc=f"channel dimension (axis {c_idx})", dims=dims
            ):
                return None
            result_dt = _check_matching_dtype(x_dt, layer_dt)
            if result_dt is None:
                return None
            spatial_in = dims[c_idx + 1 :]
            int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
            spatial_out: list[int | Type] = []
            if spec is None:
                spatial_out = [int_inst] * ndim
            else:
                ks, ss, ps, ds = spec
                for i, (d_in, k, s, p, dil) in enumerate(zip(spatial_in, ks, ss, ps, ds)):
                    out_d, err = spatial_out_dim(ctx, d_in, k, s, p, dil, axis_index=i)
                    if err is not None:
                        ctx.api.fail(
                            f"{carrier_name} spatial axis {i}: {err} (shape {_dims_str(dims)})",
                            ctx.context,
                            code=NUMTY_SHAPE,
                        )
                        return None
                    spatial_out.append(out_d if out_d is not None else int_inst)
            prefix: list[int | Type] = [dims[0], _axis_of(out_tp)] if has_batch else [_axis_of(out_tp)]
            return _make_torch_tensor(ctx, [*prefix, *spatial_out], result_dt)

        return _apply_unary_tensor(ctx, apply)

    return call


def _conv_weight(ctx: AttributeContext) -> Type | None:
    """`.weight` on `Conv1d/2d/3d` -> `Tensor[tuple[OutC, InC // Groups, *Kernel], DType]`."""
    for full, ndim in ((TORCH_CONV1D_FULLNAME, 1), (TORCH_CONV2D_FULLNAME, 2), (TORCH_CONV3D_FULLNAME, 3)):
        args = _carrier_args(ctx.type, full, 6)
        if args is None:
            continue
        in_tp, out_tp, spec_tp, g_tp, layer_dt, _ = args
        spec = _unpack_spatial_spec(spec_tp, ndim)
        int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
        in_val = _int_value(in_tp)
        g_val = _int_value(g_tp)
        if in_val is not None and g_val is not None and g_val > 0:
            in_per_group: int | Type = in_val // g_val
        elif g_val == 1:
            in_per_group = _axis_of(in_tp)
        else:
            in_per_group = int_inst
        k_dims: list[int | Type] = (
            [k if k is not None else int_inst for k in spec[0]] if spec is not None else [int_inst] * ndim
        )
        return _make_torch_tensor(ctx, [_axis_of(out_tp), in_per_group, *k_dims], layer_dt)
    return None


def _conv_bias(ctx: AttributeContext) -> Type | None:
    for full in (TORCH_CONV1D_FULLNAME, TORCH_CONV2D_FULLNAME, TORCH_CONV3D_FULLNAME):
        args = _carrier_args(ctx.type, full, 6)
        if args is None:
            continue
        _, out_tp, _, _, layer_dt, bias_tp = args
        proper_bias = get_proper_type(bias_tp)
        if isinstance(proper_bias, LiteralType) and proper_bias.value is False:
            return NoneType()
        tensor = _make_torch_tensor(ctx, [_axis_of(out_tp)], layer_dt)
        if tensor is None:
            return None
        if isinstance(proper_bias, LiteralType) and proper_bias.value is True:
            return tensor
        return UnionType([tensor, NoneType()])
    return None


def _pool_init(carrier_name: str, ndim: int, *, has_dilation: bool) -> Callable[[FunctionContext], Type | None]:
    def init(ctx: FunctionContext) -> Type | None:
        if has_dilation:
            ret_idx = _named_arg(ctx, "return_indices")
            if ret_idx is not None:
                ret_b = _bool_type_arg(ctx, ret_idx, default=False)
                if not (isinstance(ret_b, LiteralType) and ret_b.value is False):
                    return None  # return_indices=True returns a 2-tuple; leave to stubs
        k_tup, ok_k = _ntuple_int_arg(
            ctx, _named_arg(ctx, "kernel_size", 0), ndim, default=None, layer=carrier_name, label="kernel_size",
            max_value=MAX_LAYER_PARAM,
        )
        s_pair = _named_arg(ctx, "stride", 1)
        if s_pair is None or _is_none_type(s_pair[0]):
            s_tup, ok_s = k_tup, True  # PyTorch default: stride == kernel_size
        else:
            s_tup, ok_s = _ntuple_int_arg(
                ctx, s_pair, ndim, default=None, layer=carrier_name, label="stride", max_value=MAX_LAYER_PARAM
            )
        p_tup, ok_p = _ntuple_int_arg(
            ctx, _named_arg(ctx, "padding", 2), ndim, default=0, layer=carrier_name, label="padding",
            min_value=0, max_value=MAX_LAYER_PARAM,
        )
        if has_dilation:
            d_tup, ok_d = _ntuple_int_arg(
                ctx, _named_arg(ctx, "dilation", 3), ndim, default=1, layer=carrier_name, label="dilation",
                max_value=MAX_LAYER_PARAM,
            )
        else:
            int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
            fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
            d_tup, ok_d = TupleType([LiteralType(1, fallback=int_inst)] * ndim, fallback=fallback), True
        if not (ok_k and ok_s and ok_p and ok_d):
            return None
        ceil_tp = _bool_type_arg(ctx, _named_arg(ctx, "ceil_mode"), default=False)
        fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
        spec_tp: Type = (
            TupleType([k_tup, s_tup, p_tup, d_tup], fallback=fallback)
            if (k_tup is not None and s_tup is not None and p_tup is not None and d_tup is not None)
            else AnyType(TypeOfAny.special_form)
        )
        return _torch_carrier(ctx.api, carrier_name, [spec_tp, ceil_tp])

    return init


def _pool_call(carrier_name: str, fullname: str, ndim: int) -> Callable[[MethodContext], Type | None]:
    ranks = (ndim + 1, ndim + 2)

    def call(ctx: MethodContext) -> Type | None:
        args = _carrier_args(ctx.type, fullname, 2)
        if args is None:
            return None
        spec_tp, ceil_tp = args
        spec = _unpack_spatial_spec(spec_tp, ndim)
        proper_ceil = get_proper_type(ceil_tp)
        ceil_mode = (
            proper_ceil.value
            if isinstance(proper_ceil, LiteralType) and isinstance(proper_ceil.value, bool)
            else None
        )

        def apply(x_tp: Type) -> Type | None:
            if not _is_tensor(x_tp):
                return None
            parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
            if parts is None:
                return None
            dims, x_dt = parts
            if any(isinstance(d, UnpackType) for d in dims):
                return None
            if len(dims) not in ranks:
                ctx.api.fail(
                    f"{carrier_name} expects {ranks[0]}D or {ranks[1]}D input, got {len(dims)}D "
                    f"(shape {_dims_str(dims)})",
                    ctx.context,
                    code=NUMTY_SHAPE,
                )
                return None
            x_name = _dtype_fullname(x_dt)
            if x_name is not None and not x_name.startswith(_FLOAT_PREFIX):
                return None
            prefix = dims[:-ndim]
            spatial_in = dims[-ndim:]
            int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
            if spec is None or ceil_mode is None:
                spatial_out: list[int | Type] = [int_inst] * ndim
            else:
                ks, ss, ps, ds = spec
                spatial_out = []
                for i, (d_in, k, s, p, dil) in enumerate(zip(spatial_in, ks, ss, ps, ds)):
                    out_d, err = spatial_out_dim(ctx, d_in, k, s, p, dil, ceil_mode=ceil_mode, axis_index=i)
                    if err is not None:
                        ctx.api.fail(
                            f"{carrier_name} spatial axis {i}: {err} (shape {_dims_str(dims)})",
                            ctx.context,
                            code=NUMTY_SHAPE,
                        )
                        return None
                    spatial_out.append(out_d if out_d is not None else int_inst)
            return _make_torch_tensor(ctx, [*prefix, *spatial_out], x_dt)

        return _apply_unary_tensor(ctx, apply)

    return call


def _adaptive_avgpool2d_init(ctx: FunctionContext) -> Type | None:
    pair = _named_arg(ctx, "output_size", 0)
    fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    if pair is None:
        return None
    tp, expr = pair
    if isinstance(expr, (TupleExpr, ListExpr)) and len(expr.items) == 2:
        lookup = getattr(ctx.api, "lookup_type_or_none", None)
        items: list[Type] = []
        for i, elt in enumerate(expr.items):
            elt_tp = (lookup(elt) if lookup is not None else None) or AnyType(TypeOfAny.special_form)
            if _is_none_type(elt_tp) or getattr(elt, "fullname", None) == "builtins.None":
                items.append(NoneType())
            else:
                d_tp, ok = _dim_type_arg(
                    ctx, (elt_tp, elt), layer="AdaptiveAvgPool2d", label="output_size", index=i,
                    min_value=1, max_value=MAX_LAYER_PARAM,
                )
                if not ok:
                    return None
                items.append(d_tp)
        return _torch_carrier(ctx.api, "AdaptiveAvgPool2d", [TupleType(items, fallback=fallback)])
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType) and len(proper.items) == 2:
        items = []
        for i, item in enumerate(proper.items):
            if _is_none_type(item):
                items.append(NoneType())
            else:
                d_tp, ok = _dim_type_arg(
                    ctx, (item, None), layer="AdaptiveAvgPool2d", label="output_size", index=i,
                    min_value=1, max_value=MAX_LAYER_PARAM,
                )
                if not ok:
                    return None
                items.append(d_tp)
        return _torch_carrier(ctx.api, "AdaptiveAvgPool2d", [TupleType(items, fallback=fallback)])
    d_tp, ok = _dim_type_arg(
        ctx, pair, layer="AdaptiveAvgPool2d", label="output_size", index=0, min_value=1, max_value=MAX_LAYER_PARAM
    )
    if not ok:
        return None
    return _torch_carrier(ctx.api, "AdaptiveAvgPool2d", [TupleType([d_tp, d_tp], fallback=fallback)])


def _adaptive_avgpool2d_call(ctx: MethodContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_ADAPTIVE_AVGPOOL2D_FULLNAME, 1)
    if args is None:
        return None
    proper = get_proper_type(args[0])
    if not isinstance(proper, TupleType) or len(proper.items) != 2:
        return None
    out_h_tp, out_w_tp = proper.items

    def apply(x_tp: Type) -> Type | None:
        if not _is_tensor(x_tp):
            return None
        parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
        if parts is None:
            return None
        dims, x_dt = parts
        if any(isinstance(d, UnpackType) for d in dims):
            return None
        if len(dims) not in (3, 4):
            ctx.api.fail(
                f"AdaptiveAvgPool2d expects 3D or 4D input, got {len(dims)}D (shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return None
        x_name = _dtype_fullname(x_dt)
        if x_name is not None and not x_name.startswith(_FLOAT_PREFIX):
            return None
        h_out: int | Type = dims[-2] if _is_none_type(out_h_tp) else _axis_of(out_h_tp)
        w_out: int | Type = dims[-1] if _is_none_type(out_w_tp) else _axis_of(out_w_tp)
        return _make_torch_tensor(ctx, [*dims[:-2], h_out, w_out], x_dt)

    return _apply_unary_tensor(ctx, apply)


# ---------------------------------------------------------------------------
# nn.Sequential (#562)
# ---------------------------------------------------------------------------


def _sequential_init(ctx: FunctionContext) -> Type | None:
    """`nn.Sequential(l1, l2, ...)` -> `numty.torch.Sequential[T1, T2, ...]`."""
    # Only positional `*args` modules; OrderedDict form falls back cleanly.
    if not any(ctx.arg_types):
        return None  # code that makes an empty one fills it, sometimes in another function
    layers: list[Type] = []
    for group in ctx.arg_types:
        for tp in group:
            proper = get_proper_type(tp)
            if isinstance(proper, Instance) and proper.type.fullname in (
                "collections.OrderedDict", "builtins.dict", "typing.OrderedDict"
            ):
                return None
            layers.append(proper)
            if len(layers) > MAX_SEQUENTIAL_LAYERS:
                return None
    return _torch_carrier(ctx.api, "Sequential", layers)


def _apply_layer_step(ctx: MethodContext, layer_tp: Type, x_tp: Type) -> Type | None:
    """Apply one child module type of `nn.Sequential` to tensor `x_tp`."""
    proper = get_proper_type(layer_tp)
    if not isinstance(proper, Instance):
        return None
    full = proper.type.fullname
    if full in _SAME_SHAPE_MODULES:
        if not _is_tensor(x_tp):
            return None
        parts = _parts_or_unpack(x_tp) or _known_rank_parts(x_tp)
        if parts is not None:
            x_name = _dtype_fullname(parts[1])
            if x_name is not None and not x_name.startswith(_FLOAT_PREFIX):
                return None
        return x_tp
    caller = _CALLERS.get(full)
    if caller is None:
        return None
    sub_ctx = ctx._replace(type=proper, arg_types=[[x_tp]], args=[[]], callee_arg_names=["input"])
    return caller(sub_ctx)


_RETURNS_CHANGED = frozenset({"append", "extend", "insert", "__iadd__", "__imul__"})


def _changed_sequential(ctx: MethodContext) -> Type | None:
    """`net.append(l)`: `net` with other layers, so the `torch.nn.Sequential` of the stubs."""
    result = get_proper_type(ctx.default_return_type)
    if not isinstance(result, Instance) or result.type.fullname != TORCH_SEQUENTIAL_FULLNAME:
        return None
    return result.type.bases[0]


def _sequential_call(ctx: MethodContext) -> Type | None:
    proper = get_proper_type(ctx.type)
    if not isinstance(proper, Instance) or proper.type.fullname != TORCH_SEQUENTIAL_FULLNAME:
        return None
    child_layers = list(proper.args)

    def apply(x_tp: Type) -> Type | None:
        cur: Type = x_tp
        for layer_tp in child_layers:
            nxt = _apply_layer_step(ctx, layer_tp, cur)
            if nxt is None:
                return None
            cur = nxt
        return cur

    return _apply_unary_tensor(ctx, apply)


# ---------------------------------------------------------------------------
# A cast of the parameters
# ---------------------------------------------------------------------------

_CASTS = {"half": "numpy.float16", "float": "numpy.float32", "double": "numpy.float64"}


def _with_any_bias(tp: Type) -> Type:
    """The type of a torch or MLX layer that says nothing of its bias."""
    layer = get_proper_type(tp)
    if not isinstance(layer, Instance) or "_BiasT_co" not in layer.type.type_vars:
        return tp
    return layer.copy_modified(args=[
        AnyType(TypeOfAny.special_form) if name == "_BiasT_co" else arg
        for name, arg in zip(layer.type.type_vars, layer.args)
    ])


def _recast(tp: Type, dtype: Type) -> Type:
    """The type of a layer with its dtype replaced, and those of the layers a `Sequential` holds."""
    layer = get_proper_type(tp)
    if not isinstance(layer, Instance) or not layer.type.fullname.startswith(TORCH_CARRIER_PREFIX):
        return tp
    if layer.type.fullname == TORCH_SEQUENTIAL_FULLNAME:
        return layer.copy_modified(args=[_recast(arg, dtype) for arg in layer.args])
    names = layer.type.type_vars
    return layer.copy_modified(args=[
        dtype if name == "_DTypeT_co" else arg for name, arg in zip(names, layer.args)
    ]) if len(names) == len(layer.args) else tp


def _layer_cast(name: str) -> Callable[[MethodContext], Type | None]:
    """`layer.half()`, `double`, `float`, and `to`, `type`, `bfloat16`, whose dtype is unknown."""

    def cast(ctx: MethodContext) -> Type | None:
        given = [get_proper_type(tp) for group in ctx.arg_types for tp in group]
        if name == "to" and all(
            isinstance(tp, NoneType)
            or isinstance(fallback := tp.fallback if isinstance(tp, LiteralType) else tp, Instance)
            and fallback.type.fullname in ("builtins.str", "builtins.bool", "builtins.int", "torch._C.device")
            for tp in given
        ):
            return None  # moved to a device
        dtype = _construct_dtype(ctx, _CASTS[name]) if name in _CASTS else None
        return _recast(ctx.type, AnyType(TypeOfAny.special_form) if dtype is None else dtype)

    return cast


# ---------------------------------------------------------------------------
# A layer that is one of several, or that changes
# ---------------------------------------------------------------------------


def one_binding_hook(constructor: Callable[..., Type], *, holds_layers: bool = False) -> Callable[..., Type]:
    """The hook of a layer's constructor: its carrier, or the plain class for a layer that is replaced or changed.

    A layer that a cast replaces (`net = net.half()`) keeps its sizes,
    and so does one that another of the same sizes replaces, with or
    without a bias.
    """

    def hook(ctx: FunctionContext) -> Type:
        made = constructor(ctx)
        plain = ctx.default_return_type
        other = SAME_LAYER if made is plain else other_layer(ctx, holds_layers=holds_layers)
        if other & OTHER_LAYER:
            return plain
        if other & OTHER_BIAS:
            made = _with_any_bias(made)
        return _recast(made, AnyType(TypeOfAny.special_form)) if other & OTHER_DTYPE else made

    return hook


def _layers_called(ctx: MethodContext) -> list[Type]:
    """The members of the union that `layer` of `layer(x)` is, else the one layer."""
    call = ctx.context
    callee = call.callee if isinstance(call, CallExpr) else None
    if isinstance(callee, MemberExpr) and callee.name == "forward":
        callee = callee.expr
    layer = None if callee is None else get_proper_type(_quiet_type(ctx, callee))
    if not isinstance(layer, UnionType):
        return [ctx.type]
    return [item for item in layer.items if not isinstance(get_proper_type(item), NoneType)]  # mypy reports a None


def one_of_layers_hook(
    call: Callable[[MethodContext], Type], other_call: Callable[[str], Callable[[MethodContext], Type] | None]
) -> Callable[[MethodContext], Type]:
    """The hook of `layer(x)` for a `layer` that can be a union: `for layer in (self.fc1, self.fc2): x = layer(x)`.

    mypy asks once per member, for each shape `x` can have, but one
    layer meets one shape. A mismatch is reported when no layer takes
    any of the shapes. When some do, the answer is not known.
    """

    def fits(ctx: MethodContext, layer: Type, x: Type) -> bool:
        proper = get_proper_type(layer)
        hook = other_call(proper.type.fullname) if isinstance(proper, Instance) else None
        if hook is None:
            return True
        with ctx.api.msg.filter_errors(save_filtered_errors=True) as found:
            hook(ctx._replace(type=proper, arg_types=[[x], *ctx.arg_types[1:]]))
        return not found.has_new_errors()

    def hook(ctx: MethodContext) -> Type:
        layers = _layers_called(ctx)
        if len(layers) < 2 or len(ctx.arg_types) == 0 or len(ctx.arg_types[0]) != 1:
            return call(ctx)
        given = get_proper_type(ctx.arg_types[0][0])
        shapes = given.items if isinstance(given, UnionType) else [given]
        taken = {fits(ctx, layer, x) for layer in layers for x in shapes}
        if taken != {True, False}:
            return call(ctx)
        unknown = AnyType(TypeOfAny.special_form)
        return call(ctx._replace(arg_types=[[unknown], *ctx.arg_types[1:]]))

    return hook


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

_CONSTRUCTORS: dict[str, Callable[[FunctionContext], Type | None]] = {
    _TORCH_NN_LINEAR: _linear_init,
    _TORCH_NN_PARAMETER: _parameter_init,
    _TORCH_NN_EMBEDDING: _embedding_init,
    _TORCH_NN_LAYERNORM: _layernorm_init,
    _TORCH_NN_BN1D: _batchnorm_init("BatchNorm1d"),
    _TORCH_NN_BN2D: _batchnorm_init("BatchNorm2d"),
    _TORCH_NN_BN3D: _batchnorm_init("BatchNorm3d"),
    _TORCH_NN_GROUPNORM: _groupnorm_init,
    _TORCH_NN_FLATTEN: _flatten_init,
    _TORCH_NN_SOFTMAX: _softmax_init("Softmax"),
    _TORCH_NN_LOGSOFTMAX: _softmax_init("LogSoftmax"),
    _TORCH_NN_CONV1D: _conv_init("Conv1d", 1),
    _TORCH_NN_CONV2D: _conv_init("Conv2d", 2),
    _TORCH_NN_CONV3D: _conv_init("Conv3d", 3),
    _TORCH_NN_MAXPOOL1D: _pool_init("MaxPool1d", 1, has_dilation=True),
    _TORCH_NN_MAXPOOL2D: _pool_init("MaxPool2d", 2, has_dilation=True),
    _TORCH_NN_AVGPOOL1D: _pool_init("AvgPool1d", 1, has_dilation=False),
    _TORCH_NN_AVGPOOL2D: _pool_init("AvgPool2d", 2, has_dilation=False),
    _TORCH_NN_ADAPTIVE_AVGPOOL2D: _adaptive_avgpool2d_init,
    _TORCH_NN_SEQUENTIAL: _sequential_init,
}

_CALLERS: dict[str, Callable[[MethodContext], Type | None]] = {
    TORCH_LINEAR_FULLNAME: _linear_call,
    TORCH_EMBEDDING_FULLNAME: _embedding_call,
    TORCH_LAYERNORM_FULLNAME: _layernorm_call,
    TORCH_BN1D_FULLNAME: _batchnorm_call("BatchNorm1d", TORCH_BN1D_FULLNAME, (2, 3)),
    TORCH_BN2D_FULLNAME: _batchnorm_call("BatchNorm2d", TORCH_BN2D_FULLNAME, (4,)),
    TORCH_BN3D_FULLNAME: _batchnorm_call("BatchNorm3d", TORCH_BN3D_FULLNAME, (5,)),
    TORCH_GROUPNORM_FULLNAME: _groupnorm_call,
    TORCH_FLATTEN_FULLNAME: _flatten_call,
    TORCH_SOFTMAX_FULLNAME: _softmax_call("Softmax", TORCH_SOFTMAX_FULLNAME),
    TORCH_LOGSOFTMAX_FULLNAME: _softmax_call("LogSoftmax", TORCH_LOGSOFTMAX_FULLNAME),
    TORCH_CONV1D_FULLNAME: _conv_call("Conv1d", TORCH_CONV1D_FULLNAME, 1),
    TORCH_CONV2D_FULLNAME: _conv_call("Conv2d", TORCH_CONV2D_FULLNAME, 2),
    TORCH_CONV3D_FULLNAME: _conv_call("Conv3d", TORCH_CONV3D_FULLNAME, 3),
    TORCH_MAXPOOL1D_FULLNAME: _pool_call("MaxPool1d", TORCH_MAXPOOL1D_FULLNAME, 1),
    TORCH_MAXPOOL2D_FULLNAME: _pool_call("MaxPool2d", TORCH_MAXPOOL2D_FULLNAME, 2),
    TORCH_AVGPOOL1D_FULLNAME: _pool_call("AvgPool1d", TORCH_AVGPOOL1D_FULLNAME, 1),
    TORCH_AVGPOOL2D_FULLNAME: _pool_call("AvgPool2d", TORCH_AVGPOOL2D_FULLNAME, 2),
    TORCH_ADAPTIVE_AVGPOOL2D_FULLNAME: _adaptive_avgpool2d_call,
    TORCH_SEQUENTIAL_FULLNAME: _sequential_call,
}

_WEIGHT_ATTRS: dict[str, Callable[[AttributeContext], Type | None]] = {
    _TORCH_NN_LINEAR: _linear_weight,
    TORCH_LINEAR_FULLNAME: _linear_weight,
    _TORCH_NN_EMBEDDING: _embedding_weight,
    TORCH_EMBEDDING_FULLNAME: _embedding_weight,
    _TORCH_NN_LAYERNORM: _layernorm_param("weight"),
    TORCH_LAYERNORM_FULLNAME: _layernorm_param("weight"),
    _TORCH_NN_BN1D: _batchnorm_param(TORCH_BN1D_FULLNAME),
    TORCH_BN1D_FULLNAME: _batchnorm_param(TORCH_BN1D_FULLNAME),
    _TORCH_NN_BN2D: _batchnorm_param(TORCH_BN2D_FULLNAME),
    TORCH_BN2D_FULLNAME: _batchnorm_param(TORCH_BN2D_FULLNAME),
    _TORCH_NN_BN3D: _batchnorm_param(TORCH_BN3D_FULLNAME),
    TORCH_BN3D_FULLNAME: _batchnorm_param(TORCH_BN3D_FULLNAME),
    _TORCH_NN_NORMBASE: _normbase_param,
    _TORCH_NN_GROUPNORM: _groupnorm_param,
    TORCH_GROUPNORM_FULLNAME: _groupnorm_param,
    _TORCH_NN_CONV1D: _conv_weight,
    TORCH_CONV1D_FULLNAME: _conv_weight,
    _TORCH_NN_CONV2D: _conv_weight,
    TORCH_CONV2D_FULLNAME: _conv_weight,
    _TORCH_NN_CONV3D: _conv_weight,
    TORCH_CONV3D_FULLNAME: _conv_weight,
    _TORCH_NN_CONVND: _conv_weight,
}

_BIAS_ATTRS: dict[str, Callable[[AttributeContext], Type | None]] = {
    _TORCH_NN_LINEAR: _linear_bias,
    TORCH_LINEAR_FULLNAME: _linear_bias,
    _TORCH_NN_LAYERNORM: _layernorm_param("bias"),
    TORCH_LAYERNORM_FULLNAME: _layernorm_param("bias"),
    _TORCH_NN_BN1D: _batchnorm_param(TORCH_BN1D_FULLNAME),
    TORCH_BN1D_FULLNAME: _batchnorm_param(TORCH_BN1D_FULLNAME),
    _TORCH_NN_BN2D: _batchnorm_param(TORCH_BN2D_FULLNAME),
    TORCH_BN2D_FULLNAME: _batchnorm_param(TORCH_BN2D_FULLNAME),
    _TORCH_NN_BN3D: _batchnorm_param(TORCH_BN3D_FULLNAME),
    TORCH_BN3D_FULLNAME: _batchnorm_param(TORCH_BN3D_FULLNAME),
    _TORCH_NN_NORMBASE: _normbase_param,
    _TORCH_NN_GROUPNORM: _groupnorm_param,
    TORCH_GROUPNORM_FULLNAME: _groupnorm_param,
    _TORCH_NN_CONV1D: _conv_bias,
    TORCH_CONV1D_FULLNAME: _conv_bias,
    _TORCH_NN_CONV2D: _conv_bias,
    TORCH_CONV2D_FULLNAME: _conv_bias,
    _TORCH_NN_CONV3D: _conv_bias,
    TORCH_CONV3D_FULLNAME: _conv_bias,
    _TORCH_NN_CONVND: _conv_bias,
}


def _call_hook(layer: str) -> Callable[[MethodContext], Type] | None:
    """The hook of `layer(x)` for a carrier of this full name; else None."""
    caller = _CALLERS.get(layer)
    return None if caller is None else solved(caller)


class TorchLayerRouter(TorchRouter):
    """`TorchRouter` extended with stateful `torch.nn` layer carriers."""

    def function(self, fullname: str) -> Callable[..., Type] | None:
        ctor = _CONSTRUCTORS.get(fullname)
        if ctor is not None:
            hook = solved(ctor, bail=_default)
            return hook if ctor is _parameter_init else one_binding_hook(hook, holds_layers=ctor is _sequential_init)
        return super().function(fullname)

    def method(self, fullname: str) -> Callable[..., Type] | None:
        owner, _, attr = fullname.rpartition(".")
        if attr in ("__call__", "forward"):
            caller = _call_hook(owner)
            if caller is not None:
                return one_of_layers_hook(caller, _call_hook)
        if owner in _CALLERS and (attr in _CASTS or attr in ("to", "type", "bfloat16")):
            return solved(_layer_cast(attr), bail=_default)
        if owner == TORCH_SEQUENTIAL_FULLNAME and attr in _RETURNS_CHANGED:
            return solved(_changed_sequential, bail=_default)
        return super().method(fullname)

    def attribute(self, fullname: str) -> Callable[..., Type] | None:
        owner, _, attr = fullname.rpartition(".")
        if attr == "weight":
            handler = _WEIGHT_ATTRS.get(owner)
            if handler is not None:
                return solved(handler, bail=unknown_hook)
        if attr == "bias":
            handler = _BIAS_ATTRS.get(owner)
            if handler is not None:
                def _bias_bail(ctx: AttributeContext) -> Type:
                    return _default(ctx) if _own(ctx) else unknown_hook(ctx)

                return solved(handler, bail=_bias_bail)
        return super().attribute(fullname)
