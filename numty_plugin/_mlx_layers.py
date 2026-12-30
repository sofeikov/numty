"""_mlx_layers.py — stateful `mlx.nn` layer carriers.

MLX's stubs declare `mlx.nn` layers (`nn.Linear`, `nn.Embedding`,
`nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm`, `nn.BatchNorm`,
`nn.Conv1d/2d/3d`, `nn.MaxPool*`/`AvgPool*`, `nn.RNN`/`GRU`/`LSTM`,
`nn.MultiHeadAttention`, `nn.Sequential`, ...) with no type parameters.
This module gives their constructors phantom generic carriers
(`numty.mlx.<Layer>`) and checks calls and parameter reads against the
carried sizes and flags, using MLX's channels-last layout.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from mypy.nodes import ARG_POS, TypeInfo
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, NoneType, TupleType, Type, TypeOfAny, UnionType, UnpackType, get_proper_type,
)

from ._errors import NUMTY_SHAPE, NUMTY_VALUE
from ._jax import MLX_MODULE, activation_hook
from ._library import mlx_mode
from ._limits import MAX_LAYER_PARAM, MAX_SEQUENTIAL_LAYERS
from ._mlx import (
    MLX_CARRIER_METHOD,
    MLX_CARRIER_PREFIX,
    MlxRouter,
    _literal_ints,
    _mlx_array,
    erase_hook,
    mlx_hook,
    widen_hook,
)
from ._reshape import _construct_dtype, _dtype_fullname, _is_none_type
from ._spatial import spatial_out_dim
from ._torch_layers import (
    _axis_of, _bool_type_arg, _carrier_args, _check_axis_dim, _dim_type_arg, _named_arg, one_binding_hook,
    one_of_layers_hook,
)
from ._types import _dim_str, _dim_value, _dims_provably_ne, _dims_str, _parts_or_unpack

__all__ = ["MLX_CARRIER_PREFIX", "MlxLayerRouter"]

MLX_LINEAR_FULLNAME = MLX_MODULE + ".Linear"
_MLX_NN_LINEAR = "mlx.nn.layers.linear.Linear"
_MLX_NN_IDENTITY_CALL = "mlx.nn.layers.linear.Identity.__call__"
_MLX_NN_EMBEDDING = "mlx.nn.layers.embedding.Embedding"
_MLX_ACTIVATIONS = "mlx.nn.layers.activations."
_MLX_NN_SEQUENTIAL = "mlx.nn.layers.containers.Sequential"
_MLX_NN_RECURRENT = {f"mlx.nn.layers.recurrent.{name}": name for name in ("RNN", "GRU", "LSTM")}
_MLX_NN_ATTENTION = "mlx.nn.layers.transformer.MultiHeadAttention"
_MLX_NN_CONVS = {f"mlx.nn.layers.convolution.Conv{n}d": n for n in (1, 2, 3)}
_MLX_NN_POOLS = {f"mlx.nn.layers.pooling.{kind}Pool{n}d": n for kind in ("Max", "Avg") for n in (1, 2, 3)}

# `nn.relu(x)` and the rest: a float array comes back with its shape and dtype.
MLX_NN_FUNCTIONS = frozenset({
    "sigmoid", "relu", "relu2", "relu6", "leaky_relu", "log_softmax", "elu", "softmax", "softplus", "softsign",
    "softshrink", "celu", "silu", "log_sigmoid", "gelu", "gelu_approx", "gelu_fast_approx", "selu", "mish",
    "hardswish", "hard_tanh", "hard_shrink", "tanh",
})
# The layers `nn.ReLU()` and the rest, whose call is the function's.
MLX_NN_ACTIVATIONS = frozenset({
    "Sigmoid", "ReLU", "ReLU2", "ReLU6", "LeakyReLU", "LogSoftmax", "ELU", "Softmax", "Softplus", "Softsign",
    "Softshrink", "CELU", "SiLU", "LogSigmoid", "GELU", "SELU", "Mish", "Hardswish", "HardTanh", "HardShrink", "Tanh",
})
# Layers whose call keeps a float array's shape and dtype, as the activations do.
_MLX_SAME_SHAPE_CALLS = frozenset({
    "mlx.nn.layers.dropout.Dropout.__call__",
    "mlx.nn.layers.dropout.Dropout2d.__call__",
    "mlx.nn.layers.dropout.Dropout3d.__call__",
})
# The norms whose last size arg is the last axis they normalize, by their class.
_MLX_NN_NORMS = {
    "mlx.nn.layers.normalization.LayerNorm": "LayerNorm",
    "mlx.nn.layers.normalization.RMSNorm": "RMSNorm",
    "mlx.nn.layers.normalization.GroupNorm": "GroupNorm",
    "mlx.nn.layers.normalization.BatchNorm": "BatchNorm",
}
_NORM_ARITY = {"LayerNorm": 3, "RMSNorm": 1, "GroupNorm": 3, "BatchNorm": 3}
_NORM_DIM_INDEX = {"LayerNorm": 0, "RMSNorm": 0, "GroupNorm": 1, "BatchNorm": 0}
_CONV_OPTIONS = (("kernel_size", 2, None), ("stride", 3, 1), ("padding", 4, 0), ("dilation", 5, 1))
_CONV_GROUPS = ("groups", 6, 1)
# MultiHeadAttention's optional sizes: a layer that names one is not read.
_ATTENTION_OPTIONAL = ("query_input_dims", "key_input_dims", "value_input_dims", "value_dims", "value_output_dims")


def _mlx_layer(api: Any, name: str, args: list[Type]) -> Instance | None:
    """`numty.mlx.<name>[*args]`, or None when `numty.mlx` is not in the build."""
    modules = getattr(api, "modules", None)
    module = modules.get(MLX_MODULE) if modules is not None else None
    sym = module.names.get(name) if module is not None else None
    info = sym.node if sym is not None else None
    return Instance(info, args) if isinstance(info, TypeInfo) else None


def _float32_parts(tp: Type) -> tuple[list[int | Type], Type] | None:
    """An MLX array's axes and dtype, where it is float32 and no axis is a run."""
    parts = _parts_or_unpack(tp)
    if parts is None or not parts[0] or any(isinstance(d, UnpackType) for d in parts[0]):
        return None
    return (list(parts[0]), parts[1]) if _dtype_fullname(parts[1]) == "numpy.float32" else None


# ---------------------------------------------------------------------------
# Linear & Identity
# ---------------------------------------------------------------------------


def linear_init_hook(ctx: FunctionContext) -> Type:
    """`nn.Linear(input_dims, output_dims, bias=True)`: `numty.mlx.Linear[in, out, bias]`."""
    in_tp, ok_in = _dim_type_arg(ctx, _named_arg(ctx, "input_dims", 0), layer="Linear", label="input_dims", index=0)
    out_tp, ok_out = _dim_type_arg(
        ctx, _named_arg(ctx, "output_dims", 1), layer="Linear", label="output_dims", index=1
    )
    bias_tp = _bool_type_arg(ctx, _named_arg(ctx, "bias", 2), default=True)
    made = _mlx_layer(ctx.api, "Linear", [in_tp, out_tp, bias_tp]) if ok_in and ok_out else None
    return ctx.default_return_type if made is None else made


def linear_call_hook(ctx: MethodContext) -> Type:
    """`layer(x)`: the last axis of `x` must be the layer's input size, and becomes its output size."""
    args = _carrier_args(ctx.type, MLX_LINEAR_FULLNAME, 3)
    given = _named_arg(ctx, "x", 0)
    if args is None or given is None:
        return erase_hook(ctx)
    in_tp, out_tp, _ = args
    with mlx_mode():
        parts = _parts_or_unpack(given[0])
        if parts is None or not parts[0] or isinstance(parts[0][-1], UnpackType):
            return erase_hook(ctx)
        dims, dtype = parts
        if not _check_axis_dim(ctx, dims[-1], in_tp, layer="Linear", axis_desc="last dimension", dims=dims):
            return AnyType(TypeOfAny.from_error)
        if _dtype_fullname(dtype) != "numpy.float32":
            return erase_hook(ctx)
        made = _mlx_array(ctx, [*dims[:-1], _axis_of(out_tp)], dtype)
    return erase_hook(ctx) if made is None else made


def identity_call_hook(ctx: MethodContext) -> Type:
    """`nn.Identity()(x)`: returns `x` unchanged for any shape and dtype."""
    given = _named_arg(ctx, "x", 0)
    if given is None:
        return erase_hook(ctx)
    with mlx_mode():
        if _parts_or_unpack(given[0]) is None:
            return erase_hook(ctx)
        return given[0]


# ---------------------------------------------------------------------------
# Embedding & Normalization
# ---------------------------------------------------------------------------


def embedding_init_hook(ctx: FunctionContext) -> Type:
    """`nn.Embedding(num_embeddings, dims)`: `numty.mlx.Embedding[num_embeddings, dims]`."""
    num_tp, ok_n = _dim_type_arg(
        ctx, _named_arg(ctx, "num_embeddings", 0), layer="Embedding", label="num_embeddings", index=0
    )
    dim_tp, ok_d = _dim_type_arg(ctx, _named_arg(ctx, "dims", 1), layer="Embedding", label="dims", index=1)
    made = _mlx_layer(ctx.api, "Embedding", [num_tp, dim_tp]) if ok_n and ok_d else None
    return ctx.default_return_type if made is None else made


def embedding_call_hook(ctx: MethodContext) -> Type:
    """`embed(x)` of integer positions: `x`'s shape and `dims`, float32."""
    args = _carrier_args(ctx.type, MLX_MODULE + ".Embedding", 2)
    given = _named_arg(ctx, "x", 0)
    dtype = _construct_dtype(ctx, "numpy.float32")
    if args is None or given is None or dtype is None:
        return erase_hook(ctx)
    with mlx_mode():
        parts = _parts_or_unpack(given[0])
        kind = None if parts is None else _dtype_fullname(parts[1])
        if parts is None or kind is None or not kind.startswith(("numpy.int", "numpy.uint")):
            return erase_hook(ctx)
        made = _mlx_array(ctx, [*parts[0], _axis_of(args[1])], dtype)
    return erase_hook(ctx) if made is None else made


def norm_init_hook(name: str) -> Callable[[FunctionContext], Type]:
    """Init hook for `LayerNorm`, `RMSNorm`, `GroupNorm`, and `BatchNorm`."""

    def hook(ctx: FunctionContext) -> Type:
        if name == "LayerNorm":
            dim_tp, ok = _dim_type_arg(ctx, _named_arg(ctx, "dims", 0), layer=name, label="dims", index=0)
            if not ok:
                return ctx.default_return_type
            affine_tp = _bool_type_arg(ctx, _named_arg(ctx, "affine", 2), default=True)
            bias_tp = _bool_type_arg(ctx, _named_arg(ctx, "bias", 3), default=True)
            made = _mlx_layer(ctx.api, name, [dim_tp, affine_tp, bias_tp])
            return ctx.default_return_type if made is None else made
        if name == "RMSNorm":
            dim_tp, ok = _dim_type_arg(ctx, _named_arg(ctx, "dims", 0), layer=name, label="dims", index=0)
            made = _mlx_layer(ctx.api, name, [dim_tp]) if ok else None
            return ctx.default_return_type if made is None else made
        if name == "GroupNorm":
            g_tp, ok_g = _dim_type_arg(
                ctx, _named_arg(ctx, "num_groups", 0), layer=name, label="num_groups", index=0, min_value=1
            )
            d_tp, ok_d = _dim_type_arg(ctx, _named_arg(ctx, "dims", 1), layer=name, label="dims", index=1, min_value=1)
            if not ok_g or not ok_d:
                return ctx.default_return_type
            g_val, d_val = _dim_value(g_tp), _dim_value(d_tp)
            if isinstance(g_val, int) and isinstance(d_val, int) and g_val > 0 and d_val % g_val != 0:
                ctx.api.fail(
                    f"GroupNorm dims {d_val} must be divisible by num_groups {g_val}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            affine_tp = _bool_type_arg(ctx, _named_arg(ctx, "affine", 3), default=True)
            made = _mlx_layer(ctx.api, name, [g_tp, d_tp, affine_tp])
            return ctx.default_return_type if made is None else made
        # BatchNorm
        f_tp, ok = _dim_type_arg(ctx, _named_arg(ctx, "num_features", 0), layer=name, label="num_features", index=0)
        if not ok:
            return ctx.default_return_type
        affine_tp = _bool_type_arg(ctx, _named_arg(ctx, "affine", 3), default=True)
        track_tp = _bool_type_arg(ctx, _named_arg(ctx, "track_running_stats", 4), default=True)
        made = _mlx_layer(ctx.api, name, [f_tp, affine_tp, track_tp])
        return ctx.default_return_type if made is None else made

    return hook


def norm_call_hook(name: str) -> Callable[[MethodContext], Type]:
    """`norm(x)` of a float32 array: checks rank and last axis, keeps shape."""

    def hook(ctx: MethodContext) -> Type:
        args = _carrier_args(ctx.type, MLX_MODULE + "." + name, _NORM_ARITY[name])
        given = _named_arg(ctx, "x", 0)
        if args is None or given is None:
            return erase_hook(ctx)
        dim_tp = args[_NORM_DIM_INDEX[name]]
        with mlx_mode():
            parts = _parts_or_unpack(given[0])
            if parts is None or not parts[0] or isinstance(parts[0][-1], UnpackType):
                return erase_hook(ctx)
            dims, dtype = parts
            known_rank = not any(isinstance(d, UnpackType) for d in dims)
            if known_rank:
                if name == "GroupNorm" and len(dims) < 2:
                    ctx.api.fail(
                        f"GroupNorm takes an array of at least 2 axes; got shape {_dims_str(dims)}",
                        ctx.context, code=NUMTY_SHAPE,
                    )
                    return AnyType(TypeOfAny.from_error)
                if name == "BatchNorm" and not 2 <= len(dims) <= 4:
                    ctx.api.fail(
                        f"BatchNorm takes an array of 2, 3 or 4 axes; got shape {_dims_str(dims)}",
                        ctx.context, code=NUMTY_SHAPE,
                    )
                    return AnyType(TypeOfAny.from_error)
            if not _check_axis_dim(ctx, dims[-1], dim_tp, layer=name, axis_desc="last dimension", dims=dims):
                return AnyType(TypeOfAny.from_error)
            if _dtype_fullname(dtype) != "numpy.float32":
                return erase_hook(ctx)
            made = _mlx_array(ctx, list(dims), dtype)
        return erase_hook(ctx) if made is None else made

    return hook


# ---------------------------------------------------------------------------
# Convolutions & Pooling (channels last)
# ---------------------------------------------------------------------------


def _conv_init(name: str, n: int) -> Callable[[FunctionContext], Type]:
    """`nn.Conv{n}d(...)`: `numty.mlx.Conv{n}d[in, out, spec, bias]`."""

    def hook(ctx: FunctionContext) -> Type:
        in_tp, ok_in = _dim_type_arg(ctx, _named_arg(ctx, "in_channels", 0), layer=name, label="in_channels", index=0)
        out_tp, ok_out = _dim_type_arg(
            ctx, _named_arg(ctx, "out_channels", 1), layer=name, label="out_channels", index=1
        )
        spec: list[int] = []
        for label, position, default in _CONV_OPTIONS:
            given = _named_arg(ctx, label, position)
            values = _literal_ints(None if given is None else given[0], n, default)
            if values is None or any(abs(v) > MAX_LAYER_PARAM for v in values):
                return ctx.default_return_type
            spec += values
        label, position, default = _CONV_GROUPS
        given = _named_arg(ctx, label, position)
        groups = _literal_ints(None if given is None else given[0], 1, default)
        if groups is None or any(abs(v) > MAX_LAYER_PARAM for v in groups):
            return ctx.default_return_type
        in_val = _dim_value(in_tp)
        if isinstance(in_val, int) and groups[0] > 0 and in_val % groups[0] != 0:
            ctx.api.fail(
                f"{name} in_channels {in_val} must be divisible by groups {groups[0]}",
                ctx.context, code=NUMTY_SHAPE,
            )
            return AnyType(TypeOfAny.from_error)
        spec += groups
        if not ok_in or not ok_out:
            return ctx.default_return_type
        bias_tp = _bool_type_arg(ctx, _named_arg(ctx, "bias", 7), default=True)
        int_type = ctx.api.named_generic_type("builtins.int", [])
        fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
        spec_tp = TupleType([LiteralType(v, fallback=int_type) for v in spec], fallback=fallback)
        made = _mlx_layer(ctx.api, name, [in_tp, out_tp, spec_tp, bias_tp])
        return ctx.default_return_type if made is None else made

    return hook


def conv_call_hook(name: str, n: int) -> Callable[[MethodContext], Type]:
    """`conv(x)` of `(batch, *spatial, in_channels)` float32: `(batch, *spatial', out_channels)`."""

    def hook(ctx: MethodContext) -> Type:
        args = _carrier_args(ctx.type, MLX_MODULE + "." + name, 4)
        given = _named_arg(ctx, "x", 0)
        spec_tp = None if args is None else get_proper_type(args[2])
        if args is None or given is None or not isinstance(spec_tp, TupleType):
            return erase_hook(ctx)
        spec = _literal_ints(spec_tp, 4 * n + 1, None)
        with mlx_mode():
            parts = _parts_or_unpack(given[0])
            if spec is None or parts is None or any(isinstance(d, UnpackType) for d in parts[0]):
                return erase_hook(ctx)
            dims, dtype = parts
            if len(dims) != n + 2:
                ctx.api.fail(
                    f"{name} takes an array of {n + 2} axes, (batch, {'spatial, ' * n}channels); "
                    f"got shape {_dims_str(dims)}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            if not _check_axis_dim(ctx, dims[-1], args[0], layer=name, axis_desc="last dimension", dims=dims):
                return AnyType(TypeOfAny.from_error)
            if _dtype_fullname(dtype) != "numpy.float32":
                return erase_hook(ctx)
            spatial: list[int | Type] = []
            for i in range(n):
                kernel, stride, padding, dilation = (spec[k * n + i] for k in range(4))
                size, error = spatial_out_dim(ctx, dims[1 + i], kernel, stride, padding, dilation, axis_index=i)
                if error is not None:
                    ctx.api.fail(f"{name}: {error} (shape {_dims_str(dims)})", ctx.context, code=NUMTY_SHAPE)
                    return AnyType(TypeOfAny.from_error)
                if size is None:
                    return erase_hook(ctx)
                spatial.append(size)
            made = _mlx_array(ctx, [dims[0], *spatial, _axis_of(args[1])], dtype)
        return erase_hook(ctx) if made is None else made

    return hook


def _pool_init(name: str, n: int) -> Callable[[FunctionContext], Type]:
    """`nn.MaxPool2d(kernel_size, stride, padding)`: `numty.mlx.MaxPool2d[spec]`; no stride is the kernel's."""

    def hook(ctx: FunctionContext) -> Type:
        kernel_arg = _named_arg(ctx, "kernel_size", 0)
        kernel = _literal_ints(None if kernel_arg is None else kernel_arg[0], n, None)
        stride_arg = _named_arg(ctx, "stride", 1)
        if stride_arg is None or _is_none_type(stride_arg[0]):
            stride = kernel
        else:
            stride = _literal_ints(stride_arg[0], n, None)
        padding_arg = _named_arg(ctx, "padding", 2)
        if padding_arg is None or _is_none_type(padding_arg[0]):
            padding: list[int] | None = [0] * n
        else:
            padding = _literal_ints(padding_arg[0], n, 0)
        if (
            kernel is None
            or stride is None
            or padding is None
            or any(abs(v) > MAX_LAYER_PARAM for v in (*kernel, *stride, *padding))
        ):
            return ctx.default_return_type
        int_type = ctx.api.named_generic_type("builtins.int", [])
        fallback = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
        spec = TupleType([LiteralType(v, fallback=int_type) for v in [*kernel, *stride, *padding]], fallback=fallback)
        made = _mlx_layer(ctx.api, name, [spec])
        return ctx.default_return_type if made is None else made

    return hook


def pool_call_hook(name: str, n: int) -> Callable[[MethodContext], Type]:
    """`pool(x)` of `(batch, *spatial, channels)` float32: each spatial size pooled, the channels kept."""

    def hook(ctx: MethodContext) -> Type:
        args = _carrier_args(ctx.type, MLX_MODULE + "." + name, 1)
        given = _named_arg(ctx, "x", 0)
        spec = None if args is None else _literal_ints(args[0], 3 * n, None)
        if spec is None or given is None:
            return erase_hook(ctx)
        with mlx_mode():
            parts = _parts_or_unpack(given[0])
            if parts is None or any(isinstance(d, UnpackType) for d in parts[0]):
                return erase_hook(ctx)
            dims, dtype = parts
            if len(dims) != n + 2:
                ctx.api.fail(
                    f"{name} takes an array of {n + 2} axes, (batch, {'spatial, ' * n}channels); "
                    f"got shape {_dims_str(dims)}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            if _dtype_fullname(dtype) != "numpy.float32":
                return erase_hook(ctx)
            spatial: list[int | Type] = []
            for i in range(n):
                kernel, stride, padding = (spec[k * n + i] for k in range(3))
                size, error = spatial_out_dim(ctx, dims[1 + i], kernel, stride, padding, 1, axis_index=i)
                if error is not None:
                    ctx.api.fail(f"{name}: {error} (shape {_dims_str(dims)})", ctx.context, code=NUMTY_SHAPE)
                    return AnyType(TypeOfAny.from_error)
                if size is None:
                    return erase_hook(ctx)
                spatial.append(size)
            made = _mlx_array(ctx, [dims[0], *spatial, dims[-1]], dtype)
        return erase_hook(ctx) if made is None else made

    return hook


# ---------------------------------------------------------------------------
# Recurrent, Attention & Sequential
# ---------------------------------------------------------------------------


def recurrent_init_hook(name: str) -> Callable[[FunctionContext], Type]:
    """`nn.RNN/GRU/LSTM(input_size, hidden_size, bias=True)`."""

    def hook(ctx: FunctionContext) -> Type:
        in_tp, ok_in = _dim_type_arg(ctx, _named_arg(ctx, "input_size", 0), layer=name, label="input_size", index=0)
        hid_tp, ok_hid = _dim_type_arg(ctx, _named_arg(ctx, "hidden_size", 1), layer=name, label="hidden_size", index=1)
        bias_tp = _bool_type_arg(ctx, _named_arg(ctx, "bias", 2), default=True)
        made = _mlx_layer(ctx.api, name, [in_tp, hid_tp, bias_tp]) if ok_in and ok_hid else None
        return ctx.default_return_type if made is None else made

    return hook


def recurrent_call_hook(name: str) -> Callable[[MethodContext], Type]:
    """`rnn(x)` of `(..., length, input_size)` float32: `(..., length, hidden_size)`; LSTM's is a pair."""

    def hook(ctx: MethodContext) -> Type:
        args = _carrier_args(ctx.type, MLX_MODULE + "." + name, 3)
        given = _named_arg(ctx, "x", 0)
        if args is None or given is None:
            return erase_hook(ctx)
        with mlx_mode():
            parts = _parts_or_unpack(given[0])
            if parts is None or any(isinstance(d, UnpackType) for d in parts[0]):
                return erase_hook(ctx)
            dims, dtype = parts
            if len(dims) < 2:
                ctx.api.fail(
                    f"{name} takes an array of at least 2 axes (..., length, input_size); got shape {_dims_str(dims)}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            if not _check_axis_dim(ctx, dims[-1], args[0], layer=name, axis_desc="last dimension", dims=dims):
                return AnyType(TypeOfAny.from_error)
            if _dtype_fullname(dtype) != "numpy.float32":
                return erase_hook(ctx)
            made = _mlx_array(ctx, [*dims[:-1], _axis_of(args[1])], dtype)
        if made is None:
            return erase_hook(ctx)
        if name != "LSTM":
            return made
        return TupleType([made, made], fallback=ctx.api.named_generic_type("builtins.tuple", [made]))

    return hook


def attention_init_hook(ctx: FunctionContext) -> Type:
    """`nn.MultiHeadAttention(dims, num_heads)`: `numty.mlx.MultiHeadAttention[dims]`.

    `dims` not a multiple of `num_heads` is reported, as MLX raises.
    """
    if any(
        (pair := _named_arg(ctx, label)) is not None and not _is_none_type(pair[0])
        for label in _ATTENTION_OPTIONAL
    ):
        return ctx.default_return_type
    dims_tp, ok = _dim_type_arg(ctx, _named_arg(ctx, "dims", 0), layer="MultiHeadAttention", label="dims", index=0)
    heads = _named_arg(ctx, "num_heads", 1)
    dims = _dim_value(dims_tp)
    count = None if heads is None else _literal_ints(heads[0], 1, None)
    if isinstance(dims, int) and count is not None and count[0] > 0 and dims % count[0]:
        ctx.api.fail(
            f"MultiHeadAttention dims {dims} is not a multiple of num_heads {count[0]}", ctx.context, code=NUMTY_SHAPE
        )
        return AnyType(TypeOfAny.from_error)
    made = _mlx_layer(ctx.api, "MultiHeadAttention", [dims_tp]) if ok else None
    return ctx.default_return_type if made is None else made


def attention_call_hook(ctx: MethodContext) -> Type:
    """`attention(queries, keys, values)`: 3-D inputs, last axis `dims`, matching batch and key/value lengths."""
    args = _carrier_args(ctx.type, MLX_MODULE + ".MultiHeadAttention", 1)
    if args is None:
        return erase_hook(ctx)
    found: list[tuple[list[int | Type], Type]] = []
    with mlx_mode():
        for index, label in enumerate(("queries", "keys", "values")):
            given = _named_arg(ctx, label, index)
            parts = None if given is None else _float32_parts(given[0])
            if parts is None:
                return erase_hook(ctx)
            if len(parts[0]) != 3:
                ctx.api.fail(
                    f"MultiHeadAttention {label} must be 3-D (batch, seq, dims); got shape {_dims_str(parts[0])}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
            if not _check_axis_dim(
                ctx, parts[0][-1], args[0], layer="MultiHeadAttention", axis_desc=f"last dimension of {label}",
                dims=parts[0],
            ):
                return AnyType(TypeOfAny.from_error)
            found.append(parts)
        q_dims, k_dims, v_dims = found[0][0], found[1][0], found[2][0]
        k_len = k_dims[1] if isinstance(k_dims[1], int) else _dim_value(k_dims[1])
        v_len = v_dims[1] if isinstance(v_dims[1], int) else _dim_value(v_dims[1])
        if k_len is not None and v_len is not None and _dims_provably_ne(k_len, v_len):
            ctx.api.fail(
                f"MultiHeadAttention keys and values sequence lengths disagree: "
                f"{_dim_str(k_len)} vs {_dim_str(v_len)}",
                ctx.context, code=NUMTY_SHAPE,
            )
            return AnyType(TypeOfAny.from_error)
        q_b = q_dims[0] if isinstance(q_dims[0], int) else _dim_value(q_dims[0])
        for label, other_dims in (("keys", k_dims), ("values", v_dims)):
            o_b = other_dims[0] if isinstance(other_dims[0], int) else _dim_value(other_dims[0])
            if q_b is not None and o_b is not None and _dims_provably_ne(q_b, o_b):
                ctx.api.fail(
                    f"MultiHeadAttention queries and {label} batch sizes disagree: "
                    f"{_dim_str(q_b)} vs {_dim_str(o_b)}",
                    ctx.context, code=NUMTY_SHAPE,
                )
                return AnyType(TypeOfAny.from_error)
        made = _mlx_array(ctx, q_dims, found[0][1])
    return erase_hook(ctx) if made is None else made


def sequential_init_hook(ctx: FunctionContext) -> Type:
    """`nn.Sequential(l1, l2, ...)`: `numty.mlx.Sequential[L1, L2, ...]`, the layers' own types in order."""
    layers = [get_proper_type(tp) for group in ctx.arg_types for tp in group]
    if not layers or len(layers) > MAX_SEQUENTIAL_LAYERS or any(not isinstance(layer, Instance) for layer in layers):
        return ctx.default_return_type
    made = _mlx_layer(ctx.api, "Sequential", list(layers))
    return ctx.default_return_type if made is None else made


def sequential_call_hook(ctx: MethodContext) -> Type:
    """`seq(x)`: each layer's call in turn, the answer of one the argument of the next."""
    receiver = get_proper_type(ctx.type)
    given = _named_arg(ctx, "x", 0)
    if not isinstance(receiver, Instance) or receiver.type.fullname != MLX_MODULE + ".Sequential" or given is None:
        return erase_hook(ctx)
    current = given[0]
    for layer in receiver.args:
        proper = get_proper_type(layer)
        if isinstance(proper, UnpackType):
            return erase_hook(ctx)
        hook = layer_call_hook(proper.type.fullname + ".__call__") if isinstance(proper, Instance) else None
        if hook is None:
            return erase_hook(ctx)
        unknown = AnyType(TypeOfAny.special_form)
        step = ctx._replace(
            type=proper, arg_types=[[current]], arg_kinds=[[ARG_POS]], arg_names=[[None]], args=[[]],
            callee_arg_names=["x"], default_return_type=unknown,
        )
        current = hook(step)
        result = get_proper_type(current)
        if isinstance(result, AnyType):
            return current if result.type_of_any == TypeOfAny.from_error else erase_hook(ctx)
    return current


# ---------------------------------------------------------------------------
# Layer parameter attributes (.weight, .bias, .running_mean, ...)
# ---------------------------------------------------------------------------

_Dims = list[int | Type]
_ParamShape = Callable[[list[int | Type], list[int]], "_Dims | None"]
# (shape_fn, required_flags: tuple[(arg_index, flag_name)], missing_is_none: bool)
_ParamSpec = tuple[_ParamShape, tuple[tuple[int, str], ...], bool]


def _conv_weight(n: int) -> _ParamShape:
    """A conv's weight: `(out_channels, *kernel, in_channels // groups)`, MLX's channels-last layout."""

    def dims(sizes: list[int | Type], spec: list[int]) -> _Dims | None:
        in_size, out_size, groups = sizes[0], sizes[1], spec[-1]
        if groups == 1:
            return [out_size, *spec[:n], in_size]
        if isinstance(in_size, int) and groups > 0 and in_size % groups == 0:
            return [out_size, *spec[:n], in_size // groups]
        return None

    return dims


def _stacked(gates: int, second: int | None) -> _ParamShape:
    """A recurrent weight `(gates * hidden_size, sizes[second])`, or the bias `(gates * hidden_size,)`."""

    def dims(sizes: list[int | Type], _: list[int]) -> _Dims | None:
        hidden = sizes[1]
        if gates == 1:
            rows: int | Type = hidden
        elif isinstance(hidden, int):
            rows = gates * hidden
        else:
            return None
        return [rows] if second is None else [rows, sizes[second]]

    return dims


def _axes(*picks: int) -> _ParamShape:
    """A parameter whose axes are the layer's sizes at `picks`, in that order."""

    def dims(sizes: list[int | Type], _: list[int]) -> _Dims | None:
        return [sizes[k] for k in picks]

    return dims


_LAST = _axes(-1)
# Each layer's parameters: (carrier_name, total_arity, size_count, spec_index_or_None, param_specs)
_MLX_PARAMS: dict[str, tuple[str, int, int, int | None, dict[str, _ParamSpec]]] = {
    _MLX_NN_LINEAR: ("Linear", 3, 2, None, {
        "weight": (_axes(1, 0), (), False),
        "bias": (_axes(1), ((2, "bias"),), False),
    }),
    _MLX_NN_EMBEDDING: ("Embedding", 2, 2, None, {
        "weight": (_axes(0, 1), (), False),
    }),
    **{
        f"mlx.nn.layers.convolution.Conv{n}d": (f"Conv{n}d", 4, 2, 2, {
            "weight": (_conv_weight(n), (), False),
            "bias": (_axes(1), ((3, "bias"),), False),
        })
        for n in (1, 2, 3)
    },
    "mlx.nn.layers.normalization.LayerNorm": ("LayerNorm", 3, 1, None, {
        "weight": (_LAST, ((1, "affine"),), False),
        "bias": (_LAST, ((1, "affine"), (2, "bias")), False),
    }),
    "mlx.nn.layers.normalization.RMSNorm": ("RMSNorm", 1, 1, None, {
        "weight": (_LAST, (), False),
    }),
    "mlx.nn.layers.normalization.GroupNorm": ("GroupNorm", 3, 2, None, {
        "weight": (_LAST, ((2, "affine"),), False),
        "bias": (_LAST, ((2, "affine"),), False),
    }),
    "mlx.nn.layers.normalization.BatchNorm": ("BatchNorm", 3, 1, None, {
        "weight": (_LAST, ((1, "affine"),), False),
        "bias": (_LAST, ((1, "affine"),), False),
        "running_mean": (_LAST, ((2, "track_running_stats"),), False),
        "running_var": (_LAST, ((2, "track_running_stats"),), False),
    }),
    "mlx.nn.layers.recurrent.RNN": ("RNN", 3, 2, None, {
        "Wxh": (_stacked(1, 0), (), False),
        "Whh": (_stacked(1, 1), (), False),
        "bias": (_LAST, ((2, "bias"),), True),
    }),
    "mlx.nn.layers.recurrent.GRU": ("GRU", 3, 2, None, {
        "Wx": (_stacked(3, 0), (), False),
        "Wh": (_stacked(3, 1), (), False),
        "b": (_stacked(3, None), ((2, "bias"),), True),
        "bhn": (_LAST, ((2, "bias"),), True),
    }),
    "mlx.nn.layers.recurrent.LSTM": ("LSTM", 3, 2, None, {
        "Wx": (_stacked(4, 0), (), False),
        "Wh": (_stacked(4, 1), (), False),
        "bias": (_stacked(4, None), ((2, "bias"),), True),
    }),
}
# Also allow lookup by carrier fullname (`numty.mlx.Linear`, etc.).
_MLX_CARRIER_PARAMS: dict[str, tuple[str, int, int, int | None, dict[str, _ParamSpec]]] = {
    **_MLX_PARAMS,
    **{f"{MLX_MODULE}.{entry[0]}": entry for entry in _MLX_PARAMS.values()},
}


def layer_param_hook(declaring: str, param: str) -> Callable[[AttributeContext], Type]:
    """`layer.weight`, `.bias` and other parameters: float32 arrays, respecting bias/affine/track flags."""
    carrier, arity, size_count, spec_index, params = _MLX_CARRIER_PARAMS[declaring]
    shape_of, flags, missing_is_none = params[param]

    def hook(ctx: AttributeContext) -> Type:
        args = _carrier_args(ctx.type, f"{MLX_MODULE}.{carrier}", arity)
        if args is None:
            return widen_hook(ctx)
        unknown_flag = False
        for flag_idx, flag_name in flags:
            proper_flag = get_proper_type(args[flag_idx])
            if isinstance(proper_flag, LiteralType) and proper_flag.value is False:
                if missing_is_none:
                    return NoneType()
                ctx.api.fail(
                    f"{carrier} with {flag_name}=False has no '{param}' attribute",
                    ctx.context, code=NUMTY_VALUE,
                )
                return AnyType(TypeOfAny.from_error)
            if isinstance(proper_flag, AnyType):
                return widen_hook(ctx)  # one of two layers, with and without it
            if not (isinstance(proper_flag, LiteralType) and proper_flag.value is True):
                unknown_flag = True
        dtype = _construct_dtype(cast("FunctionContext", ctx), "numpy.float32")
        if dtype is None:
            return widen_hook(ctx)
        spec: list[int] | None = []
        if spec_index is not None:
            spec_tp = get_proper_type(args[spec_index])
            spec = _literal_ints(spec_tp, len(spec_tp.items), None) if isinstance(spec_tp, TupleType) else None
        dims = None if spec is None else shape_of([_axis_of(arg) for arg in args[:size_count]], spec)
        made = None if dims is None else _mlx_array(ctx, dims, dtype)
        if made is None:
            return widen_hook(ctx)
        if unknown_flag:
            return UnionType([made, NoneType()]) if missing_is_none else widen_hook(ctx)
        return made

    return hook


# ---------------------------------------------------------------------------
# Call dispatch & router
# ---------------------------------------------------------------------------


def layer_call_hook(fullname: str) -> Callable[[MethodContext], Type] | None:
    """The hook of `layer(x)` for an `mlx.nn` layer numty reads, by the call's name; else None."""
    if fullname == MLX_LINEAR_FULLNAME + ".__call__":
        return linear_call_hook
    if fullname == _MLX_NN_IDENTITY_CALL:
        return identity_call_hook
    if fullname == MLX_MODULE + ".Sequential.__call__":
        return sequential_call_hook
    if fullname == MLX_MODULE + ".MultiHeadAttention.__call__":
        return attention_call_hook
    for name in _MLX_NN_RECURRENT.values():
        if fullname == f"{MLX_MODULE}.{name}.__call__":
            return recurrent_call_hook(name)
    for pool, n in _MLX_NN_POOLS.items():
        if fullname == f"{MLX_MODULE}.{pool.rpartition('.')[2]}.__call__":
            return pool_call_hook(pool.rpartition(".")[2], n)
    for conv, n in _MLX_NN_CONVS.items():
        if fullname == f"{MLX_MODULE}.{conv.rpartition('.')[2]}.__call__":
            return conv_call_hook(conv.rpartition(".")[2], n)
    if fullname == MLX_MODULE + ".Embedding.__call__":
        return embedding_call_hook
    for norm in _MLX_NN_NORMS.values():
        if fullname == f"{MLX_MODULE}.{norm}.__call__":
            return norm_call_hook(norm)
    if fullname in _MLX_SAME_SHAPE_CALLS:
        return mlx_hook(activation_hook)
    if fullname.startswith(_MLX_ACTIVATIONS) and fullname.endswith(".__call__"):
        layer = fullname[len(_MLX_ACTIVATIONS):-len(".__call__")]
        return mlx_hook(activation_hook) if layer in MLX_NN_ACTIVATIONS else None
    return None


def layer_init_hook(fullname: str) -> Callable[[FunctionContext], Type] | None:
    """The hook of the constructor of an `mlx.nn` layer numty reads; else None."""
    if fullname == _MLX_NN_LINEAR:
        return linear_init_hook
    if fullname == _MLX_NN_SEQUENTIAL:
        return sequential_init_hook
    if fullname in _MLX_NN_RECURRENT:
        return recurrent_init_hook(_MLX_NN_RECURRENT[fullname])
    if fullname == _MLX_NN_ATTENTION:
        return attention_init_hook
    if fullname in _MLX_NN_POOLS:
        return _pool_init(fullname.rpartition(".")[2], _MLX_NN_POOLS[fullname])
    if fullname in _MLX_NN_CONVS:
        return _conv_init(fullname.rpartition(".")[2], _MLX_NN_CONVS[fullname])
    if fullname == _MLX_NN_EMBEDDING:
        return embedding_init_hook
    if fullname in _MLX_NN_NORMS:
        return norm_init_hook(_MLX_NN_NORMS[fullname])
    return None


class MlxLayerRouter(MlxRouter):
    """`MlxRouter` extended with stateful `mlx.nn` layer carriers."""

    def function(self, fullname: str) -> Callable[..., Type] | None:
        constructor = layer_init_hook(fullname)
        if constructor is not None:
            return one_binding_hook(constructor, holds_layers=fullname == _MLX_NN_SEQUENTIAL)
        if fullname.startswith(_MLX_ACTIVATIONS) and fullname[len(_MLX_ACTIVATIONS):] in MLX_NN_FUNCTIONS:
            return mlx_hook(activation_hook)
        return super().function(fullname)

    def method(self, fullname: str) -> Callable[..., Type] | None:
        layer = layer_call_hook(fullname)
        if layer is not None:
            return one_of_layers_hook(layer, lambda name: layer_call_hook(name + ".__call__"))
        if fullname.startswith(_MLX_ACTIVATIONS) and fullname.endswith(".__call__"):
            return widen_hook
        if fullname.startswith(MLX_CARRIER_PREFIX) and not fullname.startswith(MLX_CARRIER_METHOD):
            return None
        return super().method(fullname)

    def attribute(self, fullname: str) -> Callable[..., Type] | None:
        declaring, _, param = fullname.rpartition(".")
        if declaring in _MLX_CARRIER_PARAMS and param in _MLX_CARRIER_PARAMS[declaring][4]:
            return layer_param_hook(declaring, param)
        return super().attribute(fullname)
