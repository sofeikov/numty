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

from mypy.nodes import Expression, ListExpr, TupleExpr, TypeInfo
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    AnyType, Instance, LiteralType, NoneType, TupleType, Type, TypeOfAny, TypeVarType, UnionType, UnpackType,
    get_proper_type,
)

from ._errors import NUMTY_AXIS, NUMTY_NAMES, NUMTY_SHAPE, NUMTY_VALUE
from ._jax import TORCH, TORCH_MODULE, _carrier
from ._reshape import _construct_dtype, _dtype_fullname, _fold_bool, _is_none_type, _known_rank_parts
from ._torch import TorchRouter, _default, _foreign, _is_tensor, _own, dtype_argument, solved, unknown_hook
from ._types import (
    INT_FULLNAME, _dim_str, _dim_value, _dims_provably_ne, _dims_str, _distribute_solve, _fold_dim_expr,
    _int_value, _mul_dims, _named_sizes_differ, _names_enabled, _parts_or_unpack,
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
    name = dtype_argument(expr)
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
    return _torch_carrier(ctx.api, "LayerNorm", [shape_tp, dtype_tp])


def _layernorm_call(ctx: MethodContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_LAYERNORM_FULLNAME, 2)
    if args is None:
        return None
    norm_shape_tp, layer_dt = args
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


def _layernorm_param(ctx: AttributeContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_LAYERNORM_FULLNAME, 2)
    if args is None:
        return None
    norm_shape_tp, layer_dt = args
    proper_norm = get_proper_type(norm_shape_tp)
    if not isinstance(proper_norm, TupleType):
        return None
    return _carrier(ctx.api, proper_norm, layer_dt, TORCH)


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
        return _torch_carrier(ctx.api, carrier_name, [c_tp, dtype_tp])

    return init


def _batchnorm_call(carrier_name: str, fullname: str, ranks: tuple[int, ...]) -> Callable[[MethodContext], Type | None]:
    def call(ctx: MethodContext) -> Type | None:
        args = _carrier_args(ctx.type, fullname, 2)
        if args is None:
            return None
        c_tp, layer_dt = args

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
        args = _carrier_args(ctx.type, fullname, 2)
        if args is None:
            return None
        c_tp, layer_dt = args
        return _make_torch_tensor(ctx, [_axis_of(c_tp)], layer_dt)

    return attr


def _normbase_param(ctx: AttributeContext) -> Type | None:
    """`.weight` / `.bias` declared on `torch.nn.modules.batchnorm._NormBase`."""
    for full in (TORCH_BN1D_FULLNAME, TORCH_BN2D_FULLNAME, TORCH_BN3D_FULLNAME):
        args = _carrier_args(ctx.type, full, 2)
        if args is not None:
            return _make_torch_tensor(ctx, [_axis_of(args[0])], args[1])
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
    return _torch_carrier(ctx.api, "GroupNorm", [g_tp, c_tp, dtype_tp])


def _groupnorm_call(ctx: MethodContext) -> Type | None:
    args = _carrier_args(ctx.type, TORCH_GROUPNORM_FULLNAME, 3)
    if args is None:
        return None
    _, c_tp, layer_dt = args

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
    args = _carrier_args(ctx.type, TORCH_GROUPNORM_FULLNAME, 3)
    if args is None:
        return None
    _, c_tp, layer_dt = args
    return _make_torch_tensor(ctx, [_axis_of(c_tp)], layer_dt)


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
}

_WEIGHT_ATTRS: dict[str, Callable[[AttributeContext], Type | None]] = {
    _TORCH_NN_LINEAR: _linear_weight,
    TORCH_LINEAR_FULLNAME: _linear_weight,
    _TORCH_NN_EMBEDDING: _embedding_weight,
    TORCH_EMBEDDING_FULLNAME: _embedding_weight,
    _TORCH_NN_LAYERNORM: _layernorm_param,
    TORCH_LAYERNORM_FULLNAME: _layernorm_param,
    _TORCH_NN_BN1D: _batchnorm_param(TORCH_BN1D_FULLNAME),
    TORCH_BN1D_FULLNAME: _batchnorm_param(TORCH_BN1D_FULLNAME),
    _TORCH_NN_BN2D: _batchnorm_param(TORCH_BN2D_FULLNAME),
    TORCH_BN2D_FULLNAME: _batchnorm_param(TORCH_BN2D_FULLNAME),
    _TORCH_NN_BN3D: _batchnorm_param(TORCH_BN3D_FULLNAME),
    TORCH_BN3D_FULLNAME: _batchnorm_param(TORCH_BN3D_FULLNAME),
    _TORCH_NN_NORMBASE: _normbase_param,
    _TORCH_NN_GROUPNORM: _groupnorm_param,
    TORCH_GROUPNORM_FULLNAME: _groupnorm_param,
}

_BIAS_ATTRS: dict[str, Callable[[AttributeContext], Type | None]] = {
    _TORCH_NN_LINEAR: _linear_bias,
    TORCH_LINEAR_FULLNAME: _linear_bias,
    _TORCH_NN_LAYERNORM: _layernorm_param,
    TORCH_LAYERNORM_FULLNAME: _layernorm_param,
    _TORCH_NN_BN1D: _batchnorm_param(TORCH_BN1D_FULLNAME),
    TORCH_BN1D_FULLNAME: _batchnorm_param(TORCH_BN1D_FULLNAME),
    _TORCH_NN_BN2D: _batchnorm_param(TORCH_BN2D_FULLNAME),
    TORCH_BN2D_FULLNAME: _batchnorm_param(TORCH_BN2D_FULLNAME),
    _TORCH_NN_BN3D: _batchnorm_param(TORCH_BN3D_FULLNAME),
    TORCH_BN3D_FULLNAME: _batchnorm_param(TORCH_BN3D_FULLNAME),
    _TORCH_NN_NORMBASE: _normbase_param,
    _TORCH_NN_GROUPNORM: _groupnorm_param,
    TORCH_GROUPNORM_FULLNAME: _groupnorm_param,
}


class TorchLayerRouter(TorchRouter):
    """`TorchRouter` extended with stateful `torch.nn` layer carriers."""

    def function(self, fullname: str) -> Callable[..., Type] | None:
        ctor = _CONSTRUCTORS.get(fullname)
        if ctor is not None:
            return solved(ctor, bail=_default)
        return super().function(fullname)

    def method(self, fullname: str) -> Callable[..., Type] | None:
        owner, _, attr = fullname.rpartition(".")
        if attr in ("__call__", "forward"):
            caller = _CALLERS.get(owner)
            if caller is not None:
                return solved(caller)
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
