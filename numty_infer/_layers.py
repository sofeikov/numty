"""Stateful layer extraction for ``numty_infer`` (Part of #28, #559).

Scans ``ClassDef.__init__`` for ``self.<attr> = nn.<Layer>(...)`` assignments
so ``numty_infer/_chains.py`` can lower ``self.<attr>(x)`` into backward shape
constraints and forward shape transforms. Pure AST, zero mypy/torch imports.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass, field

from ._bindings import bindings, bound_names, value_bindings
from ._dialects import LibAliases, attr_of_dotted, is_dotted_attr, stated_head
from ._limits import MAX_LAYER_PARAM, MAX_SEQUENTIAL_LAYERS


@dataclass(frozen=True, slots=True)
class LinearLayer:
    """``nn.Linear(in_features, out_features, bias=..., dtype=...)``."""

    in_features: int | None
    out_features: int | None
    dtype: str = "F32"
    bias: bool | None = True


@dataclass(frozen=True, slots=True)
class EmbeddingLayer:
    """``nn.Embedding(num_embeddings, embedding_dim, dtype=...)``."""

    num_embeddings: int | None
    embedding_dim: int | None
    dtype: str = "F32"
    index_dtype: str = "I64"


@dataclass(frozen=True, slots=True)
class LayerNormLayer:
    """``nn.LayerNorm(normalized_shape, dtype=...)``."""

    normalized_shape: tuple[int, ...] | None
    dtype: str = "F32"


@dataclass(frozen=True, slots=True)
class ChannelNormLayer:
    """``nn.BatchNorm1d/2d/3d`` or ``nn.GroupNorm`` checking axis 1."""

    num_channels: int | None
    dtype: str = "F32"


@dataclass(frozen=True, slots=True)
class FlattenLayer:
    """``nn.Flatten(start_dim=1, end_dim=-1)``."""

    start_dim: int | None = 1
    end_dim: int | None = -1


@dataclass(frozen=True, slots=True)
class SoftmaxLayer:
    """``nn.Softmax(dim=...)`` / ``nn.LogSoftmax(dim=...)``."""

    dim: int | None = None


@dataclass(frozen=True, slots=True)
class ConvSameSpatialLayer:
    """``nn.Conv1d/2d/3d`` whose spatial size is unchanged (`stride=1, 2*pad == dilation*(k-1)` or `padding='same'`)."""

    in_channels: int | None
    out_channels: int | None
    dtype: str = "F32"
    channels_last: bool = False
    spatial: int = 2  # the axes after the channels, with or without a batch axis before them


@dataclass(frozen=True, slots=True)
class SequentialLayer:
    """``nn.Sequential(l1, l2, ...)`` of known child layers."""

    layers: tuple[LayerSpec, ...]


@dataclass(frozen=True, slots=True)
class SameShapeLayer:
    """Shape-preserving activation / dropout / identity ``nn.Module``."""


LayerSpec = (
    LinearLayer
    | EmbeddingLayer
    | LayerNormLayer
    | ChannelNormLayer
    | FlattenLayer
    | SoftmaxLayer
    | ConvSameSpatialLayer
    | SequentialLayer
    | SameShapeLayer
)

_SAME_SHAPE_NN = frozenset({
    "ReLU", "ReLU6", "ELU", "SELU", "CELU", "GELU", "SiLU", "Mish",
    "LeakyReLU", "Hardtanh", "Hardswish", "Hardsigmoid", "Softplus",
    "Softsign", "LogSigmoid", "Sigmoid", "Tanh", "Tanhshrink",
    "Softshrink", "Hardshrink", "Threshold", "RReLU",
    "Dropout", "AlphaDropout", "Identity",
})


# MLX's layers whose call keeps a float array's shape and dtype.
_SAME_SHAPE_MLX = frozenset({
    "Sigmoid", "ReLU", "ReLU2", "ReLU6", "LeakyReLU", "LogSoftmax", "ELU", "Softmax", "Softplus", "Softsign",
    "Softshrink", "CELU", "SiLU", "LogSigmoid", "GELU", "SELU", "Mish", "Hardswish", "HardTanh", "HardShrink", "Tanh",
    "Dropout", "Dropout2d", "Dropout3d", "Identity",
})
# MLX's norms, by the position and name of the size of the last axis each normalizes.
_MLX_NORMS = {
    "LayerNorm": (0, "dims"), "RMSNorm": (0, "dims"), "GroupNorm": (1, "dims"), "BatchNorm": (0, "num_features"),
}


@dataclass(frozen=True, slots=True)
class MlxNames:
    """How a file names `mlx.nn`: its alias, and the layers it imports by name."""

    alias: str | None = None
    direct: Mapping[str, str] = field(default_factory=dict)


def mlx_nn_names_of_module(tree: ast.Module) -> MlxNames:
    """The `nn` of `import mlx.nn as nn` or `from mlx import nn`, and `from mlx.nn import Linear` names."""
    alias: str | None = None
    direct: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for name in stmt.names:
                if name.name == "mlx.nn":
                    alias = name.asname or "mlx.nn"
        elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0:
            if stmt.module == "mlx":
                for name in stmt.names:
                    if name.name == "nn":
                        alias = name.asname or "nn"
            elif stmt.module == "mlx.nn":
                for name in stmt.names:
                    if name.name != "*":
                        direct[name.asname or name.name] = name.name
    return MlxNames(alias, direct)


def _mlx_layer_name(func: ast.AST, mlx: MlxNames) -> str | None:
    if isinstance(func, ast.Name):
        return mlx.direct.get(func.id)
    return None if mlx.alias is None else attr_of_dotted(func, mlx.alias)


def _arg(call: ast.Call, position: int, name: str) -> ast.expr | None:
    return call.args[position] if len(call.args) > position else _kwarg(call, name)


def _layer_head(call: ast.Call, aliases: LibAliases, at: int) -> str:
    """The head of a layer's weights: the ``dtype`` stated by name or as argument ``at``, else ``F32``."""
    node = _kwarg(call, "dtype") or (call.args[at] if len(call.args) > at else None)
    if isinstance(node, ast.Constant) and node.value is None:
        node = None
    return stated_head(node, aliases, "F32") or "F32"


def _param_within_limit(value: int | None) -> bool:
    return value is None or abs(value) <= MAX_LAYER_PARAM


def _sequential_len(children: Iterable[LayerSpec]) -> int:
    return sum(_sequential_len(c.layers) if isinstance(c, SequentialLayer) else 1 for c in children)


def _parse_mlx_layer(call: ast.Call, name: str, mlx: MlxNames, consts: Mapping[str, int]) -> LayerSpec | None:
    """An `mlx.nn` layer's spec, by MLX's argument names and its channels-last layout."""
    if name in _SAME_SHAPE_MLX:
        return SameShapeLayer()
    if name == "Linear":
        in_f = _eval_int(_arg(call, 0, "input_dims"), consts)
        out_f = _eval_int(_arg(call, 1, "output_dims"), consts)
        bias_node = _arg(call, 2, "bias")
        if (in_f is not None and in_f < 0) or (out_f is not None and out_f < 0):
            return None
        bias = True if bias_node is None else _eval_bool(bias_node)
        return LinearLayer(in_features=in_f, out_features=out_f, bias=bias)
    if name == "Embedding":
        num_e = _eval_int(_arg(call, 0, "num_embeddings"), consts)
        emb_d = _eval_int(_arg(call, 1, "dims"), consts)
        if (num_e is not None and num_e < 0) or (emb_d is not None and emb_d < 0):
            return None
        return EmbeddingLayer(num_embeddings=num_e, embedding_dim=emb_d, index_dtype="I32")
    if name in _MLX_NORMS:
        position, label = _MLX_NORMS[name]
        d = _eval_int(_arg(call, position, label), consts)
        return LayerNormLayer(normalized_shape=(d,) if d is not None and d >= 1 else None)
    if name in ("Conv1d", "Conv2d", "Conv3d"):
        in_c = _eval_int(_arg(call, 0, "in_channels"), consts)
        out_c = _eval_int(_arg(call, 1, "out_channels"), consts)
        k = _eval_int(_arg(call, 2, "kernel_size"), consts)
        s_node, p_node, d_node = _arg(call, 3, "stride"), _arg(call, 4, "padding"), _arg(call, 5, "dilation")
        stride = 1 if s_node is None else _eval_int(s_node, consts)
        pad = 0 if p_node is None else _eval_int(p_node, consts)
        dil = 1 if d_node is None else _eval_int(d_node, consts)
        groups_node = _arg(call, 6, "groups")
        groups = 1 if groups_node is None else _eval_int(groups_node, consts)
        if not all(_param_within_limit(v) for v in (k, stride, pad, dil, groups)):
            return None
        if (
            stride == 1 and groups == 1 and k is not None and pad is not None and dil is not None
            and 2 * pad == dil * (k - 1) and in_c is not None and out_c is not None and in_c > 0 and out_c > 0
        ):
            return ConvSameSpatialLayer(in_channels=in_c, out_channels=out_c, channels_last=True)
        return None
    if name == "Sequential":
        if len(call.args) > MAX_SEQUENTIAL_LAYERS:
            return None
        children: list[LayerSpec] = []
        for arg in call.args:
            child = None if not isinstance(arg, ast.Call) else _parse_mlx_call(arg, mlx, consts)
            if child is None:
                return None
            children.append(child)
        if _sequential_len(children) > MAX_SEQUENTIAL_LAYERS:
            return None
        return SequentialLayer(layers=tuple(children))
    return None


def _parse_mlx_call(call: ast.Call, mlx: MlxNames, consts: Mapping[str, int]) -> LayerSpec | None:
    name = _mlx_layer_name(call.func, mlx)
    return None if name is None else _parse_mlx_layer(call, name, mlx, consts)


def nn_aliases_of_module(tree: ast.Module) -> tuple[str | None, dict[str, str]]:
    """Return ``(nn_module_alias, direct_layer_names)`` imported in ``tree``.

    Detects ``from torch import nn [as alias]``, ``import torch.nn as alias``,
    and direct ``from torch.nn import Linear [as L]`` imports.
    """
    nn_alias: str | None = None
    direct: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "torch.nn":
                    nn_alias = alias.asname or "torch.nn"
        elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0:
            if stmt.module == "torch":
                for alias in stmt.names:
                    if alias.name == "nn":
                        nn_alias = alias.asname or "nn"
            elif stmt.module in (
                "torch.nn",
                "torch.nn.modules.linear",
                "torch.nn.modules.activation",
                "torch.nn.modules.sparse",
                "torch.nn.modules.normalization",
                "torch.nn.modules.batchnorm",
                "torch.nn.modules.flatten",
                "torch.nn.modules.conv",
                "torch.nn.modules.pooling",
                "torch.nn.modules.container",
            ):
                for alias in stmt.names:
                    if alias.name != "*":
                        direct[alias.asname or alias.name] = alias.name
    return nn_alias, direct


def _nn_layer_name(
    func: ast.AST, aliases: LibAliases, nn_alias: str | None, nn_direct: Mapping[str, str]
) -> str | None:
    """Return the canonical ``torch.nn`` class name if ``func`` constructs one."""
    if isinstance(func, ast.Name):
        return nn_direct.get(func.id)
    if nn_alias is not None:
        name = attr_of_dotted(func, nn_alias)
        if name is not None:
            return name
    if aliases.torch is not None and isinstance(func, ast.Attribute):
        if is_dotted_attr(func.value, aliases.torch, "nn"):
            return func.attr
    return None


def _eval_int(node: ast.AST | None, consts: Mapping[str, int]) -> int | None:
    """Evaluate a literal int, known int constant, or simple int arithmetic expression."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = _eval_int(node.operand, consts)
        return -val if val is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_int(node.operand, consts)
    if isinstance(node, ast.BinOp):
        left = _eval_int(node.left, consts)
        right = _eval_int(node.right, consts)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
    return None


def _eval_bool(node: ast.AST | None) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def module_int_constants(tree: ast.Module) -> dict[str, int]:
    """Collect simple module-level integer constants (``INPUT_DIM = 784``)."""
    consts: dict[str, int] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            val = _eval_int(stmt.value, consts)
            if val is not None:
                consts[stmt.targets[0].id] = val
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            val = _eval_int(stmt.value, consts)
            if val is not None:
                consts[stmt.target.id] = val
    return consts


def _kwarg(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _parse_layer_call(
    call: ast.Call,
    aliases: LibAliases,
    nn_alias: str | None,
    nn_direct: Mapping[str, str],
    consts: Mapping[str, int],
) -> LayerSpec | None:
    layer_name = _nn_layer_name(call.func, aliases, nn_alias, nn_direct)
    if layer_name is None:
        return None
    if layer_name in _SAME_SHAPE_NN:
        return SameShapeLayer()
    if layer_name == "Linear":
        in_node = call.args[0] if len(call.args) >= 1 else _kwarg(call, "in_features")
        out_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "out_features")
        bias_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "bias")
        in_f = _eval_int(in_node, consts)
        out_f = _eval_int(out_node, consts)
        if (in_f is not None and in_f < 0) or (out_f is not None and out_f < 0):
            return None
        dtype = _layer_head(call, aliases, 4)
        bias = True if bias_node is None else _eval_bool(bias_node)
        return LinearLayer(in_features=in_f, out_features=out_f, dtype=dtype, bias=bias)
    if layer_name == "Embedding":
        n_node = call.args[0] if len(call.args) >= 1 else _kwarg(call, "num_embeddings")
        d_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "embedding_dim")
        num_e = _eval_int(n_node, consts)
        emb_d = _eval_int(d_node, consts)
        if (num_e is not None and num_e < 0) or (emb_d is not None and emb_d < 0):
            return None
        dtype = _layer_head(call, aliases, 10)
        return EmbeddingLayer(num_embeddings=num_e, embedding_dim=emb_d, dtype=dtype)
    if layer_name == "LayerNorm":
        ns_node = call.args[0] if len(call.args) >= 1 else _kwarg(call, "normalized_shape")
        dtype = _layer_head(call, aliases, 5)
        norm_shape: tuple[int, ...] | None = None
        if isinstance(ns_node, (ast.Tuple, ast.List)):
            vals = [_eval_int(e, consts) for e in ns_node.elts]
            if vals and all(v is not None and v >= 1 for v in vals):
                norm_shape = tuple(v for v in vals if v is not None)
        else:
            v = _eval_int(ns_node, consts)
            if v is not None and v >= 1:
                norm_shape = (v,)
        return LayerNormLayer(normalized_shape=norm_shape, dtype=dtype)
    if layer_name in ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d"):
        c_node = call.args[0] if len(call.args) >= 1 else _kwarg(call, "num_features")
        c = _eval_int(c_node, consts)
        dtype = _layer_head(call, aliases, 6)
        return ChannelNormLayer(num_channels=c if c is not None and c >= 0 else None, dtype=dtype)
    if layer_name == "GroupNorm":
        c_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "num_channels")
        c = _eval_int(c_node, consts)
        dtype = _layer_head(call, aliases, 5)
        return ChannelNormLayer(num_channels=c if c is not None and c >= 0 else None, dtype=dtype)
    if layer_name == "Flatten":
        s_node = call.args[0] if len(call.args) >= 1 else _kwarg(call, "start_dim")
        e_node = call.args[1] if len(call.args) >= 2 else _kwarg(call, "end_dim")
        s = 1 if s_node is None else _eval_int(s_node, consts)
        e = -1 if e_node is None else _eval_int(e_node, consts)
        return FlattenLayer(start_dim=s, end_dim=e)
    if layer_name in ("Softmax", "LogSoftmax"):
        d_node = call.args[0] if len(call.args) >= 1 else _kwarg(call, "dim")
        d = None if d_node is None else _eval_int(d_node, consts)
        return SoftmaxLayer(dim=d)
    if layer_name in ("Conv1d", "Conv2d", "Conv3d"):
        in_c = _eval_int(call.args[0] if len(call.args) >= 1 else _kwarg(call, "in_channels"), consts)
        out_c = _eval_int(call.args[1] if len(call.args) >= 2 else _kwarg(call, "out_channels"), consts)
        k_node = call.args[2] if len(call.args) >= 3 else _kwarg(call, "kernel_size")
        s_node = call.args[3] if len(call.args) >= 4 else _kwarg(call, "stride")
        p_node = call.args[4] if len(call.args) >= 5 else _kwarg(call, "padding")
        d_node = call.args[5] if len(call.args) >= 6 else _kwarg(call, "dilation")
        stride = 1 if s_node is None else _eval_int(s_node, consts)
        dil = 1 if d_node is None else _eval_int(d_node, consts)
        k = _eval_int(k_node, consts)
        groups_node = call.args[6] if len(call.args) >= 7 else _kwarg(call, "groups")
        groups = 1 if groups_node is None else _eval_int(groups_node, consts)
        same_spatial = False
        if not all(_param_within_limit(v) for v in (k, stride, dil, groups)):
            return None
        if isinstance(p_node, ast.Constant) and p_node.value == "same" and stride == 1:
            same_spatial = True
        else:
            pad = 0 if p_node is None else _eval_int(p_node, consts)
            if not _param_within_limit(pad):
                return None
            if stride == 1 and dil is not None and k is not None and pad is not None and 2 * pad == dil * (k - 1):
                same_spatial = True
        if same_spatial and in_c is not None and out_c is not None and in_c > 0 and out_c > 0:
            dtype = _layer_head(call, aliases, 10)
            return ConvSameSpatialLayer(in_c, out_c, dtype=dtype, spatial=int(layer_name[-2]))
        return None
    if layer_name == "Sequential":
        if len(call.args) > MAX_SEQUENTIAL_LAYERS:
            return None
        children: list[LayerSpec] = []
        for arg in call.args:
            if not isinstance(arg, ast.Call):
                return None
            child = _parse_layer_call(arg, aliases, nn_alias, nn_direct, consts)
            if child is None:
                return None
            children.append(child)
        if _sequential_len(children) > MAX_SEQUENTIAL_LAYERS:
            return None
        return SequentialLayer(layers=tuple(children))
    return None


_CHANGES_LAYER = frozenset({
    "append", "insert", "extend", "pop", "add_module", "register_module", "register_parameter", "__setitem__", "update",
})
_NAMES_LAYER = frozenset({"add_module", "register_module", "register_parameter"})  # `self.add_module("fc", layer)`

# Modules whose functions and classes give no layer.
_NO_LAYERS = frozenset({
    "argparse", "datetime", "json", "logging", "math", "numpy", "os", "pathlib", "re", "tempfile", "time", "types",
    "uuid",
})
_PLAIN_BUILTINS = frozenset({"bool", "float", "format", "int", "len", "open", "repr", "round", "str"})
_TENSOR_MAKERS = frozenset({
    "arange", "as_tensor", "empty", "eye", "from_numpy", "full", "linspace", "ones", "rand", "randint", "randn",
    "tensor", "zeros",
})
# Methods of arrays and of parsers. An `nn.Module` has none of them.
_PLAIN_METHODS = frozenset({"item", "numpy", "parse_args", "tolist"})


def _changed(node: ast.AST) -> Iterator[tuple[ast.expr, str, list[str]]]:
    """The places in ``node`` that can get another layer: the code, the first name and the attributes after it.

    ``self.net[0] = layer`` changes ``net`` of ``self``.
    """
    # `self.fc.weight.data *= 0.1` keeps the shape, and so does `self.fc.weight.data = self.fc.weight.data * 0.1`.
    in_place = {id(sub.target) for sub in ast.walk(node) if isinstance(sub, ast.AugAssign)} | {
        id(target) for sub in ast.walk(node) if isinstance(sub, ast.Assign) for target in sub.targets
        if _is_scaled(sub.value, ast.unparse(target))
    }
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Attribute, ast.Subscript)) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            if id(sub) not in in_place and not _keeps_layer(sub):
                yield sub, *_place(sub)
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in _CHANGES_LAYER:
            name, attributes = _place(sub.func.value)
            yield sub, name, attributes + ([_text(sub.args[0])] if sub.args and sub.func.attr in _NAMES_LAYER else [])
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "setattr":
            if len(sub.args) == 3:
                name, attributes = _place(sub.args[0])
                yield sub, name, [*attributes, _text(sub.args[1])]


def _is_scaled(value: ast.expr, target: str) -> bool:
    """Whether ``value`` is ``target`` with other numbers in it, ``target * 0.1`` or ``target.clamp(-1, 1)``."""
    if isinstance(value, ast.BinOp) and not isinstance(value.op, ast.MatMult):
        sides = [value.left, value.right]
        others = [side for side in sides if not _is_scaled(side, target)]
        return len(others) < 2 and all(_is_literal(side) for side in others)
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and not value.keywords:
        same = value.func.attr in ("clamp", "clip", "clone", "detach", "mul", "div")
        return same and all(map(_is_literal, value.args)) and _is_scaled(value.func.value, target)
    return isinstance(value, ast.Attribute) and ast.unparse(value) == target


def _is_literal(node: ast.expr) -> bool:
    return isinstance(node.operand if isinstance(node, ast.UnaryOp) else node, ast.Constant)


def _place(node: ast.expr) -> tuple[str, list[str]]:
    """The first name in ``net.body[0].weight`` and the attributes after it."""
    attributes: list[str] = []
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        if isinstance(node, ast.Attribute):
            attributes.insert(0, node.attr)
        node = node.value
    return node.id if isinstance(node, ast.Name) else "", attributes


def _set_on_self(node: ast.AST) -> set[str]:
    """The attributes of ``self`` that ``node`` can set, or whose layer it can change."""
    return {attributes[0] for _, name, attributes in _changed(node) if name == "self" and attributes} - {""}


def replaced_layers(trees: Iterable[ast.Module]) -> dict[str, set[str]]:
    """The attributes that code outside a class gives another layer, by the name of the class.

    A subclass sets ``self.fc`` in its own ``__init__``. The entry of ``""``
    is for every class: ``net.head = nn.Linear(6, 5)`` does not say what ``net`` is.
    """
    found: dict[str, set[str]] = {"": set()}
    bases: dict[str, set[str]] = {}
    in_class: dict[str, set[str]] = {}
    members: dict[str, set[str]] = {}
    trees = list(trees)
    for tree in trees:
        for cls in ast.walk(tree):
            if isinstance(cls, ast.ClassDef):
                names = {ast.unparse(base).rsplit(".", 1)[-1] for base in cls.bases}
                bases.setdefault(cls.name, set()).update(names)
                in_class.setdefault(cls.name, set()).update(_set_on_self(cls))
                members.setdefault(cls.name, set()).update(in_class[cls.name], map(_name_of_def, cls.body))
    for tree in trees:
        values = _Values(tree, bases, members)
        given = {
            id(target): sub.value for sub in ast.walk(tree) if isinstance(sub, ast.Assign) for target in sub.targets
        }
        for node, name, attributes in _changed(tree):
            if not values.set_no_layer(node, given.get(id(node)), name, attributes):
                found[""].update(attributes[1:] if name == "self" else attributes)
    for name, attributes in in_class.items():
        for base in _above(name, bases) - {name}:
            found.setdefault(base, set()).update(attributes)
    return found


class _Values:
    """Which values in one module are no layer for sure.

    ``bases`` are the bases of each class in the repository, ``members`` its methods and what it sets on ``self``.
    """

    def __init__(self, tree: ast.Module, bases: Mapping[str, Set[str]], members: Mapping[str, Set[str]]) -> None:
        self.bases, self.members = bases, members
        self.values: dict[str, list[ast.expr | None]] = {}
        # What an imported name or a class stands for: `pathlib.Path`.
        self.stands_for: dict[str, list[str]] = {}
        for sub in ast.walk(tree):
            pairs: list[tuple[str, ast.expr | None]] = []
            if isinstance(sub, ast.arg):
                pairs = [(sub.arg, None)]
            elif isinstance(sub, ast.comprehension):
                pairs = [(part.id, None) for part in ast.walk(sub.target) if isinstance(part, ast.Name)]
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                module = f"{sub.module}." if isinstance(sub, ast.ImportFrom) else ""
                for alias in sub.names:
                    whole = alias.name if alias.asname or module else alias.name.split(".")[0]
                    self.stands_for.setdefault(alias.asname or whole, []).append(module + whole)
            elif isinstance(sub, ast.ClassDef):
                self.stands_for.setdefault(sub.name, []).append(sub.name)
            if isinstance(sub, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                pairs += [pair for stmt in sub.body for pair in value_bindings(stmt)]
                pairs += [
                    (name, None) for stmt in sub.body for name, part in bindings(stmt)
                    if isinstance(part, (ast.Import, ast.ImportFrom))
                ]
            for name, value in pairs:
                self.values.setdefault(name, []).append(value)

    def set_no_layer(self, node: ast.AST, value: ast.expr | None, name: str, attributes: list[str]) -> bool:
        """Whether ``node``, a place of `_changed`, gives no layer another one: ``args.out = Path(args.out)``."""
        if name != "self" and len(attributes) == 1 and self.is_plain(ast.Name(name)):
            classes = [self.called(value.func) for value in self.values[name] if isinstance(value, ast.Call)]
            if not any(cls and attributes[0] in self.members_of(cls) for cls in classes):
                return True  # `args` has no layers
        if not isinstance(node, ast.Call):
            # An array as a weight can have another size.
            return value is not None and attributes[-1:] not in (["weight"], ["data"]) and self.is_plain(value)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "pop":
            return False
        given = [*node.args, *(kw.value for kw in node.keywords)]
        return bool(given) and all(map(self.is_plain, given))  # `log.out.append(1.0)`

    def is_plain(self, node: ast.expr, seen: Set[str] = frozenset()) -> bool:
        """Whether ``node`` is no layer, no function and nothing that holds one."""
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.Compare, ast.UnaryOp)):
            return True
        if isinstance(node, ast.BinOp):
            sides = (node.left, node.right)
            return all(self.is_plain(side, seen) for side in sides) or any(
                isinstance(side, ast.Constant) and not isinstance(side.value, int) for side in sides
            )  # `nn.Sequential(...) * 2` is a layer
        if isinstance(node, (ast.Tuple, ast.List)):
            return all(self.is_plain(part, seen) for part in node.elts)
        if isinstance(node, ast.Name):
            values = self.values.get(node.id, [])
            return bool(values) and (node.id in seen or all(
                value is not None and self.is_plain(value, seen | {node.id}) for value in values
            ))
        if not isinstance(node, ast.Call):
            return False
        called = self.called(node.func)
        if called is None:
            if isinstance(node.func, ast.Name):  # `net(x)` for a `net = Net()`
                makers = self.values.get(node.func.id, [])
                return bool(makers) and all(
                    isinstance(maker, ast.Call) and self.is_module(self.called(maker.func)) for maker in makers
                )
            return isinstance(node.func, ast.Attribute) and node.func.attr in _PLAIN_METHODS
        root, _, last = called.partition(".")
        return (
            root in _NO_LAYERS or (root == "torch" and last in _TENSOR_MAKERS)
            or called.startswith("torch.nn.functional.")
            or (called in _PLAIN_BUILTINS and called not in self.bases) or self.is_plain_class(called)
        )

    def called(self, func: ast.expr) -> str | None:
        """The function or the class that ``func`` is: ``pathlib.Path``, None for a method and a variable."""
        parts: list[str] = []
        while isinstance(func, ast.Attribute):
            parts.insert(0, func.attr)
            func = func.value
        if not isinstance(func, ast.Name):
            return None
        bound, stands_for = self.values.get(func.id, []), self.stands_for.get(func.id, [])
        if not bound:
            return func.id if not parts else None
        # A name that has another value somewhere is a variable.
        same = len(stands_for) == len(bound) and len(set(stands_for)) == 1
        return ".".join([stands_for[0], *parts]) if same else None

    def is_module(self, called: str | None) -> bool:
        """Whether ``called`` is a class of layers."""
        return called is not None and "Module" in _above(called.rsplit(".", 1)[-1], self.bases)

    def is_plain_class(self, called: str) -> bool:
        """Whether ``called`` is a class whose objects no code can call: ``class Result: ...``."""
        name = called.rsplit(".", 1)[-1]
        known = name in self.bases and _above(name, self.bases) <= self.bases.keys() | {"object", "NamedTuple"}
        return known and "__call__" not in self.members_of(called)

    def members_of(self, called: str) -> set[str]:
        above = _above(called.rsplit(".", 1)[-1], self.bases)
        return {member for name in above for member in self.members.get(name, ())}


def _name_of_def(stmt: ast.stmt) -> str:
    return stmt.name if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) else ""


def _above(name: str, bases: Mapping[str, Set[str]]) -> set[str]:
    """The names of a class and of all its bases."""
    above, todo = {name}, set(bases.get(name, ()))
    while todo - above:
        above.add(base := (todo - above).pop())
        todo |= bases.get(base, set())
    return above


def _keeps_layer(target: ast.Attribute | ast.Subscript) -> bool:
    """Whether a store to ``target`` changes values or flags of a layer, and not its sizes."""
    if isinstance(target, ast.Attribute):
        if target.attr == "data" and isinstance(target.value, ast.Attribute) and target.value.attr == "bias":
            target = target.value
        return target.attr in ("requires_grad", "bias", "training", "grad") and not (
            isinstance(target.value, ast.Name) and target.value.id == "self"
        )
    # `self.fc.weight.data[:] = 0`, but not `self.net[0] = layer`.
    node: ast.expr = target.value
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        if isinstance(node, ast.Attribute) and node.attr in ("weight", "bias", "data"):
            return True
        node = node.value
    return False


def _text(node: ast.expr) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _self_attribute(node: ast.expr) -> str | None:
    """The ``net`` in ``self.net``, ``self.net[0]`` and ``self.net.weight``."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            return node.attr
        node = node.value
    return None


def extract_class_layers(
    cls: ast.ClassDef,
    aliases: LibAliases,
    nn_alias: str | None,
    nn_direct: Mapping[str, str],
    module_consts: Mapping[str, int],
    mlx: MlxNames | None = None,
    replaced: Set[str] = frozenset(),
) -> dict[str, LayerSpec]:
    """Extract ``self.<attr> = nn.<Layer>(...)`` specs from ``cls.__init__``.

    ``replaced`` are the attributes that other code sets, see `replaced_layers`.
    """
    consts = dict(module_consts)
    init_fn: ast.FunctionDef | None = None
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            val = _eval_int(stmt.value, consts)
            if val is not None:
                consts[stmt.targets[0].id] = val
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            val = _eval_int(stmt.value, consts)
            if val is not None:
                consts[stmt.target.id] = val
        elif isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            init_fn = stmt

    if init_fn is None:
        return {}

    # Track default int parameter values only when not overridden (conservative:
    # only local assignments inside __init__, never unconstrained params).
    local_consts = dict(consts)
    # Remove parameter names from local_consts so a param named `HIDDEN` shadows module consts.
    all_init_args = list(init_fn.args.posonlyargs) + list(init_fn.args.args) + list(init_fn.args.kwonlyargs)
    for arg in all_init_args:
        local_consts.pop(arg.arg, None)

    # A layer that another method can replace is not known.
    set_elsewhere = {attr for stmt in cls.body if stmt is not init_fn for attr in _set_on_self(stmt)} | replaced
    layers: dict[str, LayerSpec] = {}

    def forget(stmt: ast.AST) -> None:
        """Drop what ``stmt`` can give another value."""
        for name in bound_names(stmt):
            local_consts.pop(name, None)
        for attr in _set_on_self(stmt):
            layers.pop(attr, None)

    for stmt in init_fn.body:
        target: ast.AST | None = None
        value: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        else:
            forget(stmt)
            continue
        if isinstance(target, ast.Name):
            val = _eval_int(value, local_consts)
            if val is not None:
                local_consts[target.id] = val
            else:
                local_consts.pop(target.id, None)
        elif (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and isinstance(value, ast.Call)
            and target.attr not in set_elsewhere
        ):
            spec = None if mlx is None else _parse_mlx_call(value, mlx, local_consts)
            if spec is None:
                spec = _parse_layer_call(value, aliases, nn_alias, nn_direct, local_consts)
            if spec is not None:
                layers[target.attr] = spec
            else:
                layers.pop(target.attr, None)
        elif not _ties_weight(target, value, layers):
            forget(stmt)
    return layers


def _ties_weight(target: ast.AST | None, value: ast.AST | None, layers: Mapping[str, LayerSpec]) -> bool:
    """``self.head.weight = self.embed.weight``, where both have the same shape."""
    if not (isinstance(target, ast.Attribute) and isinstance(value, ast.Attribute)):
        return False
    shapes = []
    for node in (target, value):
        layer = layers.get(_self_attribute(node) or "") if node.attr == "weight" else None
        if isinstance(layer, LinearLayer):
            shapes.append((layer.out_features, layer.in_features))
        elif isinstance(layer, EmbeddingLayer):
            shapes.append((layer.num_embeddings, layer.embedding_dim))
    return len(shapes) == 2 and shapes[0] == shapes[1] and None not in shapes[0]
