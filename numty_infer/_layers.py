"""Stateful layer extraction for ``numty_infer`` (Part of #28, #559).

Scans ``ClassDef.__init__`` for ``self.<attr> = nn.<Layer>(...)`` assignments
so ``numty_infer/_chains.py`` can lower ``self.<attr>(x)`` into backward shape
constraints and forward shape transforms. Pure AST, zero mypy/torch imports.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass

from ._dialects import LibAliases, attr_of_dotted, dtype_from_expr, is_dotted_attr


@dataclass(frozen=True, slots=True)
class LinearLayer:
    """``nn.Linear(in_features, out_features, bias=..., dtype=...)``."""

    in_features: int | None
    out_features: int | None
    dtype: str = "F32"
    bias: bool | None = True


@dataclass(frozen=True, slots=True)
class SameShapeLayer:
    """Shape-preserving activation / dropout / identity ``nn.Module``."""


LayerSpec = LinearLayer | SameShapeLayer

_SAME_SHAPE_NN = frozenset({
    "ReLU", "ReLU6", "ELU", "SELU", "CELU", "GELU", "SiLU", "Mish",
    "LeakyReLU", "Hardtanh", "Hardswish", "Hardsigmoid", "Softplus",
    "Softsign", "LogSigmoid", "Sigmoid", "Tanh", "Tanhshrink",
    "Softshrink", "Hardshrink", "Threshold", "RReLU",
    "Dropout", "AlphaDropout", "Identity",
})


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
            elif stmt.module in ("torch.nn", "torch.nn.modules.linear", "torch.nn.modules.activation"):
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
        dtype_node = _kwarg(call, "dtype")
        in_f = _eval_int(in_node, consts)
        out_f = _eval_int(out_node, consts)
        if (in_f is not None and in_f < 0) or (out_f is not None and out_f < 0):
            return None
        dtype = dtype_from_expr(dtype_node, aliases) or "F32"
        bias = True if bias_node is None else _eval_bool(bias_node)
        return LinearLayer(in_features=in_f, out_features=out_f, dtype=dtype, bias=bias)
    return None


def extract_class_layers(
    cls: ast.ClassDef,
    aliases: LibAliases,
    nn_alias: str | None,
    nn_direct: Mapping[str, str],
    module_consts: Mapping[str, int],
) -> dict[str, LayerSpec]:
    """Extract ``self.<attr> = nn.<Layer>(...)`` specs from ``cls.__init__``."""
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

    layers: dict[str, LayerSpec] = {}
    for stmt in init_fn.body:
        target: ast.AST | None = None
        value: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        else:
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
        ):
            spec = _parse_layer_call(value, aliases, nn_alias, nn_direct, local_consts)
            if spec is not None:
                layers[target.attr] = spec
            else:
                layers.pop(target.attr, None)
    return layers
