"""_spatial.py — Conv/Pool spatial output-dimension algebra (#562).

Isolated helper for PyTorch Conv1d/2d/3d and MaxPool/AvgPool spatial
size rules: `(L + 2*pad - dilation*(kernel - 1) - 1) // stride + 1`,
handling `padding="same"`, `ceil_mode=True`, literal ints, and symbolic
`PolyForm` dimensions. Ready to delegate to `shaperules` once conv/pool
rules land upstream.

Top-level imports go to earlier layers only (order in
tests/test_layout.py, _LAYERS).
"""
from __future__ import annotations

import math
from typing import Any

from mypy.types import Type, TypeVarType
from shaperules import forms as _sf

from ._exprs import _expr_var, _form_of
from ._forms import _as_name, _form_has_unknown
from ._types import INT_FULLNAME


def spatial_out_int(
    size: int,
    kernel: int,
    stride: int,
    padding: int | str,
    dilation: int = 1,
    *,
    ceil_mode: bool = False,
) -> tuple[int | None, str | None]:
    """Compute one literal spatial output size, or `(None, error_msg)` when PyTorch refuses it."""
    if padding == "same":
        return size, None
    if padding == "valid":
        pad = 0
    elif isinstance(padding, int):
        pad = padding
    else:
        return None, None
    if kernel < 1 or stride < 1 or dilation < 1 or pad < 0:
        return None, None
    eff_k = dilation * (kernel - 1) + 1
    padded = size + 2 * pad
    if padded < eff_k and not ceil_mode:  # ceil_mode keeps a window that starts inside the input
        return None, f"padded input size {padded} is smaller than effective kernel size {eff_k}"
    num = padded - eff_k
    if ceil_mode:
        out = math.ceil(num / stride) + 1
        # PyTorch drops the last window if it starts strictly inside the right padding.
        if (out - 1) * stride >= size + pad:
            out -= 1
        return (out, None) if out >= 1 else (None, f"output size would be {out} (< 1)")
    return num // stride + 1, None


def spatial_out_dim(
    ctx: Any,
    dim: int | Type,
    kernel: int | None,
    stride: int | None,
    padding: int | str | None,
    dilation: int | None = 1,
    *,
    ceil_mode: bool = False,
    axis_index: int = 0,
) -> tuple[int | Type | None, str | None]:
    """Compute one spatial output dim (literal int, symbolic expr TypeVar, or dynamic `int`).

    Returns `(out_dim, error_message)`. When `error_message` is not None,
    PyTorch provably rejects the call.
    """
    int_inst = ctx.api.named_generic_type(INT_FULLNAME, [])
    if padding == "same":
        return dim, None
    if kernel is None or stride is None or padding is None or dilation is None:
        return int_inst, None
    if isinstance(dim, int):
        out, err = spatial_out_int(dim, kernel, stride, padding, dilation, ceil_mode=ceil_mode)
        if err is not None:
            return None, err
        return (out if out is not None else int_inst), None
    if isinstance(dim, TypeVarType):
        pad = 0 if padding == "valid" else (padding if isinstance(padding, int) else None)
        if pad is None or ceil_mode or kernel < 1 or stride < 1 or dilation < 1 or pad < 0:
            return int_inst, None
        form = _form_of(dim) or _sf.atom(dim.fullname)
        if _form_has_unknown(form):
            return int_inst, None
        eff_k = dilation * (kernel - 1) + 1
        delta = 2 * pad - eff_k
        num = _sf.add(form, _sf.const(delta))
        if stride == 1:
            result = _sf.add(num, _sf.const(1))
        else:
            result = _sf.add(_sf.floor_div(num, stride), _sf.const(1))
        const = _sf.as_constant(result)
        if const is not None:
            return const, None
        only = _as_name(result)
        if only == dim.fullname:
            return dim, None
        return _expr_var(ctx, "spatial", axis_index, result), None
    return int_inst, None
