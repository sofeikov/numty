"""numpy.fft hooks (Phase 3, #197). Top-level imports go to
earlier layers only (tests/test_layout.py, _LAYERS). NUMTY_* from _errors direct.
"""
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ._library import is_array_class as _is_array_class
from ._errors import NUMTY_AXIS, NUMTY_BROADCAST, NUMTY_SHAPE, _past_overload_trial
from ._forms import _form_has_unknown
from ._types import (
    _dim_add_const, _dim_div, _dim_mul_const, _has_unpack, _int_value, _ndarray_parts,
    _ndarray_type,
)
from ._reshape import (
    _check_axis, _all_positionals, _bound_args, _dims_str, _dtype_fullname,
)
from ._builders import (
    _default_dtype,
)

if TYPE_CHECKING:
    from mypy.plugin import FunctionContext
    from mypy.types import Type

# Runtime-only imports for bodies that index node types at runtime.
from mypy.types import AnyType, Instance, Type, TypeOfAny, get_proper_type
from ._reshape import (
    _construct_dtype, _formal_pair, _int_or_none, _is_none_type, _is_plain_int, _parse_axis_arg,
)
from ._linalg import (
    _dtype_base,
)
from ._ops import (
    _fft_seq_arg,
)
from ._matrix import _size_arg


def _past_trial(hook: Callable[..., Type]) -> Callable[..., Type]:
    """`hook` with its reports made past mypy's overload trial (`_past_overload_trial`).

    The stubs overload each transform by dtype: a report inside one
    trial failed it, and mypy added a `[type-var]` error against another.
    """
    @functools.wraps(hook)
    def wrapped(ctx: FunctionContext, *args: Any, **kwargs: Any) -> Type:
        with _past_overload_trial(ctx):
            return hook(ctx, *args, **kwargs)
    return wrapped


def _no_points(ctx: FunctionContext, op: str, dims: list[int | Type], axes: list[int], name: str) -> bool:
    """Report a transformed axis of size 0 that `n` or `s` does not resize.

    numpy raises "Invalid number of FFT data points (0) specified".
    """
    for ax in axes:
        if dims[ax] == 0:
            ctx.api.fail(
                f"{op} has no data points along axis {ax}; pass {name}= to pad it (shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return True
    return False


def _no_output_points(ctx: FunctionContext, op: str, dims: list[int | Type], target: int, name: str) -> bool:
    """Report an inverse real transform's axis of fewer than 2 points: 2*(m-1) has none."""
    m = dims[target]
    if not isinstance(m, int) or m >= 2:
        return False
    ctx.api.fail(
        f"{op} of {m} point{'s' if m != 1 else ''} along axis {target} has no "
        f"output points (2*(m-1) = {2 * (m - 1)}); pass {name}= (shape {_dims_str(dims)})",
        ctx.context,
        code=NUMTY_SHAPE,
    )
    return True


def _complex_dtype(ctx: FunctionContext, dtype: Type) -> Type:
    """complex64 for float16/float32, else complex128 (issue #61)."""
    name = _dtype_fullname(dtype)
    if name is None:
        return _default_dtype(ctx)
    single = ("numpy.float16", "numpy.float32", "numpy.complex64")
    out = "numpy.complex64" if name in single else "numpy.complex128"
    built = _construct_dtype(ctx, out)
    return built if built is not None else _default_dtype(ctx)


@_past_trial
def fft_function_hook(ctx: FunctionContext) -> Type:
    """np.fft.fft/ifft: the shape, with n points on the axis when n is given.

    A call that passes n where the hook cannot read n or the axis keeps
    the stubs' dtype with an unknown shape; without n the shape stays.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    parsed = _fft_axis_n(ctx)
    if parsed is None:
        return _unshaped(ctx) if _resizes(ctx, "n") else ctx.default_return_type
    n, axis = parsed
    target = _check_axis(ctx, "fft axis", axis, dims)
    if target is None or (n is None and _no_points(ctx, "fft", dims, [target], "n")):
        return ctx.default_return_type
    out = list(dims)
    if n is not None:
        out[target] = n
    return _ndarray_type(ctx, out, _complex_dtype(ctx, dtype))


def _real_dtype(ctx: FunctionContext, dtype: Type) -> Type | None:
    """The inverse real transforms' dtype: float32 for float32/complex64, float16 for float16, else float64."""
    name = _dtype_fullname(dtype)
    if name is None:
        return None
    if name == "numpy.float16":
        real = "numpy.float16"
    elif name in ("numpy.float32", "numpy.complex64"):
        real = "numpy.float32"
    else:
        real = "numpy.float64"
    return _construct_dtype(ctx, real)


def _unshaped(ctx: FunctionContext) -> Type:
    """The stubs' answer with an unknown shape.

    The stubs keep the input's shape for every transform, including the
    ones that resize an axis (n, s, the real transforms), so a call the
    hook cannot solve must not keep it.
    """
    default = get_proper_type(ctx.default_return_type)
    if not isinstance(default, Instance) or not _is_array_class(default.type.fullname) or len(default.args) != 2:
        return ctx.default_return_type
    shape = ctx.api.named_generic_type("builtins.tuple", [AnyType(TypeOfAny.special_form)])
    return default.copy_modified(args=[shape, default.args[1]])


def _resizes(ctx: FunctionContext, name: str) -> bool:
    """Whether the call passes `n` or `s` (the slot after `a`) as anything but None.

    A call whose arguments cannot be bound counts as resizing.
    """
    found = _bound_args(ctx, "a", (name,), (1,), slots_first=True)
    if found is None:
        return True
    pair = found[0]
    return pair is not None and not _is_none_type(pair[0])


def _irfft_size(ctx: FunctionContext, op: str, index: int, m: int | Type) -> int | Type:
    """2*(m-1) output points from m: `2*K-2` for a size, a fresh unknown for an unknown one."""
    from numty_plugin import _fresh_unknown, _resolve_dim
    if isinstance(m, int):
        return 2 * (m - 1)
    form = _resolve_dim(m)
    if form is None or _form_has_unknown(form):
        return _fresh_unknown(ctx, op, index)
    return _dim_add_const(ctx, op, index, _dim_mul_const(ctx, op, index, m, 2), -2)


@_past_trial
def irfft_function_hook(ctx: FunctionContext, op: str = "irfft") -> Type:
    """np.fft.irfft and np.fft.hfft: n points on the axis (default 2*(m-1)), real dtype.

    hfft is irfft of the conjugate. The stubs keep the input's shape and
    answer float64 whatever comes in. numpy returns float32 for
    float32/complex64 input and float16 for float16; everything else is
    float64. A size without n gives `2*K-2` (a fresh unknown where the
    algebra cannot spell it); a call the hook cannot read keeps the
    stubs' dtype with an unknown shape.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    parsed = _fft_axis_n(ctx)
    if parsed is None:
        return _unshaped(ctx)
    n, axis = parsed
    target = _check_axis(ctx, f"{op} axis", axis, dims)
    if target is None:
        return ctx.default_return_type
    out = list(dims)
    if n is not None:
        out[target] = n
    else:
        if _no_output_points(ctx, op, dims, target, "n"):
            return ctx.default_return_type
        out[target] = _irfft_size(ctx, op, target, out[target])
    built = _real_dtype(ctx, dtype)
    if built is None:
        return _unshaped(ctx)
    return _ndarray_type(ctx, out, built)


def _rfft_size(
    ctx: FunctionContext, op: str, index: int, dim: int | Type
) -> int | Type:
    return _dim_div(ctx, op, index, dim, 2, 1)


def _rfft_complex_input(ctx: FunctionContext, op: str) -> Type:
    """The real transforms take real input only (numpy: TypeError)."""
    ctx.api.fail(
        f"{op} needs real input, got a complex array (use fft instead)",
        ctx.context,
        code=NUMTY_BROADCAST,
    )
    return ctx.default_return_type


def _rfft_solve(
    ctx: FunctionContext, op: str, arg: Type, axis: int, n: int | Type | None
) -> Type:
    parts = _ndarray_parts(arg)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    if _dtype_base(dtype) == "c":
        return _rfft_complex_input(ctx, op)
    target = _check_axis(ctx, f"{op} axis", axis, dims)
    if target is None or (n is None and _no_points(ctx, op, dims, [target], "n")):
        return ctx.default_return_type
    out = list(dims)
    if isinstance(n, int):
        out[target] = n // 2 + 1
    elif n is not None:
        # A runtime n (issue 581): `K//2+1` for a size, `int` for an `int`.
        out[target] = n if _is_plain_int(n) else _rfft_size(ctx, op, target, n)
    else:
        out[target] = _rfft_size(ctx, op, target, out[target])
    return _ndarray_type(ctx, out, _complex_dtype(ctx, dtype))


@_past_trial
def rfft_function_hook(ctx: FunctionContext, op: str = "rfft") -> Type:
    """np.fft.rfft and np.fft.ihfft (the conjugate of rfft): n//2+1 complex points on the axis.

    An unreadable n or axis keeps the stubs' dtype with an unknown shape.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parsed = _fft_axis_n(ctx)
    if parsed is None:
        return _unshaped(ctx)
    n, axis = parsed
    return _rfft_solve(ctx, op, pairs[0][0], axis, n)


def _fft_axis_n(ctx: FunctionContext) -> tuple[int | Type | None, int] | None:
    """(n, axis) for fft/rfft: None to bail, axis defaulting to -1.

    An n that is not a literal is read like a builder's size (issue 581):
    a size (`m: M`, `2 * len(b)`) or a plain `int`, which stays `int`.
    """
    found = _bound_args(ctx, "a", ("n", "axis"), (1, 2), slots_first=True)
    if found is None:
        return None
    n: int | Type | None | str = _int_or_none(found[0])
    axis = _int_or_none(found[1])
    if n == "bail" and found[0] is not None:
        n = _size_arg(ctx, found[0])
        if n is None:
            return None
    if n == "bail" or axis == "bail":
        return None
    assert not isinstance(n, str) and not isinstance(axis, str)
    if isinstance(n, int) and n < 1:
        ctx.api.fail(
            f"fft n must be a positive number of data points, got {n}",
            ctx.context,
            code=NUMTY_SHAPE,
        )
        return None
    return (n, -1 if axis is None else axis)


def _fft_s_axes(
    ctx: FunctionContext,
) -> tuple[list[int | None] | None | str, list[int | None] | None | str] | None:
    """(s, axes) for fftn/rfftn: None to bail on an unreadable call."""
    found = _bound_args(ctx, "a", ("s", "axes"), (1, 2), slots_first=True)
    if found is None:
        return None
    s = _fft_seq_arg(found[0])
    axes = _fft_seq_arg(found[1])
    if s == "bail" or axes == "bail":
        return None
    return (s, axes)


def _fftn_solve(
    ctx: FunctionContext,
    op: str,
    arg: Type,
    axes: list[int | None] | None,
    s: list[int | None] | None,
    rfft: bool,
    inverse: bool = False,
) -> Type:
    """fftn/rfftn/irfftn output shape: s resizes, the last listed axis halves for rfft.

    axes=None with s aligns s to the trailing axes. Unlisted dims keep
    their size; None entries in s keep too. Duplicate axes bail: the
    runtime result follows application order, which has no static shape.
    `inverse` (with rfft) is irfftn: the last listed axis has 2*(m-1)
    points, or its s entry, in the real dtype.
    """
    parts = _ndarray_parts(arg)
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    ndim = len(dims)
    if rfft and not inverse and _dtype_base(dtype) == "c":
        return _rfft_complex_input(ctx, op)
    out_dtype = _real_dtype(ctx, dtype) if inverse else _complex_dtype(ctx, dtype)
    if out_dtype is None:
        return _unshaped(ctx)
    if s is None and axes is None:
        # Default axes: the last two for fft2/ifft2, every axis otherwise.
        need = 2 if op in ("fft2", "rfft2", "irfft2") else 1 if rfft else 0
        if ndim < need:
            ctx.api.fail(
                f"{op} needs at least {need} dimension{'s' if need > 1 else ''}, "
                f"got {ndim} (shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return ctx.default_return_type
        if ndim == 0:
            # fftn over no axes hands the 0-d input back untouched.
            return arg
        if _no_points(ctx, op, dims, list(range(ndim - need if need == 2 else 0, ndim)), "s"):
            return ctx.default_return_type
        out = list(dims)
        if rfft and out:
            last, m = len(out) - 1, out[-1]
            if inverse and _no_output_points(ctx, op, dims, last, "s"):
                return ctx.default_return_type
            out[-1] = _irfft_size(ctx, op, last, m) if inverse else _rfft_size(ctx, op, last, m)
        return _ndarray_type(ctx, out, out_dtype)
    sizes: list[int | None]
    if axes is None:
        assert s is not None
        if len(s) > ndim:
            ctx.api.fail(
                f"{op} s has {len(s)} entries for {ndim} dimensions "
                f"(shape {_dims_str(dims)})",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        eff = list(range(ndim - len(s), ndim))
        sizes = list(s)
    else:
        if any(ax is None for ax in axes):
            return _unshaped(ctx) if rfft or s is not None else ctx.default_return_type
        raw = [ax for ax in axes if ax is not None]
        assert len(raw) == len(axes)
        eff = []
        for ax in raw:
            target = _check_axis(ctx, f"{op} axis", ax, dims, ndim)
            if target is None:
                return ctx.default_return_type
            eff.append(target)
        if len(set(eff)) != len(eff):
            # An axis named twice: unresized, fftn keeps the shape.
            return _unshaped(ctx) if rfft or s is not None else ctx.default_return_type
        if s is not None and len(s) != len(eff):
            ctx.api.fail(
                f"{op} Shape and axes have different lengths "
                f"({len(s)} vs {len(eff)})",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return ctx.default_return_type
        sizes = list(s) if s is not None else [None] * len(eff)
    out = list(dims)
    if not eff:
        # axes=(): no transform. fftn returns the input untouched;
        # rfftn raises IndexError at runtime.
        if rfft:
            ctx.api.fail(
                f"{op} with empty axes raises IndexError",
                ctx.context,
                code=NUMTY_AXIS,
            )
            return ctx.default_return_type
        part = _ndarray_parts(arg)
        assert part is not None
        return _ndarray_type(ctx, out, part[1])
    if _no_points(ctx, op, dims, [ax for ax, size in zip(eff, sizes) if size is None], "s"):
        return ctx.default_return_type
    for ax, size in zip(eff, sizes):
        if size is None:
            continue
        if size < 1:
            ctx.api.fail(
                f"{op} s entries must be positive, got {size}",
                ctx.context,
                code=NUMTY_SHAPE,
            )
            return ctx.default_return_type
        out[ax] = size
    if rfft and eff:
        last = eff[-1]
        if not inverse:
            out[last] = _dim_div(ctx, op, last, out[last], 2, 1)
        elif sizes[-1] is None:
            if _no_output_points(ctx, op, dims, last, "s"):
                return ctx.default_return_type
            out[last] = _irfft_size(ctx, op, last, out[last])
    return _ndarray_type(ctx, out, out_dtype)


@_past_trial
def fftn_function_hook(ctx: FunctionContext) -> Type:
    """np.fft.fftn/ifftn: s resizes the axes it lines up with.

    A call with s where the hook cannot read s or axes keeps the stubs'
    dtype with an unknown shape; without s the shape stays.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parsed = _fft_s_axes(ctx)
    if parsed is None:
        return _unshaped(ctx) if _resizes(ctx, "s") else ctx.default_return_type
    s, axes = parsed
    if isinstance(s, str) or isinstance(axes, str):
        # A bare scalar matches no stub overload, so the native
        # call-overload error already fires; bail silently here.
        return ctx.default_return_type
    return _fftn_solve(ctx, "fftn", pairs[0][0], axes, s, False)


def _axes_2d(
    s: list[int | None] | None, axes: list[int | None] | None
) -> list[int | None] | None:
    """The axes a 2-D fft transforms: its `axes`, else (-2, -1) when `s` resizes them.

    Without `s` the default stays None, which _fftn_solve reads as the
    last two axes for the 2-D ops.
    """
    return [-2, -1] if axes is None and s is not None else axes


def _s_misses_2d(
    ctx: FunctionContext, op: str, s: list[int | None] | None, axes: list[int | None] | None
) -> bool:
    """Report an `s` that is not two long against the default axes: numpy's ValueError."""
    if axes is None and s is not None and len(s) != 2:
        ctx.api.fail(f"{op} Shape and axes have different lengths ({len(s)} vs 2)", ctx.context, code=NUMTY_AXIS)
        return True
    return False


@_past_trial
def fft2_function_hook(ctx: FunctionContext) -> Type:
    """np.fft.fft2/ifft2: 2-D fft over the last two axes (issue #58).

    No s keeps the shape with the fft complex dtype; s resizes the axes
    it lines up with, (-2, -1) by default, as fftn does, and an
    unreadable s or axes with s keeps the stubs' dtype only.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parsed = _fft_s_axes(ctx)
    if parsed is None:
        return _unshaped(ctx) if _resizes(ctx, "s") else ctx.default_return_type
    s, axes = parsed
    if isinstance(s, str) or isinstance(axes, str):
        return ctx.default_return_type
    if _s_misses_2d(ctx, "fft2", s, axes):
        return ctx.default_return_type
    return _fftn_solve(ctx, "fft2", pairs[0][0], _axes_2d(s, axes), s, False)


@_past_trial
def rfft2_function_hook(ctx: FunctionContext) -> Type:
    """np.fft.rfft2: real 2-D fft over the last two axes.

    Same contract as fft2_function_hook; the last axis halves, so an
    unreadable s or axes always loses the shape.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parsed = _fft_s_axes(ctx)
    if parsed is None:
        return _unshaped(ctx)
    s, axes = parsed
    if isinstance(s, str) or isinstance(axes, str):
        return ctx.default_return_type
    if _s_misses_2d(ctx, "rfft2", s, axes):
        return ctx.default_return_type
    return _fftn_solve(ctx, "rfft2", pairs[0][0], _axes_2d(s, axes), s, True)


def fftshift_function_hook(ctx: FunctionContext, op: str = "fftshift") -> Type:
    """np.fft.fftshift/ifftshift: same shape and dtype (issue #58).

    Axes only select which axes shift; the shape never changes. A literal
    axis out of range is an error, and so is a 0-d array with every axis
    (axes=None), as numpy raises for both; past the trial, as the stubs
    are overloaded. Unranked shapes bail.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, dtype = parts
    axes = _parse_axis_arg(_formal_pair(ctx, "axes"))
    with _past_overload_trial(ctx):
        if not _has_unpack(dims) and axes in ("absent", "none") and not dims:
            ctx.api.fail(f"{op} of every axis needs at least 1 dimension, got shape ()", ctx.context, code=NUMTY_SHAPE)
        elif not _has_unpack(dims) and isinstance(axes, list):
            for ax in axes:
                if _check_axis(ctx, f"{op} axis", ax, list(dims)) is None:
                    break
    return _ndarray_type(ctx, list(dims), dtype)


@_past_trial
def rfftn_function_hook(ctx: FunctionContext) -> Type:
    """np.fft.rfftn: fftn with the last transformed axis halved.

    An unreadable s or axes keeps the stubs' dtype with an unknown shape.
    """
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parsed = _fft_s_axes(ctx)
    if parsed is None:
        return _unshaped(ctx)
    s, axes = parsed
    if isinstance(s, str) or isinstance(axes, str):
        # A bare scalar matches no stub overload, so the native
        # call-overload error already fires; bail silently here.
        return ctx.default_return_type
    return _fftn_solve(ctx, "rfftn", pairs[0][0], axes, s, True)


@_past_trial
def irfftn_function_hook(ctx: FunctionContext) -> Type:
    """np.fft.irfftn: the inverse of rfftn, 2*(m-1) points on the last axis it transforms."""
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parsed = _fft_s_axes(ctx)
    if parsed is None:
        return _unshaped(ctx)
    s, axes = parsed
    if isinstance(s, str) or isinstance(axes, str):
        return _unshaped(ctx)
    return _fftn_solve(ctx, "irfftn", pairs[0][0], axes, s, True, inverse=True)


@_past_trial
def irfft2_function_hook(ctx: FunctionContext) -> Type:
    """np.fft.irfft2: irfftn over the last two axes (as rfft2)."""
    pairs = _all_positionals(ctx)
    if not pairs:
        return ctx.default_return_type
    parsed = _fft_s_axes(ctx)
    if parsed is None:
        return _unshaped(ctx)
    s, axes = parsed
    if isinstance(s, str) or isinstance(axes, str):
        return _unshaped(ctx)
    if _s_misses_2d(ctx, "irfft2", s, axes):
        return ctx.default_return_type
    return _fftn_solve(ctx, "irfft2", pairs[0][0], _axes_2d(s, axes), s, True, inverse=True)


def fftfreq_function_hook(ctx: FunctionContext, op: str = "fftfreq") -> Type:
    """np.fft.fftfreq(n, d): (n,); rfftfreq(n, d): (n//2+1,), in the stubs' dtype.

    n is read like eye's N. A plain `int` n, an n below 1 and an array d
    (the stubs give d's shape) keep the stubs' answer. numpy raises for
    n=0 (it divides by n*d) and for fftfreq of a negative n, so those are
    errors, reported past the trial (a report fails each of the stubs'
    overloads); rfftfreq of a negative n is empty in numpy.
    """
    pair = _formal_pair(ctx, "n")
    d_pair = _formal_pair(ctx, "d")
    default = get_proper_type(ctx.default_return_type)
    value = None if pair is None else _int_value(pair[0])
    if value is not None and (value == 0 or (value < 0 and op == "fftfreq")):
        with _past_overload_trial(ctx):
            ctx.api.fail(f"{op} n must be at least 1, got {value}", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    if pair is None or not isinstance(default, Instance) or len(default.args) != 2:
        return ctx.default_return_type
    if d_pair is not None and _ndarray_parts(d_pair[0]) is not None:
        return ctx.default_return_type
    n = _size_arg(ctx, pair)
    if n is None or _is_plain_int(n) or (isinstance(n, int) and n < 1):
        return ctx.default_return_type
    if op == "rfftfreq":
        n = n // 2 + 1 if isinstance(n, int) else _rfft_size(ctx, op, 0, n)
    return _ndarray_type(ctx, [n], default.args[1])
