"""numty for PyTorch: shapes of torch code, checked by mypy.

torch's own stubs type every tensor as `torch.Tensor`, with no shape and
no dtype. With the numty plugin on, a torch call returns `Tensor` below:
a `torch.Tensor` whose type also holds the shape and the dtype, as
`numpy.ndarray`'s does. It is a `torch.Tensor` to every signature that
asks for one.

The heads spell shapes in annotations, as `numty.F64` does for NumPy:

    from numty.torch import F32

    def logits(w: F32["classes features"], x: F32["batch features"]) -> F32["batch classes"]:
        return x @ w.T

The rules are torch's, not NumPy's: `torch.zeros(2, 3)` is float32, an
int tensor with a float tensor gives the float's type, a reduction over
every axis is a tensor of no axes, and `x.squeeze(1)` leaves an axis
whose size is not 1.

A dtype is named in a type as numpy names it: `Tensor[tuple[int, int],
np.dtype[np.float32]]` is a float32 tensor of two axes. numpy is only a
vocabulary here; no tensor is turned into an array.

Importing this module imports torch. `import numty` alone does not.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeVar, TypeVarTuple, Unpack

import numpy as np
import torch

# The ready-made dim names and reveal_guard are numty's own: `F32[batch, features]`.
from numty import (  # noqa: F401
    batch, channel, classes, depth, features, head, height, hid, hidden, inp, out, reveal_guard, seq, width,
)

_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[Any, ...], default=tuple[Any, ...], covariant=True)
# No bound: the dtypes of a float32 and an int64 array join to `object`. With a bound of `np.dtype`
# mypy would then join the two arrays to `object` too.
_DTypeT_co = TypeVar("_DTypeT_co", default=np.dtype[Any], covariant=True)
# Covariant: a list of two `Linear` layers of other sizes is a list of `Linear`, not of `object`.
_InT_co = TypeVar("_InT_co", bound=int, default=Any, covariant=True)
_OutT_co = TypeVar("_OutT_co", bound=int, default=Any, covariant=True)
_BiasT_co = TypeVar("_BiasT_co", bound=bool, default=Any, covariant=True)
_WeightT_co = TypeVar("_WeightT_co", bound=bool, default=Any, covariant=True)
_StartT_co = TypeVar("_StartT_co", bound=int, default=Any, covariant=True)
_EndT_co = TypeVar("_EndT_co", bound=int, default=Any, covariant=True)
_DimT_co = TypeVar("_DimT_co", bound=int, default=Any, covariant=True)
_GroupsT_co = TypeVar("_GroupsT_co", bound=int, default=Any, covariant=True)
_SpecT_co = TypeVar("_SpecT_co", default=Any, covariant=True)
_CeilT_co = TypeVar("_CeilT_co", bound=bool, default=Any, covariant=True)
_LayersTs = TypeVarTuple("_LayersTs")

if TYPE_CHECKING:

    class Tensor(torch.Tensor, Generic[_ShapeT_co, _DTypeT_co]):
        """A `torch.Tensor` whose type holds its shape and dtype.

        `Tensor[tuple[Literal[2], Literal[3]], np.dtype[np.float32]]` is
        a 2 by 3 float32 tensor. The plugin gives this type to the
        results of torch calls; write a head (`F32[2, 3]`) in
        annotations.
        """

        # Older torch releases leave these operators unannotated in their
        # own source. mypy then types the whole operation `Any`, `x @ y`
        # included, before the plugin is asked. Declared here as torch
        # 2.15 declares them, they are found on this class whatever the
        # release.
        def __rsub__(self, other: torch.Tensor | int | float | bool | complex) -> torch.Tensor: ...
        def __rtruediv__(self, other: torch.Tensor | int | float | bool | complex) -> torch.Tensor: ...
        def __rmod__(self, other: torch.Tensor | int | float | bool | complex) -> torch.Tensor: ...
        def __rpow__(self, other: torch.Tensor | int | float | bool | complex) -> torch.Tensor: ...
        def __floordiv__(self, other: torch.Tensor | int | float | bool) -> torch.Tensor: ...  # type: ignore[override]
        def __rfloordiv__(self, other: torch.Tensor | int | float | bool) -> torch.Tensor: ...  # type: ignore[override]
        def __rmatmul__(self, other: torch.Tensor) -> torch.Tensor: ...

    class Parameter(Tensor[_ShapeT_co, _DTypeT_co], torch.nn.Parameter):
        """A `torch.nn.Parameter` whose type holds its shape and dtype."""

    class Linear(torch.nn.Linear, Generic[_InT_co, _OutT_co, _DTypeT_co, _BiasT_co]):
        """A `torch.nn.Linear` whose type holds its feature sizes, dtype, and bias flag.

        `Linear[Literal[784], Literal[128], np.dtype[np.float32], Literal[True]]`
        is an `nn.Linear(784, 128)` layer. The plugin gives this type to
        `nn.Linear(...)` calls so `layer(x)`, `layer.weight`, and `layer.bias`
        check statically.
        """

    class Embedding(torch.nn.Embedding, Generic[_InT_co, _OutT_co, _DTypeT_co]):
        """A `torch.nn.Embedding` whose type holds `(num_embeddings, embedding_dim, dtype)`."""

    class LayerNorm(torch.nn.LayerNorm, Generic[_ShapeT_co, _DTypeT_co, _WeightT_co, _BiasT_co]):
        """A `torch.nn.LayerNorm` whose type holds `(normalized_shape, dtype, has a weight, has a bias)`."""

    class BatchNorm1d(torch.nn.BatchNorm1d, Generic[_InT_co, _DTypeT_co, _WeightT_co]):
        """A `torch.nn.BatchNorm1d` whose type holds `(num_features, dtype, affine)`."""

    class BatchNorm2d(torch.nn.BatchNorm2d, Generic[_InT_co, _DTypeT_co, _WeightT_co]):
        """A `torch.nn.BatchNorm2d` whose type holds `(num_features, dtype, affine)`."""

    class BatchNorm3d(torch.nn.BatchNorm3d, Generic[_InT_co, _DTypeT_co, _WeightT_co]):
        """A `torch.nn.BatchNorm3d` whose type holds `(num_features, dtype, affine)`."""

    class GroupNorm(torch.nn.GroupNorm, Generic[_GroupsT_co, _InT_co, _DTypeT_co, _WeightT_co]):
        """A `torch.nn.GroupNorm` whose type holds `(num_groups, num_channels, dtype, affine)`."""

    class Flatten(torch.nn.Flatten, Generic[_StartT_co, _EndT_co]):
        """A `torch.nn.Flatten` whose type holds `(start_dim, end_dim)`."""

    class Softmax(torch.nn.Softmax, Generic[_DimT_co]):
        """A `torch.nn.Softmax` whose type holds `dim`."""

    class LogSoftmax(torch.nn.LogSoftmax, Generic[_DimT_co]):
        """A `torch.nn.LogSoftmax` whose type holds `dim`."""

    class Conv1d(torch.nn.Conv1d, Generic[_InT_co, _OutT_co, _SpecT_co, _GroupsT_co, _DTypeT_co, _BiasT_co]):
        """A `torch.nn.Conv1d` whose type holds `(in_c, out_c, spatial_spec, groups, dtype, bias)`."""

    class Conv2d(torch.nn.Conv2d, Generic[_InT_co, _OutT_co, _SpecT_co, _GroupsT_co, _DTypeT_co, _BiasT_co]):
        """A `torch.nn.Conv2d` whose type holds `(in_c, out_c, spatial_spec, groups, dtype, bias)`."""

    class Conv3d(torch.nn.Conv3d, Generic[_InT_co, _OutT_co, _SpecT_co, _GroupsT_co, _DTypeT_co, _BiasT_co]):
        """A `torch.nn.Conv3d` whose type holds `(in_c, out_c, spatial_spec, groups, dtype, bias)`."""

    class MaxPool1d(torch.nn.MaxPool1d, Generic[_SpecT_co, _CeilT_co]):
        """A `torch.nn.MaxPool1d` whose type holds `(spatial_spec, ceil_mode)`."""

    class MaxPool2d(torch.nn.MaxPool2d, Generic[_SpecT_co, _CeilT_co]):
        """A `torch.nn.MaxPool2d` whose type holds `(spatial_spec, ceil_mode)`."""

    class AvgPool1d(torch.nn.AvgPool1d, Generic[_SpecT_co, _CeilT_co]):
        """A `torch.nn.AvgPool1d` whose type holds `(spatial_spec, ceil_mode)`."""

    class AvgPool2d(torch.nn.AvgPool2d, Generic[_SpecT_co, _CeilT_co]):
        """A `torch.nn.AvgPool2d` whose type holds `(spatial_spec, ceil_mode)`."""

    class AdaptiveAvgPool2d(torch.nn.AdaptiveAvgPool2d, Generic[_ShapeT_co]):
        """A `torch.nn.AdaptiveAvgPool2d` whose type holds `output_size`."""

    class Sequential(torch.nn.Sequential, Generic[Unpack[_LayersTs]]):
        """A `torch.nn.Sequential` whose type holds its ordered child layer types."""

else:

    class _TensorMeta(type):
        """Runtime `Tensor`: every torch tensor is one, whatever its shape."""

        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, torch.Tensor)

        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            raise TypeError(
                "numty.torch.Tensor is a type for annotations, not a constructor; "
                "build the tensor with torch (e.g. torch.zeros(...))"
            )

    class Tensor(metaclass=_TensorMeta):
        """A `torch.Tensor` whose type holds its shape and dtype (see the stub above)."""

        def __class_getitem__(cls, params: Any) -> Any:
            return cls

    class _ParameterMeta(type):
        """Runtime `Parameter`: every `torch.nn.Parameter` is one, whatever its shape."""

        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, torch.nn.Parameter)

        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            raise TypeError(
                "numty.torch.Parameter is a type for annotations, not a constructor; "
                "build the parameter with torch.nn.Parameter(...)"
            )

    class Parameter(metaclass=_ParameterMeta):
        """A `torch.nn.Parameter` whose type holds its shape and dtype (see the stub above)."""

        def __class_getitem__(cls, params: Any) -> Any:
            return cls

    def _layer_carrier(name: str, torch_cls: type[Any]) -> type[Any]:
        class _LayerMeta(type):
            def __instancecheck__(cls, obj: object) -> bool:
                return isinstance(obj, torch_cls)

            def __call__(cls, *args: Any, **kwargs: Any) -> Any:
                raise TypeError(
                    f"numty.torch.{name} is a type for annotations, not a constructor; "
                    f"build the layer with torch.nn.{name}(...)"
                )

        class _Carrier(metaclass=_LayerMeta):
            def __class_getitem__(cls, params: Any) -> Any:
                return cls

        _Carrier.__name__ = name
        _Carrier.__qualname__ = name
        return _Carrier

    Linear = _layer_carrier("Linear", torch.nn.Linear)
    Embedding = _layer_carrier("Embedding", torch.nn.Embedding)
    LayerNorm = _layer_carrier("LayerNorm", torch.nn.LayerNorm)
    BatchNorm1d = _layer_carrier("BatchNorm1d", torch.nn.BatchNorm1d)
    BatchNorm2d = _layer_carrier("BatchNorm2d", torch.nn.BatchNorm2d)
    BatchNorm3d = _layer_carrier("BatchNorm3d", torch.nn.BatchNorm3d)
    GroupNorm = _layer_carrier("GroupNorm", torch.nn.GroupNorm)
    Flatten = _layer_carrier("Flatten", torch.nn.Flatten)
    Softmax = _layer_carrier("Softmax", torch.nn.Softmax)
    LogSoftmax = _layer_carrier("LogSoftmax", torch.nn.LogSoftmax)
    Conv1d = _layer_carrier("Conv1d", torch.nn.Conv1d)
    Conv2d = _layer_carrier("Conv2d", torch.nn.Conv2d)
    Conv3d = _layer_carrier("Conv3d", torch.nn.Conv3d)
    MaxPool1d = _layer_carrier("MaxPool1d", torch.nn.MaxPool1d)
    MaxPool2d = _layer_carrier("MaxPool2d", torch.nn.MaxPool2d)
    AvgPool1d = _layer_carrier("AvgPool1d", torch.nn.AvgPool1d)
    AvgPool2d = _layer_carrier("AvgPool2d", torch.nn.AvgPool2d)
    AdaptiveAvgPool2d = _layer_carrier("AdaptiveAvgPool2d", torch.nn.AdaptiveAvgPool2d)
    Sequential = _layer_carrier("Sequential", torch.nn.Sequential)


TsFam = TypeVarTuple("TsFam")


class _HeadMeta(type):
    """Metaclass that makes the torch heads honest at runtime.

    Statically the plugin rewrites `F32[...]` in annotations to `Tensor`,
    so `isinstance(x, F32)` narrows `x` to a tensor. At runtime a head
    matches the tensors of its dtype. Rank and dims are not checked.
    Heads are annotations, never values, so calling one raises.
    """

    _numty_dtype: torch.dtype | None = None
    _numty_any_dtype: bool = False
    _numty_family: str | None = None

    def __instancecheck__(cls, obj: object) -> bool:
        if not isinstance(obj, torch.Tensor):
            return False
        dtype = cls._numty_dtype
        if dtype is not None:
            return bool(obj.dtype == dtype)
        family = cls._numty_family
        if family == "floating":
            return bool(obj.dtype.is_floating_point)
        if family == "integer":
            return not (obj.dtype.is_floating_point or obj.dtype.is_complex or obj.dtype == torch.bool)
        return cls._numty_any_dtype

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            f"{cls.__name__} is a shape annotation, not a constructor; "
            "build the tensor with torch (e.g. torch.zeros(..., dtype=...))"
        )


class _StringDims(metaclass=_HeadMeta):
    """Runtime side of the heads: a string spec (`"batch features"`) is kept out of `typing`."""

    def __class_getitem__(cls, params: Any) -> Any:
        try:
            return super().__class_getitem__(params)  # ty: ignore[unresolved-attribute]  # pyright: ignore[reportAttributeAccessIssue]
        except (SyntaxError, TypeError):
            return cls


class F32(_StringDims, Generic[Unpack[TsFam]]):
    """float32 tensor with flat dims, e.g. F32[batch, features]. torch's default float."""

    _numty_dtype = torch.float32


class F16(_StringDims, Generic[Unpack[TsFam]]):
    """float16 tensor with flat dims."""

    _numty_dtype = torch.float16


class F64(_StringDims, Generic[Unpack[TsFam]]):
    """float64 tensor with flat dims."""

    _numty_dtype = torch.float64


class I64(_StringDims, Generic[Unpack[TsFam]]):
    """int64 tensor with flat dims, e.g. I64[batch]. torch's default int, and the type of an index."""

    _numty_dtype = torch.int64


class I32(_StringDims, Generic[Unpack[TsFam]]):
    """int32 tensor with flat dims."""

    _numty_dtype = torch.int32


class I16(_StringDims, Generic[Unpack[TsFam]]):
    """int16 tensor with flat dims."""

    _numty_dtype = torch.int16


class I8(_StringDims, Generic[Unpack[TsFam]]):
    """int8 tensor with flat dims."""

    _numty_dtype = torch.int8


class U8(_StringDims, Generic[Unpack[TsFam]]):
    """uint8 tensor with flat dims, e.g. U8[3, height, width] for an image."""

    _numty_dtype = torch.uint8


class Bool(_StringDims, Generic[Unpack[TsFam]]):
    """boolean tensor with flat dims, e.g. Bool[batch, seq] for a mask."""

    _numty_dtype = torch.bool


class C64(_StringDims, Generic[Unpack[TsFam]]):
    """complex64 tensor with flat dims. torch's default complex."""

    _numty_dtype = torch.complex64


class C128(_StringDims, Generic[Unpack[TsFam]]):
    """complex128 tensor with flat dims."""

    _numty_dtype = torch.complex128


DT = TypeVar("DT", bound=np.generic)


class Arr(_StringDims, Generic[DT, Unpack[TsFam]]):
    """Tensor with the dtype as a parameter and flat dims, e.g. Arr[T, batch, features]."""

    _numty_any_dtype = True


class Floating(_StringDims, Generic[Unpack[TsFam]]):
    """Tensor of any float dtype with flat dims."""

    _numty_family = "floating"


class Integer(_StringDims, Generic[Unpack[TsFam]]):
    """Tensor of any integer dtype, signed or unsigned, with flat dims."""

    _numty_family = "integer"


__all__ = [
    "AdaptiveAvgPool2d", "Arr", "AvgPool1d", "AvgPool2d", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "Bool", "C64",
    "C128", "Conv1d", "Conv2d", "Conv3d", "Embedding", "F16", "F32", "F64", "Flatten", "Floating", "GroupNorm", "I8",
    "I16", "I32", "I64", "Integer", "LayerNorm", "Linear", "LogSoftmax", "MaxPool1d", "MaxPool2d", "Parameter",
    "Sequential", "Softmax", "Tensor", "U8",
    "batch", "channel", "classes", "depth", "features", "head", "height", "hid", "hidden", "inp", "out", "seq",
    "width",
]
