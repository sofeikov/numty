"""numty for MLX: shapes of `mlx.core` code, checked by mypy.

MLX's own stubs type every array as `mlx.core.array`, with no shape and
no dtype. With the numty plugin on, an `mlx.core` call returns `Array`
below: an `mlx.core.array` whose type also holds the shape and the
dtype, as `numpy.ndarray`'s does. It is an `mlx.core.array` to every
signature that asks for one.

The heads spell shapes in annotations, as `numty.F64` does for NumPy:

    import mlx.core as mx
    from numty.mlx import F32

    def loss(w: F32["features classes"], x: F32["batch features"]) -> F32["batch classes"]:
        return x @ w

The rules are MLX's on its CPU device, not NumPy's: `mx.zeros((2, 3))`
is float32, a Python int is int32, an int32 array with a float32 one
gives float32, `matmul` takes floats only, and a boolean index is
refused. The dtype is named as NumPy names it (`np.dtype[np.float32]`);
numpy is only a vocabulary here.

Importing this module imports MLX. `import numty` alone does not.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeVar, TypeVarTuple, Unpack

import mlx.core as mx
import mlx.nn
import numpy as np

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
_SpecT_co = TypeVar("_SpecT_co", default=Any, covariant=True)
_BiasT_co = TypeVar("_BiasT_co", bound=bool, default=Any, covariant=True)
_AffineT_co = TypeVar("_AffineT_co", bound=bool, default=Any, covariant=True)
_TrackT_co = TypeVar("_TrackT_co", bound=bool, default=Any, covariant=True)
_LayersTs = TypeVarTuple("_LayersTs")

if TYPE_CHECKING:

    class Array(mx.array, Generic[_ShapeT_co, _DTypeT_co]):
        """An `mlx.core.array` whose type holds its shape and dtype.

        `Array[tuple[Literal[2], Literal[3]], np.dtype[np.float32]]` is a
        2 by 3 float32 array. The plugin gives this type to the results
        of `mlx.core` calls; write a head (`F32[2, 3]`) in annotations.
        """

    class Linear(mlx.nn.Linear, Generic[_InT_co, _OutT_co, _BiasT_co]):
        """An `mlx.nn.Linear` whose type holds its input/output sizes and bias flag.

        `Linear[Literal[784], Literal[128], Literal[True]]` is an `nn.Linear(784, 128)`
        layer. The plugin gives this type to `nn.Linear(...)` calls, so
        `layer(x)`, `layer.weight`, and `layer.bias` check statically.
        """

    class Embedding(mlx.nn.Embedding, Generic[_InT_co, _OutT_co]):
        """An `mlx.nn.Embedding` whose type holds `(num_embeddings, dims)`."""

    class LayerNorm(mlx.nn.LayerNorm, Generic[_OutT_co, _AffineT_co, _BiasT_co]):
        """An `mlx.nn.LayerNorm` whose type holds `(dims, affine, bias)`."""

    class RMSNorm(mlx.nn.RMSNorm, Generic[_OutT_co]):
        """An `mlx.nn.RMSNorm` whose type holds `dims`, the size of the last axis it normalizes."""

    class GroupNorm(mlx.nn.GroupNorm, Generic[_InT_co, _OutT_co, _AffineT_co]):
        """An `mlx.nn.GroupNorm` whose type holds `(num_groups, dims, affine)`; `dims` is the last axis."""

    class BatchNorm(mlx.nn.BatchNorm, Generic[_OutT_co, _AffineT_co, _TrackT_co]):
        """An `mlx.nn.BatchNorm` whose type holds `(num_features, affine, track_running_stats)`."""

    class Conv1d(mlx.nn.Conv1d, Generic[_InT_co, _OutT_co, _SpecT_co, _BiasT_co]):
        """An `mlx.nn.Conv1d` whose type holds its channels, spatial spec, and bias flag."""

    class Conv2d(mlx.nn.Conv2d, Generic[_InT_co, _OutT_co, _SpecT_co, _BiasT_co]):
        """An `mlx.nn.Conv2d` whose type holds its channels, spatial spec, and bias flag."""

    class Conv3d(mlx.nn.Conv3d, Generic[_InT_co, _OutT_co, _SpecT_co, _BiasT_co]):
        """An `mlx.nn.Conv3d` whose type holds its channels, spatial spec, and bias flag."""

    class MaxPool3d(mlx.nn.MaxPool3d, Generic[_SpecT_co]):
        """An `mlx.nn.MaxPool3d` whose type holds its kernel, stride and padding per axis."""

    class AvgPool3d(mlx.nn.AvgPool3d, Generic[_SpecT_co]):
        """An `mlx.nn.AvgPool3d` whose type holds its kernel, stride and padding per axis."""

    class RNN(mlx.nn.RNN, Generic[_InT_co, _OutT_co, _BiasT_co]):
        """An `mlx.nn.RNN` whose type holds `(input_size, hidden_size, bias)`."""

    class GRU(mlx.nn.GRU, Generic[_InT_co, _OutT_co, _BiasT_co]):
        """An `mlx.nn.GRU` whose type holds `(input_size, hidden_size, bias)`."""

    class LSTM(mlx.nn.LSTM, Generic[_InT_co, _OutT_co, _BiasT_co]):
        """An `mlx.nn.LSTM` whose type holds `(input_size, hidden_size, bias)`."""

    class MultiHeadAttention(mlx.nn.MultiHeadAttention, Generic[_OutT_co]):
        """An `mlx.nn.MultiHeadAttention` whose type holds `dims`, the last axis of its inputs and its answer."""

    class Sequential(mlx.nn.Sequential, Generic[Unpack[_LayersTs]]):
        """An `mlx.nn.Sequential` whose type holds its layers' types, in order."""

    class MaxPool1d(mlx.nn.MaxPool1d, Generic[_SpecT_co]):
        """An `mlx.nn.MaxPool1d` whose type holds its kernel, stride and padding per axis."""

    class MaxPool2d(mlx.nn.MaxPool2d, Generic[_SpecT_co]):
        """An `mlx.nn.MaxPool2d` whose type holds its kernel, stride and padding per axis."""

    class AvgPool1d(mlx.nn.AvgPool1d, Generic[_SpecT_co]):
        """An `mlx.nn.AvgPool1d` whose type holds its kernel, stride and padding per axis."""

    class AvgPool2d(mlx.nn.AvgPool2d, Generic[_SpecT_co]):
        """An `mlx.nn.AvgPool2d` whose type holds its kernel, stride and padding per axis."""

else:

    class _ArrayMeta(type):
        """Runtime `Array`: every MLX array is one, whatever its shape."""

        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, mx.array)

        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            raise TypeError(
                "numty.mlx.Array is a type for annotations, not a constructor; "
                "build the array with MLX (e.g. mx.zeros(...))"
            )

    class Array(metaclass=_ArrayMeta):
        """An `mlx.core.array` whose type holds its shape and dtype (see the stub above)."""

        def __class_getitem__(cls, params: Any) -> Any:
            return cls

    def _layer_carrier(name: str, layer: type[Any]) -> type[Any]:
        """Runtime `numty.mlx.<name>`: every `mlx.nn.<name>` is one, whatever its sizes."""

        class _LayerMeta(type):
            def __instancecheck__(cls, obj: object) -> bool:
                return isinstance(obj, layer)

            def __call__(cls, *args: Any, **kwargs: Any) -> Any:
                raise TypeError(
                    f"numty.mlx.{name} is a type for annotations, not a constructor; "
                    f"build the layer with mlx.nn.{name}(...)"
                )

        class _Carrier(metaclass=_LayerMeta):
            def __class_getitem__(cls, params: Any) -> Any:
                return cls

        _Carrier.__name__ = _Carrier.__qualname__ = name
        return _Carrier

    Linear = _layer_carrier("Linear", mlx.nn.Linear)
    Embedding = _layer_carrier("Embedding", mlx.nn.Embedding)
    LayerNorm = _layer_carrier("LayerNorm", mlx.nn.LayerNorm)
    RMSNorm = _layer_carrier("RMSNorm", mlx.nn.RMSNorm)
    GroupNorm = _layer_carrier("GroupNorm", mlx.nn.GroupNorm)
    BatchNorm = _layer_carrier("BatchNorm", mlx.nn.BatchNorm)
    Conv1d = _layer_carrier("Conv1d", mlx.nn.Conv1d)
    Conv2d = _layer_carrier("Conv2d", mlx.nn.Conv2d)
    Conv3d = _layer_carrier("Conv3d", mlx.nn.Conv3d)
    MaxPool3d = _layer_carrier("MaxPool3d", mlx.nn.MaxPool3d)
    AvgPool3d = _layer_carrier("AvgPool3d", mlx.nn.AvgPool3d)
    Sequential = _layer_carrier("Sequential", mlx.nn.Sequential)
    RNN = _layer_carrier("RNN", mlx.nn.RNN)
    GRU = _layer_carrier("GRU", mlx.nn.GRU)
    LSTM = _layer_carrier("LSTM", mlx.nn.LSTM)
    MultiHeadAttention = _layer_carrier("MultiHeadAttention", mlx.nn.MultiHeadAttention)
    MaxPool1d = _layer_carrier("MaxPool1d", mlx.nn.MaxPool1d)
    MaxPool2d = _layer_carrier("MaxPool2d", mlx.nn.MaxPool2d)
    AvgPool1d = _layer_carrier("AvgPool1d", mlx.nn.AvgPool1d)
    AvgPool2d = _layer_carrier("AvgPool2d", mlx.nn.AvgPool2d)


TsFam = TypeVarTuple("TsFam")


class _HeadMeta(type):
    """Metaclass that makes the MLX heads answer `isinstance` at runtime.

    Statically the plugin rewrites `F32[...]` in annotations to `Array`,
    so `isinstance(x, F32)` narrows `x` to an array. At runtime a head
    matches the arrays of its dtype. Rank and dims are not checked.
    Heads are annotations, never values, so calling one raises.
    """

    _numty_dtype: Any = None
    _numty_any_dtype: bool = False
    _numty_family: Any = None

    def __instancecheck__(cls, obj: object) -> bool:
        if not isinstance(obj, mx.array):
            return False
        if cls._numty_dtype is not None:
            return bool(obj.dtype == cls._numty_dtype)
        if cls._numty_family is not None:
            return bool(mx.issubdtype(obj.dtype, cls._numty_family))
        return cls._numty_any_dtype

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            f"{cls.__name__} is a shape annotation, not a constructor; "
            "build the array with MLX (e.g. mx.zeros(..., dtype=...))"
        )


class _StringDims(metaclass=_HeadMeta):
    """Runtime side of the heads: a string spec (`"batch features"`) is kept out of `typing`."""

    def __class_getitem__(cls, params: Any) -> Any:
        try:
            return super().__class_getitem__(params)  # ty: ignore[unresolved-attribute]  # pyright: ignore[reportAttributeAccessIssue]
        except (SyntaxError, TypeError):
            return cls


class F32(_StringDims, Generic[Unpack[TsFam]]):
    """float32 array with flat dims, e.g. F32[batch, features]. MLX's default float."""

    _numty_dtype = mx.float32


class F16(_StringDims, Generic[Unpack[TsFam]]):
    """float16 array with flat dims."""

    _numty_dtype = mx.float16


class F64(_StringDims, Generic[Unpack[TsFam]]):
    """float64 array with flat dims. MLX makes float64 on its CPU device only."""

    _numty_dtype = mx.float64


class I64(_StringDims, Generic[Unpack[TsFam]]):
    """int64 array with flat dims."""

    _numty_dtype = mx.int64


class I32(_StringDims, Generic[Unpack[TsFam]]):
    """int32 array with flat dims, e.g. I32[batch]. MLX's default int."""

    _numty_dtype = mx.int32


class I16(_StringDims, Generic[Unpack[TsFam]]):
    """int16 array with flat dims."""

    _numty_dtype = mx.int16


class I8(_StringDims, Generic[Unpack[TsFam]]):
    """int8 array with flat dims."""

    _numty_dtype = mx.int8


class U8(_StringDims, Generic[Unpack[TsFam]]):
    """uint8 array with flat dims, e.g. U8[height, width, 3] for an image."""

    _numty_dtype = mx.uint8


class U16(_StringDims, Generic[Unpack[TsFam]]):
    """uint16 array with flat dims."""

    _numty_dtype = mx.uint16


class U32(_StringDims, Generic[Unpack[TsFam]]):
    """uint32 array with flat dims, e.g. U32[batch] for `argmax` or U32[2] for `mx.random.key`."""

    _numty_dtype = mx.uint32


class U64(_StringDims, Generic[Unpack[TsFam]]):
    """uint64 array with flat dims."""

    _numty_dtype = mx.uint64


class Bool(_StringDims, Generic[Unpack[TsFam]]):
    """boolean array with flat dims, e.g. Bool[batch, seq] for a mask."""

    _numty_dtype = mx.bool_


class C64(_StringDims, Generic[Unpack[TsFam]]):
    """complex64 array with flat dims. MLX's only complex type."""

    _numty_dtype = mx.complex64


DT = TypeVar("DT", bound=np.generic)


class Arr(_StringDims, Generic[DT, Unpack[TsFam]]):
    """Array with the dtype as a parameter and flat dims, e.g. Arr[T, batch, features]."""

    _numty_any_dtype = True


class Floating(_StringDims, Generic[Unpack[TsFam]]):
    """Array of any float dtype with flat dims."""

    _numty_family = mx.floating


class Integer(_StringDims, Generic[Unpack[TsFam]]):
    """Array of any integer dtype, signed or unsigned, with flat dims."""

    _numty_family = mx.integer


__all__ = [
    "Arr", "Array", "AvgPool1d", "AvgPool2d", "AvgPool3d", "BatchNorm", "Bool", "C64", "Conv1d", "Conv2d", "Conv3d",
    "Embedding", "F16", "F32", "F64", "Floating", "GRU", "GroupNorm", "I16", "I32", "I64", "I8", "Integer", "LSTM",
    "LayerNorm", "Linear", "MaxPool1d", "MaxPool2d", "MaxPool3d", "MultiHeadAttention", "RMSNorm", "RNN", "Sequential",
    "U16", "U32", "U64", "U8",
    "batch", "channel", "classes", "depth", "features", "head", "height", "hid", "hidden", "inp", "out", "seq", "width",
]
