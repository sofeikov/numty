"""numty for the Array API standard: shapes of code written against `xp`, checked by mypy.

SciPy, scikit-learn and others write a function once and run it on
NumPy, JAX, PyTorch or CuPy arrays, through a namespace argument, `xp`.
Such a function may use only what every one of them has, which is what
the standard (https://data-apis.org/array-api/) specifies. With the
numty plugin on, a function annotated with the types below is checked by
the standard's rules, at its version 2025.12:

    from numty.array_api import F64, Namespace, batch, features

    def norms(xp: Namespace, x: F64[batch, features]) -> F64[batch]:
        return xp.sqrt(xp.sum(x * x, axis=1))

The rules are stricter than NumPy's. `x[0]` of a matrix, `int64 +
float32`, `mean` of integers and `squeeze` with no axis run on NumPy and
are reported here, because the standard leaves them out. A function the
standard does not have (`xp.dot`) is no attribute of `Namespace`.

At a call the arrays and the namespace are a real library's:
`norms(np, np.zeros((3, 4)))` checks the sizes and returns a
`numpy.ndarray`.

The dtype is named as NumPy names it (`np.dtype[np.float64]`); numpy is
only a vocabulary here. Importing this module imports numpy and no other
array library, array-api-strict included.
"""
from __future__ import annotations

from collections.abc import Iterator
from types import ModuleType
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, TypeVarTuple, Unpack, runtime_checkable

import numpy as np

# The ready-made dim names and reveal_guard are numty's own: `F64[batch, features]`.
from numty import (  # noqa: F401
    batch, channel, classes, depth, features, head, height, hid, hidden, inp, out, reveal_guard, seq, width,
)

if TYPE_CHECKING:
    from ._array_api import ArrayAPI, ArrayMembers

    _ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[Any, ...], default=tuple[Any, ...], covariant=True)
    # No bound: the dtypes of a float32 and an int64 array join to `object`. With a bound of `np.dtype`
    # mypy would then join the two arrays to `object` too.
    _DTypeT_co = TypeVar("_DTypeT_co", default=np.dtype[Any], covariant=True)

    # The element types of torch and MLX, by what `np.dtype` does not have.
    class _TorchDtype(Protocol):
        is_floating_point: bool
        is_complex: bool

    class _MlxDtype(Protocol):
        @property
        def size(self) -> int: ...

    # A protocol: a `numpy.ndarray` is one, with the sizes its own type
    # holds. Most operators come from a class that is no protocol, so no
    # library's array has to match their signatures.
    @runtime_checkable
    class Array(  # type: ignore[misc]
        ArrayMembers[_ShapeT_co, _DTypeT_co],  # ty: ignore[invalid-protocol]
        Protocol[_ShapeT_co, _DTypeT_co],
    ):
        """An array of any library that follows the standard, whose type holds its shape and dtype.

        `Array[tuple[Literal[2], Literal[3]], np.dtype[np.float64]]` is a
        2 by 3 float64 array. The plugin gives this type to the results
        of `xp` calls; write a head (`F64[2, 3]`) in annotations.
        """

        @property
        def shape(self) -> _ShapeT_co: ...
        # The plugin leaves the other two out of `x.dtype`: they are here
        # so that a tensor fits, and its element type is then not compared.
        @property
        def dtype(self) -> _DTypeT_co | _TorchDtype | _MlxDtype: ...

        # What `float(x)`, `abs(x)` and `list(x)` ask for. A protocol type
        # fits another protocol by the members it declares itself, so these
        # are here and not with the operators. Each library types their
        # results its own way, hence `Any`; the plugin answers for `abs`.
        def __abs__(self) -> Any: ...
        def __float__(self) -> float: ...
        def __int__(self) -> int: ...
        def __complex__(self) -> complex: ...
        def __index__(self) -> int: ...
        def __iter__(self) -> Iterator[Any]: ...
        # And `sum(xs)`, `max(s, t)`, `pow(x, 2)` and `math.prod(xs)`.
        def __add__(self, other: Any, /) -> Any: ...
        def __radd__(self, other: Any, /) -> Any: ...
        def __mul__(self, other: Any, /) -> Any: ...
        def __rmul__(self, other: Any, /) -> Any: ...
        def __pow__(self, other: Any, /) -> Any: ...
        def __lt__(self, other: Any, /) -> Any: ...
        def __gt__(self, other: Any, /) -> Any: ...

    # The one member every module has, so that `numpy`, `torch` and
    # `array_api_compat.torch` all fit, and a number does not.
    @runtime_checkable
    class Namespace(ArrayAPI, Protocol):  # type: ignore[misc]  # ty: ignore[invalid-protocol]
        """The `xp` of a function: a module that follows the standard.

        It has the names of the standard and no other. `xp.linalg` and
        `xp.fft` are the standard's extensions, which a library may leave
        out.
        """

        __name__: str

else:

    def _is_array(obj: object) -> bool:
        """Whether an object is an array: it has a shape and a dtype, as torch's tensors do too."""
        return not isinstance(obj, type) and hasattr(obj, "shape") and hasattr(obj, "dtype")

    class _ArrayMeta(type):
        """Runtime `Array`: every array of any library is one, whatever its shape."""

        def __instancecheck__(cls, obj: object) -> bool:
            return _is_array(obj)

        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            raise TypeError(
                "numty.array_api.Array is a type for annotations, not a constructor; "
                "build the array with the namespace (e.g. xp.zeros(...))"
            )

    class Array(metaclass=_ArrayMeta):
        """An array of any library that follows the standard (see the stub above)."""

        def __class_getitem__(cls, params: Any) -> Any:
            return cls

    class _NamespaceMeta(type):
        """Runtime `Namespace`: a module, or an object with the standard's version, is one."""

        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, ModuleType) or hasattr(obj, "__array_api_version__")

        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            raise TypeError(
                "numty.array_api.Namespace is a type for annotations, not a constructor; "
                "take the namespace from an array (x.__array_namespace__()) or import it"
            )

    class Namespace(metaclass=_NamespaceMeta):
        """The `xp` of a function (see the stub above)."""


def _dtype_name(obj: Any) -> str:
    """An array's element type by NumPy's name: `float32` for `torch.float32` and `array_api_strict.float32`."""
    return str(obj.dtype).rpartition(".")[2].rstrip("_")


TsFam = TypeVarTuple("TsFam")


class _HeadMeta(type):
    """Metaclass that makes the heads answer `isinstance` at runtime.

    Statically the plugin rewrites `F64[...]` in annotations to `Array`,
    so `isinstance(x, F64)` narrows `x` to an array. At runtime a head
    matches the arrays of its dtype, of any library. Rank and dims are
    not checked. Heads are annotations, never values, so calling one
    raises.
    """

    _numty_dtypes: tuple[str, ...] = ()
    _numty_any_dtype: bool = False

    def __instancecheck__(cls, obj: object) -> bool:
        if isinstance(obj, type) or not (hasattr(obj, "shape") and hasattr(obj, "dtype")):
            return False
        return cls._numty_any_dtype or _dtype_name(obj) in cls._numty_dtypes

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            f"{cls.__name__} is a shape annotation, not a constructor; "
            "build the array with the namespace (e.g. xp.zeros(..., dtype=...))"
        )


class _StringDims(metaclass=_HeadMeta):
    """Runtime side of the heads: a string spec (`"batch features"`) is kept out of `typing`."""

    def __class_getitem__(cls, params: Any) -> Any:
        try:
            return super().__class_getitem__(params)  # ty: ignore[unresolved-attribute]  # pyright: ignore[reportAttributeAccessIssue]
        except (SyntaxError, TypeError):
            return cls


class F64(_StringDims, Generic[Unpack[TsFam]]):
    """float64 array with flat dims, e.g. F64[batch, features]."""

    _numty_dtypes = ("float64",)


class F32(_StringDims, Generic[Unpack[TsFam]]):
    """float32 array with flat dims."""

    _numty_dtypes = ("float32",)


class I64(_StringDims, Generic[Unpack[TsFam]]):
    """int64 array with flat dims, e.g. I64[batch]."""

    _numty_dtypes = ("int64",)


class I32(_StringDims, Generic[Unpack[TsFam]]):
    """int32 array with flat dims."""

    _numty_dtypes = ("int32",)


class I16(_StringDims, Generic[Unpack[TsFam]]):
    """int16 array with flat dims."""

    _numty_dtypes = ("int16",)


class I8(_StringDims, Generic[Unpack[TsFam]]):
    """int8 array with flat dims."""

    _numty_dtypes = ("int8",)


class U8(_StringDims, Generic[Unpack[TsFam]]):
    """uint8 array with flat dims, e.g. U8[height, width, 3] for an image."""

    _numty_dtypes = ("uint8",)


class U16(_StringDims, Generic[Unpack[TsFam]]):
    """uint16 array with flat dims."""

    _numty_dtypes = ("uint16",)


class U32(_StringDims, Generic[Unpack[TsFam]]):
    """uint32 array with flat dims."""

    _numty_dtypes = ("uint32",)


class U64(_StringDims, Generic[Unpack[TsFam]]):
    """uint64 array with flat dims."""

    _numty_dtypes = ("uint64",)


class Bool(_StringDims, Generic[Unpack[TsFam]]):
    """boolean array with flat dims, e.g. Bool[batch, seq] for a mask."""

    _numty_dtypes = ("bool",)


class C64(_StringDims, Generic[Unpack[TsFam]]):
    """complex64 array with flat dims."""

    _numty_dtypes = ("complex64",)


class C128(_StringDims, Generic[Unpack[TsFam]]):
    """complex128 array with flat dims."""

    _numty_dtypes = ("complex128",)


DT = TypeVar("DT", bound=np.generic)


class Arr(_StringDims, Generic[DT, Unpack[TsFam]]):
    """Array with the dtype as a parameter and flat dims, e.g. Arr[T, batch, features]."""

    _numty_any_dtype = True


class Floating(_StringDims, Generic[Unpack[TsFam]]):
    """Array of float32 or float64, the standard's two float types, with flat dims."""

    _numty_dtypes = ("float32", "float64")


class Integer(_StringDims, Generic[Unpack[TsFam]]):
    """Array of any integer dtype, signed or unsigned, with flat dims."""

    _numty_dtypes = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")


__all__ = [
    "Arr", "Array", "Bool", "C128", "C64", "F32", "F64", "Floating", "I16", "I32", "I64", "I8", "Integer",
    "Namespace", "U16", "U32", "U64", "U8",
    "batch", "channel", "classes", "depth", "features", "head", "height", "hid", "hidden", "inp", "out", "seq", "width",
]
