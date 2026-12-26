"""numty for JAX: shapes of `jax.numpy` code, checked by mypy.

JAX's own stubs type every array as `jax.Array`, with no shape and no
dtype. With the numty plugin on, a `jax.numpy` call returns `Array`
below: a `jax.Array` whose type also holds the shape and the dtype, as
`numpy.ndarray`'s does. It is a `jax.Array` to every signature that
asks for one.

The heads spell shapes in annotations, as `numty.F64` does for NumPy:

    from numty.jax import F32

    def loss(w: F32["features classes"], x: F32["batch features"]) -> F32["batch classes"]:
        return x @ w

The rules are JAX's, not NumPy's: `jnp.zeros((2, 3))` is float32, an int
array with a float array gives the float's type, and a 64-bit type is
made as the 32-bit one unless `JAX_ENABLE_X64` is set for the mypy run.

Importing this module imports JAX. `import numty` alone does not.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeVar, TypeVarTuple, Unpack

import jax
import numpy as np

# The ready-made dim names and reveal_guard are numty's own: `F32[batch, features]`.
from numty import (  # noqa: F401
    batch, channel, classes, depth, features, head, height, hid, hidden, inp, out, reveal_guard, seq, width,
)

_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[Any, ...], default=tuple[Any, ...], covariant=True)
# No bound: the dtypes of a float32 and an int64 array join to `object`. With a bound of `np.dtype`
# mypy would then join the two arrays to `object` too.
_DTypeT_co = TypeVar("_DTypeT_co", default=np.dtype[Any], covariant=True)

if TYPE_CHECKING:
    from jax._src.basearray import _IndexUpdateHelper, _IndexUpdateRef

    class Array(jax.Array, Generic[_ShapeT_co, _DTypeT_co]):
        """A `jax.Array` whose type holds its shape and dtype.

        `Array[tuple[Literal[2], Literal[3]], np.dtype[np.float32]]` is a
        2 by 3 float32 array. The plugin gives this type to the results
        of `jax.numpy` calls; write a head (`F32[2, 3]`) in annotations.
        """

        @property
        def at(self) -> _At[_ShapeT_co, _DTypeT_co]: ...

    class _At(_IndexUpdateHelper, Generic[_ShapeT_co, _DTypeT_co]):
        """`x.at`: an update through it has `x`'s shape and dtype."""

        def __getitem__(self, index: Any) -> _AtRef[_ShapeT_co, _DTypeT_co]: ...

    class _AtRef(_IndexUpdateRef, Generic[_ShapeT_co, _DTypeT_co]):
        """`x.at[index]`: `set`, `add` and the rest return an array like `x`.

        `divide` is a true division: the plugin gives a float dtype for an integer or bool `x`.
        """

        def set(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def add(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def subtract(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def mul(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def multiply(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def divide(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def power(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def min(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def max(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...
        def apply(self, *args: Any, **kwargs: Any) -> Array[_ShapeT_co, _DTypeT_co]: ...

else:

    class _ArrayMeta(type):
        """Runtime `Array`: every JAX array is one, whatever its shape."""

        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, jax.Array)

        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            raise TypeError(
                "numty.jax.Array is a type for annotations, not a constructor; "
                "build the array with jax.numpy (e.g. jnp.zeros(...))"
            )

    class Array(metaclass=_ArrayMeta):
        """A `jax.Array` whose type holds its shape and dtype (see the stub above)."""

        def __class_getitem__(cls, params: Any) -> Any:
            return cls


TsFam = TypeVarTuple("TsFam")


class _HeadMeta(type):
    """Metaclass that makes the JAX heads honest at runtime.

    Statically the plugin rewrites `F32[...]` in annotations to `Array`,
    so `isinstance(x, F32)` narrows `x` to an array. At runtime a head
    matches the JAX arrays of its dtype. Rank and dims are not checked.
    Heads are annotations, never values, so calling one raises.
    """

    _numty_dtype: np.dtype[Any] | None = None
    _numty_any_dtype: bool = False
    _numty_family: type[np.generic] | None = None

    def __instancecheck__(cls, obj: object) -> bool:
        if not isinstance(obj, jax.Array):
            return False
        dtype = cls._numty_dtype
        if dtype is not None:
            return bool(obj.dtype == dtype)
        family = cls._numty_family
        if family is not None:
            return bool(np.issubdtype(obj.dtype, family))
        return cls._numty_any_dtype

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            f"{cls.__name__} is a shape annotation, not a constructor; "
            "build the array with jax.numpy (e.g. jnp.zeros(..., dtype=...))"
        )


class _StringDims(metaclass=_HeadMeta):
    """Runtime side of the heads: a string spec (`"batch features"`) is kept out of `typing`."""

    def __class_getitem__(cls, params: Any) -> Any:
        try:
            return super().__class_getitem__(params)  # ty: ignore[unresolved-attribute]  # pyright: ignore[reportAttributeAccessIssue]
        except (SyntaxError, TypeError):
            return cls


class F32(_StringDims, Generic[Unpack[TsFam]]):
    """float32 JAX array with flat dims, e.g. F32[batch, features]. JAX's default float."""

    _numty_dtype = np.dtype(np.float32)


class F16(_StringDims, Generic[Unpack[TsFam]]):
    """float16 JAX array with flat dims."""

    _numty_dtype = np.dtype(np.float16)


class F64(_StringDims, Generic[Unpack[TsFam]]):
    """float64 JAX array with flat dims. JAX makes one only with `jax_enable_x64` on."""

    _numty_dtype = np.dtype(np.float64)


class I32(_StringDims, Generic[Unpack[TsFam]]):
    """int32 JAX array with flat dims, e.g. I32[batch]. JAX's default int."""

    _numty_dtype = np.dtype(np.int32)


class I16(_StringDims, Generic[Unpack[TsFam]]):
    """int16 JAX array with flat dims."""

    _numty_dtype = np.dtype(np.int16)


class I8(_StringDims, Generic[Unpack[TsFam]]):
    """int8 JAX array with flat dims."""

    _numty_dtype = np.dtype(np.int8)


class I64(_StringDims, Generic[Unpack[TsFam]]):
    """int64 JAX array with flat dims. JAX makes one only with `jax_enable_x64` on."""

    _numty_dtype = np.dtype(np.int64)


class U8(_StringDims, Generic[Unpack[TsFam]]):
    """uint8 JAX array with flat dims, e.g. U8[height, width, 3] for an image."""

    _numty_dtype = np.dtype(np.uint8)


class U16(_StringDims, Generic[Unpack[TsFam]]):
    """uint16 JAX array with flat dims."""

    _numty_dtype = np.dtype(np.uint16)


class U32(_StringDims, Generic[Unpack[TsFam]]):
    """uint32 JAX array with flat dims."""

    _numty_dtype = np.dtype(np.uint32)


class U64(_StringDims, Generic[Unpack[TsFam]]):
    """uint64 JAX array with flat dims. JAX makes one only with `jax_enable_x64` on."""

    _numty_dtype = np.dtype(np.uint64)


class Bool(_StringDims, Generic[Unpack[TsFam]]):
    """boolean JAX array with flat dims, e.g. Bool[batch, mask]."""

    _numty_dtype = np.dtype(np.bool_)


DT = TypeVar("DT", bound=np.generic)


class Arr(_StringDims, Generic[DT, Unpack[TsFam]]):
    """JAX array with the dtype as a parameter and flat dims, e.g. Arr[T, batch, features]."""

    _numty_any_dtype = True


class Floating(_StringDims, Generic[Unpack[TsFam]]):
    """JAX array of any float dtype with flat dims."""

    _numty_family = np.floating


class Integer(_StringDims, Generic[Unpack[TsFam]]):
    """JAX array of any integer dtype, signed or unsigned, with flat dims."""

    _numty_family = np.integer


__all__ = [
    "Array", "Arr", "Bool", "F16", "F32", "F64", "Floating", "I8", "I16", "I32", "I64", "Integer",
    "U8", "U16", "U32", "U64",
    "batch", "channel", "classes", "depth", "features", "head", "height", "hid", "hidden", "inp", "out", "seq",
    "width",
]
