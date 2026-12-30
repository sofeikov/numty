"""Which array library the hook being run answers for.

numty's solvers were written for NumPy. A JAX or torch call runs the
same solvers with three things switched for the length of the hook:

- the rules: shaperules answers for JAX through `shaperules.library("jax")`
  for torch through `shaperules.library("torch")`, for MLX through
  `shaperules.library("mlx")` and for the Array API standard through
  `shaperules.library("array-api-strict")`, with every rule
  under NumPy's name and signature, so `RULES.matmul` and
  `DTYPES.promote` are the library's while its hook runs;
- what counts as an array: `numty.jax.Array`, `numty.torch.Tensor`,
  `numty.mlx.Array` and `numty.array_api.Array`, the types that carry an array's shape and dtype,
  are read like `numpy.ndarray`;
- the element types: JAX makes a 64-bit type as the 32-bit one unless
  `jax_enable_x64` is set, so a 64-bit name is read as JAX reads it.
  torch keeps every width, and its default float is float32. MLX keeps
  every width but `complex128`, which it has no type for. The Array API
  has the widths of NumPy and no `float16`.

Outside such a hook nothing here changes an answer: `LIB.jax`,
`LIB.torch`, `LIB.mlx` and `LIB.strict` are False, the rules are the
module functions of shaperules, and only `numpy.ndarray` is an array.

No mypy import, no package imports.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import lru_cache, wraps
from typing import Any, ParamSpec, TypeVar

import shaperules as _shaperules
from shaperules import dtypes as _numpy_dtypes
from shaperules.outcome import Unknown as _Unknown
from shaperules.outcome import UnsupportedArgument as _UnsupportedArgument

from ._limits import CACHE_MAXSIZE

NDARRAY_FULLNAME = "numpy.ndarray"
# The class a JAX array's shape and dtype ride on (numty/jax.py), and the
# class of JAX's own stubs it derives from.
JAX_ARRAY_FULLNAME = "numty.jax.Array"
JAX_BASE_FULLNAME = "jax._src.basearray.Array"
# The same pair for torch (numty/torch.py).
TORCH_TENSOR_FULLNAME = "numty.torch.Tensor"
TORCH_PARAMETER_FULLNAME = "numty.torch.Parameter"
TORCH_BASE_FULLNAME = "torch._tensor.Tensor"
TORCH_BASE_PARAMETER_FULLNAME = "torch.nn.parameter.Parameter"
# The same pair for MLX (numty/mlx.py).
MLX_ARRAY_FULLNAME = "numty.mlx.Array"
MLX_BASE_FULLNAME = "mlx.core.array"
# The same pair for the Array API standard (numty/array_api.py): the arrays
# of `xp`, and the array class of array-api-strict, its reference.
STRICT_ARRAY_FULLNAME = "numty.array_api.Array"
STRICT_BASE_FULLNAME = "array_api_strict._array_object.Array"
NAMESPACE_FULLNAME = "numty.array_api.Namespace"
# The scalar that mypy finds for the dtypes of arrays it joins.
_JOINED_SCALARS = frozenset({"numpy.number", "numpy.generic", "numpy.inexact"})
_CARRIERS = frozenset({
    JAX_ARRAY_FULLNAME, TORCH_TENSOR_FULLNAME, TORCH_PARAMETER_FULLNAME, MLX_ARRAY_FULLNAME, STRICT_ARRAY_FULLNAME,
})
# torch's names for its element types (`torch.float32`, `torch.long`), by numpy's.
TORCH_DTYPE_NAMES = {
    "float16": "numpy.float16", "half": "numpy.float16",
    "float32": "numpy.float32", "float": "numpy.float32",
    "float64": "numpy.float64", "double": "numpy.float64",
    "int8": "numpy.int8", "int16": "numpy.int16", "short": "numpy.int16",
    "int32": "numpy.int32", "int": "numpy.int32", "int64": "numpy.int64", "long": "numpy.int64",
    "uint8": "numpy.uint8", "uint16": "numpy.uint16", "uint32": "numpy.uint32", "uint64": "numpy.uint64",
    "bool": "numpy.bool",
    "complex64": "numpy.complex64", "cfloat": "numpy.complex64",
    "complex128": "numpy.complex128", "cdouble": "numpy.complex128",
}

# MLX's names for its element types (`mx.float32`, `mx.bool_`), by numpy's.
# `bfloat16` has no numpy name and is left out.
MLX_DTYPE_NAMES = {
    "bool_": "numpy.bool",
    "uint8": "numpy.uint8", "uint16": "numpy.uint16", "uint32": "numpy.uint32", "uint64": "numpy.uint64",
    "int8": "numpy.int8", "int16": "numpy.int16", "int32": "numpy.int32", "int64": "numpy.int64",
    "float16": "numpy.float16", "float32": "numpy.float32", "float64": "numpy.float64",
    "complex64": "numpy.complex64",
}

# The modules that define the carriers. mypy has one in the build when a
# file imports the library (`NumtyPlugin.get_additional_deps`) or numty's heads for it.
CARRIER_MODULES = ("numty.jax", "numty.torch", "numty.mlx", "numty.array_api")
# The packages whose own files keep their stubs' array classes.
LIBRARY_PACKAGES = frozenset({"jax", "jaxlib", "numty", "torch", "functorch", "torchgen", "mlx", "array_api_strict"})

_P = ParamSpec("_P")
_R = TypeVar("_R")


def jax_x64() -> bool:
    """Whether JAX runs in its 64-bit mode, by the variable JAX itself reads.

    `JAX_ENABLE_X64` set to a true value turns `jax_enable_x64` on when
    JAX is imported. Code that sets it with `jax.config.update` instead
    is read in the default 32-bit mode unless the variable is set for
    the mypy run too.
    """
    return os.environ.get("JAX_ENABLE_X64", "").strip().lower() in ("1", "true", "yes", "on")


class _Library:
    """The library of the hook being run.

    Attributes:
        jax: A JAX hook is running: the rules and the element types are
            JAX's.
        torch: A torch hook is running: the rules and the element types
            are torch's.
        mlx: An MLX hook is running: the rules and the element types
            are MLX's.
        strict: A hook of the Array API standard is running: the rules
            and the element types are array-api-strict's.
        other: `jax`, `torch`, `mlx` or `strict`: the rules are not NumPy's.
        carriers: `numty.jax.Array` and `numty.torch.Tensor` read as
            arrays. On in a JAX or torch hook, and in the hooks of a
            user's own functions, which bind sizes by every library's
            annotations alike.
        loaded: A module that defines a carrier is in the build (see
            `carriers_in_build`). Until then no hook pays for the switch.
    """

    __slots__ = (
        "jax", "torch", "mlx", "strict", "other", "carriers", "loaded",
        "_jax", "_torch", "_mlx", "_strict",
    )

    def __init__(self) -> None:
        self.jax = False
        self.torch = False
        self.mlx = False
        self.strict = False
        self.other = False
        self.carriers = False
        self.loaded = False
        self._jax: Any = None
        self._torch: Any = None
        self._mlx: Any = None
        self._strict: Any = None

    def facade(self) -> Any:
        """shaperules' rules for the library of the hook, JAX's in the mode `jax_x64` names."""
        if self.strict:
            if self._strict is None:
                self._strict = _shaperules.library("array-api-strict")
            return self._strict
        if self.mlx:
            if self._mlx is None:
                self._mlx = _shaperules.library("mlx")
            return self._mlx
        if self.torch:
            if self._torch is None:
                self._torch = _shaperules.library("torch")
            return self._torch
        if self._jax is None:
            self._jax = _shaperules.library("jax", x64=jax_x64())
        return self._jax

    def key(self) -> int:
        """A cache key part: 0 for NumPy, 1 for JAX, 2 for torch, 3 for MLX, 4 for the Array API."""
        return 4 if self.strict else 3 if self.mlx else 2 if self.torch else 1 if self.jax else 0

    def array(self) -> str:
        """The class a head of the library being analyzed is: `numpy.ndarray` for `numty.F64`."""
        if self.strict:
            return STRICT_ARRAY_FULLNAME
        if self.mlx:
            return MLX_ARRAY_FULLNAME
        return TORCH_TENSOR_FULLNAME if self.torch else JAX_ARRAY_FULLNAME if self.jax else NDARRAY_FULLNAME


LIB = _Library()


def carriers_in_build(api: Any) -> bool:
    """Whether a call may meet an array of a library other than NumPy.

    The checker is asked for the modules of the build: a caller may name
    no library itself, and mypy may read the file that does from its
    cache, or check it in another process (`mypy -n`), and then no hook
    ran for that file here.
    """
    if not LIB.loaded:
        modules = getattr(api, "modules", None) or ()
        LIB.loaded = any(name in modules for name in CARRIER_MODULES)
    return LIB.loaded


def file_imports(semanal: Any, names: Callable[[Any], bool]) -> bool:
    """Whether the file being analyzed imports a library, by `names` of its import statements.

    False in a library's own files. The file itself is asked, not a list
    made when mypy built its graph: a mypy worker (`mypy -n`) analyzes
    files that another process parsed.
    """
    if getattr(semanal, "cur_mod_id", "").partition(".")[0] in LIBRARY_PACKAGES:
        return False
    tree = getattr(semanal, "cur_mod_node", None)
    return any(names(node) for node in getattr(tree, "imports", ()))


@contextmanager
def _mode(jax: bool, torch: bool, carriers: bool, mlx: bool = False, strict: bool = False) -> Generator[None]:
    before = (LIB.jax, LIB.torch, LIB.mlx, LIB.strict, LIB.other, LIB.carriers)
    LIB.jax, LIB.torch, LIB.mlx, LIB.strict, LIB.carriers = jax, torch, mlx, strict, carriers
    LIB.other = jax or torch or mlx or strict
    try:
        yield
    finally:
        LIB.jax, LIB.torch, LIB.mlx, LIB.strict, LIB.other, LIB.carriers = before


def jax_mode() -> Any:
    """The rules, the arrays and the element types are JAX's inside."""
    return _mode(True, False, True)


def torch_mode() -> Any:
    """The rules, the arrays and the element types are torch's inside."""
    return _mode(False, True, True)


def mlx_mode() -> Any:
    """The rules, the arrays and the element types are MLX's inside."""
    return _mode(False, False, True, mlx=True)


def strict_mode() -> Any:
    """The rules, the arrays and the element types are the Array API standard's inside."""
    return _mode(False, False, True, strict=True)


def numpy_mode() -> Any:
    """NumPy's rules, and only `numpy.ndarray` is an array, inside."""
    return _mode(False, False, False)


def both_arrays_mode() -> Any:
    """NumPy's rules, with every library's carrier read as an array, inside."""
    return _mode(False, False, True)


def is_array_class(fullname: str) -> bool:
    """Whether a class is an array the solvers read a shape and a dtype from."""
    return fullname == NDARRAY_FULLNAME or (LIB.carriers and fullname in _CARRIERS)


# The rules of the facade that answer for a library. `ravel` has no
# facade entry, and `slice_length` stays on the module so negative-step
# refusal remains `index`'s job.
_FACADE_RULES = frozenset(
    rule.value
    for rule in _shaperules.Rule
    if rule not in (_shaperules.Rule.RAVEL, _shaperules.Rule.SLICE_LENGTH)
)


# `Outcome`-returning rules degrade `UnsupportedArgument` (arguments
# outside shaperules' envelope) to `Unknown` at this boundary.
_NON_OUTCOME_RULES = frozenset({
    "normalize_axis",
    "normalize_axes",
    "reduce_shape_names",
    "repair_graph",
    "repairs",
    "requires",
    "synthesize_adapter",
    "product_names",
    "reduction_names",
    "ufunc_arity",
    "ufunc_names",
    "ravel",
})
_OUTCOME_RULES = frozenset(
    rule.value for rule in _shaperules.Rule if rule.value not in _NON_OUTCOME_RULES
) | {"match_shapes"}
_OUTSIDE_ENVELOPE: _Unknown[Any] = _Unknown("outside supported envelope")
_WRAPPED_RULES: dict[tuple[int, str], tuple[Any, Any]] = {}


def _wrap_outcome(key: int, name: str, fn: Any) -> Any:
    cached = _WRAPPED_RULES.get((key, name))
    if cached is not None and cached[0] is fn:
        return cached[1]

    @wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except _UnsupportedArgument:
            return _OUTSIDE_ENVELOPE

    _WRAPPED_RULES[(key, name)] = (fn, wrapped)
    return wrapped


class _Rules:
    """`shaperules`, with each rule answering for the library of the hook being run.

    A name that is no rule (`sym`, `fresh`, `ANY`, `Edit`) is the
    module's whatever the library. `Outcome`-returning rules degrade
    `UnsupportedArgument` to `Unknown("outside supported envelope")`.
    """

    def __getattr__(self, name: str) -> Any:
        if LIB.other and name in _FACADE_RULES:
            fn = getattr(LIB.facade(), name)
        else:
            fn = getattr(_shaperules, name)
        if name in _OUTCOME_RULES:
            return _wrap_outcome(LIB.key(), name, fn)
        return fn


RULES: Any = _Rules()

# What `shaperules.dtypes` and a library's `dtypes` both hold.
_LIBRARY_DTYPES = frozenset({"kind_bits_name", "promote", "promote_all", "promote_weak", "WEAK_DEFAULT"})


class _Dtypes:
    """`shaperules.dtypes`, answering for the library of the hook being run.

    The type list (`DTYPE_INFO`) and the ufunc names stay NumPy's: the
    plugin names element types as numpy's stubs do, and a JAX type that
    numpy has no name for (`bfloat16`) never reaches a rule.
    `Outcome`-returning rules degrade `UnsupportedArgument` to
    `Unknown("outside supported envelope")`.
    """

    def __getattr__(self, name: str) -> Any:
        if LIB.other:
            if name in _LIBRARY_DTYPES:
                fn = getattr(LIB.facade().dtypes, name)
            elif name in _FACADE_RULES:
                fn = getattr(LIB.facade(), name)
            else:
                fn = getattr(_numpy_dtypes, name)
        else:
            fn = getattr(_numpy_dtypes, name)
        if name in _OUTCOME_RULES:
            return _wrap_outcome(LIB.key(), name, fn)
        return fn


DTYPES: Any = _Dtypes()


def canonical(name: str) -> str | None:
    """An element type's name as the library makes it.

    Under JAX's 32-bit mode `int64` is `int32` and `float64` is
    `float32`; a name the library has no type for (`longdouble`) is None.
    Under NumPy every name is itself.
    """
    if not LIB.other:
        return name
    return LIB.facade().dtypes.canonical(name)


def library_cache(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """`functools.lru_cache`, with one bounded table per library."""
    slots = tuple(lru_cache(maxsize=CACHE_MAXSIZE)(function) for _ in range(5))

    @wraps(function)
    def cached(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        return slots[LIB.key()](*args, **kwargs)

    cached.cache_info = lambda: slots[LIB.key()].cache_info()  # type: ignore[attr-defined]
    cached.cache_clear = lambda: [slot.cache_clear() for slot in slots]  # type: ignore[attr-defined]
    return cached
