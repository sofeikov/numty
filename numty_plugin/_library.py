"""Which array library the hook being run answers for.

numty's solvers were written for NumPy. A JAX call runs the same
solvers with three things switched for the length of the hook:

- the rules: shaperules answers for JAX through `shaperules.library("jax")`,
  with every rule under NumPy's name and signature, so `RULES.matmul`
  and `DTYPES.promote` are JAX's while a JAX hook runs;
- what counts as an array: `numty.jax.Array`, the type that carries a
  JAX array's shape and dtype, is read like `numpy.ndarray`;
- the element types: JAX makes a 64-bit type as the 32-bit one unless
  `jax_enable_x64` is set, so a 64-bit name is read as JAX reads it.

Outside a JAX hook nothing here changes an answer: `LIB.jax` is False,
the rules are the module functions of shaperules, and only
`numpy.ndarray` is an array.

No mypy import, no package imports.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from typing import Any, ParamSpec, TypeVar

import shaperules as _shaperules
from shaperules import dtypes as _numpy_dtypes

NDARRAY_FULLNAME = "numpy.ndarray"
# The class a JAX array's shape and dtype ride on (numty/jax.py), and the
# class of JAX's own stubs it derives from.
JAX_ARRAY_FULLNAME = "numty.jax.Array"
JAX_BASE_FULLNAME = "jax._src.basearray.Array"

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
        carriers: `numty.jax.Array` reads as an array. On in a JAX hook,
            and in the hooks of a user's own functions, which bind sizes
            by NumPy's and JAX's annotations alike.
        loaded: A checked file imports JAX. Until then no hook pays for
            the switch.
        jax_files: The modules that import JAX and so depend on
            `numty.jax`: their annotations may name `numty.jax.Array`.
    """

    __slots__ = ("jax", "carriers", "loaded", "jax_files", "_facade")

    def __init__(self) -> None:
        self.jax = False
        self.carriers = False
        self.loaded = False
        self.jax_files: set[str] = set()
        self._facade: Any = None

    def facade(self) -> Any:
        """shaperules' rules for JAX, in the mode `jax_x64` names."""
        if self._facade is None:
            self._facade = _shaperules.library("jax", x64=jax_x64())
        return self._facade

    def key(self) -> int:
        """A cache key part: 0 for NumPy, 1 for JAX."""
        return 1 if self.jax else 0


LIB = _Library()


@contextmanager
def _mode(jax: bool, carriers: bool) -> Generator[None]:
    before = (LIB.jax, LIB.carriers)
    LIB.jax, LIB.carriers = jax, carriers
    try:
        yield
    finally:
        LIB.jax, LIB.carriers = before


def jax_mode() -> Any:
    """The rules, the arrays and the element types are JAX's inside."""
    return _mode(True, True)


def numpy_mode() -> Any:
    """NumPy's rules, and only `numpy.ndarray` is an array, inside."""
    return _mode(False, False)


def both_arrays_mode() -> Any:
    """NumPy's rules, with `numty.jax.Array` read as an array, inside."""
    return _mode(False, True)


def is_array_class(fullname: str) -> bool:
    """Whether a class is an array the solvers read a shape and a dtype from."""
    return fullname == NDARRAY_FULLNAME or (LIB.carriers and fullname == JAX_ARRAY_FULLNAME)


# The rules of the facade that answer for a library. `name`, `held`,
# `bugs` and `dtypes` describe the facade itself.
_FACADE_RULES = frozenset(
    name
    for name in dir(_shaperules.library("jax"))
    if not name.startswith("_") and name not in ("name", "held", "bugs", "dtypes")
)


class _Rules:
    """`shaperules`, with each rule answering for the library of the hook being run.

    A name that is no rule (`sym`, `fresh`, `ANY`, `Edit`) is the
    module's whatever the library.
    """

    def __getattr__(self, name: str) -> Any:
        if LIB.jax and name in _FACADE_RULES:
            return getattr(LIB.facade(), name)
        return getattr(_shaperules, name)


RULES: Any = _Rules()

# What `shaperules.dtypes` and a library's `dtypes` both hold.
_LIBRARY_DTYPES = frozenset({"kind_bits_name", "promote", "promote_all", "promote_weak", "WEAK_DEFAULT"})


class _Dtypes:
    """`shaperules.dtypes`, answering for the library of the hook being run.

    The type list (`DTYPE_INFO`) and the ufunc names stay NumPy's: the
    plugin names element types as numpy's stubs do, and a JAX type that
    numpy has no name for (`bfloat16`) never reaches a rule.
    """

    def __getattr__(self, name: str) -> Any:
        if LIB.jax:
            if name in _LIBRARY_DTYPES:
                return getattr(LIB.facade().dtypes, name)
            if name in _FACADE_RULES:
                return getattr(LIB.facade(), name)
        return getattr(_numpy_dtypes, name)


DTYPES: Any = _Dtypes()


def canonical(name: str) -> str | None:
    """An element type's name as the library makes it.

    Under JAX's 32-bit mode `int64` is `int32` and `float64` is
    `float32`; a name JAX has no type for (`longdouble`) is None. Under
    NumPy every name is itself.
    """
    if not LIB.jax:
        return name
    return LIB.facade().dtypes.canonical(name)


def library_cache(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """`functools.cache`, with one table per library."""
    tables: tuple[dict[Any, _R], dict[Any, _R]] = ({}, {})

    @wraps(function)
    def cached(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        table = tables[LIB.key()]
        key = (args, tuple(sorted(kwargs.items()))) if kwargs else args
        try:
            return table[key]
        except KeyError:
            result = table[key] = function(*args, **kwargs)
            return result

    return cached
