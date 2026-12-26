"""A chain of lambdas gives the size its slices give, and each lambda has to return what is declared."""
from collections.abc import Callable
from typing import TypeVar

from numty import F64

A = TypeVar("A", bound=int)
B = TypeVar("B", bound=int)
C = TypeVar("C", bound=int)
K = TypeVar("K", bound=int)


def pipe(x: F64[A], f: Callable[[F64[A]], F64[B]], g: Callable[[F64[B]], F64[C]]) -> F64[C]:
    return g(f(x))


def twice(x: F64[A], f: Callable[[F64[A]], F64[A]], g: Callable[[F64[A]], F64[A]]) -> F64[A]:
    return g(f(x))


def use(v: F64[K]) -> F64["K-1"]:
    twice(v, lambda z: z[1:], lambda z: z)  # type: ignore[return-value]  # E: arg-type
    short = pipe(v, lambda z: z[1:], lambda z: z[1:])
    return short  # E: return-value
