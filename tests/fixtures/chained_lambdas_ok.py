"""Two lambdas in one call, the second of which takes what the first returns."""
from collections.abc import Callable
from typing import TypeVar, reveal_type

import numpy as np

from numty import F64

A = TypeVar("A", bound=int)
B = TypeVar("B", bound=int)
C = TypeVar("C", bound=int)
K = TypeVar("K", bound=int)


def pipe(x: F64[A], f: Callable[[F64[A]], F64[B]], g: Callable[[F64[B]], F64[C]]) -> F64[C]:
    return g(f(x))


def compose(g: Callable[[F64[B]], F64[C]], f: Callable[[F64[A]], F64[B]], x: F64[A]) -> F64[C]:
    return g(f(x))


def twice(x: F64[A], f: Callable[[F64[A]], F64[A]], g: Callable[[F64[A]], F64[A]]) -> F64[A]:
    return g(f(x))


def use(v: F64[K], w: F64[A]) -> F64["K-2"]:
    ends = compose(lambda z: np.append(z, z), lambda z: z[1:], w)
    reveal_type(ends)
    same = twice(v, lambda z: z * 2, lambda z: z + 1)
    reveal_type(same)
    print(ends.shape, same.shape)
    return pipe(v, lambda z: z[1:], lambda z: z[1:])


known = pipe(np.ones(5), lambda z: z[1:], lambda z: z[1:])
reveal_type(known)
print(known.shape, use(np.ones(3), np.ones(4)).shape, twice(np.ones(5), lambda z: z * 2, lambda z: z + 1).shape)
