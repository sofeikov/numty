"""Issue 415: a union formal with a formula member takes the sizes the other arguments give its names."""
from typing import TypeVar, overload

import numpy as np
from numty import F64

K = TypeVar("K", bound=int)
N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def fill(alpha: F64[K], x: F64[K] | F64["K-1"]) -> F64["K-1"]:
    raise NotImplementedError


def fill2(alpha: F64[K], x: F64[K, M] | F64["K-1", M]) -> F64[K, M]:
    raise NotImplementedError


class D:
    def fill(self, alpha: F64[K], x: F64[K] | F64["K-1"] | None = None) -> F64[K]:
        raise NotImplementedError


@overload
def pick(a: F64[K], x: F64[K] | F64["K-1"]) -> F64[K]: ...
@overload
def pick(a: F64[K], x: F64[K, N]) -> F64[K, N]: ...
def pick(a: F64[K], x: F64[K] | F64["K-1"] | F64[K, N]) -> F64[K] | F64[K, N]:  # type: ignore[misc]
    raise NotImplementedError


def use(a: F64[K], full: F64[K], short: F64["K-1"], u: F64[K] | F64["K-1"], d: F64[int]) -> None:
    fill(a, full)
    fill(a, short)
    fill(a, u)
    fill(d, short)
    D().fill(a, short)
    pick(a, short)


def other(a: F64[N], s: F64["N-1"], w: F64["N-1", M]) -> None:
    reveal_type(fill(a, s))
    reveal_type(fill2(a, w))
    reveal_type(fill(np.zeros(6), np.zeros(5)))
