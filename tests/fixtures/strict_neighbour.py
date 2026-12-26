"""Calls numty leaves to the stubs: a strict flag, for this module or another one, must not give them a claim."""
from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

n = TypeVar("n", bound=int)
k = TypeVar("k", bound=int)


def area(w: F32[n, k]) -> F64[n]:
    return np.trapezoid(w, dx=np.float64(0.5))


def total(x: F64[n, k], t: list[float]) -> F64[n]:
    return np.trapezoid(x, t)


def phase(i: I32[n, k]) -> I32[n, k]:
    return np.unwrap(i, period=6)


def half(x: F64[4, 4], axis: int) -> F64[2, 4]:
    return np.split(x, 2, axis=axis)[0]


def wrong_product(x: F64[n, k]) -> F64[n, n]:
    return x @ x


q = np.ones((2, 3))
print(area(q.astype(np.float32)).dtype, total(q, [0.0, 1.0, 2.0]).shape, phase(q.astype(np.int32)).dtype)
print(half(np.ones((4, 4)), 0).shape)
