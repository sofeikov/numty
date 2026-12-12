"""Issue 581: the scalar member of a union is checked, not `Any`."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def predict(x: F64[5, 1], B: F64[5, 2], u: F64[2, 1] | float) -> F64[5, 1]:
    return x + np.dot(B, u)  # E: the `u=0` member gives (5, 2)


def g(x: F64[N]) -> None: ...


def squeezed(s: F64[N, N] | F64[N, 1]) -> None:
    g(np.squeeze(s))  # E: the (N, N) member is not (N,)


def lifted(zu: F64[3] | float) -> F64[1, 3]:
    return np.atleast_2d(zu)  # E: the (1, 1) member
