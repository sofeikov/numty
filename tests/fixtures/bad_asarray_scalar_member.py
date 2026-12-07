"""Issue 414: the 0-d member of np.asarray of a union is checked in its branch."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
P = TypeVar("P", bound=int)


def scalar_returned(c: F64[N] | float) -> F64[N]:
    c_a = np.asarray(c, dtype=float)
    if c_a.ndim == 0:
        return c_a
    return c_a


def point_axis_first(x: F64[N, N, P] | F64[N, N] | float, n: N) -> F64[N, N, P] | F64[N, N, 1]:
    x_a = np.asarray(x, dtype=float)
    x3: F64[N, N, P] | F64[N, N, 1]
    if x_a.ndim == 0:
        x3 = x_a * np.eye(n)[:, :, np.newaxis]
    elif x_a.ndim == 2:
        x3 = x_a[np.newaxis, :, :]
    else:
        x3 = x_a
    return x3


def scalar_indexed(c: F64[N] | float) -> float:
    c_a = np.asarray(c, dtype=float)
    if c_a.ndim == 0:
        return float(c_a[0])
    return float(c_a[0])
