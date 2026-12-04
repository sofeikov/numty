"""np.apply_along_axis puts the result of func1d where the axis was (issue 412)."""

from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
B = TypeVar("B", bound=int)


def pair(v: F64[N]) -> F64[N, 2]:
    return np.stack([v, v], axis=-1)


def f(x: F64[B, N], y: I64[B, N]) -> None:
    reveal_type(np.apply_along_axis(np.diag, -1, x))
    reveal_type(np.apply_along_axis(np.diag, 0, x))
    reveal_type(np.apply_along_axis(np.sum, 1, y))
    reveal_type(np.apply_along_axis(pair, 0, x))
    reveal_type(np.apply_along_axis(np.percentile, 1, x, 50))
    np.apply_along_axis(np.diag, 2, x)  # E: axis out of range
    np.apply_along_axis(pair, axis=-3, arr=x)  # E: axis out of range
    out: F64[B, N, N] = np.apply_along_axis(np.diag, 0, x)  # E: (B, B, N)


x = np.ones((2, 3))
print(np.apply_along_axis(np.diag, -1, x).shape)
print(np.apply_along_axis(np.diag, 0, x).shape)
print(np.apply_along_axis(np.sum, 1, x).shape)
print(np.apply_along_axis(lambda v: np.stack([v, v], axis=-1), 0, x).shape)
