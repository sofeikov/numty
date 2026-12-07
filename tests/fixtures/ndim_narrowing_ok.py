"""Issues 354, 414: a test on `.ndim` narrows a union of ranks."""
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
P = TypeVar("P", bound=int)


def lift(x: F64[N] | F64[P, N]) -> F64[1, N] | F64[P, N]:
    if x.ndim == 1:
        return x[np.newaxis, :]
    return x


def last(x: F64[N, N] | F64[N, N, P]) -> F64[N, N, 1] | F64[N, N, P]:
    if x.ndim == 2:
        return x[:, :, np.newaxis]
    return x[:, :, :]


def not_equal(x: F64[N] | F64[P, N]) -> F64[P, N] | F64[N]:
    if x.ndim != 1:
        return x.T.T
    return x * 2.0


def asserted(x: F64[N] | F64[P, N]) -> F64[P, N]:
    assert x.ndim == 2
    return x


def early_exit(x: F64[N] | F64[P, N]) -> F64[P, N]:
    if x.ndim == 1:
        raise ValueError("one point")
    return x


def ternary(x: F64[N] | F64[P, N], d: F64[N]) -> F64[N] | F64[P, N]:
    return x * d if x.ndim == 1 else x * np.expand_dims(d, -2)


def by_len(x: F64[N] | F64[P, N]) -> F64[P, N]:
    if len(x.shape) == 1:
        raise ValueError("one point")
    return x


def numpy_scalar(x: np.float64 | F64[N]) -> F64[N]:
    if x.ndim == 0:
        raise ValueError("a scalar")
    return x


def unknown_rank(x: F64[N] | np.ndarray[Any, np.dtype[np.float64]]) -> None:
    if x.ndim == 1:
        reveal_type(x)
    else:
        reveal_type(x)


def rank_as_value(x: F64[N] | F64[P, N]) -> int:
    n = x.ndim
    n -= 1
    return n


def renamed(x: F64[N] | F64[P, N]) -> F64[1, N] | F64[P, N]:
    x2: F64[1, N] | F64[P, N]
    if x.ndim == 1:
        x2 = x[np.newaxis, :]
    else:
        x2 = x
    return x2
