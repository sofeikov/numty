"""Issue 415: a union formal with a formula member refuses other sizes, and a union formal binds its names."""
from typing import TypeVar

import numpy as np
from numty import F64

K = TypeVar("K", bound=int)
N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def fill(alpha: F64[K], x: F64[K] | F64["K-1"]) -> F64[K]:
    raise NotImplementedError


def params(mean: F64[N, M], rowcov: F64[N, N] | F64[N] | float, colcov: F64[M, M] | F64[M] | float) -> float:
    raise NotImplementedError


def use(a: F64[K], two: F64["K-2"], rowcov: F64[N, N], colcov: F64[M, M]) -> None:
    fill(a, two)
    fill(np.zeros(6), np.zeros(4))
    n, m = rowcov.shape[0], colcov.shape[0]
    params(np.zeros((m, n)), rowcov, 1.0)
    params(np.zeros((3, 4)), np.zeros(4), colcov)
