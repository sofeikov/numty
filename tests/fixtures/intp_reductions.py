"""Sums of an Intp array have an answer; np.intp reads as int64 (issue 421)."""
from typing import TypeVar

import numpy as np

from numty import F64, Intp

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def f(X: F64[N, M], lengths: Intp[K], grid: Intp[K, M]) -> None:
    reveal_type(np.cumsum(lengths))
    reveal_type(lengths.cumsum())
    reveal_type(np.cumprod(lengths))
    reveal_type(np.sum(lengths))
    reveal_type(grid.sum(axis=0))
    reveal_type(grid.max(axis=1))
    reveal_type(grid.mean(axis=1))
    reveal_type(np.split(X, np.cumsum(lengths)))
    reveal_type(np.split(X, np.cumsum(lengths)[:-1]))
