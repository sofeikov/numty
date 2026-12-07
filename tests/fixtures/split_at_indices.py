"""Pieces of a split at indices have `int` on the split axis (issue 421)."""
from typing import TypeVar

import numpy as np

from numty import F64, Intp

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def split(X: F64[N, M], lengths: Intp[K]) -> list[F64[int, M]]:
    reveal_type(np.split(X, [2, 5]))
    reveal_type(np.split(X, np.cumsum(lengths)))
    reveal_type(np.array_split(X, (2, 5)))
    reveal_type(np.array_split(X, np.cumsum(lengths)[:-1]))
    reveal_type(np.hsplit(X, [1]))
    reveal_type(np.split(X, 3))
    by_list: list[F64[int, M]] = np.split(X, [2, 5])
    by_array: list[F64[int, M]] = np.split(X, np.cumsum(lengths))
    del by_list, by_array
    return np.split(X, np.cumsum(lengths)[:-1])


def pieces(X: F64[N, M]) -> None:
    a, b = np.split(X, [2])
    reveal_type(a + b)
    c, d = np.split(X, 2)
    reveal_type(c + d)
