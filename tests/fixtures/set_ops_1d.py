"""union1d / intersect1d / setdiff1d / setxor1d give one axis of unknown length (issue 406)."""
from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def f(A: F64[N, N], B: F64[N, M], w: F64[M], idx: I64[N]) -> None:
    rows_a = np.where(~A.any(axis=1))[0]
    rows_b = np.where(~B.any(axis=1))[0]
    reveal_type(np.intersect1d(rows_a, rows_b, assume_unique=True))
    reveal_type(np.union1d(rows_a, rows_b))
    reveal_type(np.setdiff1d(idx, rows_a))
    reveal_type(np.setxor1d(idx, w))
    reveal_type(np.setdiff1d(idx, w))
    reveal_type(np.intersect1d(idx, idx, return_indices=True))
    reveal_type(A[np.union1d(rows_a, rows_b)])


print(np.union1d(np.arange(3), np.array([0.5])).dtype, np.setdiff1d(np.arange(3), np.array([0.5])).dtype)
