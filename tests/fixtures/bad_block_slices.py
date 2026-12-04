"""A block written in the wrong order or with the wrong value is reported (issue 359)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def swapped(A: F64[N, N], B: F64[N, M]) -> None:
    n, m = A.shape[0], B.shape[1]
    out = np.zeros((n, n * m))
    out[:, :m] = B
    for k in range(1, n):
        out[:, k * m:(k + 1) * m] = out[:, (k - 1) * m:k * m] @ A  # E: (N, M) @ (N, N)


def whole(A: F64[N, N], B: F64[N, M]) -> None:
    n, m = A.shape[0], B.shape[1]
    out = np.zeros((n, n * m))
    for k in range(1, n):
        out[:, k * m:(k + 1) * m] = A  # E: (N, N) into (N, M)


if __name__ == "__main__":
    for f in (swapped, whole):
        try:
            f(np.eye(2), np.ones((2, 3)))
        except ValueError:
            print("ValueError")
