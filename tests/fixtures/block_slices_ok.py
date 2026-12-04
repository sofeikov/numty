"""Block slices whose bounds hold a loop variable times a size (issue 359).

`out[:, k * m:(k + 1) * m]` is the block idiom of a loop over `k`: the
end less the start is `m`, whatever `k` is.
"""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def ctrb(A: F64[N, N], B: F64[N, M]) -> F64[N, int]:
    n = A.shape[0]
    m = B.shape[1]
    out = np.zeros((n, n * m))
    out[:, :m] = B
    for k in range(1, n):
        reveal_type(out[:, k:k + m])
        reveal_type(out[:, k * m:(k + 1) * m])
        reveal_type(out[:, k * m:k * m + m])
        out[:, k * m:(k + 1) * m] = A @ out[:, (k - 1) * m:k * m]
    return out


def blocks(x: F64[N], m: int) -> None:
    for k in range(3):
        reveal_type(x[k * m:(k + 1) * m])
        reveal_type(x[k * 32:(k + 1) * 32])
        reveal_type(x[(k + 1) * m:k * m])
