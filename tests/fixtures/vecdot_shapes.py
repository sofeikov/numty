"""np.vecdot, np.matvec and np.vecmat: matmul with the vector made a row or a column."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

B = TypeVar("B", bound=int)
N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def products(x: F64[N, K], y: F64[N, K], a: F64[M, K], s: F32[B, N, K], v: F64[K], w: F64[N], i: I32[K]) -> F64[N]:
    reveal_type(np.vecdot(x, y))
    reveal_type(np.vecdot(s, v))
    reveal_type(np.vecdot(v, v))
    reveal_type(np.matvec(a, v))
    reveal_type(np.matvec(a, x))
    reveal_type(np.vecmat(w, x))
    reveal_type(np.vecmat(i, a.T))
    reveal_type(np.vecdot(np.ones((2, 3)), np.ones(3)))
    np.vecdot(np.ones((2, 3)), np.ones(4))
    np.matvec(np.ones((2, 3)), np.ones(2))
    np.vecdot(np.ones((2, 3)), np.ones((4, 3)))
    return np.vecdot(x, y)


if __name__ == "__main__":
    a = np.ones((2, 3))
    print(np.vecdot(a, np.ones(3)).shape, np.matvec(a, np.ones((4, 3))).shape, np.vecmat(np.ones(2), a).shape)
