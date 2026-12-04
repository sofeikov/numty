"""np.linalg.matmul answers as np.matmul; np.linalg.outer as np.outer, for vectors only."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

B = TypeVar("B", bound=int)
N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def products(x: F64[N, K], y: F64[K, M], s: F32[B, N, K], v: F64[K], u: F32[N], i: I32[M]) -> F64[N, M]:
    reveal_type(np.linalg.matmul(x, y))
    reveal_type(np.linalg.matmul(s, v))
    reveal_type(np.linalg.matmul(v, y))
    reveal_type(np.linalg.matmul(np.ones((2, 3)), np.ones((3, 4))))
    reveal_type(np.linalg.outer(v, u))
    reveal_type(np.linalg.outer(i, i))
    reveal_type(np.linalg.outer(np.ones(2), np.ones(3)))
    np.linalg.matmul(np.ones((2, 3)), np.ones((4, 5)))
    np.linalg.matmul(x, x)
    return np.linalg.matmul(x, y)


if __name__ == "__main__":
    print(np.linalg.matmul(np.ones((2, 3)), np.ones((3, 4))).shape, np.linalg.outer(np.ones(2), np.ones(3)).shape)
