"""np.linalg.diagonal and np.linalg.trace work on the last two axes; the batch axes stay."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
B = TypeVar("B", bound=int)


def diagonals(x: F64[N, N], b: F32[B, N, N], r: F64[N, K], i: I32[B, N, N], v: F64[N]) -> F32[B]:
    reveal_type(np.linalg.diagonal(x))
    reveal_type(np.linalg.diagonal(b))
    reveal_type(np.linalg.diagonal(np.ones((2, 3, 4)), offset=1))
    reveal_type(np.linalg.diagonal(r))
    reveal_type(np.linalg.trace(x))
    reveal_type(np.linalg.trace(b))
    reveal_type(np.linalg.trace(i, offset=1))
    reveal_type(np.linalg.diagonal(v))
    reveal_type(np.linalg.trace(b, dtype=np.float64))
    return np.linalg.trace(b)


if __name__ == "__main__":
    print(np.linalg.diagonal(np.ones((2, 3, 4)), offset=1).shape, np.linalg.trace(np.ones((2, 3, 3), dtype=np.int32)).dtype)
