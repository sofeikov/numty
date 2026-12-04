"""np.linalg.matrix_rank is one rank per matrix: the batch axes, in int64."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
B = TypeVar("B", bound=int)


def ranks(x: F64[N, K], b: F32[B, N, K], i: I64[N, N], v: F64[N]) -> I64[B]:
    reveal_type(np.linalg.matrix_rank(x))
    reveal_type(np.linalg.matrix_rank(b))
    reveal_type(np.linalg.matrix_rank(i, tol=1e-3))
    reveal_type(np.linalg.matrix_rank(np.ones((2, 3, 4, 5))))
    reveal_type(np.linalg.matrix_rank(v))
    reveal_type(np.linalg.matrix_rank(np.ones((3, 3), dtype=np.float16)))
    return np.linalg.matrix_rank(b)


if __name__ == "__main__":
    print(np.linalg.matrix_rank(np.ones((3, 4))).dtype, np.linalg.matrix_rank(np.ones((2, 3, 4, 5))).shape)
