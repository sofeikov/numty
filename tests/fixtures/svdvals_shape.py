"""np.linalg.svdvals is svd(a, compute_uv=False): (..., min(M, N)) in the real dtype."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
B = TypeVar("B", bound=int)


def singular_values(x: F64[N, K], b: F32[B, N, K], i: I64[N, N], v: F64[N]) -> F64[N]:
    reveal_type(np.linalg.svdvals(x))
    reveal_type(np.linalg.svdvals(b))
    reveal_type(np.linalg.svdvals(i))
    reveal_type(np.linalg.svdvals(np.ones((3, 4))))
    reveal_type(np.linalg.svdvals(np.ones((2, 3), dtype=np.complex64)))
    reveal_type(np.linalg.svdvals(v))
    return np.linalg.svdvals(i)


if __name__ == "__main__":
    print(np.linalg.svdvals(np.ones((3, 4))).shape, np.linalg.svdvals(np.ones((5, 2, 3), dtype=np.complex64)).dtype)
