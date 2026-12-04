"""np.linalg.matrix_norm reduces the last two axes; vector_norm reduces `axis` (all of them by default)."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
B = TypeVar("B", bound=int)


def norms(x: F64[N, K], b: F32[B, N, K], i: I64[N, K], v: F64[N]) -> F32[B]:
    reveal_type(np.linalg.matrix_norm(x))
    reveal_type(np.linalg.matrix_norm(b))
    reveal_type(np.linalg.matrix_norm(b, keepdims=True))
    reveal_type(np.linalg.matrix_norm(i, ord="nuc"))
    reveal_type(np.linalg.matrix_norm(np.ones((2, 3), dtype=np.complex64)))
    reveal_type(np.linalg.vector_norm(x))
    reveal_type(np.linalg.vector_norm(b, axis=1))
    reveal_type(np.linalg.vector_norm(b, axis=(0, 1)))
    reveal_type(np.linalg.vector_norm(x, keepdims=True))
    reveal_type(np.linalg.vector_norm(i, axis=0, ord=3))
    reveal_type(np.linalg.matrix_norm(v))
    reveal_type(np.linalg.vector_norm(x, axis=2))
    return np.linalg.vector_norm(np.linalg.vector_norm(b, axis=-1), axis=-1)


if __name__ == "__main__":
    b = np.ones((2, 3, 4), dtype=np.float32)
    print(np.linalg.matrix_norm(b).shape, np.linalg.matrix_norm(b, keepdims=True).shape, np.linalg.matrix_norm(b).dtype)
    print(np.linalg.vector_norm(b, axis=1).shape, np.linalg.vector_norm(b, axis=(0, 1)).shape, np.linalg.vector_norm(b).shape)
