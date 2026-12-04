"""cumsum, cumprod and cumulative_sum with dtype= keep the accumulated shape."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F64 = np.ndarray[tuple[N, K], np.dtype[np.float64]]
I64 = np.ndarray[tuple[N], np.dtype[np.int64]]
F32 = np.ndarray[tuple[N, K], np.dtype[np.float32]]


def acc(a: F64[N, K], i: I64[N]) -> None:
    reveal_type(np.cumsum(i, dtype=np.float32))
    reveal_type(np.cumsum(a, axis=0, dtype=np.float32))
    reveal_type(np.cumsum(a, dtype=np.float32))
    reveal_type(a.cumsum(dtype=np.float32))
    reveal_type(np.cumprod(a, axis=1, dtype="float32"))
    reveal_type(np.nancumsum(a, axis=0, dtype=np.float32))
    reveal_type(np.cumulative_sum(a, axis=0, dtype=np.float32))
    reveal_type(np.cumulative_prod(i, dtype=float))
    wrong: F32[K, N] = np.cumsum(a, axis=0, dtype=np.float32)  # E: (N, K), not (K, N)


if __name__ == "__main__":
    a = np.ones((2, 3))
    i = np.arange(4)
    r1 = np.cumsum(i, dtype=np.float32)
    r2 = np.cumsum(a, axis=0, dtype=np.float32)
    r3 = np.cumsum(a, dtype=np.float32)
    r4 = np.cumulative_prod(i, dtype=float)
    print(r1.shape, r1.dtype, r2.shape, r2.dtype, r3.shape, r4.dtype)
