"""np.i0 keeps the shape; float dtypes stay, integer and bool input gives float64."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def bessel(x: F64[N, K], w: F32[N], i: I32[N, K], b: Bool[N]) -> F64[N, K]:
    reveal_type(np.i0(x))
    reveal_type(np.i0(w))
    reveal_type(np.i0(i))
    reveal_type(np.i0(b))
    reveal_type(np.i0(np.ones((2, 3), np.float16)))
    return np.i0(i)


if __name__ == "__main__":
    print(np.i0(np.ones((2, 3), np.int32)).dtype, np.i0(np.ones(3, np.float32)).dtype, np.i0(np.ones((2, 3))).shape)
