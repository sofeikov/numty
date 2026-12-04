"""np.unwrap keeps the shape; float dtypes stay, integer and bool samples give float64."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def phases(x: F64[N, K], w: F32[N], i: I32[N, K], b: Bool[N]) -> F64[N, K]:
    reveal_type(np.unwrap(x))
    reveal_type(np.unwrap(w, discont=1.0))
    reveal_type(np.unwrap(x, axis=0, period=np.pi))
    reveal_type(np.unwrap(i, axis=0))
    reveal_type(np.unwrap(b))
    reveal_type(np.unwrap(np.zeros((2, 3), np.float16)))
    reveal_type(np.unwrap(i, period=6))
    reveal_type(np.unwrap(x, axis=2))
    return np.unwrap(x, axis=-2)


if __name__ == "__main__":
    a = np.zeros((2, 3), np.int32)
    print(np.unwrap(a, axis=0).shape, np.unwrap(a).dtype, np.unwrap(np.zeros(3, np.float32), period=np.pi).dtype)
