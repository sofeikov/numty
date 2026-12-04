"""np.diagflat puts the flattened input on a diagonal of a square."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def squared(v: F64[K], x: F64[N, K], w: F32[K]) -> F64[K, K]:
    reveal_type(np.diagflat(v))
    reveal_type(np.diagflat(v, 2))
    reveal_type(np.diagflat(w, k=-1))
    reveal_type(np.diagflat(x))
    reveal_type(np.diagflat(np.ones((2, 3)), 1))
    reveal_type(np.diagflat(np.float64(3.0)))
    return np.diagflat(v)


if __name__ == "__main__":
    print(np.diagflat(np.ones((2, 3)), 1).shape, np.diagflat(np.float64(3.0)).shape)
