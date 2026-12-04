"""np.broadcast_shapes is the shape its arguments broadcast to."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def shapes(x: F64[N, K], v: F64[K], w: F32[N, 1], k: int) -> F64[N, K]:
    reveal_type(np.broadcast_shapes(x.shape, v.shape))
    reveal_type(np.broadcast_shapes(w.shape, v.shape))
    reveal_type(np.broadcast_shapes((2, 1), 3, (4, 1, 1)))
    reveal_type(np.broadcast_shapes(x.shape))
    reveal_type(np.broadcast_shapes((k, 3), (3,)))
    reveal_type(np.broadcast_shapes((2, 3), (4,)))
    rows, cols = np.broadcast_shapes(w.shape, v.shape)
    reveal_type(cols)
    return np.zeros(np.broadcast_shapes(w.shape, v.shape))


if __name__ == "__main__":
    print(np.broadcast_shapes((2, 1), 3, (4, 1, 1)))
