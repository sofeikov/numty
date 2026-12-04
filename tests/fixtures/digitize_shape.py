"""np.digitize(x, bins) has the shape of x, in int64."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def bucket(v: F64[N], w: F64[K], x: F32[N, K], b2: F64[N, K]) -> I64[N, K]:
    reveal_type(np.digitize(v, w))
    reveal_type(np.digitize(x, [0.0, 0.5, 1.0], right=True))
    reveal_type(np.digitize(1.5, w))
    reveal_type(np.digitize(v, b2))
    return np.digitize(x, w)


if __name__ == "__main__":
    x = np.ones((2, 3), dtype=np.float32)
    print(np.digitize(x, np.arange(4.0)).shape, np.digitize(x, np.arange(4.0)).dtype)
