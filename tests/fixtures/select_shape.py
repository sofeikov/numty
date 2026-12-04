"""np.select broadcasts every condition and choice; Python scalars promote weakly."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I8

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def picked(x: F64[N, K], w: F32[N, K], i: I8[N, K], v: F64[K]) -> F64[N, K]:
    reveal_type(np.select([x < 0, x > 1], [x, 2 * x]))
    reveal_type(np.select([w > 0, w < 0], [w, 1]))
    reveal_type(np.select([x > 0, x < 0], [1, -1]))
    reveal_type(np.select([i > 0], [i], default=np.nan))
    reveal_type(np.select([x > 0], [v]))
    reveal_type(np.select((w > 0, w < 0), (w, x), default=0.0))
    reveal_type(np.select([np.ones((2, 1)) > 0], [np.ones(3, np.float32)]))
    return np.select([x < 0], [x], default=0)


if __name__ == "__main__":
    a = np.arange(6.0).reshape(2, 3).astype(np.float32)
    print(np.select([a > 1, a < 1], [a, 1]).dtype, np.select([np.ones((2, 1)) > 0], [np.ones(3, np.float32)]).shape)
