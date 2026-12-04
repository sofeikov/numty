"""np.repeat with a count that is a size multiplies, as np.tile does."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def rep(a: F64[1], c: F64[N], x: F64[N, K], n: K, t: int) -> F64[K]:
    reveal_type(np.repeat(a, n))
    reveal_type(np.repeat(c, n))
    reveal_type(c.repeat(n))
    reveal_type(np.repeat(x, n, axis=0))
    reveal_type(x.repeat(x.shape[0], axis=1))
    reveal_type(np.repeat(c, t))
    return np.repeat(a, n)


if __name__ == "__main__":
    x = np.ones((2, 3))
    print(np.repeat(x, 3, axis=0).shape, x.repeat(x.shape[0], axis=1).shape, np.repeat(np.ones(2), 3).shape)
