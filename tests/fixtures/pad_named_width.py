"""np.pad with a width that is a size adds it, as a concatenation does."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def widths(v: F64[N], x: F64[N, K], k: K, t: int) -> F64[N, K]:
    reveal_type(np.pad(v, (0, k)))
    reveal_type(np.pad(v, k))
    reveal_type(np.pad(x, ((0, 0), (k, 1))))
    reveal_type(np.pad(v, (2, x.shape[1])))
    reveal_type(np.pad(v, (0, t)))
    return np.pad(x, ((0, 0), (0, k)))


if __name__ == "__main__":
    x = np.ones((2, 3))
    print(np.pad(np.ones(2), (0, 3)).shape, np.pad(x, ((0, 0), (3, 1))).shape)
