"""np.logspace and np.geomspace give (num,), as np.linspace does."""

from typing import Literal, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def spaces(v: F64[N], x: F64[N, K], n: N, t: int) -> F64[Literal[5]]:
    reveal_type(np.logspace(0, 1, n))
    reveal_type(np.logspace(0, 1, x.shape[1], base=2))
    reveal_type(np.logspace(0, 1, 4, True, 2j))
    reveal_type(np.logspace(0, 1))
    reveal_type(np.logspace(0, 1, 3, base=v))
    reveal_type(np.logspace(0, 1, t))
    reveal_type(np.geomspace(1, 10, n))
    reveal_type(np.geomspace(1, 10j, 3))
    reveal_type(np.geomspace(1, 10, 3, True, np.float32))
    np.geomspace(1, 10, -1)
    return np.logspace(0, 1, 5)


if __name__ == "__main__":
    x = np.ones((4, 3))
    print(np.logspace(0, 1, x.shape[1], base=2).shape, np.geomspace(1, 10j, 3).dtype, np.logspace(0, 1).shape)
