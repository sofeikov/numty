"""np.choose broadcasts its index array and its choices; Python scalars promote weakly."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def chosen(i: I64[N, K], x: F64[N, K], w: F32[N, K], v: F64[K], s: F64[N, N, K]) -> F64[N, K]:
    reveal_type(np.choose(i, [x, 2 * x]))
    reveal_type(np.choose(i, [w, 1.0]))
    reveal_type(np.choose(i, (x, v)))
    reveal_type(np.choose(i > 0, [w, w]))
    reveal_type(np.choose(i, [1, 2]))
    reveal_type(np.choose(i, s))
    reveal_type(np.choose(np.zeros((2, 1), np.int64), [np.ones(3, np.float32), np.ones((2, 1))]))
    return np.choose(i, [x, v])


if __name__ == "__main__":
    a = np.zeros((2, 1), np.int64)
    print(np.choose(a, [np.ones(3, np.float32), np.ones((2, 1))]).shape, np.choose(a, [np.ones(3, np.float32), 1.0]).dtype)
