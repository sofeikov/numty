"""a.choose(choices) is np.choose(a, choices)."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def chosen(i: I64[N, K], x: F64[N, K], w: F32[N, K], v: F64[K], s: F64[N, N, K]) -> F64[N, K]:
    reveal_type(i.choose([x, 2 * x]))
    reveal_type(i.choose((x, v)))
    reveal_type((i > 0).choose([w, w]))
    reveal_type(i.choose([1, 2]))
    reveal_type(i.choose(s))
    reveal_type(np.zeros((2, 1), np.int64).choose([np.ones(3, np.float32), np.ones((2, 1), np.float32)]))
    reveal_type(x.choose([x, x]))
    return i.choose([x, v])


if __name__ == "__main__":
    a = np.zeros((2, 1), np.int64)
    print(a.choose([np.ones(3, np.float32), np.ones((2, 1), np.float32)]).shape, a.choose([np.ones(3), np.ones(3)]).dtype)
