"""np.linalg.multi_dot is matmul folded over its arrays; 1-D ends are a row and a column."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)
P = TypeVar("P", bound=int)


def chain(a: F64[N, K], b: F64[K, M], c: F64[M, P], v: F64[K], w: F64[P], f: F32[N, K], i: I32[K, M]) -> F64[N, P]:
    reveal_type(np.linalg.multi_dot([a, b, c]))
    reveal_type(np.linalg.multi_dot([v, b, c]))
    reveal_type(np.linalg.multi_dot([a, b, c, w]))
    reveal_type(np.linalg.multi_dot([v, b, c, w]))
    reveal_type(np.linalg.multi_dot([f, i]))
    reveal_type(np.linalg.multi_dot((a, b)))
    reveal_type(np.linalg.multi_dot([np.ones((2, 3)), np.ones((3, 4)), np.ones(4)]))
    np.linalg.multi_dot([np.ones((2, 3)), np.ones((4, 5)), np.ones(5)])
    np.linalg.multi_dot([a, b, b])
    return np.linalg.multi_dot([a, b, c])


if __name__ == "__main__":
    print(np.linalg.multi_dot([np.ones((2, 3)), np.ones((3, 4)), np.ones(4)]).shape)
