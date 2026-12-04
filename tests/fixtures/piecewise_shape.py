"""np.piecewise has x's shape and dtype, whatever the functions return."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def pieces(x: F64[N, K], w: F32[N], i: I32[N, K], m: Bool[N, K]) -> F64[N, K]:
    reveal_type(np.piecewise(x, [m], [1.0]))
    reveal_type(np.piecewise(w, [w > 0], [lambda t: t * 2, 0.0]))
    reveal_type(np.piecewise(i, [i > 2, i < 1], [1.5, 0, -1]))
    reveal_type(np.piecewise(np.ones((2, 3)), [np.ones((2, 3)) > 0], [0.0]))
    return np.piecewise(x, [x < 0, x >= 0], [lambda t: -t, lambda t: t])


if __name__ == "__main__":
    a = np.arange(6, dtype=np.int32).reshape(2, 3)
    print(np.piecewise(a, [a > 2], [1.5, 0]).shape, np.piecewise(a, [a > 2], [1.5, 0]).dtype)
