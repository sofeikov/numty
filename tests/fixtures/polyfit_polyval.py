"""np.polyfit gives deg+1 coefficients; np.polyval has the shape of x."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def fit(v: F64[N], v32: F32[N], x: F64[N, K], p32: F32[K], d: K, t: int) -> F64[N]:
    reveal_type(np.polyfit(v, v, 3))
    reveal_type(np.polyfit(v, x, 2))
    reveal_type(np.polyfit(v, v, d))
    reveal_type(np.polyfit(v, v, t))
    reveal_type(np.polyfit(v, v, 2, cov=True))
    reveal_type(np.polyval(p32, v32))
    reveal_type(np.polyval(p32, x))
    return np.polyval(np.polyfit(v, v, 3), v)


if __name__ == "__main__":
    v = np.arange(6.0)
    x = np.ones((6, 2))
    print(np.polyfit(v, x, 2).shape, np.polyval(np.polyfit(v, v, 3), v).shape, np.polyval(np.ones(3, np.float32), x).dtype)
