"""np.trapezoid integrates y along `axis`: y's shape without that axis."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def integrals(v: F64[N], t: F64[N], x: F64[N, K], w: F32[N, K], i: I64[N], b: Bool[N]) -> F64[N]:
    reveal_type(np.trapezoid(v))
    reveal_type(np.trapezoid(x))
    reveal_type(np.trapezoid(x, axis=0))
    reveal_type(np.trapezoid(w))
    reveal_type(np.trapezoid(w, dx=0.5))
    reveal_type(np.trapezoid(i))
    reveal_type(np.trapezoid(b))
    reveal_type(np.trapezoid(v, t))
    reveal_type(np.trapezoid(w, x))
    reveal_type(np.trapezoid(np.ones((2, 3, 4)), axis=1))
    reveal_type(np.trapezoid(np.ones(4, dtype=np.complex64)))
    reveal_type(np.trapezoid(w, dx=np.float64(0.5)))
    reveal_type(np.trapezoid(v, np.ones(3)))
    reveal_type(np.trapezoid(x, axis=2))
    return np.trapezoid(x, axis=1)


if __name__ == "__main__":
    x = np.ones((3, 4), dtype=np.float32)
    print(np.trapezoid(x).shape, np.trapezoid(x, axis=0).shape, np.trapezoid(np.ones((2, 3, 4)), axis=1).shape)
    print(np.trapezoid(x).dtype, np.trapezoid(np.arange(4)).dtype, np.trapezoid(x, np.ones((3, 4))).dtype)
