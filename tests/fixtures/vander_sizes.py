"""np.vander(x, N) is (len(x), N) in promote_types(x.dtype, int)."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def van(v: F64[N], w: F32[N], b: Bool[N], x: F64[N, K], k: K, t: int) -> F64[N, N]:
    reveal_type(np.vander(v, k))
    reveal_type(np.vander(v, N=x.shape[1], increasing=True))
    reveal_type(np.vander(v, 3))
    reveal_type(np.vander(v, t))
    reveal_type(np.vander(w))
    reveal_type(np.vander(b))
    np.vander(v, -1)
    return np.vander(w)


if __name__ == "__main__":
    v = np.ones(4, dtype=np.float32)
    print(np.vander(v).shape, np.vander(v).dtype, np.vander(v, 2).shape, np.vander(v > 0).dtype)
