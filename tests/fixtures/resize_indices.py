"""np.resize is new_shape in a's dtype; np.indices is (len(dims), *dims)."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def shaped(v: F32[N], x: F64[N, K], n: N, t: int) -> F32[N, K]:
    reveal_type(np.resize(v, (2, 3)))
    reveal_type(np.resize(x, (n, 3)))
    reveal_type(np.resize(v, n))
    reveal_type(np.resize(v, (t, 3)))
    reveal_type(np.indices(x.shape))
    reveal_type(np.indices((n, 3), dtype=np.float32))
    reveal_type(np.indices(()))
    reveal_type(np.indices((2, 3), sparse=True)[0])
    np.resize(v, (-1, 2))
    return np.resize(v, x.shape)


if __name__ == "__main__":
    x = np.ones((4, 3))
    v = np.ones(3, dtype=np.float32)
    print(np.resize(v, x.shape).shape, np.resize(v, x.shape).dtype, np.indices(x.shape).shape, np.indices(()).shape)
