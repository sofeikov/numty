"""a.nonzero() is np.nonzero(a)."""
from typing import TypeVar

import numpy as np

from numty import Bool, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def f(m: Bool[N, K], v: F64[N], z: F64[()]) -> None:
    reveal_type(m.nonzero())
    reveal_type(v.nonzero())
    (idx,) = v.nonzero()
    reveal_type(v[idx])
    z.nonzero()  # E: numpy raises on 0-d


m = np.array([[True, False], [False, True]])
r, c = m.nonzero()
print(r.shape, r.dtype)
