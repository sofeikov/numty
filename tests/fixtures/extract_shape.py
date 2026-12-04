"""np.extract is 1-D in arr's dtype; a mask variable gives the count arr[mask] has."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def picks(x: F64[N, K], w: F32[N], m: Bool[N, K]) -> None:
    keep = x > 0
    reveal_type(np.extract(keep, x))
    reveal_type(np.extract(keep, x) - x[keep])
    reveal_type(np.extract(m, x))
    reveal_type(np.extract(w > 0, w))
    reveal_type(np.extract(np.ones(3) > 0, np.arange(3, dtype=np.int32)))


if __name__ == "__main__":
    a = np.arange(6.0).reshape(2, 3)
    print(np.extract(a > 2, a).shape, np.extract(a > 2, a).dtype)
