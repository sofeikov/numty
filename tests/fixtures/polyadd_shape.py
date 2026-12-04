"""np.polyadd and np.polysub have as many coefficients as the longer polynomial."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I8, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def summed(v: F64[N], w: F32[N], i: I8[N], c: F64[K], b: Bool[N]) -> F64[N]:
    reveal_type(np.polyadd(v, v))
    reveal_type(np.polyadd(w, i))
    reveal_type(np.polysub(v, w))
    reveal_type(np.polyadd(np.ones(2, np.float32), np.ones(4, np.int64)))
    reveal_type(np.polysub(np.ones(5), np.ones(3)))
    reveal_type(np.polyadd(b, b))
    reveal_type(np.polyadd(v, c))
    return np.polysub(v, i)


if __name__ == "__main__":
    print(np.polyadd(np.ones(2, np.float32), np.ones(4, np.int64)).shape, np.polysub(np.ones(5), np.ones(3)).shape)
