"""np.ediff1d flattens, then differences: (size-1,) in the input's dtype."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, Bool

N = TypeVar("N", bound=int)


def steps(v: F64[N], w: F32[N], b: Bool[N]) -> F64[N]:
    reveal_type(np.ediff1d(v))
    reveal_type(np.ediff1d(w))
    reveal_type(np.ediff1d(np.ones((2, 3))))
    reveal_type(np.ediff1d(np.ones(0)))
    reveal_type(np.ediff1d(v, to_begin=0.0))
    reveal_type(np.ediff1d(b))
    return np.concatenate([[0.0], np.ediff1d(v)])


if __name__ == "__main__":
    v = np.arange(5.0)
    print(np.ediff1d(v).shape, np.ediff1d(np.ones((2, 3))).shape, np.ediff1d(np.ones(0)).shape)
