"""np.tile with a repeat count that is a size (issue 418)."""
from typing import TypeVar

import numpy as np
from numty import F64

K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def f(a: F64[M, M], v: F64[M], col: F64[K, 1], k: K, j: int) -> None:
    m = a.shape[0]
    reveal_type(np.tile(v, (4, 1)))
    reveal_type(np.tile(v, (k, 1)))
    reveal_type(np.tile(a, (k, 1, 1)))
    reveal_type(np.tile(v, (col.shape[0], 1)))
    reveal_type(np.tile(col, (1, m)))
    reveal_type(np.tile(col, (1, a.shape[1])))
    reveal_type(np.tile(v, (k, 2)))
    reveal_type(np.tile(v, (k, m)))
    reveal_type(np.tile(v, k))
    reveal_type(np.tile(v, (j, 1)))  # a plain int is still unknown


def distribute(tied_cv: F64[M, M], n_components: K) -> F64[K, M]:
    return np.tile(np.diag(tied_cv), (n_components, 1))


def spherical(cv: F64[K, M]) -> F64[K, M]:
    return np.tile(cv.mean(1)[:, None], (1, cv.shape[1]))
