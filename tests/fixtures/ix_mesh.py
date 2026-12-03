"""np.ix_ gives an open mesh, so indexing with it has a shape (issue 412)."""
from typing import TypeVar

import numpy as np

from numty import Arr, F64, I64, Intp

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def f(a: F64[N, N], s: I64[M], r: Intp[K], keep: Arr[np.bool_, N]) -> F64[M, M]:
    reveal_type(np.ix_(s, r))
    reveal_type(a[np.ix_(s, r)])
    reveal_type(a[np.ix_(s, s)])
    reveal_type(np.ix_(keep, keep))
    return a[np.ix_(s)]  # E: rows only, (M, N)


print([m.shape for m in np.ix_(np.arange(2), np.arange(3))])
