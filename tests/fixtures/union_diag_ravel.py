"""np.diag and np.ravel of a union answer per member (issue 414)."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def f(d: F64[N] | F64[N, N], u: F64[K] | F64[K, M]) -> None:
    reveal_type(np.diag(d))
    reveal_type(np.ravel(u))
    reveal_type(np.ravel(u)[:, np.newaxis])


def wrong(d: F64[N] | F64[N, N]) -> F64[N]:
    return np.diag(d)  # E: (N, N) is a member
