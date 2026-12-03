"""`np.add.at(a, idx, b)` is checked as `a[idx] += b` (issue 421)."""

from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def accumulate(obs: F64[K, M], idx: I64[N], post: F64[N, K], w: F64[N, 3]) -> None:
    np.add.at(obs.T, idx, post)
    np.add.at(obs, idx, 1.0)
    np.negative.at(obs, idx)
    np.add.at(obs, idx, post)  # E: K and M are different names
    np.maximum.at(obs, 0, w)  # E: (N, 3) into (M,)


c = np.zeros((4, 3))
np.add.at(c, [0, 1], np.ones((2, 3)))
np.add.at(c, [0, 1], np.ones((2, 5)))  # E: (2, 5) into (2, 3)
np.add.at(c, 7, 1.0)  # E: index 7
