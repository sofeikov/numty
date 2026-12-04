"""A names report on a stack of three arrays stands alone (issue 409)."""

from typing import TypeVar

import numpy as np

from numty import F64

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)


def gain(K: F64[M, N], v: F64[M], w: F64[N]) -> None:
    n = K.shape[1]
    np.hstack([K, np.eye(n), -K])  # E: M and N
    np.vstack([K, np.eye(K.shape[0]), -K])  # E: N and M
    np.stack([K, np.eye(n), -K])  # E: M and N
    np.column_stack([v, w, v])  # E: M and N
    np.dstack([K, np.eye(n), -K])  # E: M and N
    reveal_type(np.hstack([K, K, -K]))
