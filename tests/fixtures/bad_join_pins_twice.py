"""concatenate, stack: one named size that the items need to be two literals."""
from typing import TypeVar

import numpy as np
from numty import F32, F64, I64

M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def f(a: I64[M, M, 3], b: F32[2, K, M], c: F64[M, 2], d: F64[3, M]) -> None:
    np.concatenate((a, b), axis=1)  # E: M is 2 on axis 0 and 3 on axis 2
    np.stack((c, d))  # E: M is 3 on axis 0 and 2 on axis 1
    reveal_type(np.concatenate((c, d), axis=0))  # M is 2 only
    reveal_type(np.concatenate((c, d), axis=1))  # M is 3 only
