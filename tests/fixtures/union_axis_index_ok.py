"""An axis whose size is a union (`int | M`) keeps the other axes when indexed (issue 408)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
T = TypeVar("T", bound=int)


def step(x: F64[N, T], B: F64[N, M], one_input: bool) -> None:
    ninputs = 1 if one_input else B.shape[1]
    xout = np.empty((x.shape[0], ninputs, x.shape[1]))
    reveal_type(xout[:, 0, :])
    reveal_type(xout[0])
    reveal_type(xout.T)
    xout[:, 0, :] = x
