"""A slice bound that is another axis's size is assumed inside the axis (issue 407)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
P = TypeVar("P", bound=int)
S = TypeVar("S", bound=int)


def split(E: F64[M, "P+S"], D1: F64[P, M], x: F64[M]) -> None:
    p, m = D1.shape[0], D1.shape[1]
    reveal_type(E[:, :p])
    reveal_type(E[:, p:])
    reveal_type(E[:, :m])
    reveal_type(x[p:m])
    reveal_type(x[m:p])


def append(B1: F64[N, M], B2: F64[S, P]) -> F64["N+S", "M+P"]:
    n, m = B1.shape[0], B1.shape[1]
    B = np.zeros((n + B2.shape[0], m + B2.shape[1]))
    B[:n, :m] = B1
    B[n:, m:] = B2
    reveal_type(B[m:, n:])
    return B
