"""Two union variables of two conditions: each member of one can meet each member of the other."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def flags(x: F64[N, 3], a: bool, b: bool) -> None:
    p = x if a else x[0]
    lo = x[0] if b else x
    p.clip(lo, None)[0, 1]  # E: numty-axis


def two(A: F64[5, 5], b: F64[5], a: bool, c: bool) -> None:
    M = A[1:, 1:] if a else A
    v = b[1:] if c else b
    np.linalg.solve(M, v)  # E: numty-shape
    np.linalg.lstsq(M, v)  # E: numty-shape
    np.append(M, v[:, None], axis=1)  # E: numty-shape
    np.trapezoid(M, v)  # E: numty-shape
    M.clip(v, None)  # E: numty-broadcast
    M[v.argsort()]  # E: numty-axis


def two_blocks(A: F64[5, 5], b: F64[5], a: bool, c: bool) -> None:
    if a:
        A = A[1:, 1:]
    if c:
        b = b[1:]
    np.linalg.solve(A, b)  # E: numty-shape


def one_block(A: F64[5, 5], b: F64[5], a: bool) -> None:
    if a:
        A = A[1:, 1:]
        b = b[2:]
    np.linalg.solve(A, b)  # E: numty-shape
