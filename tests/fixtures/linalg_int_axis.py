"""linalg.norm and linalg.solve of an array with an `int` axis (issues 406, 413)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
B = TypeVar("B", bound=int)


def norms(x: F64[B, N], v: F64[N, int]) -> None:
    reveal_type(np.linalg.norm(x @ v, axis=-1))
    reveal_type(np.linalg.norm(x @ v, axis=0))
    reveal_type(np.linalg.norm(x @ v))


def solves(ct: F64[N, int], b: F64[N], bi: F64[int, M], sq: F64[int, int], bad: F64[M, N], pmat: F64[N, N]) -> None:
    reveal_type(np.linalg.solve(ct, pmat))
    reveal_type(np.linalg.solve(ct, b))
    reveal_type(np.linalg.solve(ct, bi))
    reveal_type(np.linalg.solve(sq, pmat))
    reveal_type(np.linalg.solve(sq, sq))
    np.linalg.solve(ct, bad)  # E: N and M


def acker(ct: F64[N, int], pmat: F64[N, N]) -> F64[1, N]:
    gain = np.linalg.solve(ct, pmat)
    return gain[:, -1:]  # E: the last column (N, 1), not the last row
