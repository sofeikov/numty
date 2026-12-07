"""linalg.solve of a matrix with an `int` axis (issue 406)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def solves(ct: F64[N, int], b: F64[N], bi: F64[int, M], sq: F64[int, int], pmat: F64[N, N]) -> None:
    reveal_type(np.linalg.solve(ct, pmat))  # line 13: (N, N), as `a` is square
    reveal_type(np.linalg.solve(ct, b))  # (N,)
    reveal_type(np.linalg.solve(ct, bi))  # line 15: (N, M)
    reveal_type(np.linalg.solve(sq, pmat))  # (N, N)
    reveal_type(np.linalg.solve(sq, sq))  # line 17: (int, int)


def other_rows(ct: F64[N, int], bad: F64[M, N], tc: F64[int, N]) -> None:
    np.linalg.solve(ct, bad)  # E: N and M
    np.linalg.solve(tc, bad)  # E: N and M


def acker(ct: F64[N, int], pmat: F64[N, N]) -> F64[1, N]:
    gain = np.linalg.solve(ct, pmat)
    return gain[-1:, :]  # the last row


def acker_last_column(ct: F64[N, int], pmat: F64[N, N]) -> F64[1, N]:
    gain = np.linalg.solve(ct, pmat)
    return gain[:, -1:]  # E: the last column (N, 1), not the last row


if __name__ == "__main__":
    ct, pmat = np.eye(3) * 2.0, np.ones((3, 3))
    print(np.linalg.solve(ct, pmat).shape, acker(ct, pmat).shape, acker_last_column(ct, pmat).shape)
