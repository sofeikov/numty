"""Two union variables that one condition makes pair place by place, and those of two conditions keep each pair."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)


def solved(A: F64[N, N], b: F64[N], skip: bool, first: int) -> None:
    M = A[1:, 1:] if skip else A
    v = b[1:] if skip else b
    reveal_type(np.linalg.solve(M, v))
    np.linalg.lstsq(M, v)
    np.append(M, v[:, None], axis=1)
    np.trapezoid(M, v)
    M.clip(v, None)
    M[v.argsort()]
    M + v
    P = A[1:, 1:] if first > 0 else A
    q = b[1:] if first > 0 else b
    np.linalg.solve(P, q)


def masked(X: F64[N, N], y: F64[N], m: "np.ndarray[tuple[N], np.dtype[np.bool_]] | None") -> None:
    A = X[m] if m is not None else X
    b = y[m] if m is not None else y
    reveal_type(np.linalg.lstsq(A, b, rcond=None)[0])


def clipped(x: F64[N, 3], whole: bool, low: bool) -> None:
    p = x if whole else x[0]
    reveal_type(p.clip(x[0] if low else x, None))
    lo = x[0] if low else x
    reveal_type(p.clip(lo, None))
    reveal_type(p.clip(lo, lo))


for flag in (True, False):
    solved(np.eye(5), np.arange(5.0), flag, int(flag))
masked(np.eye(3), np.ones(3), np.arange(3) > 0)
masked(np.eye(3), np.ones(3), None)
clipped(np.ones((4, 3)), False, True)
