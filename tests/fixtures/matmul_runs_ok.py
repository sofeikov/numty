"""`(*Ts, K)` times a vector or a matrix, and sizes that are one size spelled twice (issue 595)."""
from typing import TypeVar, TypeVarTuple, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


def dot(x: F64[*Ts, K], w: F64[K]) -> F64[*Ts]:
    reveal_type(x @ w)
    return np.matmul(x, w)


def project(x: F64[*Ts, K], w: F64[K, M]) -> F64[*Ts, M]:
    reveal_type(x @ w)
    return np.matmul(x, w)


def project_after(x: F64[N, *Ts, K], w: F64[K, M]) -> F64[N, *Ts, M]:
    return x @ w


def dot_after(x: F64[N, *Ts, K], w: F64[K]) -> F64[N, *Ts]:
    return x @ w


def literal(x: F64[*Ts, K], w: F64[4, M], n: int) -> None:
    # K may be 4; an `int` size is taken to fit.
    reveal_type(x @ w)
    reveal_type(x @ np.zeros((n, 5)))


def not_solved(x: F64[*Ts, K], y: F64[*Ts, K], w: F64[N, K, M]) -> None:
    # The rank of the result depends on the length of *Ts.
    reveal_type(x @ y)
    reveal_type(x @ w)


def halves(x: F64[N]) -> F64[N]:
    # (N+1)//2 + N//2 is N.
    joined = np.concatenate([x[::2], x[1::2]])
    reveal_type(joined)
    return joined + x


def thirds(x: F64[N, M]) -> F64[N, M]:
    return np.concatenate([x[::3], x[1::3], x[2::3]])


def written(x: F64["(N+1)//2+N//2"]) -> F64[N]:
    return x


def extremes(n: N, m: M) -> None:
    # n*n + 1 - 2*n is (n-1)**2, never below 0.
    reveal_type(np.zeros(max(n * n + 1, 2 * n)))
    reveal_type(np.zeros(min(n, n // 2 + (n + 1) // 2)))
    reveal_type(np.zeros(max(n, m)))


def open_pairs(x: F64[M, M, 2, N], y: F64[3, 5, 4, 6], a: F64[N, K], b: F64[3, M]) -> None:
    # Runs at M = 1, N = 4; and at K = 3.
    x @ y
    reveal_type(a @ b)


def broadcast_squares(x: F64["N*N"], y: F64["2*N+1"]) -> None:
    # Never equal, but one of them is 1 at N = 0 and at N = 1.
    x + y


if __name__ == "__main__":
    a = np.ones((2, 3, 4))
    print(dot.__name__, np.matmul(a, np.ones(4)).shape, np.matmul(a[0, 0], np.ones(4)).shape)
    print(project.__name__, np.matmul(a, np.ones((4, 5))).shape, np.matmul(a[0, 0], np.ones((4, 5))).shape)
    for n in range(5):
        x = np.arange(float(n))
        assert np.concatenate([x[::2], x[1::2]]).shape == (n,)
        assert np.concatenate([x[::3], x[1::3], x[2::3]]).shape == (n,)
    print((np.ones((1, 1, 2, 4)) @ np.ones((3, 5, 4, 6))).shape)
    print(np.ones(4) @ np.ones(4), (np.ones(1) + np.ones(3)).shape, (np.ones(0) + np.ones(1)).shape)
