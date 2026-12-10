"""Issue #306: consistent `int` count expressions in builders pass at annotated locals and returns."""
from typing import Generic, TypeVar

import numpy as np
from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
S = TypeVar("S", bound=int)
K = TypeVar("K", bound=int)


class Filter(Generic[N, M]):
    def __init__(self, dim_x: int, dim_z: int) -> None:
        self._dim_x = dim_x
        self._dim_z = dim_z
        self.x: F64[N] = np.zeros(dim_x)
        self.K: F64[N, M] = np.zeros((dim_x, dim_z))
        self.Wc: F64["2*N+1"] = np.full(2 * dim_x + 1, 0.5)

    def sigmas(self) -> F64["2*N+1", N]:
        n = self._dim_x
        out: F64["2*N+1", N] = np.zeros((2 * n + 1, n))
        return out

    def covs(self, steps: F64[S]) -> F64[S, N, N]:
        z_n = len(steps)
        out: F64[S, N, N] = np.zeros((z_n, self._dim_x, self._dim_x))
        return out


def aliases(n: int, xs: list[float], x: F64[N], data: F64[int, int]) -> None:
    a = n
    m1: F64[N, N] = np.zeros((a, n))
    k = len(xs)
    m2: F64[N, N] = np.zeros((k, len(xs)))
    m3: F64[N, N] = np.zeros((n, len(x)))
    m4: F64[N, N] = np.zeros((data.shape[0], data.shape[0]))
    m5: F64[N, N] = np.eye(n)
    _ = (m1, m2, m3, m4, m5)


def union_target(a: int, b: int) -> F64[N, N] | F64[N, M]:
    return np.zeros((a, b))


def reshape_neg1(x: F64[int], n: int) -> F64[N, N]:
    return x.reshape(-1, n)


def cond_zero(y: F64["N+1", N], flag: bool) -> F64["N+1", N]:
    return y if flag else np.zeros((0, 0))


def free_return(n: int) -> F64["2*K+1", K]:
    return np.zeros((2 * n + 1, n))


def guarded_same_count(a: int, x: F64[N], y: F64[M]) -> F64[N, M]:
    if x.shape[0] == 1 and y.shape[0] == 1:
        return np.zeros((a, a))
    return np.zeros((x.shape[0], y.shape[0]))


def unannotated_rebind(a: int, b: int, flag: bool) -> F64[int]:
    if flag:
        w = np.ones(a)
    else:
        w = np.ones(b)
    return w
