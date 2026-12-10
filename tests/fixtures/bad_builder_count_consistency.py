"""Issue #306: inconsistent `int` count expressions in builders against declared shapes."""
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
        self.Wc: F64["2*N+1"] = np.full(2 * dim_x, 0.5)  # E: numty-shape (1-D parity)
        self.K: F64[N, M] = np.zeros((dim_x, dim_x))  # E: numty-names (equates N and M)

    def sigmas(self) -> F64["2*N+1", N]:
        n = self._dim_x
        out: F64["2*N+1", N] = np.zeros((2 * n, n))  # E: numty-shape (m09)
        return out

    def covs(self, steps: F64[S]) -> F64[S, N, N]:
        z_n = len(steps)
        out: F64[S, N, N] = np.zeros((z_n, self._dim_x, self._dim_z))  # E: numty-names (m32)
        return out


def contradictions(n: int, x: F64[int], items: list[float]) -> None:
    a: F64["2*N+1", N] = np.zeros((2 * n, n))  # E: numty-shape
    b: F64["N+1", N] = np.zeros((n, n + 1))  # E: numty-shape (transposed)
    c: F64[N, N] = np.zeros((n, n + 1))  # E: numty-shape (off by one)
    d: F64[N, "N+1"] = np.eye(n)  # E: numty-shape (square eye)
    e: F64["2*N+1", N] = x.reshape(2 * n, n)  # E: numty-shape (reshape)
    f: F64["2*N+1", N] = np.zeros((2 * len(items), len(items)))  # E: numty-shape (len)
    g: F64["2*N+1", N]
    g = np.zeros((2 * n, n))  # E: numty-shape (pre-declared local)
    _ = (a, b, c, d, e, f, g)


def ret_free(n: int) -> F64["2*K+1", K]:
    return np.zeros((2 * n, n))  # E: numty-shape (free return name)


def ret_via_local(n: int) -> F64["2*N+1", N]:
    out = np.zeros((2 * n, n))  # E: numty-shape (returned plain local)
    return out


def ret_tuple(n: int) -> tuple[F64["2*N+1", N], F64[N]]:
    return np.zeros((2 * n, n)), np.zeros(n)  # E: numty-shape (tuple return)


def names_mismatches(a: int, b: int, xs: list[float], ys: list[float], data: F64[int, int]) -> None:
    m1: F64["2*N+1", N] = np.zeros((2 * a + 1, b))  # E: numty-names
    m2: F64[N, N] = np.zeros((len(xs), len(ys)))  # E: numty-names
    m3: F64[N, N] = np.zeros((data.shape[0], data.shape[1]))  # E: numty-names
    m4: F64[N, N] = np.eye(a, b)  # E: numty-names
    m5: F64[K, K] = np.zeros((a, b))  # E: numty-names (body-only name)
    _ = (m1, m2, m3, m4, m5)
