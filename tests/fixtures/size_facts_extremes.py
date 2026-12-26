"""A test of the order of two sizes says which of them their `max` and `min` are."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def least_squares(a: F64[N, M], b: F64[N]) -> F64[M]:
    n, m = a.shape
    if n < m:
        raise ValueError("underdetermined")
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    reg = s / (s**2 + np.full(m, 0.1))
    return vt.T @ (reg * (u.T @ b))


def tall(a: F64[N, M], x: F64[N], y: F64[M]) -> None:
    n, m = a.shape
    if n >= m:
        np.zeros(min(n, m)) + y
        np.zeros(max(n, m)) + x
        np.linalg.svd(a, full_matrices=False)[1] + y
        np.zeros(max(n, m) + 1) + np.zeros(n + 1)
        np.zeros(min(n, m)) + x  # E: names
        np.zeros(max(n, m)) + y  # E: names


def wide(a: F64[N, M], x: F64[N], y: F64[M]) -> None:
    n, m = a.shape
    if n < m:
        np.linalg.qr(a)[0] @ x
        np.zeros(min(n, m)) + y  # E: names
    np.zeros(min(n, m)) + x  # E: names


def solved(a: F64[N, M], y: F64[M]) -> None:
    n, m = a.shape
    assert n >= m
    np.linalg.solve(np.linalg.qr(a)[1], y)


def of_three(x: F64[N], y: F64[M], z: F64[K]) -> None:
    n, m, k = len(x), len(y), len(z)
    if n >= m:
        np.zeros(max(n, m, k)) + x  # E: names
        if n >= k:
            np.zeros(max(n, m, k)) + x


def returned(a: F64[N, M], x: F64[N], y: F64[M]) -> tuple[F64[M], F64[M], F64[N]]:
    assert a.shape[0] >= a.shape[1]
    s = np.linalg.svd(a, compute_uv=False)
    scaled = s * y
    return scaled, y / s, x + np.zeros(max(len(x), len(y)))


def returned_other(a: F64[N, M], y: F64[M]) -> F64[N]:
    assert a.shape[0] >= a.shape[1]
    return np.linalg.svd(a, compute_uv=False) * y  # E: return-value


if __name__ == "__main__":
    for shape in ((6, 3), (5, 5), (1, 0), (4, 1)):
        a = np.random.default_rng(0).random(shape)
        n, m = shape
        least_squares(a, np.ones(n))
        np.zeros(min(n, m)) + np.ones(m), np.zeros(max(n, m)) + np.ones(n)
        solved(a, np.ones(m))
        assert [item.shape for item in returned(a + 1.0, np.ones(n), np.ones(m))] == [(m,), (m,), (n,)]
    np.linalg.qr(np.ones((3, 6)))[0] @ np.ones(3)
    print("ok")
