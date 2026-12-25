"""Positions changed by the expression around the call that made them, or in place, keep no record."""
from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def wrap(x: F64[N]) -> F64["N+1"]:
    n = len(x)
    i = np.arange(n + 1) % n
    return x[np.arange(n + 1) % n] + x[i]


def nearest(v: F64[M], y: F64[N]) -> F64[N]:
    return v[(np.arange(len(y)) * len(v)) // len(y)]


def clipped(x: F64[N]) -> F64["N+1"]:
    n = len(x)
    i = np.arange(n + 1).clip(0, n - 1)
    return x[np.arange(n + 1).clip(0, n - 1)] + x[i]


def back(x: F64[3]) -> F64[4]:
    i = -np.arange(4)
    return x[i]  # -3 is the last value


def first_ones(x: F64[3]) -> F64[2]:
    return x[np.arange(8)[[0, 1]]]


def looked_up(x: F64[3], table: I64[5]) -> F64[5]:
    i = table[np.arange(5)]
    return x[i]  # values of the table


def unravel(x: F64[N, M]) -> F64["N*M"]:
    n, m = x.shape
    i, j = np.unravel_index(np.arange(n * m), (n, m))
    q, r = divmod(np.arange(n * m), m)
    return x[i, j] + x[q, r]


def written(x: F64[3]) -> None:
    i = np.arange(5)
    i[i > 2] = 0
    x[i]
    j = np.arange(5)
    np.minimum(j, 2, out=j)
    x[j]
    k = np.arange(5)
    np.minimum(k, 2, k)
    x[k]
    m = np.arange(5)
    m.fill(1)
    x[m]


def written_by_place(x: F64[3]) -> None:
    i = np.arange(5)
    i.clip(0, 2, i)
    x[i]
    j = np.arange(5)
    np.divmod(j, 3, np.zeros(5, dtype=np.int64), j)  # the second output
    x[j]
    k = np.arange(5)
    np.cumsum(np.zeros(5, dtype=np.int64), 0, np.int64, k)
    x[k]


def written_behind_a_name(x: F64[3], a: F64[N]) -> None:
    i = np.arange(5)
    h = i
    i[i > 2] = 0
    x[h]
    j = np.arange(5)
    tail = j[3:]
    tail[:] = 0
    x[j]
    n = len(a)
    base = np.arange(n + 1)
    idx = base
    base[base == n] = n - 1
    a[idx]


order = np.arange(5)
order = order % 3
np.zeros(3)[order]


if __name__ == "__main__":
    print(wrap(np.ones(5)).shape, wrap(np.ones(8)).shape)
    print(nearest(np.ones(3), np.ones(7)).shape, nearest(np.ones(6), np.ones(4)).shape)
    print(clipped(np.ones(5)).shape, back(np.ones(3)).shape, first_ones(np.ones(3)).shape)
    print(looked_up(np.ones(3), np.array([0, 1, 2, 0, 1])).shape)
    print(unravel(np.ones((3, 4))).shape, unravel(np.ones((5, 2))).shape)
    written(np.ones(3))
    written_by_place(np.ones(3))
    written_behind_a_name(np.ones(3), np.ones(6))
