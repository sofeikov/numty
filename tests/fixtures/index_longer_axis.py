"""Index positions on N fit every axis that is never shorter than N."""

from typing import TypeVar

import numpy as np

from numty import F64, Index

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
P = TypeVar("P", bound=int)
A = TypeVar("A", bound=int)
B = TypeVar("B", bound=int)


def fits(a: F64[N, "2*N"], d: F64[N, "N+M"], x: F64[N]) -> None:
    a[:, np.arange(len(x))]
    d[:, np.argsort(x)]
    np.concatenate([x, x])[np.arange(len(x))]


def extremes(e: F64["max(N,M)"], c: F64["min(N,M)"], h: F64["N//2"], x: F64[N]) -> None:
    e[np.argsort(x)]
    x[np.argsort(c)]
    x[np.argsort(h)]
    x[range(len(h))]


def read(m: F64[P, N], rows: Index[P, N]) -> F64[N]:
    return m[rows, np.arange(len(rows))]


def pick(v: F64[P], at: Index[P, N]) -> F64[N]:
    return v[at]


def calls(m: F64[A, B], w: F64["2*A", B], z: F64[3, B]) -> None:
    read(m, m.argmin(axis=0))
    read(w, m.argmin(axis=0))
    read(z, z.argmin(axis=0))
    pick(z[0], np.argsort(m[0]))
    pick(np.append(m[0], 1.0), np.argsort(m[0]))


def same_names(q: F64[N, N], t: F64[N]) -> None:
    read(q, np.argsort(t))
    read(q, q.argmin(axis=0))


def may_overrun(
    x: F64[N], y: F64[M], h: F64["N//2"], p: F64["N*M"], e: F64["max(N,M)"], c: F64["min(N,M)"], q: F64["N+M"]
) -> None:
    h[np.argsort(x)]  # E: names
    p[np.argsort(x)]  # E: names
    y[np.argsort(x)]  # E: names
    x[np.argsort(e)]  # E: names
    c[np.argsort(x)]  # E: names
    y[np.argsort(q)]  # E: names


def tested(x: F64[N], y: F64[M]) -> None:
    if len(x) <= len(y):
        y[np.argsort(x)]
    else:
        y[np.argsort(x)]  # E: names


def shortened(x: F64[N]) -> None:
    x[2:][np.argsort(x[3:])]


def wrong_rows(m: F64[A, B], t: F64[B]) -> None:
    read(m, np.argsort(t))  # E: names


def wrong_names(q: F64[N, N], m: F64[P, N]) -> None:
    # The callee's `P` is this function's `N`.
    read(q, m.argmin(axis=0))  # E: names


def too_long(x: F64[N], w: F64["N+1"], i: Index[N, M]) -> None:
    pick(x[1:], np.argsort(x))  # E: axis
    pick(x, np.argsort(w))  # E: axis
    pick(x[1:], i)  # E: names


if __name__ == "__main__":
    for n, m in ((4, 3), (1, 1), (2, 6)):
        x, y = np.ones(n), np.ones(m)
        fits(np.ones((n, 2 * n)), np.ones((n, n + m)), x)
        extremes(np.ones(max(n, m)), np.ones(min(n, m)), np.ones(n // 2), x)
        calls(np.ones((n, m)), np.ones((2 * n, m)), np.ones((3, m)))
        tested(x, y) if n <= m else shortened(x)
    print("ok")
    try:
        may_overrun(np.ones(4), np.ones(3), np.ones(2), np.ones(12), np.ones(4), np.ones(3), np.ones(7))
    except IndexError:
        print("IndexError")
