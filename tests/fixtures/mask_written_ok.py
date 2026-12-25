"""A write into a mask changes its count."""
from typing import TypeVar

import numpy as np

from numty import Bool, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def without_best(x: F64[N]) -> F64[int]:
    keep = x > 0
    a = x[keep]
    keep[np.argmax(keep)] = False  # one entry less
    return a[1:] - x[keep]


def cleared(x: F64[N], keep: Bool[N], other: Bool[N]) -> None:
    a = x[keep]
    np.logical_and(keep, other, out=keep)
    b = x[keep]
    np.logical_and(keep, other, keep)
    c = np.flatnonzero(keep)
    keep.fill(True)
    a[1:] + b
    b[1:] + c
    c[1:] + x[keep]


def one_count_again(x: F64[N], y: F64[N]) -> tuple[F64[K], F64[K]]:
    keep = x > 0
    for i in range(1):
        keep[i] = False
    return x[keep], y[keep]  # no write in between: one count


def per_run(x: F64[N], y: F64[N]) -> None:
    keep = x > 0
    for i in range(1):
        a = x[keep]
        keep[i] = not keep[i]
        a[1:] + x[keep]
        mask = y > i
        mask[0] = False
        y[mask] + x[mask]


if __name__ == "__main__":
    print(without_best(np.array([1.0, 2.0, -1.0, 3.0])).shape, without_best(np.ones(7)).shape)
    p, q = one_count_again(np.ones(4), np.ones(4))
    print(p.shape, q.shape)
