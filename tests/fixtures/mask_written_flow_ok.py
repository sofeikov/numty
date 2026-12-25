"""The counts of a mask that is written: one per pass of a loop, and a local can hold them in turn."""
import queue
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
D = TypeVar("D", bound=int)


@dataclass
class Pair(Generic[K]):
    a: F64[K]
    b: F64[K]


def prune(x: F64[N], y: F64[N]) -> tuple[F64[K], F64[K]]:
    keep = np.ones(len(x), dtype=bool)
    while True:
        a, b = x[keep], y[keep]
        bad = np.abs(x - y) > 5
        if not (bad & keep).any():
            return a, b
        keep[bad] = False


def early(x: F64[N], y: F64[N]) -> tuple[F64[K], F64["K+1"], F64["K-1"]]:
    keep = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        keep[i] = x[i] > 0
        if keep.sum() < len(x):
            return x[keep], np.append(y[keep], 0.0), x[keep][1:]
    return x[keep], np.append(y[keep], 0.0), x[keep][1:]


def fit(X: F64[N, D], y: F64[N]) -> tuple[F64[D], F64[K, D], F64[K]]:
    use = np.ones(len(y), dtype=bool)
    while True:
        A, b = X[use], y[use]
        beta = np.linalg.solve(A.T @ A, A.T @ b)
        bad = np.abs(y - X @ beta) > 3
        if not bad[use].any():
            return beta, A, b
        use[bad] = False


def shrink(x: F64[N]) -> F64[K]:
    keep = np.ones(len(x), dtype=bool)
    sel, rest, column = x[keep], x[keep][1:], x[keep].reshape(-1, 1)
    while sel.size > 2:
        keep[np.argmax(np.where(keep, x, -np.inf))] = False
        sel, rest, column = x[keep], x[keep][1:], x[keep].reshape(-1, 1)
    return sel


def steps(x: F64[N]) -> None:
    keep = x > 0
    sel = x[keep]
    for _ in range(2):
        old = sel
        keep[np.argmax(keep)] = False
        sel = x[keep]
        old[1:] - sel  # one entry less in each pass


def settle(x: F64[N], y: F64[N]) -> tuple[F64[K], F64[K]]:
    keep = np.ones(len(x), dtype=bool)
    a, b = x[keep], y[keep]
    for _ in range(2):
        a, b = x[keep], y[keep]
        a - y[keep]  # `a` has the declared name
        keep[keep] = np.abs(a - b) < 5
    return a, b


def pairs(x: F64[N], y: F64[N]) -> None:
    keep = x > 0
    p = Pair(x[keep], y[keep])
    keep[1] = False
    p = Pair(x[keep], y[keep])
    p.a + p.b


def written_inside(x: F64[N], y: F64[N]) -> tuple[F64[K], F64[K]]:
    keep = x > 0

    def drop(i: int) -> None:
        keep[i] = False

    a = x[keep]
    drop(0)
    a[1:] + y[keep]
    return x[keep], y[keep]


def behind_a_name(x: F64[N], y: F64[N]) -> None:
    keep = x > 0
    same = keep
    a = x[keep]
    same[0] = False
    a[1:] + y[keep]


def queued(x: F64[N], y: F64[N], q: "queue.Queue[object]") -> tuple[F64[K], F64[K]]:
    keep = x > 0
    a = x[keep]
    q.put(keep)  # no write
    return a, y[keep]


def combined(x: F64[N], y: F64[N]) -> F64[K]:
    keep = x > 0
    r = x[keep]
    keep[0] = False
    r = x[keep]
    p = y[keep]
    r = r - p
    r -= p
    r = np.where(r > 0, r, p)
    return np.maximum(r, p)


def outliers(X: F64[N, D], y: F64[N]) -> F64[K]:
    keep = np.ones(len(y), dtype=bool)
    r = y[keep]
    for _ in range(3):
        A = X[keep]
        p = A @ np.linalg.lstsq(A, r, rcond=None)[0]
        r = r - p
        keep[np.argmax(np.abs(r))] = False
        r = y[keep]
    return r


def refit(X: F64[N, D], y: F64[N]) -> F64[Any, Any]:
    keep = np.ones(len(y), dtype=bool)
    A, B = np.column_stack([X[keep], y[keep]]), np.vstack([y[keep], y[keep]])
    d = np.diff(y[keep])
    for _ in range(3):
        keep[np.argmax(np.where(keep, y, -np.inf))] = False
        A, B = np.column_stack([X[keep], y[keep]]), np.vstack([y[keep], y[keep]])
        d = np.diff(y[keep])
        mid = (y[keep][1:] + y[keep][:-1]) / 2
        mid = mid * d
        d = mid - d
        np.append(d, 0.0) - y[keep]
    return A


class Fold:
    def __init__(self, x: F64[N]) -> None:
        keep = x > 0
        self.pred = x[keep]


def folds(all_folds: list[Fold], a: Fold, b: Fold) -> None:
    total = a.pred
    for fold in all_folds:
        total = total + fold.pred
        fold.pred + a.pred
    a.pred = (a.pred + b.pred) / 2


if __name__ == "__main__":
    x, y = np.array([1.0, 2.0, 30.0]), np.zeros(3)
    print([a.shape for a in prune(x, y)], [a.shape for a in early(np.array([1.0, -1.0, 2.0]), y)])
    X = np.c_[np.ones(9), np.arange(9.0)]
    print([a.shape for a in fit(X, np.where(np.arange(9) == 4, 7.0, 1.0))], shrink(np.arange(5.0)).shape)
    steps(np.arange(5.0))
    pairs(x, y)
    behind_a_name(x, y)
    print([a.shape for a in settle(x, y)])
    print(combined(x, y).shape, outliers(X, np.arange(9.0) ** 2).shape, refit(X, X[:, 1]).shape)
    folds([Fold(x), Fold(x)], Fold(x), Fold(x))
    print([a.shape for a in written_inside(x, y)], [a.shape for a in queued(x, y, queue.Queue())])
