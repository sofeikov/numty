"""Issue 581: sizes kept through `x + x`, an `int` axis of an argument, and lists of known length."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
P = TypeVar("P", bound=int)
L = TypeVar("L", bound=int)
S = TypeVar("S", bound=int)


def counts(a: F64[N], b: F64[N, K], m: int) -> None:
    x = a[-m:]
    y = a[:-m]
    reveal_type(x + x)
    reveal_type(np.add(y, y))
    w = b[-m:]
    reveal_type(np.column_stack((w, w)))


def drop(y: F64[N, K], lags: M) -> F64["N-M", K]:
    return y[lags:]


def int_axis(a: F64[N, int], m: M) -> None:
    reveal_type(drop(a, 2))
    reveal_type(drop(a, m))


def named(c: F64[P, K, K]) -> None:
    p = c.shape[0]
    blocks = [c[i] * 2.0 for i in range(p)]
    reveal_type(np.stack(blocks))
    reveal_type(np.array(blocks))


def appended(x: F64[N, K], nlags: L) -> F64["L+1", K, K]:
    result = []
    for lag in range(nlags + 1):
        result.append(np.dot(x.T, x))
    return np.array(result)


def skipped(x: F64[N, K], nlags: L) -> None:
    result = []
    for lag in range(nlags + 1):
        if lag:
            continue
        result.append(np.dot(x.T, x))
    reveal_type(np.array(result))


def columns(x: F64[N], y: F64[N]) -> None:
    reveal_type(np.column_stack([x + 1.0 for j in range(3)]))
    reveal_type(np.column_stack([x + 1.0 for j in range(3)] + [y for j in range(2)]))


def mixed(steps: S, ex: F64[S, K]) -> None:
    items: list[F64[S] | F64[S, K]] = [np.ones(steps), ex]
    reveal_type(np.column_stack(items))
