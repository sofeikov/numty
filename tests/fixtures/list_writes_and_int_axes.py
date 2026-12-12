"""PR 583 review: every write to a list local, int axes at a call, atleast of a union with two arrays."""

from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
C = TypeVar("C", bound=int)
L = TypeVar("L", bound=int)
P = TypeVar("P", bound=int)


def shapes(y: F64[C, M]) -> None:
    p1 = list(y.shape)
    del p1[0]
    reveal_type(np.zeros(p1))  # `del` changes the length: the stubs' answer
    p2 = list(y.shape)
    p2[0] += 1
    reveal_type(np.zeros(p2))  # (int, M)
    p3 = list(y.shape)
    p3[0], p3[1] = 1, 2
    reveal_type(np.zeros(p3))  # (int, int)
    p4 = list(y.shape)
    p4[:1] += [1, 2]
    reveal_type(np.zeros(p4))  # a slice write: the stubs' answer
    p5 = list(y.shape)
    for p5[0] in range(3):
        pass
    reveal_type(np.zeros(p5))  # (int, M)


def lengths(c: F64[P, K, K], x: F64[N, K], nlags: L) -> None:
    blocks = [c[i] * 2.0 for i in range(c.shape[0])]
    del blocks[0]
    reveal_type(np.stack(blocks))  # the length is not P
    res = []
    for lag in range(nlags + 1):
        res.append(np.dot(x.T, x))
    del res[0]
    reveal_type(np.array(res))  # the length is not L+1


def sums(t1: tuple[F64[N], ...], t2: tuple[F64[N], ...], u1: np.ndarray[Any, Any], u2: np.ndarray[Any, Any]) -> None:
    # A tuple or an array sum is no list built at runtime: no bail.
    np.vstack(t1 + t2)
    np.stack(t1 + t2)
    np.concatenate(u1 + u2)


def combine(a: F64[N, K], b: F64[K]) -> F64["N+1", "K+1"]:
    raise NotImplementedError


def drop(y: F64[N, K], lags: M) -> F64["N-M", K]:
    return y[lags:]


def int_axes(x: F64[M, int], y: F64[L], m: P) -> None:
    reveal_type(combine(x, y))  # the int axis binds nothing: K is y's L
    reveal_type(drop(x, m))


def lifts(u: F64[N, K] | F64[N] | float, v: F64[3] | float) -> None:
    reveal_type(np.atleast_2d(u))  # two array members: issue 354's stubs' answer
    reveal_type(np.atleast_2d(v))
