"""Issue 358: what a protocol formal still refuses of a user generic class.

A member whose formula differs from the protocol's, under the names the
class and the protocol share, is refused at a call (`[arg-type]`). A size
the other arguments do not give is mypy's `Cannot infer value of type
parameter` (`[misc]`). Outside a call the comparison is mypy's, which
compares `2*N+1` with `2*X+1` as two names. The `[misc]` lines and those
outside a call carry ignores that --warn-unused-ignores proves still fire.
"""
from typing import Generic, Literal, Protocol, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
X = TypeVar("X", bound=int)
Y = TypeVar("Y", bound=int)


class Merwe(Generic[N]):
    def __init__(self, n: N) -> None:
        self.n = n

    def sigmas(self, x: F64[N]) -> F64["2*N+1", N]:
        return np.zeros((2 * x.shape[0] + 1, x.shape[0]))


class Pts(Protocol[X]):
    def sigmas(self, x: F64[X]) -> F64["2*X+1", X]: ...


class Even(Protocol[X]):
    def sigmas(self, x: F64[X]) -> F64["2*X", X]: ...


class Pair(Generic[N, M]):
    def join(self, a: F64[N], b: F64[M]) -> F64["N+M", N, M]:
        return np.zeros((a.shape[0] + b.shape[0], a.shape[0], b.shape[0]))


class Skew(Protocol[X, Y]):
    def join(self, a: F64[X], b: F64[Y]) -> F64["X+2*Y", X, Y]: ...


def via(p: Pts[X], x: F64[X]) -> None: ...


def even(p: Even[X], x: F64[X]) -> None: ...


def skew(p: Skew[X, Y], a: F64[X], b: F64[Y]) -> None: ...


def widen(m: Merwe[N]) -> Pts[N]:
    return m  # type: ignore[return-value]


def use(m: Merwe[Literal[4]], x: F64[4], x5: F64[5], pair: Pair[Literal[2], Literal[3]], a: F64[2], b: F64[3],
        mn: Merwe[N], xm: F64[M]) -> None:
    even(m, x)  # E: 2*N+1 is not 2*X
    skew(pair, a, b)  # E: N+M is not X+2*Y
    via(m, x5)  # type: ignore[misc]  # the class gives 4, the array 5
    via(mn, xm)  # type: ignore[misc]  # N is not M
    p: Pts[Literal[4]] = m  # type: ignore[assignment]
