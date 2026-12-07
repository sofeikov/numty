"""Issue 358: a user generic class against a protocol formal at a call.

The class returns a formula over its own names (`2*N+1`), the protocol
the same formula over its names (`2*X+1`). At a call the members are
compared with the class's names written as the protocol's, so the
class is accepted, with a literal or a name for its size, through a
function or a method, a subclass, a property and two names.
"""
from typing import TYPE_CHECKING, Generic, Literal, Protocol, TypeVar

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

    @property
    def weights(self) -> F64["2*N+1"]:
        return np.ones(2 * self.n + 1)


class Julier(Merwe[N]):
    pass


class Pts(Protocol[X]):
    def sigmas(self, x: F64[X]) -> F64["2*X+1", X]: ...

    @property
    def weights(self) -> F64["2*X+1"]: ...


class Pair(Generic[N, M]):
    def join(self, a: F64[N], b: F64[M]) -> F64["N+M", N, M]:
        return np.zeros((a.shape[0] + b.shape[0], a.shape[0], b.shape[0]))


class Joins(Protocol[X, Y]):
    def join(self, a: F64[X], b: F64[Y]) -> F64["X+Y", X, Y]: ...


def via(p: Pts[X], x: F64[X]) -> F64["2*X+1", X]:
    return p.sigmas(x)


def via_n(p: Pts[N], x: F64[N]) -> F64["2*N+1", N]:
    return p.sigmas(x)


def fixed(p: Pts[Literal[4]]) -> F64[9]:
    return p.weights


def joined(p: Joins[X, Y], a: F64[X], b: F64[Y]) -> F64["X+Y", X, Y]:
    return p.join(a, b)


class Filter:
    def points(self, p: Pts[X], x: F64[X]) -> F64["2*X+1", X]:
        return p.sigmas(x)


def use(m: Merwe[Literal[4]], x: F64[4], mn: Merwe[N], xn: F64[N], j: Julier[Literal[4]],
        pair: Pair[Literal[2], Literal[3]], a: F64[2], b: F64[3]) -> None:
    if TYPE_CHECKING:
        reveal_type(via(m, x))
        reveal_type(via_n(m, x))
        reveal_type(via(mn, xn))
        reveal_type(via_n(mn, xn))
        reveal_type(Filter().points(m, x))
        reveal_type(via(j, x))
        reveal_type(joined(pair, a, b))
    fixed(m)
    print(via(m, x).shape, Filter().points(j, x).shape, joined(pair, a, b).shape, fixed(m).shape)


if __name__ == "__main__":
    use(Merwe(4), np.zeros(4), Merwe(4), np.zeros(4), Julier(4), Pair[Literal[2], Literal[3]](), np.zeros(2), np.zeros(3))
