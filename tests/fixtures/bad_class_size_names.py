"""A wrong size given to a class or a method that shares a size name with the caller."""
from typing import Generic, TypeVar

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
J = TypeVar("J", bound=int)


class Pair(Generic[N]):
    def __init__(self, x: F64[N], y: F64["N-1"]) -> None:
        self.x = x
        self.y = y

    def add(self, z: F64[N]) -> F64[N]:
        return self.x + z

    def outer(self, w: F64[K]) -> F64[N, K]:
        raise NotImplementedError


def f(x: F64[N]) -> F64[N]:
    p = Pair(x[1:], x[2:])
    p.add(x[2:])  # E: arg-type
    p.x + p.y  # E: numty-broadcast
    Pair(x[1:], x[1:])  # E: numty-callsite
    return p.x  # E: return-value


def g(p: Pair[K], w: F64[J]) -> F64[K, K]:
    return p.outer(w)  # E: return-value
