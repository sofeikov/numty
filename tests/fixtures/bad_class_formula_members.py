"""A wrong size next to a member of a class that has a formula in its sizes."""
from typing import Generic, TypeVar

from typing_extensions import TypeVarTuple, Unpack

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


class Batch(Generic[N, Unpack[Ts]]):
    d: F64["N-1", Unpack[Ts]]


def run_of_names(b: Batch[K, N], w: F64[K]) -> None:
    b.d @ w  # E: numty-names


class Mat(Generic[N, K]):
    x: F64[N, K]

    def tail(self) -> "Mat['N-1', K]":
        raise NotImplementedError

    def __mul__(self, w: F64[K]) -> F64["N+K"]:
        raise NotImplementedError


def methods(m: Mat[K, N], v: F64[K]) -> F64[K]:
    m.tail().x[:, 0] + v  # E: numty-broadcast
    m * v  # E: operator
    return m * m.x[0]  # E: return-value


class Pad(Generic[N]):
    def pad(self, w: F64["N-1"] | None = None) -> F64["N-1"]:
        raise NotImplementedError


def optional_argument(p: Pad[K], w: F64[K]) -> F64[K]:
    p.pad(w)  # E: arg-type
    return p.pad()  # E: return-value
