"""Issue 404: where a test has fixed a size at 1, the size is 1."""
from typing import Generic, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
P = TypeVar("P", bound=int)
K = TypeVar("K", bound=int)


def branch(C: F64[P, N], B: F64[N, M], x: F64[K]) -> F64[P, M, K]:
    if C.shape[1] == 1:
        return C[:, :, np.newaxis] / x * B[:, :, np.newaxis]
    raise NotImplementedError


def asserted(C: F64[P, N], B: F64[N, M], x: F64[K]) -> F64[P, M, K]:
    assert B.shape[0] == 1
    return C[:, :, np.newaxis] / x * B[:, :, np.newaxis]


def raised(u: F64[K], B: F64[N, M]) -> F64[M, K]:
    if B.shape[1] != 1:
        raise ValueError("a 1-D input needs a single-input system")
    return u.reshape(1, -1)


def sized(n: N, a: F64[N], b: F64[M]) -> F64[M]:
    if n == 1:
        return a + b
    return b


def held(a: F64[N], b: F64[M]) -> F64[M]:
    n = a.shape[0]
    if n != 1:
        return b
    return a * b


def both(a: F64[N, 1], b: F64[M, 1]) -> F64[1, 1]:
    if a.shape[0] == 1 and b.shape[0] == 1:
        return a.T @ b
    raise ValueError


def negated(a: F64[N], b: F64[M]) -> F64[M]:
    if not a.shape[0] == 1:
        raise ValueError
    reveal_type(a - b)
    return a - b


def annotated(u: F64[K], B: F64[N, M]) -> None:
    if B.shape[1] != 1:
        raise ValueError
    row: F64[M, K] = u.reshape(1, -1)
    print(row)


S = TypeVar("S", bound=int)
I = TypeVar("I", bound=int)
O = TypeVar("O", bound=int)


class System(Generic[S, I, O]):
    def __init__(self, A: F64[S, S], B: F64[S, I], C: F64[O, S]) -> None:
        self.A = A
        self.B = B
        self.C = C
        self.nstates = A.shape[0]

    def horner(self, x: F64[K]) -> F64[O, I, K]:
        if self.nstates == 0:
            raise ValueError
        elif self.nstates == 1:
            return self.C[:, :, np.newaxis] / (x - self.A[0, 0]) * self.B[:, :, np.newaxis]
        raise NotImplementedError

    def single(self, u: F64[K]) -> F64[S, K]:
        if self.ninputs == 1:
            return self.B * u
        raise ValueError

    @property
    def ninputs(self) -> int:
        """The number of inputs."""
        return self.B.shape[1]
