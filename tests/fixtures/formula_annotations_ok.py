"""Issue 582: products, floor divisions and max/min are written in annotations."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(x.shape)
        return x

C = TypeVar("C", bound=int)
D = TypeVar("D", bound=int)
M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)


def flat(w: F64[C, D]) -> F64["C*D"]:
    return w.ravel(order="F")


def unflat(p: F64["C*D"], c: C) -> F64[C, D]:
    reveal_type(p)  # R: (C*D,)
    return p.reshape(c, -1, order="F")


def block(q: F64[D, D], b: C) -> F64["D*C+D", "(C+1)*D"]:
    return np.kron(q, np.eye(b + 1))


def spectrum(x: F64[N]) -> F64["N//2+1"]:
    return np.abs(np.fft.rfft(x))


def head(m: M, n: N) -> F64[M]:
    k = reveal_type(np.arange(max(m, n)) * 1.0)  # R: (max(M, N),)
    out: F64[M] = reveal_type(k[:m])  # R: (M,)
    return out


def zi_len(b: F64[M], a: F64[N]) -> F64["max(M,N)-1"]:
    return np.zeros(max(len(a), len(b)) - 1)


def common(b: F64[M], a: F64[N]) -> F64["min(N, M)"]:
    return b[: min(len(a), len(b))]


def callers(x: F64[N], w: F64[C, D]) -> None:
    reveal_type(flat(w))  # R: (C*D,)
    reveal_type(unflat(np.zeros(12), 3))  # R: (3, ?U)
    reveal_type(spectrum(x))  # R: (N//2+1,)
    reveal_type(zi_len(x, np.zeros(3)))  # R: (max(N, 3)-1,)
    reveal_type(zi_len(np.zeros(3), np.zeros(7)))  # R: (6,)
    reveal_type(common(np.zeros(3), np.zeros(7)))  # R: (3,)


if __name__ == "__main__":
    print(flat(np.zeros((3, 4))).shape)
    print(unflat(np.zeros(12), 3).shape)
    print(block(np.zeros((2, 2)), 3).shape)
    print(spectrum(np.zeros(9)).shape)
    print(head(3, 5).shape)
    print(zi_len(np.zeros(3), np.zeros(5)).shape)
    print(common(np.zeros(3), np.zeros(5)).shape)
    callers(np.zeros(10), np.zeros((3, 4)))
