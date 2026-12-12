"""Issue 582: products, floor divisions and max/min are written in annotations."""
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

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
    reveal_type(unflat(np.zeros(12), 3))  # R: (3, 4): C*D is 3*D, so D is 4
    reveal_type(spectrum(x))  # R: (N//2+1,)
    reveal_type(zi_len(x, np.zeros(3)))  # R: (max(N, 3)-1,)
    reveal_type(zi_len(np.zeros(3), np.zeros(7)))  # R: (6,)
    reveal_type(common(np.zeros(3), np.zeros(7)))  # R: (3,)


# Review of #585: a bare max or min through a call, shifted arguments,
# a size argument, a protocol and a size fixed at 1.
X = TypeVar("X", bound=int)
Y = TypeVar("Y", bound=int)


def bigger(b: F64[M], a: F64[N]) -> F64["max(M, N)"]:
    return np.zeros(max(len(a), len(b)))


def drop_one(a: F64["M+1"]) -> F64[M]:
    return a[1:]


def shifted(x: F64["max(M-2, N-2)+2"], a: F64[M], b: F64[N]) -> F64["max(M,N)"]:
    return x


def floored(a: F64[M], b: F64[N]) -> F64["max(min(M-5, N-5), -1)+5"]:
    return np.zeros(max(min(len(a) - 5, len(b) - 5), -1) + 5)


def unflat_both(p: F64["C*D"], c: C, d: D) -> F64[C, D]:
    return p.reshape(c, d, order="F")


class Pair(Generic[N, M]):
    def join(self, a: F64[N], b: F64[M]) -> F64["max(N, M)", N, M]:
        return np.zeros((max(a.shape[0], b.shape[0]), a.shape[0], b.shape[0]))


class Joins(Protocol[X, Y]):
    def join(self, a: F64[X], b: F64[Y]) -> F64["max(X, Y)", X, Y]: ...


def via(p: Joins[X, Y], a: F64[X], b: F64[Y]) -> F64["max(X, Y)", X, Y]:
    return p.join(a, b)


def at_one(a: F64["max(M, N)"], b: F64[M], c: F64[N], d: F64[D]) -> F64[D]:
    if b.shape[0] == 1 and c.shape[0] == 1:
        return a * d
    return d


def review(x: F64[N], y: F64[M], w: F64[C, D], z: F64["max(N, M)+1"]) -> None:
    reveal_type(common(x, y))  # R: (min(M, N),)
    reveal_type(bigger(x, np.zeros(3)))  # R: (max(N, 3),)
    reveal_type(drop_one(z))  # R: (max(M, N),)
    reveal_type(np.zeros(max(len(x) - 1, len(y) - 1)))  # R: (max(M, N)-1,)
    reveal_type(floored(np.zeros(0), np.zeros(0)))  # R: (4,)
    reveal_type(unflat(w.ravel(), w.shape[0]))  # R: (C, D)
    reveal_type(via(Pair[N, M](), x, y))  # R: (max(M, N), N, M)


if __name__ == "__main__":
    print(flat(np.zeros((3, 4))).shape)
    print(unflat(np.zeros(12), 3).shape)
    print(block(np.zeros((2, 2)), 3).shape)
    print(spectrum(np.zeros(9)).shape)
    print(head(3, 5).shape)
    print(zi_len(np.zeros(3), np.zeros(5)).shape)
    print(common(np.zeros(3), np.zeros(5)).shape)
    callers(np.zeros(10), np.zeros((3, 4)))
    print(shifted(np.zeros(1), np.zeros(1), np.zeros(1)).shape)
    print(unflat_both(np.zeros(12), 3, 4).shape)
    print(at_one(np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(4)).shape)
    review(np.zeros(5), np.zeros(2), np.zeros((3, 4)), np.zeros(6))
