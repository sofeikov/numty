"""Issue 580: the mistakes next to each fix are still reported."""
from typing import Any, Generic, TypeVar, overload

import numpy as np

from numty import F64, Arr

N = TypeVar("N", bound=int)
L = TypeVar("L", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)
X = TypeVar("X", bound=int)
C128 = np.ndarray[tuple[Any, ...], np.dtype[np.complex128]]


def drop_first(x: F64["L+1"]) -> F64[L]:
    return x[1:]


def ranks(x: F64[N]) -> F64[N]:
    return np.arange(0, len(x) + 1, dtype=np.float64)  # E: N+1


def tail(k: L) -> F64[L]:
    return np.zeros(k + 2)[1:]  # E: L+1


def pick(x: F64[N]) -> tuple[F64[N], np.float64 | F64[K]]:
    return x, x[x > 0]


def fwd(x: F64[N]) -> tuple[F64[K], np.float64 | F64[K]]:
    return pick(x)  # E: N is no free name


def horner(u: C128, x: Arr[np.complex128, N], v: F64[N]) -> F64[N]:
    return v + u * x  # E: complex128


@overload
def head(x: F64[N], k: None = ...) -> F64[N]: ...
@overload
def head(x: F64[N], k: L) -> F64["L+1"]: ...
def head(x: F64[N], k: L | None = None) -> F64[N] | F64["L+1"]:
    if k is None:
        return x
    return x[: k + 2]  # E: L+2


def two_sizes(z: F64[N], w: F64[M], P: F64[X, N], S: F64[N, N], flag: bool) -> F64[X, N]:
    if flag:
        length = len(z)
    else:
        length = len(w)
    if length == 1:
        return P * (1.0 / S)  # E: M may be 1 and N not
    return P @ np.linalg.inv(S)


def augmented(z: F64[N], P: F64[X, N], S: F64[N, N]) -> F64[X, N]:
    length = len(z)
    length += 0
    if length == 1:
        return P * (1.0 / S)  # E: bound by more than a plain assignment
    return P @ np.linalg.inv(S)


def other_len(z: F64[N], w: F64[M], P: F64[X, N], S: F64[N, N]) -> F64[X, N]:
    if len(w) == 1:
        return P * (1.0 / S)  # E: w's size
    return P @ np.linalg.inv(S)


def not_one(z: F64[N], P: F64[X, N], S: F64[N, N]) -> F64[X, N]:
    if len(z) != 1:
        return P * (1.0 / S)  # E: the other branch
    return P @ np.linalg.inv(S)


class Box(Generic[K]):
    def __init__(self) -> None:
        self.v: F64[K] | None = None


def boxed(a: F64[K], m: F64[M]) -> None:
    b: Box[K] = Box()
    c: Box[M] = b  # E: K is not M


class Pair(Generic[K, M]):
    def __init__(self) -> None: ...


def make_diag() -> Pair[K, K]:
    return Pair()


def diag(a: F64[N], b: F64[M]) -> None:
    p: Pair[N, M] = make_diag()  # E: K is one size
