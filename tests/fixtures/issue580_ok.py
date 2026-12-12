"""Issue 580: correct code the bug hunt found refused, in six kinds."""
from typing import Any, Generic, TypeVar, overload

import numpy as np

from numty import F64, Arr

N = TypeVar("N", bound=int)
L = TypeVar("L", bound=int)
K = TypeVar("K", bound=int)
X = TypeVar("X", bound=int)
C128 = np.ndarray[tuple[Any, ...], np.dtype[np.complex128]]


# 1. A size that cancels back to a bare name is the function's own name,
# not another function's of the same TypeVar.
def ranks(x: F64[N]) -> F64[N]:
    return np.arange(1, len(x) + 1, dtype=np.float64)


def tail(k: L) -> F64[L]:
    return np.zeros(k + 1)[1:]


def drop_first(x: F64["L+1"]) -> F64[L]:
    return x[1:]


def tail_again(k: L) -> F64[L]:
    return np.zeros(k + 1)[1:]


# 2. A forwarded tuple whose item is a union with a free name.
def pick(x: F64[N]) -> tuple[F64[N], np.float64 | F64[K]]:
    return x, x[x > 0]


def fwd(x: F64[N]) -> tuple[F64[N], np.float64 | F64[K]]:
    return pick(x)


# 3. An array of no known rank with a ranked one keeps the dtype.
def horner(u: C128, x: Arr[np.complex128, N], v: F64[N]) -> None:
    reveal_type(u * x)
    reveal_type(v + u * x)
    u = v + u * x


# 4. An overload implementation that returns a formula.
@overload
def head(x: F64[N], k: None = ...) -> F64[N]: ...
@overload
def head(x: F64[N], k: L) -> F64["L+1"]: ...
def head(x: F64[N], k: L | None = None) -> F64[N] | F64["L+1"]:
    if k is None:
        return x
    return x[: k + 1]


# 5. `len(z) == 1` fixes `N` at 1, inline and through a local bound in
# both arms of an `if`.
def by_len(z: F64[N], P: F64[X, N], S: F64[N, N]) -> F64[X, N]:
    if len(z) == 1:
        return P * (1.0 / S)
    return P @ np.linalg.inv(S)


def by_rebound(z: F64[N], P: F64[X, N], S: F64[N, N], flag: bool) -> F64[X, N]:
    if flag:
        length = len(z)
    else:
        length = z.shape[0]
    if length == 1:
        return P * (1.0 / S)
    return P @ np.linalg.inv(S)


def by_isinstance(z: F64[N], P: F64[X, N], S: F64[N, N]) -> F64[X, N]:
    if isinstance(z, np.ndarray) and len(z) == 1:
        return P * (1.0 / S)
    return P @ np.linalg.inv(S)


# 6. A class built empty takes its name from the declared type.
class Box(Generic[K]):
    def __init__(self) -> None:
        self.v: F64[K] | None = None


def boxed(a: F64[K]) -> Box[K]:
    b: Box[K] = Box()
    c: Box[K] | None = Box()
    assert c is not None
    b.v = a
    return b


T = TypeVar("T")


class Shelf(Generic[T]):
    def __init__(self) -> None: ...


def make_nested() -> Shelf[Shelf[K]]:
    return Shelf()


def nested(a: F64[X]) -> None:
    b: Shelf[Shelf[X]] = make_nested()


class Pair(Generic[K, X]):
    def __init__(self) -> None: ...


def make_diag() -> Pair[K, K]:
    return Pair()


def diag(a: F64[N]) -> None:
    p: Pair[N, N] = make_diag()


class SubBox(Box[K]):
    pass


def sub(a: F64[K]) -> None:
    s: Box[K] = SubBox()


def int_rank(u: np.ndarray[tuple[int, ...], np.dtype[np.complex128]], x: Arr[np.complex128, N]) -> None:
    reveal_type(u * x)
