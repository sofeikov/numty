"""Issue 582: a size spelled with a product, a division or max is checked."""
from typing import TypeVar

import numpy as np

from numty import F64

C = TypeVar("C", bound=int)
D = TypeVar("D", bound=int)
M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)


def block(q: F64[D, D], b: C) -> F64["D*C", "D*C"]:
    return np.kron(q, np.eye(b + 1))  # (C*D+D, C*D+D)


def spectrum(x: F64[N]) -> F64["N//2"]:
    return np.abs(np.fft.rfft(x))  # (N//2+1,)


def zi_len(b: F64[M], a: F64[N]) -> F64["max(M,N)-1"]:
    return np.zeros(max(len(a), len(b)) - 2)


def pair(p: F64["C*D"], w: F64[C, D]) -> None: ...


def caller() -> None:
    pair(np.zeros(13), np.zeros((3, 4)))


def unflat(p: F64["C*D"], c: C) -> F64[C, D]:
    return p.reshape(c, -1, order="F")


def unflat_both(p: F64["C*D"], c: C, d: D) -> F64[C, D]:
    return p.reshape(c, d, order="F")


def sizes() -> None:
    unflat(np.zeros(13), 3)
    unflat_both(np.zeros(13), 3, 4)


def never(a: F64["min(M-10, -5)"]) -> None: ...


def joined(a: F64["(M N)"]) -> None: ...


def unbounded(a: F64["max(M-N, N-M)"]) -> None: ...
