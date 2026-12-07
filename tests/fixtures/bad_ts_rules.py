"""Issue 411: shapes over `*Ts` that shaperules' rules refuse, or prove only for some batch shapes."""
from typing import Literal, TypeVar, TypeVarTuple

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
Ts = TypeVarTuple("Ts")


def f(p: F64[*Ts, K], w: F64[K, M], v: F64[*Ts, Literal[2]]) -> None:
    p * w  # E: K and M are different names; the last axis of *Ts and K are different names
    v + np.zeros((2, 3))  # E: 2 vs 3


def swapped(x: F64[*Ts, N, K]) -> F64[*Ts, N, K]:
    return x.swapaxes(-1, -2)  # E: (*Ts, K, N) is not (*Ts, N, K)


def ratio(a: F64[*Ts, K], s: F64[*Ts]) -> F64[*Ts, K]:
    return a / s  # E: the last axis of *Ts; note: s[..., None] in place of s


def joined(a: F64[*Ts, K], b: F64[*Ts]) -> None:
    np.concatenate([a, b], axis=-1)  # E: ranks differ at every length of *Ts
    np.stack([a, b], axis=-1)  # E: ranks differ at every length of *Ts
