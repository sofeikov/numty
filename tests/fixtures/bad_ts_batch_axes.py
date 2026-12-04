"""Issue 411: `(*Ts,)` against `(*Ts, K)` is the names report, as `(B,)` against `(B, K)` is."""
from typing import TypeVar, TypeVarTuple

import numpy as np

from numty import F64, I64

K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)
Ts = TypeVarTuple("Ts")


def f(n: I64[*Ts], p: F64[*Ts, K], q: F64[*Ts, M], s: F64[*Ts]) -> None:
    n * p  # E: the last axis of *Ts and K
    n[..., np.newaxis] + s  # E: *Ts meets itself 1 axis off
    p / s  # E: the last axis of *Ts and K
    p > s  # E: the last axis of *Ts and K
    np.add(n, p)  # E: the last axis of *Ts and K
    p += s  # E: the last axis of *Ts and K
    np.einsum("...j,...j->...", p, q)  # E: einsum label 'j'
    n[..., np.newaxis] * p
    n + s
    p / s[..., np.newaxis]
