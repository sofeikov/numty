"""shaperules 0.12.1: np.dot, np.inner, np.vecdot and np.tensordot take a `*Ts` operand as a run of axes."""
from typing import Literal, TypeVar, TypeVarTuple

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
Ts = TypeVarTuple("Ts")


def f(a: F64[*Ts, K], x: F64[*Ts, N, K], w: F64[K, M], k: F64[K], v: F64[*Ts, Literal[3]]) -> None:
    reveal_type(np.dot(a, w))
    reveal_type(np.dot(x, w))
    reveal_type(a.dot(w))
    reveal_type(np.inner(x, w.T))
    reveal_type(np.vecdot(a, k))
    reveal_type(np.tensordot(a, w, 1))
    reveal_type(np.tensordot(a, w, axes=([0], [0])))  # axis 0 may fall in *Ts: the stubs'
    np.dot(v, np.zeros((4, 5)))  # E: 3 vs 4
    np.inner(v, np.zeros((5, 4)))  # E: 3 vs 4
    np.vecdot(v, np.zeros(4))  # E: 3 vs 4
    np.tensordot(v, np.zeros((4, 5)), 1)  # E: 3 vs 4
