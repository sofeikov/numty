"""Issue 411: shapes over `*Ts` through shaperules' rules: broadcast, matmul, argmax, the axis movers, the joins."""
from typing import TypeVar, TypeVarTuple

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
Ts = TypeVarTuple("Ts")


def f(a: F64[*Ts, K], k: F64[K], x: F64[*Ts, N, K], w: F64[K, M]) -> None:
    reveal_type(a + k)
    reveal_type(x @ w)
    reveal_type(np.argmax(a, axis=-1))
    reveal_type(x.swapaxes(-1, -2))
    reveal_type(np.moveaxis(x, -1, -2))
    reveal_type(np.matrix_transpose(x))
    reveal_type(np.expand_dims(a, -1))
    reveal_type(np.stack([a, a], axis=-1))
    reveal_type(np.concatenate([a, a], axis=-1))


def swapped(x: F64[*Ts, N, K]) -> F64[*Ts, K, N]:
    return x.swapaxes(-1, -2)
