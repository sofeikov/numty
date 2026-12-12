"""Issue 581: one `*Shape` for two arguments, and the items of a stacking helper of mixed ranks."""

from typing import TypeVar

import numpy as np
from typing_extensions import TypeVarTuple, Unpack

from numty import F64

N = TypeVar("N", bound=int)
C = TypeVar("C", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


def same(x: F64[Unpack[Ts]], y: F64[Unpack[Ts]]) -> None: ...


def shared(a: F64[C, M], b: F64[N], c: F64[C, N]) -> None:
    same(a, b)  # E: runs of different lengths
    same(a, c)  # E: M and N are different names
    same(a[1:], a)  # E: C-1 vs C


def items(steps: N, ex: F64[N, K, K]) -> None:
    rows: list[F64[N] | F64[N, K, K]] = [np.ones(steps), ex]
    np.vstack(rows)  # E: mixed ranks
