"""np.broadcast_to with named sizes keeps the target shape (issue 419)."""
from typing import TypeVar

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def ok(col: F64[K, 1], means: F64[K, M]) -> F64[K, M]:
    k, m = means.shape
    reveal_type(np.broadcast_to(col, (k, m)))
    return np.broadcast_to(col, (k, m))


def swapped(col: F64[K, 1], means: F64[K, M]) -> F64[K, M]:
    k, m = means.shape
    reveal_type(np.broadcast_to(col, (m, k)))
    return np.broadcast_to(col, (m, k))  # E: return-value


def row(v: F64[K], means: F64[K, M]) -> None:
    k, m = means.shape
    reveal_type(np.broadcast_to(v, (k, m)))


def to_literal(v: F64[K]) -> None:
    reveal_type(np.broadcast_to(v, (4, 3)))


def literal() -> None:
    reveal_type(np.broadcast_to(np.zeros((3, 1)), (4, 3)))
    reveal_type(np.broadcast_to(np.zeros((3, 1)), (3, 4)))
