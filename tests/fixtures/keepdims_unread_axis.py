"""keepdims=True with an axis that cannot be read keeps the rank only (issue 420)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def f(a: F64[N, K], one: F64[N, 1], ax: int, axis: int | None, axes: tuple[int, ...]) -> None:
    reveal_type(a.sum(axis=1, keepdims=True))
    reveal_type(a.sum(axis=ax, keepdims=True))
    reveal_type(a.sum(axis=axis, keepdims=True))
    reveal_type(a.max(axis=ax, keepdims=True))
    reveal_type(a.mean(axis=ax, keepdims=True))
    reveal_type(np.sum(a, axis=ax, keepdims=True))
    reveal_type(np.amax(a, axis=ax, keepdims=True))
    reveal_type(a.sum(axis=axes, keepdims=True))
    reveal_type(one.sum(axis=ax, keepdims=True))
    reveal_type(a.any(axis=ax, keepdims=True))
    reveal_type(a.sum(axis=ax))
    reveal_type(a.sum(axis=ax, keepdims=False))


def normalize(a: F64[N, K], ax: int) -> F64[N, K]:
    total: F64[N, K] = a.sum(axis=ax, keepdims=True)
    return a / total


def lit(a: F64[3, 4], ax: int) -> F64[3, 4]:
    return a.sum(axis=ax, keepdims=True)
