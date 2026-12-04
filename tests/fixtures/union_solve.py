"""linalg.solve with a union right side answers per member (issue 414)."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
P = TypeVar("P", bound=int)


def f(a: F64[N, N], b: F64[N, 1] | F64[N, P], s: F64[3, 3], t: F64[3] | F64[4]) -> None:
    reveal_type(np.linalg.solve(a, b))
    np.linalg.solve(s, t)  # E: the (4,) member


def wrong(a: F64[N, N], b: F64[N, 1] | F64[N, P]) -> F64[P, N]:
    return np.linalg.solve(a, b)  # E: (N, 1) | (N, P) as (P, N)
