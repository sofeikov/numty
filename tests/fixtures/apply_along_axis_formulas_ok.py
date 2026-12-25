"""np.apply_along_axis of a function whose result is a formula over the size of the slice."""
from typing import reveal_type

import numpy as np

from numty import F64, N


def steps[M: int](x: F64[M]) -> F64["M-1"]:
    return np.diff(x)


def widths(edges: F64["N+1"]) -> F64[N]:
    return np.diff(edges)


def table(x: F64["N+1"], scale: float = 1.0) -> F64[N, "2*N"]:
    return np.full((len(x) - 1, 2 * len(x) - 2), scale)


def rows[A: int, B: int](x: F64[A, B]) -> F64[A, "B-1"]:
    reveal_type(np.apply_along_axis(widths, 0, x))
    reveal_type(np.apply_along_axis(table, 1, x))
    return np.apply_along_axis(steps, 1, x)


y = np.ones((3, 5))
reveal_type(np.apply_along_axis(steps, 1, y))
reveal_type(np.apply_along_axis(table, 1, y))
print(rows(y).shape, np.apply_along_axis(widths, 0, y).shape, np.apply_along_axis(table, 1, y).shape)
