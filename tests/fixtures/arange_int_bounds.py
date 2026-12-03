"""Issue 359: np.arange(start, stop) with a start that is an `int` expression."""
from typing import TypeVar

import numpy as np
from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def bounds(x: F64["c n"], y: F64[N], i: int, ws: int, we: int) -> None:
    reveal_type(np.arange(ws, we))
    reveal_type(np.arange(ws, stop=we))
    reveal_type(np.arange(ws, we, 1))
    reveal_type(np.arange(i, len(y)))
    reveal_type(np.arange(i, i + 3))
    reveal_type(np.arange(i + 3, i))
    reveal_type(np.arange(ws, we, dtype=np.float64))
    # Not answered: a step other than 1, a start that is not an int, and
    # an `int` stop alone, which is `int` as in `np.zeros(we)`.
    reveal_type(np.arange(ws, we, 2))
    reveal_type(np.arange(ws + 0.5, we))
    reveal_type(np.arange(we))
    x[:, ws:we] + np.arange(ws, we)
    x[:, ws:we] + np.arange(ws, we + 1)  # E: 1 apart


def names(a: F64[N, M]) -> None:
    n, m = a.shape
    # A name is never assumed larger than another.
    reveal_type(np.arange(n, m))


if __name__ == "__main__":
    print(np.arange(2, 5).shape, np.arange(4, 4 + 3).shape, np.arange(4 + 3, 4).shape)
