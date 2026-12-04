"""np.bincount reports an x or weights that is not 1-D, and a negative minlength."""
from typing import Any, TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)


def counts(i: I64[N], grid: I64[N, 3], w: F64[N], col: F64[N, 1]) -> None:
    np.bincount(grid)  # E: x of rank 2
    np.bincount(np.array(3))  # E: x of rank 0
    np.bincount(i, weights=col)  # E: weights of rank 2
    np.bincount(i, minlength=-1)  # E: negative minlength
    reveal_type(np.bincount(i, w))


if __name__ == "__main__":
    g: Any = np.zeros((4, 3), dtype=np.int64)
    c: Any = np.ones((4, 1))
    for args, kw in (((g,), {}), ((np.array(3),), {}), ((np.arange(4),), {"weights": c}), ((np.arange(4),), {"minlength": -1})):
        try:
            np.bincount(*args, **kw)
        except ValueError:
            print("ValueError")
