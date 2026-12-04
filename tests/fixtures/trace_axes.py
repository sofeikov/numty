"""trace sums over axis1 and axis2, which may be written."""
from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
B = TypeVar("B", bound=int)


def f(x: F64[B, N, N], c: F64[2, 3, 4], k: I64[3, 3], w: F32[2, 3, 3]) -> None:
    reveal_type(np.trace(x, axis1=1, axis2=2))
    reveal_type(x.trace(axis1=-2, axis2=-1))
    reveal_type(np.trace(c, 0, 1, 2))
    reveal_type(c.trace(0, 0, 2))
    reveal_type(np.trace(c, axis1=2, axis2=0))
    reveal_type(c.trace(axis2=2))
    reveal_type(np.trace(k, axis1=1, axis2=0))
    reveal_type(w.trace(axis1=1, axis2=2))
    np.trace(c, axis1=1, axis2=-2)  # E: numpy raises
    np.trace(c, axis1=3)  # E: numpy raises
    reveal_type(np.trace(c, axis1=1, dtype=np.float32))


c = np.ones((2, 3, 4))
print(np.trace(c, 0, 1, 2).shape, c.trace(0, 0, 2).shape, np.ones((2, 3, 3), dtype=np.float32).trace(axis1=1, axis2=2).dtype)
