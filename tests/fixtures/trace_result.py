"""trace sums along the first two axes (issue 412)."""
from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
B = TypeVar("B", bound=int)


def f(a: F64[N, N], x: F64[B, N, N], k: I64[N, N]) -> float:
    reveal_type(np.trace(a))
    reveal_type(a.trace())
    reveal_type(np.trace(a, 1))
    reveal_type(np.trace(x))
    reveal_type(x.trace())
    reveal_type(k.trace())
    reveal_type(np.trace(x, axis1=1, axis2=2))
    wrong: F64[B] = x.trace()  # E: (N,), the first two axes go
    return a.trace()


print(np.ones((2, 3, 3)).trace().shape, type(np.eye(3, dtype=np.int32).trace()).__name__)
