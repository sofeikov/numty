"""np.polyval with a list of coefficients, and at a scalar point."""
from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)


def f(v: F64[N], w: F32[N], i: I64[N], p: F64[3]) -> float:
    reveal_type(np.polyval([1.0, 2.0], v))
    reveal_type(np.polyval([1.0, 2.0], w))
    reveal_type(np.polyval([1, 2], i))
    reveal_type(np.polyval(p, 3.0))
    reveal_type(np.polyval([1, 2], 3))
    wrong: F64[3] = np.polyval([1.0, 2.0], v)  # E: (N,)
    return float(np.polyval(p, 0.5))


w = np.ones(4, dtype=np.float32)
print(
    np.polyval([1.0, 2.0], w).dtype,
    np.polyval([1, 2], np.arange(3)).dtype,
    type(np.polyval(np.ones(3), 3.0)).__name__,
    type(np.polyval([1, 2], 3)).__name__,
)
