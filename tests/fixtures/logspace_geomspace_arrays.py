"""np.logspace and np.geomspace with array or numpy-scalar endpoints."""
from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)


def f(w: F32[N], a: F64[3], i: I64[3]) -> None:
    reveal_type(np.logspace(w, 2, 4))
    reveal_type(np.logspace(i, 5, 4))
    reveal_type(np.logspace(w, 2, 4, base=2j))
    reveal_type(np.logspace(w, 2, 4, base=np.float64(2)))
    reveal_type(np.logspace(a, 2, 4, axis=1))
    reveal_type(np.logspace(a, 2, 4, base=a))
    reveal_type(np.geomspace(w, 2, 4))
    reveal_type(np.geomspace(a, 2 * a, 4, axis=-1))
    reveal_type(np.logspace(0, 1, 3, base=np.float32(2)))
    wrong: F32[N, 4] = np.logspace(w, 2, 4)  # E: (4, N)


w = np.ones(3, dtype=np.float32)
print(
    np.logspace(w, 2, 4).dtype,
    np.logspace(w, 2, 4, base=2j).dtype,
    np.logspace(np.ones(3), 2, 4, axis=1).shape,
    np.geomspace(w, 2, 4).dtype,
    np.logspace(0, 1, 3, base=np.float32(2)).dtype,
)
