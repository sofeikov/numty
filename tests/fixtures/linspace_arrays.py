"""np.linspace with array or numpy-scalar endpoints: (num, *shape)."""
from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def f(a: F64[3], b: F64[3], w: F32[N], i: I64[2, K], c: F64[4]) -> None:
    reveal_type(np.linspace(a, b, 5))
    reveal_type(np.linspace(a, b, 5, axis=-1))
    reveal_type(np.linspace(0.0, b, 5))
    reveal_type(np.linspace(w, 1.0, 4))
    reveal_type(np.linspace(i, 10, 3, axis=2))
    reveal_type(np.linspace(np.float32(0), np.float32(1), 5))
    reveal_type(np.linspace(w, 1j, 4))
    reveal_type(np.linspace(a, b, 5, dtype=np.float32))
    reveal_type(np.linspace(a, b))
    reveal_type(np.linspace(a, c, 5))
    wrong: F64[3, 5] = np.linspace(a, b, 5)  # E: (5, 3)


a = np.ones(3)
w = np.ones(7, dtype=np.float32)
i = np.ones((2, 5), dtype=np.int64)
print(
    np.linspace(a, a * 2, 5).shape,
    np.linspace(a, a * 2, 5, axis=-1).shape,
    np.linspace(w, 1.0, 4).dtype,
    np.linspace(i, 10, 3, axis=2).shape,
    np.linspace(i, 10, 3).dtype,
    np.linspace(np.float32(0), np.float32(1), 5).dtype,
    np.linspace(w, 1j, 4).dtype,
)
