"""np.interp has the shape of x; xp and fp are compared (issue 406)."""
from typing import TypeVar

import numpy as np

from numty import Arr, F64

K = TypeVar("K", bound=int)
T = TypeVar("T", bound=int)
M = TypeVar("M", bound=int)


def resample(tout: F64[K], t: F64[T], u: F64[T, M], z: Arr[np.complex128, T]) -> F64[K, M]:
    out = np.zeros((tout.shape[0], u.shape[1]))
    reveal_type(np.interp(tout, t, u[:, 0]))
    reveal_type(np.interp(0.5, t, u[:, 0]))
    reveal_type(np.interp(u, t, t))
    reveal_type(np.interp(tout, t, z))
    reveal_type(np.interp(tout, t, u[0, :]))
    reveal_type(np.interp(tout, np.zeros(3), np.zeros(4)))
    for j in range(u.shape[1]):
        out[:, j] = np.interp(tout, t, u[:, j])
        out[:, j] = np.interp(t, tout, u[:, j])
    return out


print(np.interp(np.zeros((2, 5)), np.arange(3.0), np.arange(3.0)).shape, type(np.interp(0.5, [0, 1], [0, 1])).__name__)
