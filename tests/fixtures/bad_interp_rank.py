"""np.interp reports an xp or fp that is not 1-D: numpy raises for it."""
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def resample(x: F64[N], table: F64[N, 3]) -> None:
    np.interp(x, table, x)  # E: xp of rank 2
    np.interp(x, x, table)  # E: fp of rank 2
    np.interp(x, np.ones(()), x)  # E: xp of rank 0
    np.interp(x, [[0.0, 1.0]], [0.0, 1.0])  # E: a nested display
    reveal_type(np.interp(x, x, x))


if __name__ == "__main__":
    t: Any = np.ones((5, 3))
    for xp, fp in ((t, np.ones(5)), (np.ones(5), t), (np.ones(()), np.ones(5)), ([[0.0, 1.0]], [0.0, 1.0])):
        try:
            np.interp(np.ones(5), xp, fp)
        except ValueError:
            print("ValueError")
