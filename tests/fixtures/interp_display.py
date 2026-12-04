"""np.interp and np.digitize with list displays: the arrays numpy makes of them."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
F = np.dtype[np.float64]


def lookup(t: np.ndarray[tuple[N], F]) -> None:
    reveal_type(np.interp([0.5, 1.5], [0.0, 1.0], [0.0, 2.0]))
    reveal_type(np.interp(t, (0.0, 1.0), (0.0, 2.0)))
    reveal_type(np.digitize([1, 2, 3], [0.0, 1.5]))
    reveal_type(np.digitize([[1.0], [2.0]], (0.0, 1.5)))
    bad = np.interp(t, [0.0, 1.0, 2.0], [0.0, 2.0])  # E: 3 vs 2
    worse = np.interp([0.5], [0.0, 1.0, 2.0], [0.0, 2.0])  # E: 3 vs 2


if __name__ == "__main__":
    print(
        np.interp([0.5, 1.5], [0.0, 1.0], [0.0, 2.0]).shape,
        np.interp(np.ones(4), (0.0, 1.0), (0.0, 2.0)).shape,
        np.digitize([1, 2, 3], [0.0, 1.5]).shape,
        np.digitize([[1.0], [2.0]], (0.0, 1.5)).shape,
    )
