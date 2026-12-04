"""ufunc.reduce/accumulate of a list of arrays of one shape: numpy stacks them first."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
V = np.ndarray[tuple[N], np.dtype[np.float64]]


def masks(v: V[N]) -> None:
    reveal_type(np.logical_and.reduce([v > 0, v < 1, np.isfinite(v)]))
    reveal_type(np.logical_or.reduce((v > 0, v < 1)))
    reveal_type(np.maximum.reduce([v, 2 * v]))
    reveal_type(np.add.accumulate([v, v]))
    reveal_type(np.add.reduce([v, v], axis=1))
    wrong: np.ndarray[tuple[N], np.dtype[np.float64]] = np.logical_and.reduce([v > 0, v < 1])  # E: bool


if __name__ == "__main__":
    v = np.linspace(-1.0, 2.0, 4)
    print(
        np.logical_and.reduce([v > 0, v < 1, np.isfinite(v)]).shape,
        np.logical_or.reduce((v > 0, v < 1)).dtype,
        np.maximum.reduce([v, 2 * v]).shape,
        np.add.accumulate([v, v]).shape,
        np.add.reduce([v, v], axis=1).shape,
    )
