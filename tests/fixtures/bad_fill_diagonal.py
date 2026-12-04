"""np.fill_diagonal reports an array numpy has no diagonal for."""
from typing import Any

import numpy as np


def diagonals(n: int) -> None:
    np.fill_diagonal(np.ones(3), 1.0)  # E: 1-D
    np.fill_diagonal(np.ones(()), 1.0)  # E: 0-d
    np.fill_diagonal(np.ones((2, 3, 3)), 1.0)  # E: 3-D with sides of two lengths
    b = np.ones((n,))
    np.fill_diagonal(b, 1.0)  # E: 1-D of an unknown side too
    np.fill_diagonal(np.ones((2, 3)), 1.0)
    np.fill_diagonal(np.ones((3, 3, 3)), 1.0)
    np.fill_diagonal(np.ones((n, 3, 3)), 1.0)


if __name__ == "__main__":
    shapes: Any = [(3,), (), (2, 3, 3), (4,)]
    for shape in shapes:
        try:
            np.fill_diagonal(np.ones(shape), 1.0)
        except ValueError as e:
            print(type(e).__name__)
    a = np.zeros((2, 3))
    np.fill_diagonal(a, 1.0)
    print(a.sum())
