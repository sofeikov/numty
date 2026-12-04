"""np.putmask and np.place report a mask whose size is not the array's."""
from typing import Any

import numpy as np


def masks() -> None:
    np.putmask(np.ones((2, 3)), np.ones(3, dtype=bool), 0.0)  # E: size 3
    np.putmask(np.ones((2, 3)), True, 0.0)  # E: a scalar mask, size 1
    np.place(np.ones((2, 3)), np.ones((1, 3), dtype=bool), [0.0])  # E: size 3
    np.putmask(np.ones((2, 3)), np.ones(6, dtype=bool), 0.0)
    np.place(np.ones((2, 3)), np.ones((3, 2), dtype=bool), [0.0])
    np.putmask(np.ones(()), True, 0.0)


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.putmask(grid, np.ones(3, dtype=bool), 0.0),
        lambda: np.putmask(grid, True, 0.0),
        lambda: np.place(grid, np.ones((1, 3), dtype=bool), [0.0]),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
