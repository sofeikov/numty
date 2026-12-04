"""np.unstack reports a 0-d array and an axis out of range."""
from typing import Any

import numpy as np


def rows(a: np.ndarray[tuple[int, int], np.dtype[np.float64]]) -> None:
    np.unstack(np.ones(()))  # E: 0-d
    np.unstack(np.ones((2, 3)), axis=2)  # E: axis out of range
    np.unstack(np.ones((2, 3)), axis=-3)  # E: axis out of range
    np.unstack(np.ones((2, 3)), axis=-2)


if __name__ == "__main__":
    point: Any = np.ones(())
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.unstack(point),
        lambda: np.unstack(grid, axis=2),
        lambda: np.unstack(grid, axis=-3),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
