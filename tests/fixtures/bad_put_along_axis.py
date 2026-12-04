"""np.put_along_axis reports the axis and indices take_along_axis reports."""
from typing import Any

import numpy as np


def puts() -> None:
    i = np.ones((2, 3), dtype=np.int64)
    np.put_along_axis(np.ones((2, 3)), i, 1.0, axis=2)  # E: axis out of range
    np.put_along_axis(np.ones((2, 3)), np.ones(3, dtype=np.int64), 1.0, axis=0)  # E: rank 1 indices
    np.put_along_axis(np.ones((2, 3)), i, 1.0, axis=None)  # E: 2-d indices with axis=None
    np.put_along_axis(np.ones((2, 3)), np.ones((3, 3), dtype=np.int64), 1.0, axis=1)  # E: 3 against 2
    np.put_along_axis(np.ones((2, 3)), np.ones((2, 1), dtype=np.int64), 1.0, axis=1)
    np.put_along_axis(np.ones((2, 3)), np.ones(6, dtype=np.int64), 1.0, axis=None)


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.put_along_axis(grid, np.ones((2, 3), dtype=np.int64), 1.0, axis=2),
        lambda: np.put_along_axis(grid, np.ones(3, dtype=np.int64), 1.0, axis=0),
        lambda: np.put_along_axis(grid, np.ones((2, 3), dtype=np.int64), 1.0, axis=None),
        lambda: np.put_along_axis(grid, np.ones((3, 3), dtype=np.int64), 1.0, axis=1),
    )
    for call in calls:
        try:
            call()
        except (IndexError, ValueError) as e:
            print(type(e).__name__)
