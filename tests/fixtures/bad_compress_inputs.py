"""np.compress and a.compress report a condition, axis or True numpy refuses."""
from typing import Any

import numpy as np


def kept(a: np.ndarray[tuple[int, int], np.dtype[np.float64]]) -> None:
    a2 = np.ones((2, 3))
    np.compress(np.ones((2, 2), bool), a2, axis=0)  # E: 2-d condition
    np.compress([True, False, True], a2, axis=0)  # E: True past axis 0
    np.compress([True], a2, axis=3)  # E: axis out of range
    a2.compress([True], axis=-3)  # E: axis out of range
    np.compress([False, False, False, False, False, False, True], a2)  # E: True past the 6 items
    np.compress([True, False, True], a2, axis=1)


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    square: Any = np.ones((2, 2), bool)
    calls = (
        lambda: np.compress(square, grid, axis=0),
        lambda: np.compress([True, False, True], grid, axis=0),
        lambda: np.compress([True], grid, axis=3),
        lambda: grid.compress([True], axis=-3),
        lambda: np.compress([False, False, False, False, False, False, True], grid),
    )
    for call in calls:
        try:
            call()
        except (ValueError, IndexError) as e:
            print(type(e).__name__)
