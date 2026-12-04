"""np.trapezoid reports an axis out of range, the default -1 of a 0-d y included."""
from typing import Any

import numpy as np


def areas(a2: np.ndarray[tuple[int, int], np.dtype[np.float64]]) -> None:
    np.trapezoid(np.ones(()))  # E: -1 of a 0-d y
    np.trapezoid(np.ones((2, 3)), axis=2)  # E: axis out of range
    np.trapezoid(np.ones((2, 3)), axis=-3)  # E: axis out of range
    np.trapezoid(np.ones((2, 3)), x=np.ones(2), axis=5)  # E: with x
    np.trapezoid(np.ones((2, 3)), axis=0)


if __name__ == "__main__":
    point: Any = np.ones(())
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.trapezoid(point),
        lambda: np.trapezoid(grid, axis=2),
        lambda: np.trapezoid(grid, axis=-3),
        lambda: np.trapezoid(grid, x=np.ones(2), axis=5),
    )
    for call in calls:
        try:
            call()
        except IndexError:
            print("IndexError")
