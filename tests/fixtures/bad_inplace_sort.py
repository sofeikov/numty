"""a.sort() and a.partition(kth) report an axis out of range and a kth past the axis."""
from typing import Any

import numpy as np


def in_place() -> None:
    np.ones((2, 3)).sort(axis=3)  # E: axis out of range
    np.ones(()).sort()  # E: -1 of a 0-d array
    np.ones(3).partition(5)  # E: kth past the axis
    np.ones((2, 3)).partition(1, axis=3)  # E: axis out of range
    np.ones((2, 3)).partition(-4, axis=0)  # E: kth before the axis
    np.ones((2, 3)).sort(axis=0)
    np.ones((2, 3)).partition(2)


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    point: Any = np.ones(())
    line: Any = np.ones(3)
    calls = (
        lambda: grid.sort(axis=3),
        lambda: point.sort(),
        lambda: line.partition(5),
        lambda: grid.partition(1, axis=3),
        lambda: grid.partition(-4, axis=0),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
