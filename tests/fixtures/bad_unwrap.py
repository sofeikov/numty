"""np.unwrap reports a 0-d p and an axis out of range."""
from typing import Any

import numpy as np


def phases() -> None:
    np.unwrap(np.ones(()))  # E: 0-d
    np.unwrap(np.ones((2, 3)), axis=3)  # E: axis out of range
    np.unwrap(np.ones((2, 3)), axis=-3, period=np.float64(1.0))  # E: with a numpy period
    np.unwrap(np.ones(3, np.int64), axis=1)  # E: axis out of range
    np.unwrap(np.ones((2, 3)), axis=0)


if __name__ == "__main__":
    point: Any = np.ones(())
    grid: Any = np.ones((2, 3))
    line: Any = np.ones(3, np.int64)
    calls = (
        lambda: np.unwrap(point),
        lambda: np.unwrap(grid, axis=3),
        lambda: np.unwrap(grid, axis=-3, period=np.float64(1.0)),
        lambda: np.unwrap(line, axis=1),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
