"""np.trapezoid reports an x whose spacings do not broadcast with y's pairs."""
from typing import Any

import numpy as np


def areas() -> None:
    np.trapezoid(np.ones(3), x=np.ones(4))  # E: 3 spacings against 2 pairs
    np.trapezoid(np.ones((2, 3)), x=np.ones((2, 4)))  # E: along the last axis
    np.trapezoid(np.ones((2, 3)), x=np.ones((3, 3)))  # E: 3 rows against 2
    np.trapezoid(np.ones(3), x=np.ones(3))
    np.trapezoid(np.ones(5), x=np.ones(2))
    np.trapezoid(np.ones((2, 3)), x=np.ones((1, 3)))
    np.trapezoid(np.ones((2, 3)), x=np.ones(3), axis=0)


if __name__ == "__main__":
    line: Any = np.ones(3)
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.trapezoid(line, x=np.ones(4)),
        lambda: np.trapezoid(grid, x=np.ones((2, 4))),
        lambda: np.trapezoid(grid, x=np.ones((3, 3))),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
