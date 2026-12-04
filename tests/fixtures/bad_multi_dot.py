"""np.linalg.multi_dot reports fewer than two arrays and a rank numpy refuses."""
from typing import Any

import numpy as np


def chains() -> None:
    g = np.ones((2, 2))
    c = np.ones((2, 2, 2))
    np.linalg.multi_dot([g])  # E: one array
    np.linalg.multi_dot([g, c, g])  # E: a 3-d array between the ends
    np.linalg.multi_dot([c, g, g])  # E: a 3-d first array
    np.linalg.multi_dot([g, np.ones(2), g])  # E: a 1-d array between the ends
    np.linalg.multi_dot([g, g, np.ones(2)])
    np.linalg.multi_dot([c, c])


if __name__ == "__main__":
    grid: Any = np.ones((2, 2))
    cube: Any = np.ones((2, 2, 2))
    alone: Any = [grid]
    calls = (
        lambda: np.linalg.multi_dot(alone),
        lambda: np.linalg.multi_dot([grid, cube, grid]),
        lambda: np.linalg.multi_dot([cube, grid, grid]),
        lambda: np.linalg.multi_dot([grid, grid[0], grid]),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
