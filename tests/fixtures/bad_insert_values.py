"""np.insert at one index along an axis reports values that do not fit the slot."""
from typing import Any

import numpy as np


def inserts() -> None:
    np.insert(np.ones((2, 3)), 1, [1.0, 2.0], axis=0)  # E: 2 against axis 1 of size 3
    np.insert(np.ones((2, 3)), 1, [1.0, 2.0, 3.0], axis=1)  # E: 3 against axis 0 of size 2
    np.insert(np.ones((2, 3)), 1, np.ones(2), axis=0)  # E: 2 against axis 1 of size 3
    np.insert(np.ones((2, 3)), 1, [1.0, 2.0, 3.0], axis=0)
    np.insert(np.ones((2, 3)), 1, [1.0, 2.0], axis=1)
    np.insert(np.ones((2, 3)), 1, np.ones((2, 2)), axis=1)
    np.insert(np.ones((2, 3)), 1, 5.0, axis=0)


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.insert(grid, 1, [1.0, 2.0], axis=0),
        lambda: np.insert(grid, 1, [1.0, 2.0, 3.0], axis=1),
        lambda: np.insert(grid, 1, np.ones(2), axis=0),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
