"""np.append with an axis reports two arrays of different rank, as np.concatenate does."""
from typing import Any

import numpy as np


def appends() -> None:
    np.append(np.ones((2, 3)), np.ones(3), axis=0)  # E: 2 against 1
    np.append(np.ones((2, 3)), np.ones((1, 2, 3)), axis=0)  # E: 2 against 3
    np.append(np.ones((2, 3)), np.ones((1, 3)), axis=0)
    np.append(np.ones((2, 3)), np.ones(3))


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.append(grid, np.ones(3), axis=0),
        lambda: np.append(grid, np.ones((1, 2, 3)), axis=0),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
