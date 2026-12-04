"""np.vsplit, np.hsplit and np.dsplit report an array below the rank they split."""
from typing import Any

import numpy as np


def splits() -> None:
    np.vsplit(np.ones(4), 2)  # E: 1-D
    np.dsplit(np.ones((2, 4)), 2)  # E: 2-D
    np.hsplit(np.ones(()), 1)  # E: 0-d
    np.vsplit(np.ones((2, 4)), 2)
    np.hsplit(np.ones(4), 2)
    np.dsplit(np.ones((2, 2, 4)), 2)


if __name__ == "__main__":
    line: Any = np.ones(4)
    grid: Any = np.ones((2, 4))
    point: Any = np.ones(())
    calls = (lambda: np.vsplit(line, 2), lambda: np.dsplit(grid, 2), lambda: np.hsplit(point, 1))
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
