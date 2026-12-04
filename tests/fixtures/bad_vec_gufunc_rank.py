"""np.matvec, np.vecmat and np.vecdot report an operand below its core rank."""
from typing import Any

import numpy as np


def products() -> None:
    np.matvec(np.ones(3), np.ones(3))  # E: a 1-D matrix
    np.vecmat(np.ones(3), np.ones(3))  # E: a 1-D matrix
    np.vecdot(np.ones(()), np.ones(3))  # E: a 0-d vector
    np.matvec(np.ones((2, 3)), np.ones(()))  # E: a 0-d vector
    np.matvec(np.ones((2, 3)), np.ones(3))


if __name__ == "__main__":
    line: Any = np.ones(3)
    point: Any = np.ones(())
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.matvec(line, line),
        lambda: np.vecmat(line, line),
        lambda: np.vecdot(point, line),
        lambda: np.matvec(grid, point),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
