"""np.vander reports an x that is not 1-D."""
from typing import Any

import numpy as np


def vanders() -> None:
    np.vander(np.ones((2, 3)))  # E: 2-D
    np.vander(np.ones(()))  # E: 0-d
    np.vander(np.ones(3))


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    point: Any = np.ones(())
    for x in (grid, point):
        try:
            np.vander(x)
        except ValueError as e:
            print(type(e).__name__)
