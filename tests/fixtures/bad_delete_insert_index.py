"""np.delete and np.insert report a literal index out of range of a literal size."""
from typing import Any

import numpy as np


def edits(a: np.ndarray[tuple[int], np.dtype[np.float64]]) -> None:
    np.delete(np.ones(3), 3)  # E: past the end
    np.delete(np.ones(3), -4)  # E: before the start
    np.insert(np.ones(3), 4, 0.0)  # E: past the end
    np.insert(np.ones(3), -4, 0.0)  # E: before the start
    np.delete(np.ones((2, 3)), 6)  # E: past the flattened end
    np.delete(np.ones((2, 3)), 2, axis=0)  # E: past axis 0
    reveal_type(np.insert(np.ones(3), 3, 0.0))
    reveal_type(np.insert(np.ones((2, 3)), 3, 0.0, axis=1))


if __name__ == "__main__":
    line: Any = np.ones(3)
    grid: Any = np.ones((2, 3))
    calls = (
        lambda: np.delete(line, 3),
        lambda: np.delete(line, -4),
        lambda: np.insert(line, 4, 0.0),
        lambda: np.insert(line, -4, 0.0),
        lambda: np.delete(grid, 6),
        lambda: np.delete(grid, 2, axis=0),
    )
    for call in calls:
        try:
            call()
        except IndexError:
            print("IndexError")
