"""a.put(ind, v) and np.put(a, ind, v) report a literal index out of range."""
from typing import Any

import numpy as np


def puts() -> None:
    np.ones((2, 3)).put(6, 0.0)  # E: past the end
    np.ones((2, 3)).put(-7, 0.0)  # E: before the start
    np.ones((2, 3)).put([0, 7], [1.0, 2.0])  # E: 7 past the end
    np.ones((2, 3)).put(7, 0.0, mode="raise")  # E: past the end
    np.put(np.ones(3), 3, 0.0)  # E: past the end
    np.ones(()).put(1, 0.0)  # E: size 1
    np.ones((2, 3)).put(5, 0.0)
    np.ones((2, 3)).put(-6, 0.0)
    np.ones((2, 3)).put(7, 0.0, mode="wrap")
    np.put(np.ones(3), 3, 0.0, mode="clip")
    np.ones((2, 3)).put(7, [])


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    line: Any = np.ones(3)
    point: Any = np.ones(())
    seven: Any = 7
    calls = (
        lambda: grid.put(6, 0.0),
        lambda: grid.put(-seven, 0.0),
        lambda: grid.put([0, seven], [1.0, 2.0]),
        lambda: grid.put(seven, 0.0, mode="raise"),
        lambda: np.put(line, 3, 0.0),
        lambda: point.put(1, 0.0),
    )
    for call in calls:
        try:
            call()
        except IndexError as e:
            print(type(e).__name__)
