"""a.item() reports a missing index, an index out of range and a count of indices other than the rank."""
from typing import Any

import numpy as np


def scalar() -> None:
    np.ones((2, 3)).item()  # E: size 6, no index
    np.ones((2, 3)).item(7)  # E: flat index past the end
    np.ones((2, 3)).item(-7)  # E: flat index before the start
    np.ones((2, 3)).item(2, 0)  # E: 2 past axis 0
    np.ones((2, 3)).item(1, 2, 0)  # E: three indices for two dimensions
    np.ones((2, 3)).item((1, 3))  # E: 3 past axis 1
    np.ones(()).item(1)  # E: size 1
    np.ones((2, 3)).item(5)
    np.ones((2, 3)).item((5,))
    np.ones((2, 3)).item(-1, -3)
    np.ones(()).item()
    np.ones((1, 1)).item()


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    point: Any = np.ones(())
    seven: Any = 7
    calls = (
        lambda: grid.item(),
        lambda: grid.item(seven),
        lambda: grid.item(-seven),
        lambda: grid.item(2, 0),
        lambda: grid.item(1, 2, 0),
        lambda: grid.item((1, 3)),
        lambda: point.item(1),
    )
    for call in calls:
        try:
            call()
        except (IndexError, ValueError) as e:
            print(type(e).__name__)
