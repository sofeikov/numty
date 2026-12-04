"""np.cumulative_sum and cumulative_prod report a missing axis for more than one dimension."""
from typing import Any

import numpy as np


def totals() -> None:
    np.cumulative_sum(np.ones((2, 3)))  # E: no axis
    np.cumulative_prod(np.ones((2, 3, 4)), include_initial=True)  # E: no axis
    np.cumulative_sum(np.ones((2, 3)), axis=None)  # E: axis=None
    np.cumulative_sum(np.ones(3))
    np.cumulative_sum(np.ones((2, 3)), axis=1)


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    cube: Any = np.ones((2, 3, 4))
    calls = (
        lambda: np.cumulative_sum(grid),
        lambda: np.cumulative_prod(cube, include_initial=True),
        lambda: np.cumulative_sum(grid, axis=None),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
    print(np.cumulative_sum(np.ones(3)).shape, np.cumulative_sum(np.ones(())).shape)
