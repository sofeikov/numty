"""np.ravel_multi_index reports a literal coordinate outside [0, size) of its axis."""
from typing import Any

import numpy as np


def ravels() -> None:
    np.ravel_multi_index((2, 0), (2, 3))  # E: 2 past axis 0
    np.ravel_multi_index((-1, 0), (2, 3))  # E: negative
    np.ravel_multi_index(([0, 2], [0, 0]), (2, 3))  # E: 2 past axis 0
    np.ravel_multi_index((1, 3), (2, 3), mode="raise")  # E: 3 past axis 1
    np.ravel_multi_index((1, 2), (2, 3))
    np.ravel_multi_index((2, 0), (2, 3), mode="wrap")
    np.ravel_multi_index((0, 5), (2, 3), mode=("raise", "clip"))


if __name__ == "__main__":
    two: Any = 2
    calls = (
        lambda: np.ravel_multi_index((two, 0), (2, 3)),
        lambda: np.ravel_multi_index((-two // two, 0), (2, 3)),
        lambda: np.ravel_multi_index(([0, two], [0, 0]), (2, 3)),
        lambda: np.ravel_multi_index((1, two + 1), (2, 3), mode="raise"),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
