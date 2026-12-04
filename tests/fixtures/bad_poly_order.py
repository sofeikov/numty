"""np.polyder and np.polyint report a literal order m below 0."""
from typing import Any

import numpy as np


def orders() -> None:
    np.polyder(np.ones(3), -1)  # E: m below 0
    np.polyint(np.ones(3), -2)  # E: m below 0
    np.polyder([1.0, 2.0], m=-1)  # E: a list p too
    np.polyint(np.poly1d([1.0, 2.0]), -1)  # E: a poly1d too
    np.polyint(np.ones(3), -1, k=[1.0])  # E: with k
    np.polyder(np.ones(3), 0)


if __name__ == "__main__":
    minus: Any = -1
    calls = (
        lambda: np.polyder(np.ones(3), minus),
        lambda: np.polyint(np.ones(3), 2 * minus),
        lambda: np.polyder([1.0, 2.0], m=minus),
        lambda: np.polyint(np.poly1d([1.0, 2.0]), minus),
        lambda: np.polyint(np.ones(3), minus, k=[1.0]),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
