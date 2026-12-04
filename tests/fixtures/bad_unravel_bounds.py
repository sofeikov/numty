"""np.unravel_index reports a literal index outside [0, size)."""
from typing import Any

import numpy as np


def unravels() -> None:
    np.unravel_index(6, (2, 3))  # E: past the end
    np.unravel_index(-1, (2, 3))  # E: negative
    np.unravel_index([0, 7], (2, 3))  # E: 7 past the end
    np.unravel_index(1, ())  # E: size 1
    np.unravel_index(5, (2, 3))
    np.unravel_index(0, ())


if __name__ == "__main__":
    six: Any = 6
    calls = (
        lambda: np.unravel_index(six, (2, 3)),
        lambda: np.unravel_index(-1 * six // six, (2, 3)),
        lambda: np.unravel_index([0, six + 1], (2, 3)),
        lambda: np.unravel_index(six // six, ()),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
