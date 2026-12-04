"""np.gradient reports an axis too short among several, as it does for one."""
from typing import Any

import numpy as np


def slopes() -> None:
    np.gradient(np.ones((1, 4)))  # E: axis 0 has one element
    np.gradient(np.ones((3, 1)), axis=(0, 1))  # E: axis 1 has one element
    np.gradient(np.ones((3, 1)), axis=1)  # E: one axis, as before


if __name__ == "__main__":
    wide: Any = np.ones((1, 4))
    short: Any = np.ones((3, 1))
    calls = (
        lambda: np.gradient(wide),
        lambda: np.gradient(short, axis=(0, 1)),
        lambda: np.gradient(short, axis=1),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
