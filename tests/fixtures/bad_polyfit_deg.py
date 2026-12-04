"""np.polyfit reports a negative deg, and its reports stand alone with cov= and full=."""
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def fits(x: F64[N], z: F64[M]) -> None:
    a = np.ones(5)
    np.polyfit(a, a, -1)  # E: deg below 0
    np.polyfit(a, a, deg=-2, cov=True)  # E: deg below 0
    np.polyfit(a, a, -1, full=True)  # E: deg below 0
    np.polyfit(np.ones((2, 2)), a, 1, cov=True)  # E: 1-D x
    np.polyfit(a, np.ones(4), 1, full=True)  # E: same length
    np.polyfit(x, z, 1, cov=True)  # E: [numty-names]
    np.polyfit(a, a, 0)


if __name__ == "__main__":
    five: Any = np.ones(5)
    minus: Any = -1
    calls = (
        lambda: np.polyfit(five, five, minus),
        lambda: np.polyfit(five, five, deg=2 * minus, cov=True),
        lambda: np.polyfit(five, five, minus, full=True),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
