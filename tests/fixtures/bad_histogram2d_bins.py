"""np.histogram2d and np.histogramdd report a literal count of bins below 1."""
from typing import Any

import numpy as np


def counts() -> None:
    x = np.ones(3)
    np.histogram2d(x, x, bins=0)  # E: one count for both
    np.histogram2d(x, x, bins=[3, -1])  # E: the second count
    np.histogramdd(np.ones((3, 2)), bins=0)  # E: one count for every axis
    np.histogramdd(np.ones((3, 2)), bins=(2, 0))  # E: the second count
    np.histogram2d(x, x, bins=[np.ones(4), np.ones(5)])  # arrays of edges


if __name__ == "__main__":
    points = np.ones(3)
    sample = np.ones((3, 2))
    zero: Any = 0
    calls = (
        lambda: np.histogram2d(points, points, bins=zero),
        lambda: np.histogram2d(points, points, bins=[3, zero - 1]),
        lambda: np.histogramdd(sample, bins=zero),
        lambda: np.histogramdd(sample, bins=(2, zero)),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
