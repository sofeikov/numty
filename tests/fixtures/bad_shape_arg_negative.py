"""np.resize, np.indices, np.unravel_index, np.ravel_multi_index and as_strided report a negative size."""
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import as_strided


def shaped(x: Any) -> None:
    np.resize(np.ones(6), (-1, 2))  # E: negative
    np.indices((-1, 2))  # E: negative
    np.unravel_index(np.arange(3), (-1, 2))  # E: negative
    np.ravel_multi_index((np.arange(2), np.arange(2)), (-3, 2))  # E: negative
    as_strided(np.ones(6), shape=(-1, 2))  # E: negative
    reveal_type(np.indices((2, 3)))


if __name__ == "__main__":
    neg: Any = -1
    calls = (
        lambda: np.resize(np.ones(6), (neg, 2)),
        lambda: np.indices((neg, 2)),
        lambda: np.unravel_index(np.arange(3), (neg, 2)),
        lambda: np.ravel_multi_index((np.arange(2), np.arange(2)), (3 * neg, 2)),
        lambda: as_strided(np.ones(6), shape=(neg, 2)),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
