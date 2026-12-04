"""np.ravel_multi_index reports a count of indices other than the length of dims."""
from typing import Any

import numpy as np


def flat(i: np.ndarray[tuple[int], np.dtype[np.intp]]) -> None:
    np.ravel_multi_index((i,), (3, 4))  # E: 1 for 2
    np.ravel_multi_index((i, i, i), (3, 4))  # E: 3 for 2
    np.ravel_multi_index((1, 2, 3), (3, 4))  # E: scalars too
    np.ravel_multi_index((1,), 5)  # an int dims is one dimension


if __name__ == "__main__":
    index = np.zeros(2, np.intp)
    picks: list[Any] = [(index,), (index, index, index), (1, 2, 3)]
    for multi in picks:
        try:
            np.ravel_multi_index(multi, (3, 4))
        except ValueError:
            print("ValueError")
    print(np.ravel_multi_index((1,), 5))
