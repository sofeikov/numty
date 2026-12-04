"""np.lexsort reports keys whose shapes differ: numpy does not broadcast them."""
from typing import Any

import numpy as np


def sorts() -> None:
    np.lexsort((np.ones(3), np.ones(4)))  # E: (3,) against (4,)
    np.lexsort((np.ones(3), np.ones((1, 3))))  # E: a rank more
    np.lexsort((np.ones((2, 3)), np.ones((2, 1))))  # E: no broadcasting
    np.lexsort((np.ones(3), np.ones(3)))


if __name__ == "__main__":
    line: Any = np.ones(3)
    calls = (
        lambda: np.lexsort((line, np.ones(4))),
        lambda: np.lexsort((line, np.ones((1, 3)))),
        lambda: np.lexsort((np.ones((2, 3)), line[:1].reshape(1, 1) * np.ones((2, 1)))),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
