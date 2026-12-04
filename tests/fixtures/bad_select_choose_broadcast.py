"""np.select and np.choose report operands that cannot broadcast together."""
from typing import Any

import numpy as np

from numty import F64, I64


def pick(a: F64[3, 4], b: F64[3, 5], i: I64[3, 4], stacked: F64[2, 3, 5]) -> None:
    np.select([a > 0, b > 0], [a, b])  # E: (3, 4) against (3, 5)
    np.select([a > 0], [b])  # E: the choice against the condition
    np.choose(i, [a, b])  # E: (3, 4) against (3, 5)
    np.choose(i, stacked)  # E: (3, 4) against (3, 5)
    i.choose([a, b])  # E: (3, 4) against (3, 5)
    reveal_type(np.select([a > 0], [a]))


if __name__ == "__main__":
    x: Any = np.ones((3, 4))
    y: Any = np.ones((3, 5))
    k: Any = np.zeros((3, 4), dtype=np.int64)
    calls = (
        lambda: np.select([x > 0, y > 0], [x, y]),
        lambda: np.select([x > 0], [y]),
        lambda: np.choose(k, [x, y]),
        lambda: np.choose(k, np.ones((2, 3, 5))),
        lambda: k.choose([x, y]),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
