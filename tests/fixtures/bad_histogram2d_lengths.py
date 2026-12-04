"""np.histogram2d reports x and y of different lengths."""
from typing import Any, Literal, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def counts(a: F64[N], b: F64[N], three: F64[Literal[3]], five: F64[Literal[5]]) -> None:
    np.histogram2d(np.ones(3), np.ones(4))  # E: 3 and 4
    np.histogram2d(three, five, bins=(2, 3))  # E: 3 and 5
    np.histogram2d(a, b)  # one name: one length
    np.histogram2d(a, np.ones(4))  # N may be 4


if __name__ == "__main__":
    x: Any = np.ones(3)
    for y in (np.ones(4), np.ones(5)):
        try:
            np.histogram2d(x, y)
        except ValueError:
            print("ValueError")
