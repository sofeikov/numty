"""One mask with no write between its uses has one count, before a write and after it."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def f(x: F64[N]) -> None:
    keep = x > 0
    a = x[keep]
    a[1:] - x[keep]  # E
    keep[0] = False
    b = x[keep]
    b[1:] - x[keep]  # E


if __name__ == "__main__":
    try:
        f(np.ones(5))
    except ValueError:
        print("ValueError")
