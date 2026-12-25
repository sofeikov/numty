"""Uses of a mask in one pass of a loop, with no write between them, that do not fit."""
from typing import TypeVar

import numpy as np

from numty import Bool, F64

N = TypeVar("N", bound=int)


def f(x: F64[N], y: F64[N], other: Bool[N]) -> None:
    keep = x > 0
    for i in range(2):
        x[keep][1:] - y[keep]  # E: one less
        x[keep] - y[other]  # E: another mask
        x[keep] - y  # E
        keep[i] = False


if __name__ == "__main__":
    try:
        f(np.ones(5), np.ones(5), np.ones(5) > 0)
    except ValueError:
        print("ValueError")
