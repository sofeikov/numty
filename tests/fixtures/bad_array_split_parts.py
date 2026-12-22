"""One part of an array_split is not another, and two of three are not the whole."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def two_of_three(x: F64[N]) -> F64[N]:
    a, b, _ = np.array_split(x, 3)
    return np.concatenate([a, b])


def twice(z: F64[5]) -> None:
    a, b = np.array_split(z, 2)
    a + b
