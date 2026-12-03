"""A list of literal positions that leaves an axis of a known size."""
from typing import TypeVar

import numpy as np
from numty import F64

N = TypeVar("N", bound=int)


def f(a: F64[2, 5, 4], s: F64[N, 4], k: int) -> None:
    a[..., [0, 4]]  # E
    a[:, :, [0, 4]]  # E
    a[None, ..., [0, -5]]  # E
    a[[0, 2]]  # E
    a[[0, 1], [0, 5]]  # E
    s[:, [0, 7]]  # E
    a[..., [4]] = 1.0  # E
    reveal_type(a[..., [0, 3]])
    reveal_type(a[[-2, -1]])
    reveal_type(a[[True, False]])  # a mask, not positions
    reveal_type(s[[0, 7]])  # the axis is N: not known
    reveal_type(s[:, [0, k]])  # k is not a literal


if __name__ == "__main__":
    x = np.zeros((2, 5, 4))
    for index in ((..., [0, 4]), (slice(None), slice(None), [0, 4]), (None, ..., [0, -5]), ([0, 2],), ([0, 1], [0, 5])):
        try:
            x[index]
            print("ok")
        except IndexError:
            print("IndexError")
    print(x[..., [0, 3]].shape, x[[-2, -1]].shape)
