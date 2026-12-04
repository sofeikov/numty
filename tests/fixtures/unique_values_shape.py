"""np.unique_values is (?U,) in x's dtype, as np.unique(x) is."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def distinct(x: F64[N, K], w: F32[N], i: I32[N]) -> None:
    reveal_type(np.unique_values(x))
    reveal_type(np.unique_values(w))
    reveal_type(np.unique_values(i))
    reveal_type(np.unique_values(np.ones((2, 3), np.int16)))


if __name__ == "__main__":
    a = np.array([[3, 1], [3, 2]], np.int16)
    print(np.unique_values(a).shape, np.unique_values(a).dtype)
