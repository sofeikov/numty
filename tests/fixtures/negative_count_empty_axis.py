"""A negative tile or repeat count is accepted where the axis it multiplies is empty."""
from typing import Literal, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
Empty = np.ndarray[tuple[Literal[0]], np.dtype[np.float64]]
Wide = np.ndarray[tuple[Literal[2], Literal[0]], np.dtype[np.float64]]


def show(e: Empty, w: Wide, x: F64[3], n: F64[N]) -> None:
    reveal_type(np.tile(e, -1))  # line 14
    reveal_type(np.repeat(e, -1))
    reveal_type(e.repeat(-1))  # line 16
    reveal_type(np.tile(e, (2, -1)))
    reveal_type(np.repeat(w, -1, axis=1))  # line 18
    reveal_type(np.repeat(w, -1))
    np.repeat(w, -1, axis=0)  # line 20: axis 0 has 2 elements
    np.tile(x, -1)
    np.repeat(x, -1)  # line 22
    np.tile(n, -1)  # N is likely not 0


if __name__ == "__main__":
    e, w = np.zeros(0), np.zeros((2, 0))
    print(np.tile(e, -1).shape, np.repeat(e, -1).shape, e.repeat(-1).shape, np.tile(e, (2, -1)).shape)
    print(np.repeat(w, -1, axis=1).shape, np.repeat(w, -1).shape)
    neg = int("-1")  # a count mypy does not read: these calls are the ones numty reports above
    for call in (lambda: np.repeat(w, neg, axis=0), lambda: np.tile(np.zeros(3), neg), lambda: np.repeat(np.zeros(3), neg)):
        try:
            call()
        except ValueError as error:
            print(type(error).__name__)
