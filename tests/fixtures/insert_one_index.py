"""np.insert at one integer index adds the first axis of the values padded to the array's rank."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
L = TypeVar("L", bound=int)


def inserted(x: F64[N, K], m: F64[3, 4], a: F64[3], v: F64[L]) -> None:
    reveal_type(np.insert(x, 0, 1.0, axis=1))
    reveal_type(np.insert(m, 1, [1, 2, 3], axis=1))
    reveal_type(np.insert(m, 1, np.zeros((3, 1)), axis=1))
    reveal_type(np.insert(m, 1, np.zeros((2, 4)), axis=0))
    reveal_type(np.insert(m, 1, 0.0))
    reveal_type(np.insert(a, 1, v))
    reveal_type(np.insert(m, [0, 1], 0.0, axis=1))


if __name__ == "__main__":
    m = np.ones((3, 4))
    print(np.insert(np.ones((5, 2)), 0, 1.0, axis=1).shape, np.insert(m, 1, [1, 2, 3], axis=1).shape)
    print(np.insert(m, 1, np.zeros((3, 1)), axis=1).shape, np.insert(m, 1, np.zeros((2, 4)), axis=0).shape)
    print(np.insert(m, 1, 0.0).shape, np.insert(np.ones(3), 1, np.ones(6)).shape)
