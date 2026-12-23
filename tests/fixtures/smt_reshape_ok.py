"""A reshape whose element count divides for a reason no linear rule sees (issue 594)."""
from typing import TypeVar, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def pairs(x: F64[N, "N+1"]) -> None:
    # One of N and N+1 is even, so 2 divides N*(N+1) at every N.
    halves = x.reshape(2, -1)
    columns = np.reshape(x, (-1, 2))
    reveal_type(halves)
    reveal_type(columns)
    print(halves.shape, columns.shape)


def square(x: F64[N, N]) -> None:
    # N*N is odd at an odd N: nothing is known of the quotient.
    reveal_type(x.reshape(2, -1))


if __name__ == "__main__":
    pairs(np.zeros((3, 4)))
    pairs(np.zeros((4, 5)))
