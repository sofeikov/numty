"""Reshapes to sizes with a floor division whose count is never the count of the input."""
from typing import TypeVar

import numpy as np

from numty import F64

B = TypeVar("B", bound=int)
D = TypeVar("D", bound=int)


def thirds_of_halves(x: F64[D]) -> None:
    d, = x.shape
    x.reshape(3, d // 2)


def same_half(x: F64["D//2", 3]) -> None:
    d, _ = x.shape
    x.reshape(d, 2)


def halves_of_quarters(x: F64[B, D]) -> None:
    b, d = x.shape
    x.reshape(b, 2, d // 4)


def twice_the_pairs(x: F64[B, D]) -> None:
    b, d = x.shape
    np.reshape(x, (b, 2 * (d // 2), 2))


if __name__ == "__main__":
    raised = 0
    for d in range(4, 40):
        for call in (
            lambda: thirds_of_halves(np.zeros(d)), lambda: same_half(np.zeros((d // 2, 3))),
            lambda: halves_of_quarters(np.zeros((3, d))), lambda: twice_the_pairs(np.zeros((3, d))),
        ):
            try:
                call()
            except ValueError:
                raised += 1
    print(raised, "of", 36 * 4, "raise")
