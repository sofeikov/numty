"""Reshapes to sizes with a floor division, which fit where the division is exact."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(x.shape)

B = TypeVar("B", bound=int)
D = TypeVar("D", bound=int)
H = TypeVar("H", bound=int)
W = TypeVar("W", bound=int)


def heads(x: F64[B, D]) -> F64[B, 8, "D//8"]:
    b, d = x.shape
    reveal_type(x.reshape(b, 8, d // 8))
    reveal_type(np.reshape(x, (b, d // 2, 2)))
    return x.reshape(b, 8, d // 8)


def pool(x: F64[H, W]) -> F64["H//2", 2, "W//2", 2]:
    h, w = x.shape
    return x.reshape(h // 2, 2, w // 2, 2)


def rounded_up(x: F64[D]) -> None:
    d, = x.shape
    reveal_type(x.reshape(2, (d + 1) // 2))


def few_sizes(x: F64[D], y: F64["D//2", 3]) -> None:
    # Each fits for a few sizes: D of 3, 9 and 3.
    d, = x.shape
    x.reshape(3, d // 2)
    x.reshape(9, d // 8)
    y.reshape(d)


if __name__ == "__main__":
    print(heads(np.zeros((4, 16))).shape, pool(np.zeros((4, 6))).shape)
    rounded_up(np.zeros(6))
    print(np.zeros(3).reshape(3, 3 // 2).shape, np.zeros(9).reshape(9, 9 // 8).shape, np.zeros((3 // 2, 3)).reshape(3).shape)
