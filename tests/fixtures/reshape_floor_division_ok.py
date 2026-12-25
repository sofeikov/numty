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


if __name__ == "__main__":
    print(heads(np.zeros((4, 16))).shape, pool(np.zeros((4, 6))).shape)
    rounded_up(np.zeros(6))
