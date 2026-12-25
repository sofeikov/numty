"""An index array that may be empty indexes an axis of size 0."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64, I64

P = TypeVar("P", bound=int)
Q = TypeVar("Q", bound=int)
K = TypeVar("K", bound=int)


def pick(a: F64[P, Q], idx: I64[K]) -> None:
    k = np.flatnonzero(a[0] > 2.0)
    empty = np.empty((2, 0))
    print(empty[:, k].shape, np.empty((0, 0))[idx, idx].shape)
    if TYPE_CHECKING:
        reveal_type(empty[:, k])
        reveal_type(np.empty((0, 3))[idx])
        reveal_type(np.empty((0, 0))[idx, idx])


def bad(i: int, idx: I64[3]) -> None:
    empty = np.empty((0, 3))
    for key in (0, 1):
        try:
            empty[idx] if key else empty[i]  # E: three positions; E: one
        except IndexError:
            print("IndexError")


if __name__ == "__main__":
    pick(np.ones((2, 3)), np.array([], dtype=np.int64))
    pick(np.ones((4, 5)), np.array([], dtype=np.int64))
    bad(0, np.zeros(3, dtype=np.int64))
