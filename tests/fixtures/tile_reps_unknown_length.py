"""A list, an array or a tuple of unknown length as `reps` of np.tile is any number of counts."""

from typing import TypeVar, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def several(z: F64[N, M], reps: tuple[int, ...], listed: list[int], counts: np.ndarray) -> None:
    np.tile(np.zeros((2, 3)), reps) + np.zeros((4, 3))
    np.tile(np.zeros((2, 3)), reps)[3]
    reveal_type(np.tile(z, listed))
    reveal_type(np.tile(z, counts))
    reveal_type(np.tile(z, (2, *reps[1:])))
    ones = [1] * z.ndim
    ones[0] = 2
    reveal_type(np.tile(z, ones))


def one(z: F64[N, M], n: int, i: np.int64) -> None:
    reveal_type(np.tile(z, n))
    reveal_type(np.tile(z, i))
    reveal_type(np.tile(z, max(len(z), 2)))
    np.tile(np.zeros((2, 3)), n)[3]


if __name__ == "__main__":
    a = np.ones((7, 5))
    several(a, (2, 1), [2, 4], np.array([2, 1]))
    print(np.tile(a, [2, 4]).shape, np.tile(a, np.array([2, 1])).shape, np.tile(a, max(len(a), 2)).shape)
    try:
        one(a, 2, np.int64(2))
    except IndexError:
        print("IndexError")
