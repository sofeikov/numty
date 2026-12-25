"""An index array that may be empty indexes an axis of size 0."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64, I64

P = TypeVar("P", bound=int)
Q = TypeVar("Q", bound=int)
K = TypeVar("K", bound=int)


def pick(a: F64[P, Q], idx: I64[K], some: I64[int]) -> None:
    k = np.flatnonzero(a[0] > 2.0)
    empty = np.empty((2, 0))
    print(empty[:, k].shape, np.empty((0, 0))[idx, idx].shape)
    if TYPE_CHECKING:
        reveal_type(empty[:, k])
        reveal_type(np.empty((0, 3))[idx])
        reveal_type(np.empty((0, 0))[idx, idx])
    none = np.empty((0, 3))
    r, c = np.nonzero(none > 0)
    print(none[r, c].shape, none[np.nonzero(none > 0)].shape, none[some, some].shape)
    print(none[np.flatnonzero(none[:, 0] > 0), np.argmax(none, axis=1)].shape)


def named(z: F64[0, P], idx: I64[2], i: I64[1]) -> None:
    for key in (0, 1):
        try:
            z[idx] if key else z[i, 0]  # E: two positions; E: one
        except IndexError:
            print("IndexError")


def bad(i: int, idx: I64[3]) -> None:
    empty = np.empty((0, 3))
    for key in (0, 1):
        try:
            empty[idx] if key else empty[i]  # E: three positions; E: one
        except IndexError:
            print("IndexError")


def beside_two(z: F64[0, P], two: I64[2], one: I64[1], any_number: I64[K]) -> None:
    z[one, any_number]
    z[any_number]
    try:
        z[two, any_number]  # E: two positions take two at least
    except IndexError:
        print("IndexError")


if __name__ == "__main__":
    pick(np.ones((2, 3)), np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    pick(np.ones((4, 5)), np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    named(np.ones((0, 4)), np.zeros(2, dtype=np.int64), np.zeros(1, dtype=np.int64))
    beside_two(np.ones((0, 4)), np.zeros(2, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64))
    bad(0, np.zeros(3, dtype=np.int64))
