"""np.append joins index arrays (np.arange, np.argsort) as np.concatenate does."""

from typing import TypeVar, reveal_type

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def joined(x: F64[N], y: F64[M], z: F64[N, K], s: np.ndarray[tuple[N], np.dtype[np.str_]], ax: int) -> None:
    order = np.argsort(x)
    reveal_type(np.append(order, order, axis=0))
    reveal_type(np.append(order, order))
    reveal_type(np.append(x, np.arange(len(y)), axis=0))
    reveal_type(np.append(s, s, axis=0))
    reveal_type(np.append(x, x, axis=ax))
    reveal_type(np.append(z, z, axis=ax))


def wrong(idx: F64[N]) -> None:
    np.append(np.arange(3), np.arange(3), axis=0) + np.zeros(3)
    np.append(np.arange(3), np.arange(3), axis=0)[6]


if __name__ == "__main__":
    index = np.append(np.arange(3), np.arange(3), axis=0)
    index + np.zeros(6)
    index[4]
    index.reshape(2, 3)
    print(index.shape)
    a, b, c = np.ones(4), np.ones(5), np.ones((4, 3))
    joined(a, b, c, np.array(["a", "b"]), 0)
    order = np.argsort(a)
    shapes = np.append(order, order, axis=0).shape, np.append(a, np.arange(5), axis=0).shape
    print(*shapes, np.append(a, a, axis=0).shape, np.append(c, c, axis=0).shape)
    try:
        wrong(a)
    except ValueError:
        print("ValueError")
