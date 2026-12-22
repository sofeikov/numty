"""The parts of an array_split differ in size, and add up to the whole axis again."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def halves(x: F64[N, M]) -> F64[N, M]:
    a, b = np.array_split(x, 2)
    reveal_type(a)
    reveal_type(b)
    return np.concatenate([a, b])


def thirds(x: F64[M, N], z: F64[5, 7]) -> F64[M, N]:
    a, b, c = np.array_split(x, 3, axis=1)
    reveal_type(np.concatenate([a, b], axis=1))
    d, e = np.array_split(z, 2)
    reveal_type(d)
    reveal_type(e)
    return np.hstack([a, b, c])


def kept_whole(x: F64[N, M], z: F64[6, 7], k: int) -> list[F64[int, M]]:
    reveal_type(np.array_split(x, 2))
    reveal_type(np.array_split(z, 2))
    a, b = np.array_split(x, k)
    reveal_type(a)
    first, *rest = np.array_split(x, 3)
    reveal_type(first)
    whole = c, d = np.array_split(x, 2)
    reveal_type(whole)
    parts = np.array_split(x, 2)
    joined: F64[int, M] = np.concatenate([parts[0], parts[1]])
    del a, b, rest, c, d, joined
    return np.array_split(x, 2)


if __name__ == "__main__":
    for n in range(6):
        print(halves(np.ones((n, 2))).shape, thirds(np.ones((2, n)), np.ones((5, 7))).shape)
    print([p.shape for p in np.array_split(np.ones((5, 7)), 2)], [p.shape for p in np.array_split(np.ones((6, 7)), 2)])
