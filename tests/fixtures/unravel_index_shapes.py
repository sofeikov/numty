"""np.unravel_index gives one array per axis of shape; np.ravel_multi_index the index arrays' shape."""

from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def positions(x: F64[N, K], i: I64[N], j: I64[N, K], s: tuple[int, ...]) -> I64[N]:
    reveal_type(np.unravel_index(i, (3, 4)))
    reveal_type(np.unravel_index(j, (3, 4, 5)))
    reveal_type(np.unravel_index(np.argmax(x), x.shape))
    reveal_type(np.unravel_index(i, 7))
    reveal_type(np.unravel_index(i, s))
    reveal_type(np.ravel_multi_index((i, i), (3, 4)))
    reveal_type(np.ravel_multi_index((j, 2, j), (3, 4, 5)))
    reveal_type(np.ravel_multi_index((i, i, i), (3, 4)))
    reveal_type(np.ravel_multi_index((i, j), (3, 4)))
    r, c = np.unravel_index(np.argmax(x), x.shape)
    rows, cols = np.unravel_index(i, (3, 4))
    a, b, z = np.unravel_index(i, (3, 4))
    return rows


if __name__ == "__main__":
    i, j = np.arange(4), np.arange(6).reshape(2, 3)
    print([a.shape for a in np.unravel_index(i, (3, 4))], len(np.unravel_index(j, (3, 4, 5))))
    print(np.ravel_multi_index((i, i), (5, 5)).shape, np.ravel_multi_index((j, 2, j), (9, 9, 9)).shape)
