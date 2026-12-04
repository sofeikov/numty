"""np.vsplit, np.hsplit and np.dsplit are np.split along axis 0, 1 (0 for 1-D) and 2."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def pieces(x: F64[N, K], v: F64[K], t: F32[N, K, K]) -> None:
    reveal_type(np.vsplit(x, 2))
    reveal_type(np.hsplit(x, 2))
    reveal_type(np.hsplit(v, 2))
    reveal_type(np.dsplit(t, [1, 2]))
    reveal_type(np.vsplit(np.ones((4, 6)), 2))
    reveal_type(np.hsplit(np.ones((4, 6)), 3))
    reveal_type(np.dsplit(np.ones((4, 6, 8)), 4))
    np.hsplit(np.ones((4, 6)), 4)


if __name__ == "__main__":
    print(np.hsplit(np.ones((4, 6)), 3)[0].shape, np.dsplit(np.ones((4, 6, 8)), 4)[0].shape)
