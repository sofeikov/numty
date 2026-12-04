"""np.shape(a) is the tuple a.shape gives."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def sizes(x: F64[N, K], v: F32[K], u: F64[N] | F64[N, N]) -> None:
    reveal_type(np.shape(x))
    reveal_type(np.shape(v))
    reveal_type(np.shape(np.ones((2, 3))))
    reveal_type(np.shape(u))
    reveal_type(np.shape([1, 2, 3]))
    rows, cols = np.shape(x)
    reveal_type(rows)
    reveal_type(np.zeros(np.shape(x)))


if __name__ == "__main__":
    print(np.shape(np.ones((2, 3))), np.zeros(np.shape(np.ones((2, 3)))).shape)
