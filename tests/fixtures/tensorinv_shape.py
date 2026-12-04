"""np.linalg.tensorinv moves the first `ind` axes to the end, in inv's dtype."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def inverted(s: F64[N, N], t: F32[N, K, N, K], i: I64[N, N], x: F64[N, K]) -> None:
    reveal_type(np.linalg.tensorinv(s, ind=1))
    reveal_type(np.linalg.tensorinv(t))
    reveal_type(np.linalg.tensorinv(i, 1))
    reveal_type(np.linalg.tensorinv(np.eye(24).reshape(4, 6, 8, 3)))
    reveal_type(np.linalg.tensorinv(np.eye(6).reshape(6, 2, 3), ind=1))
    reveal_type(np.linalg.tensorinv(x, ind=1))


if __name__ == "__main__":
    print(np.linalg.tensorinv(np.eye(24).reshape(4, 6, 8, 3)).shape, np.linalg.tensorinv(np.eye(6).reshape(6, 2, 3), ind=1).shape)
