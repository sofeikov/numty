"""np.concat is np.concatenate under its array-API name."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def joined(x: F64[N, K], y: F64[N, K], z: F64[N, M], w: F32[N, K]) -> None:
    reveal_type(np.concat([x, y]))
    reveal_type(np.concat((x, z), axis=1))
    reveal_type(np.concat([x, w]))
    reveal_type(np.concat([np.ones((2, 3)), np.ones((4, 3))]))
    np.concat([np.ones((2, 3)), np.ones((2, 4))])


if __name__ == "__main__":
    print(np.concat([np.ones((2, 3)), np.ones((4, 3))]).shape, np.concat((np.ones((2, 3)), np.ones((2, 1))), axis=1).shape)
