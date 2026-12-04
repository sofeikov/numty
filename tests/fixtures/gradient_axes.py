"""np.gradient along several axes gives one array of the input's shape per axis."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def slopes(x: F64[N, K], w: F32[N, K, M], i: I64[N, K], v: F64[K]) -> None:
    reveal_type(np.gradient(x))
    reveal_type(np.gradient(w, axis=(0, 2)))
    reveal_type(np.gradient(i, axis=None))
    reveal_type(np.gradient(v))
    reveal_type(np.gradient(x, axis=-1))
    reveal_type(np.gradient(np.ones((3, 4))))
    gx, gy = np.gradient(x)
    reveal_type(gy)
    np.gradient(np.ones((1, 4)))


if __name__ == "__main__":
    print(len(np.gradient(np.ones((3, 4, 5)), axis=(0, 2))), np.gradient(np.ones((3, 4)))[1].shape)
