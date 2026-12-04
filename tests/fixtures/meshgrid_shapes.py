"""np.meshgrid gives one grid per input, all of the inputs' sizes."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def grids(v: F64[N], w: F32[K], x: F64[N, K], t: list[float]) -> F64[K, N]:
    xx, yy = np.meshgrid(v, w)
    reveal_type(xx)
    reveal_type(yy)
    reveal_type(np.meshgrid(v, w, indexing="ij")[0])
    reveal_type(np.meshgrid(v, w, sparse=True))
    reveal_type(np.meshgrid(x, w)[0])
    reveal_type(np.meshgrid(v, t))
    return xx * yy


if __name__ == "__main__":
    v, w = np.ones(2), np.ones(3, dtype=np.float32)
    xx, yy = np.meshgrid(v, w)
    sx, sy = np.meshgrid(v, w, sparse=True)
    print(xx.shape, yy.dtype, np.meshgrid(v, w, indexing="ij")[0].shape, sx.shape, sy.shape)
