"""np.histogram2d: H has one axis per count of bins, each edges array one entry more."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
B = TypeVar("B", bound=int)


def hist(w: F32[N], x: F64[N], i: I64[N], b: B, k: int) -> F64[B, B]:
    reveal_type(np.histogram2d(w, w, bins=4))
    reveal_type(np.histogram2d(x, i))
    reveal_type(np.histogram2d(i, i, bins=[3, 4]))
    reveal_type(np.histogram2d(w, x, bins=(b, 2)))
    reveal_type(np.histogram2d(i, i, bins=k))
    reveal_type(np.histogram2d(np.ones(5), np.ones(4)))
    h, xedges, yedges = np.histogram2d(w, i, bins=b)
    reveal_type(xedges)
    return h


if __name__ == "__main__":
    f32 = np.ones(5, np.float32)
    h, xe, ye = np.histogram2d(f32, np.arange(5), bins=[3, 4])
    print(h.shape, h.dtype, xe.shape, ye.shape, xe.dtype, np.histogram2d(f32, f32, bins=4)[1].dtype)
