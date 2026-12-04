"""np.histogramdd: H has one axis per sample dimension, one per count of bins."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)
B = TypeVar("B", bound=int)


def hist(s3: F64["N 3"], w: F32[N], i: I64[N], sd: F64[N, D], b: B) -> F64[B, B]:
    reveal_type(np.histogramdd(s3))
    reveal_type(np.histogramdd(s3, bins=(2, 3, 4)))
    reveal_type(np.histogramdd(w))
    reveal_type(np.histogramdd((w, i)))
    reveal_type(np.histogramdd(sd))
    _, edges = np.histogramdd(s3, bins=5)
    reveal_type(edges[0])
    h, _ = np.histogramdd((w, w), bins=b)
    return h


if __name__ == "__main__":
    h, edges = np.histogramdd(np.ones((5, 3), np.float32), bins=(2, 3, 4))
    print(h.shape, h.dtype, [e.shape for e in edges], edges[0].dtype, np.histogramdd(np.ones(5))[0].shape)
