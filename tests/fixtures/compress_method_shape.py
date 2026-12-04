"""ndarray.compress is np.compress with the array as `a`."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def kept(x: F64[N, K], w: F32[N], v: F64[K]) -> None:
    keep = v > 0
    reveal_type(x.compress(keep, axis=1))
    reveal_type(x.compress(keep))
    reveal_type(w.compress(w > 0, axis=0))
    reveal_type(x.compress(keep, axis=-1))
    reveal_type(v[keep])
    reveal_type(np.ones((3, 4)).compress(np.array([True, False, True]), axis=0))


if __name__ == "__main__":
    print(np.ones((3, 4)).compress(np.array([True, False, True]), axis=0).shape)
