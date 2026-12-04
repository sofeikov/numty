"""ndarray.view(dtype): the last axis holds items of the new size."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def viewed(x: F64[N, K], y: F64[N, 4], w: F32[N, K], b: Bool[N, 6]) -> None:
    reveal_type(x.view(np.float32))
    reveal_type(x.view(dtype=np.uint8))
    reveal_type(y.view(np.complex128))
    reveal_type(y.view(np.float16))
    reveal_type(w.view(np.float64))
    reveal_type(b.view(np.int16))
    reveal_type(x.view(np.float64))
    reveal_type(x.view())


if __name__ == "__main__":
    x = np.ones((3, 4))
    print(x.view(np.float32).shape, x.view(np.uint8).shape, x.view(np.complex128).shape, x.view(np.float16).shape)
    print(np.ones((3, 4), np.float32).view(np.float64).shape, np.ones((3, 6), bool).view(np.int16).shape)
