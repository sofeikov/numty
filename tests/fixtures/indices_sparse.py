"""np.indices(..., sparse=True): one grid per axis, that axis's size on it and 1 elsewhere."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F64 = np.ndarray[tuple[N, K], np.dtype[np.float64]]


def grids(img: F64[N, K]) -> None:
    yy, xx = np.indices(img.shape, sparse=True)
    reveal_type(yy)
    reveal_type(xx)
    reveal_type(yy * img.shape[1] + xx)
    reveal_type(np.indices((2, 3, 4), sparse=True)[2])
    reveal_type(np.indices((2, 3), dtype=np.float32, sparse=True)[0])
    reveal_type(np.indices((5,), sparse=True))
    wrong: np.ndarray[tuple[K, N], np.dtype[np.intp]] = yy + xx  # E: (N, K)


if __name__ == "__main__":
    yy, xx = np.indices((2, 3), sparse=True)
    r = np.indices((2, 3, 4), sparse=True)
    f = np.indices((2, 3), dtype=np.float32, sparse=True)
    print(yy.shape, xx.shape, (yy * 3 + xx).shape, r[2].shape, f[0].shape, f[0].dtype, np.indices((5,), sparse=True)[0].shape)
