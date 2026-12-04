"""np.mgrid and np.ogrid of slices."""
from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def f(img: F64[N, K]) -> None:
    h, w = img.shape
    reveal_type(np.mgrid[0:3, 0:4])
    reveal_type(np.mgrid[0:1:5j])
    reveal_type(np.mgrid[0:3, 0.0:1:0.25])
    reveal_type(np.ogrid[0:3, 0:4])
    reveal_type(np.mgrid[5:0:-1])
    yy, xx = np.mgrid[:h, :w]
    reveal_type(yy)
    reveal_type(np.ogrid[:h, :w])
    reveal_type(np.mgrid[1:h])
    r2 = yy**2 + xx**2
    wrong: I64[K, N] = r2  # E: (N, K)


print(
    np.mgrid[0:3, 0:4].shape,
    np.mgrid[0:1:5j].dtype,
    np.mgrid[0:3, 0.0:1:0.25].shape,
    [a.shape for a in np.ogrid[0:3, 0:4]],
    np.mgrid[5:0:-1].shape,
)
