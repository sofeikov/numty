"""An index with an ellipsis is an array, 0-d when integers take every axis."""

import numpy as np

from numty import F64


def zero_d(z: F64[()], m: F64[3, 4]) -> None:
    reveal_type(z[...])
    reveal_type(m[0, 1, ...])
    reveal_type(m[..., 0, 1])
    reveal_type(m[0, ..., 1])
    reveal_type(m[0, 1])
    reveal_type(z[()])
    view: np.ndarray[tuple[()], np.dtype[np.float64]] = z[...]
    view[...] = 2.0


if __name__ == "__main__":
    z, m = np.array(1.0), np.ones((3, 4))
    print(type(z[...]).__name__, type(m[0, 1, ...]).__name__, type(m[..., 0, 1]).__name__, type(m[0, ..., 1]).__name__)
    print(type(m[0, 1]).__name__, type(z[()]).__name__)
