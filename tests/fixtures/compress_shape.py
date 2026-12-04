"""np.compress cuts one axis to the entries its condition keeps; without an axis it is 1-D."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, Bool

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def kept(x: F64[N, K], w: F32[N], m: Bool[K]) -> None:
    keep = w > 0
    reveal_type(np.compress(keep, x, axis=0))
    reveal_type(np.compress(keep, x, axis=0) - x[keep])
    reveal_type(np.compress(m, x, axis=1))
    reveal_type(np.compress(m, x, axis=-1))
    reveal_type(np.compress(keep, w))
    reveal_type(np.compress(np.ones(3) > 0, np.ones((2, 3), np.int16), axis=1))
    reveal_type(np.compress(keep, x, axis=2))


if __name__ == "__main__":
    a = np.arange(6.0).reshape(2, 3)
    print(np.compress([True, False, True], a, axis=1).shape, np.compress([True, False, True], a).shape)
