"""np.asarray_chkfinite and np.require are np.asarray with a check or flags."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def checked(x: F64[N, K]) -> F64[N, K]:
    reveal_type(np.asarray_chkfinite(x))
    reveal_type(np.asarray_chkfinite(np.ones((2, 3))))
    reveal_type(np.asarray_chkfinite([[1.0, 2.0]]))
    reveal_type(np.require(x))
    reveal_type(np.require(x, requirements="C"))
    reveal_type(np.require(x, np.float32))
    reveal_type(np.require([1, 2, 3]))
    return np.require(np.asarray_chkfinite(x), requirements=["A", "W"])


if __name__ == "__main__":
    print(np.asarray_chkfinite([[1.0, 2.0]]).shape, np.require(np.ones((2, 3)), np.float32).dtype, np.require([1, 2, 3]).shape)
