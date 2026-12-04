"""np.searchsorted of one value is a numpy scalar, as numpy and its stubs have it."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def position(v: F64[N], z: F64[()]) -> np.intp:
    reveal_type(np.searchsorted(v, 1.0))
    reveal_type(v.searchsorted(1.0))
    reveal_type(np.searchsorted(v, z))
    reveal_type(np.searchsorted(v, [1.0]))
    k: np.intp = np.searchsorted(v, 1.0)
    return k


if __name__ == "__main__":
    v = np.arange(4.0)
    print(type(np.searchsorted(v, 1.0)).__name__, type(v.searchsorted(1.0)).__name__)
    print(type(np.searchsorted(v, np.array(1.0))).__name__, np.searchsorted(v, [1.0]).shape)
