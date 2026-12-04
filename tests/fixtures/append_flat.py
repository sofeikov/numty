"""np.append without an axis ravels both: one axis of the two sizes summed."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I8

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def appended(v: F64[N], u: F64[M], m: F64[3, 4], w: F32[3], a: I8[3]) -> None:
    reveal_type(np.append(v, 0.0))
    reveal_type(np.append(v, u))
    reveal_type(np.append(m, 1.0))
    reveal_type(np.append(w, 0.0))
    reveal_type(np.append(w, np.float32(1)))
    reveal_type(np.append(a, 1))


if __name__ == "__main__":
    w = np.ones(3, np.float32)
    print(np.append(np.ones(5), 0.0).shape, np.append(np.ones(5), np.ones(2)).shape, np.append(np.ones((3, 4)), 1.0).shape)
    print(np.append(w, 0.0).dtype, np.append(w, np.float32(1)).dtype, np.append(np.ones(3, np.int8), 1).dtype)
