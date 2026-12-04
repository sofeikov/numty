"""np.polyder drops m coefficients and np.polyint adds m, in the dtype numpy computes."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

N = TypeVar("N", bound=int)


def calculus(v: F64[N], w: F32[N], i: I32[N], c: np.ndarray[tuple[N], np.dtype[np.complex64]]) -> None:
    reveal_type(np.polyder(v))
    reveal_type(np.polyder(w, 2))
    reveal_type(np.polyder(i))
    reveal_type(np.polyder(c, 0))
    reveal_type(np.polyder(np.ones(3), 5))
    reveal_type(np.polyint(v))
    reveal_type(np.polyint(i, 2))
    reveal_type(np.polyint(c))
    reveal_type(np.polyint(np.ones(3, np.float32), 2))
    reveal_type(np.polyint(v, 1, k=[1.0]))


if __name__ == "__main__":
    print(np.polyder(np.ones(3), 5).shape, np.polyint(np.ones(3, np.float32), 2).shape, np.polyder(np.ones(3, np.int32)).dtype)
