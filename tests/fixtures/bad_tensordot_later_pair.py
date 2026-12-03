"""tensordot: a pair that never fits is reported behind one that cannot be decided."""
from typing import TypeVar

import numpy as np
from numty import F64

N = TypeVar("N", bound=int)


def f(a: F64[2, N, 2], b: F64[3, 3], c: F64[N, 2, 5]) -> None:
    np.tensordot(a, b)  # E: N against 3 is open, 2 against 3 never fits
    np.tensordot(a, b, axes=([1, 2], [0, 1]))  # E
    reveal_type(np.tensordot(a, c))  # N against N, 2 against 2
    reveal_type(np.tensordot(c, b, axes=([0], [0])))  # N against 3: not decided
