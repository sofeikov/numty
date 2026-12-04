"""np.diff with prepend=/append= differences the joined array."""
from typing import TypeVar

import numpy as np

from numty import F32, F64, I64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def f(v: F64[N], m: F64[3, 4], i: I64[5], w: F32[5], u: F64[M]) -> None:
    reveal_type(np.diff(v, prepend=0.0))
    reveal_type(np.diff(v, append=v[-1]))
    reveal_type(np.diff(m, prepend=np.zeros((3, 1)), axis=1))
    reveal_type(np.diff(m, axis=0, prepend=np.zeros((2, 4)), append=0.0))
    reveal_type(np.diff(i, prepend=0.0))
    reveal_type(np.diff(w, prepend=0.0))
    reveal_type(np.diff(w, prepend=np.float32(0)))
    reveal_type(np.diff(v, prepend=u))
    reveal_type(np.diff(m, prepend=np.zeros(3)))
    wrong: F64[3, 3] = np.diff(m, axis=1, prepend=0.0)  # E: (3, 4)


m = np.ones((3, 4))
w = np.ones(5, dtype=np.float32)
print(
    np.diff(m, prepend=np.zeros((3, 1)), axis=1).shape,
    np.diff(m, axis=0, prepend=np.zeros((2, 4)), append=0.0).shape,
    np.diff(np.arange(5), prepend=0.0).dtype,
    np.diff(w, prepend=0.0).dtype,
    np.diff(w, prepend=np.float32(0)).dtype,
    np.diff(np.ones(4), prepend=np.ones(2)).shape,
)
