"""linalg.norm of an array with an `int` axis (issue 413)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
B = TypeVar("B", bound=int)


def norms(x: F64[B, N], v: F64[N, int]) -> None:
    reveal_type(np.linalg.norm(x @ v, axis=-1))
    reveal_type(np.linalg.norm(x @ v, axis=0))
    reveal_type(np.linalg.norm(x @ v))

