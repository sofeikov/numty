"""`linalg.det` and `linalg.slogdet` of a stack with an `int` batch axis."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def f(b: F64[int, N, N]) -> None:
    reveal_type(np.linalg.det(b))
    sign, logdet = np.linalg.slogdet(b)
    reveal_type(sign)
    reveal_type(logdet)
