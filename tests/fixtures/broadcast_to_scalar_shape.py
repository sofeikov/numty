"""np.broadcast_to with the shape written as one size (issue 412)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def f(a: F64[N, N], n: N, k: int) -> None:
    reveal_type(np.broadcast_to(a[0], (n,)))
    reveal_type(np.broadcast_to(a[0], n))
    reveal_type(np.broadcast_to(a[0], a.shape[0]))
    reveal_type(np.broadcast_to(1.0, 3))
    reveal_type(np.broadcast_to(1.0, k))
    reveal_type(np.broadcast_to(np.zeros(4), 3))
