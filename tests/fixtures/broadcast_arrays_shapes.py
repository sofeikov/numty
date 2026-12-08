"""np.broadcast_arrays gives each array the broadcast shape (issue 412)."""
from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
B = TypeVar("B", bound=int)


def f(a: F64[N, N], x: F64[B, N], k: I64[B, 1]) -> None:
    reveal_type(np.broadcast_arrays(x, a[0]))
    xb, kb = np.broadcast_arrays(x, k)
    reveal_type(xb)
    reveal_type(kb)
    reveal_type(np.broadcast_arrays(x))
    reveal_type(np.broadcast_arrays(np.zeros((2, 3)), np.zeros(3), np.zeros((2, 1))))
    np.broadcast_arrays(np.zeros((2, 3)), np.zeros(4))  # E: 3 vs 4


def hidden(d: F64[3], g: F64[N], e: F64[4]) -> None:
    # Three shapes are read axis by axis: the 3 and the 4 never fit,
    # whatever N is, though each fits N alone.
    np.broadcast_arrays(d, g, e)


print([b.shape for b in np.broadcast_arrays(np.zeros((2, 3)), np.zeros(3), np.zeros((2, 1)))])
