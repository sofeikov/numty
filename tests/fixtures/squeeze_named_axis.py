"""squeeze with a written axis drops a named size (issue 406)."""
from typing import TypeVar

import numpy as np

from numty import Arr, F64

P = TypeVar("P", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def point(out: Arr[np.complex128, P, M, K], y: F64[P, 1, K]) -> None:
    reveal_type(np.squeeze(y, axis=1))
    reveal_type(np.squeeze(out, axis=2))
    reveal_type(out.squeeze(axis=2))
    reveal_type(np.squeeze(out, axis=(0, 2)))
    reveal_type(out.squeeze())
    reveal_type(np.squeeze(np.zeros((2, 3)), axis=0))


def wrong_axis(out: Arr[np.complex128, P, M, K]) -> Arr[np.complex128, P, M]:
    # (M, K), not (P, M).
    return np.squeeze(out, axis=0)
