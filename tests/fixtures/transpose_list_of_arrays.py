"""np.transpose of a list of arrays (issue 421)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def rows_to_columns(rows: list[F64[N]], mats: list[F64[N, M]], a: F64[N], xs: list[float]) -> F64[N, int]:
    reveal_type(np.array(rows).T)
    reveal_type(np.transpose(rows))
    reveal_type(np.transpose(mats))
    reveal_type(np.transpose(mats, (1, 0, 2)))
    reveal_type(np.transpose([a, a]))
    reveal_type(np.transpose(xs))
    wrong: F64[int, N] = np.transpose(rows)  # E: the rows are the last axis
    return np.transpose(rows)


print(np.transpose([np.zeros(3), np.zeros(3)]).shape)
