"""np.r_ with one item: an array, or a list display of arrays (issue 412)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def f(a: F64[N, N], v: F64[M]) -> None:
    reveal_type(np.r_[[a[0], a[1]]])
    reveal_type(np.r_[v])
    reveal_type(np.r_[a])
    reveal_type(np.r_[[a[0], a[1]], a])
    reveal_type(np.r_[[a[0], v]])
    reveal_type(np.c_[v])


x = np.arange(3.0)
print(np.r_[[x, x]].shape, np.r_[x].shape, np.r_[[x, x], np.ones((4, 3))].shape, np.c_[x].shape)
