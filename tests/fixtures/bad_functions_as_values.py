"""Wrong sizes given to a function that is a value."""
from functools import partial

import numpy as np

from numty import F64


def words(w: F64["k n"], x: F64["m k"]) -> F64["m n"]:
    return x @ w


def half(w: F64["k n"], x: F64["m 2*k"]) -> F64["m n"]:
    return x[:, : w.shape[0]] @ w


w = np.ones((3, 4))
partial(words, w)(w)  # E: arg-type
partial(half, w)(np.ones(6))  # E: arg-type
partial(half, np.ones(3))  # E: arg-type
y: F64[5, 3] = partial(words, w)(np.ones((5, 3)))  # E: assignment
