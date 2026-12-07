"""Issues 354, 414: where a test on `.ndim` does not narrow, or narrows to a member the code gets wrong."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
P = TypeVar("P", bound=int)


def wrong_place(x: F64[N] | F64[P, N]) -> F64[1, N] | F64[P, N]:
    if x.ndim == 1:
        return x[:, np.newaxis]
    return x


def wrong_branch(x: F64[N] | F64[P, N]) -> F64[1, N] | F64[P, N]:
    if x.ndim == 2:
        return x[np.newaxis, :]
    return x


def ordering(x: F64[N] | F64[P, N]) -> F64[P, N]:
    if x.ndim < 2:
        raise ValueError("one point")
    return x


def stored_rank(x: F64[N] | F64[P, N]) -> F64[P, N]:
    nd = x.ndim
    if nd == 1:
        raise ValueError("one point")
    return x


def other_name(x: F64[N] | F64[P, N], y: F64[N] | F64[P, N]) -> F64[P, N]:
    if y.ndim == 1:
        raise ValueError("one point")
    return x


def rebound(x: F64[N] | F64[P, N], y: F64[N] | F64[P, N]) -> F64[P, N]:
    if x.ndim == 1:
        raise ValueError("one point")
    x = y
    return x


def one_rank(x: F64[N]) -> F64[N]:
    if x.ndim == 2:
        return x[:, 0]
    return x


def lifted_in_place(x: F64[N] | F64[P, N]) -> F64[1, N] | F64[P, N]:
    if x.ndim == 1:
        x = x[np.newaxis, :]
    return x
