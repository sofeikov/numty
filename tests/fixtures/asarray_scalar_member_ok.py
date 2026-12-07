"""Issue 414: np.asarray of a union with a scalar member, held in a local, is a union of ranks."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
P = TypeVar("P", bound=int)


def held(c: F64[N] | float) -> None:
    c_a = np.asarray(c, dtype=float)
    reveal_type(c_a)


def dispatch(x: F64[N] | F64[N, N] | float, n: N) -> F64[N, N]:
    x_a = np.asarray(x, dtype=float)
    out: F64[N, N]
    if x_a.ndim == 0:
        out = x_a * np.eye(n)
    elif x_a.ndim == 1:
        out = np.diag(x_a)
    else:
        out = x_a
    return out


def quantiles(x: F64[N, N, P] | F64[N, N] | float, n: N) -> F64[N, N, P] | F64[N, N, 1]:
    x_a = np.asarray(x, dtype=float)
    x3: F64[N, N, P] | F64[N, N, 1]
    if x_a.ndim == 0:
        x3 = x_a * np.eye(n)[:, :, np.newaxis]
    elif x_a.ndim == 2:
        x3 = x_a[:, :, np.newaxis]
    else:
        x3 = x_a
    return x3


def rebound(weights: F64[N] | float, n: N) -> F64[N]:
    # `w` is bound again: the scalar member keeps the stubs' answer.
    w = np.array(weights)
    reveal_type(w)
    if w.shape == ():
        w = np.repeat(w, n)
    out: F64[N] = w
    return out


def takes(v: F64[N]) -> F64[N]:
    return v


def argument(c: F64[N] | float) -> F64[N]:
    # A parameter that refuses the 0-d member: the stubs' answer for it.
    return takes(np.asarray(c, dtype=float))
