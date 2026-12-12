"""Issue 581: a scalar member of a union keeps its shape through dot,
atleast_1d/2d and squeeze, and a one-letter dtype code keeps the shape."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
L = TypeVar("L", bound=int)


def dot_member(x: F64[5, 1], B: F64[5, 2], u: F64[2, 1] | float) -> None:
    reveal_type(np.dot(B, u))
    reveal_type(B.dot(u))


def lifts(z: F64[3], c: float, zu: F64[3] | float) -> None:
    reveal_type(np.atleast_2d(c))
    reveal_type(np.atleast_1d(c))
    reveal_type(np.atleast_2d(zu))
    reveal_type(np.atleast_1d(zu))
    reveal_type(np.atleast_3d(np.float32(1.0)))


def squeezed(s: F64[N, N] | F64[N, 1]) -> None:
    reveal_type(np.squeeze(s))


def codes(x: F64[L]) -> None:
    n = x.shape[0]
    reveal_type(np.zeros((n + 1, n + 1), "d"))
    reveal_type(np.zeros((n, n), dtype="f"))
    reveal_type(np.ones(n, "D"))


def rebound(zu: F64[3] | float) -> None:
    # A parameter lifted in place keeps the stubs' answer: its declared
    # union refuses the lifted members.
    zu = np.atleast_1d(zu)
