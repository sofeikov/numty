"""A sampler's size with a plain `int` member has an `int` axis there (issue 412).

`size=(m, t)` with `t: int` is `(M, int)`, as np.zeros((m, t)) is. As
the value of a name bound again, it keeps the stubs' `(Any, ...)`, so
the name can be rebound to a draw of another size.
"""
from typing import TypeVar

import numpy as np

from numty import F64

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)


def draws(rs: np.random.RandomState, g: np.random.Generator, m: M, t: int) -> None:
    reveal_type(rs.normal(size=(m, t)))
    reveal_type(rs.normal(0.0, 1.0, (m, t)))
    reveal_type(rs.chisquare(3.0, size=(t, m)))
    reveal_type(rs.random_sample((m, t)))
    reveal_type(rs.rand(m, t))
    reveal_type(rs.randint(0, 5, size=(m, t)))
    reveal_type(g.standard_normal((m, t, 4)))
    reveal_type(g.random((m, t)))
    reveal_type(g.gamma(1.0, 2.0, size=(t, m)))
    reveal_type(g.integers(0, 5, size=(m, t)))
    reveal_type(g.multivariate_normal(np.zeros(3), np.eye(3), size=(m, t)))
    reveal_type(np.random.sample((m, t)))
    reveal_type(g.normal(size=(t, t)))


def rebind(g: np.random.Generator, n: N, d: int) -> tuple[int, ...]:
    x = g.standard_normal((n, 3, 4))
    x = g.standard_normal((n, d, 4))
    return x.shape


class Weights:
    def __init__(self, g: np.random.Generator, n: int) -> None:
        self.w = g.standard_normal((n, 3))

    def redraw(self, g: np.random.Generator, n: int, d: int) -> None:
        self.w = g.standard_normal((n, d))


def kept(g: np.random.Generator, m: M, t: int) -> F64[M, int]:
    return g.standard_normal((m, t))


def swapped(g: np.random.Generator, m: M, t: int) -> F64[M, int]:
    return g.standard_normal((t, m))


if __name__ == "__main__":
    g = np.random.default_rng(0)
    w = Weights(g, 2)
    w.redraw(g, 2, 5)
    print(rebind(g, 2, 5), w.w.shape, kept(g, 2, 3).shape, np.random.RandomState(0).rand(2, 3).shape)
