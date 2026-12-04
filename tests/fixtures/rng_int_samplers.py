"""Integer samplers with a size= have that shape (issue 412)."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def f(g: np.random.Generator, rs: np.random.RandomState, lam: F64[M], n: N, m: M) -> None:
    reveal_type(g.poisson(lam, size=(n, m)))
    reveal_type(g.binomial(10, 0.5, size=n))
    reveal_type(g.hypergeometric(5, 5, 3, size=4))
    reveal_type(rs.poisson(3.0, size=(n, 3)))
    reveal_type(g.poisson(3.0))


def counts(g: np.random.Generator, k: N, m: M) -> F64[N, M]:
    return g.poisson(2.0, size=(m, k)).astype(np.float64)  # E: (M, N) as (N, M)


print(np.random.default_rng(0).poisson(3.0, size=(2, 3)).shape)
