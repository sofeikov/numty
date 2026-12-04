"""Samplers with no size= draw one value per element of the parameters (issue 412)."""

from typing import TypeVar

import numpy as np

from numty import F64

M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)


def f(g: np.random.Generator, rs: np.random.RandomState, lam: F64[M], mu: F64[K, M], k3: F64[3], k4: F64[4]) -> None:
    reveal_type(rs.normal(lam, 1.0))
    reveal_type(g.normal(mu, lam))
    reveal_type(g.gamma(lam))
    reveal_type(rs.poisson(lam))
    reveal_type(g.binomial(10, lam))
    reveal_type(g.normal(0.0, 1.0))
    reveal_type(g.normal([1.0, 2.0]))
    g.normal(k3, k4)  # E: (3,) and (4,)


def rates(g: np.random.Generator, lam: F64[M]) -> F64[K, M]:
    return g.exponential(lam)  # E: (M,) as (K, M)


rng = np.random.default_rng(0)
print(rng.normal(np.zeros((2, 3)), np.ones(3)).shape)
print(rng.poisson(np.ones(4)).shape)
