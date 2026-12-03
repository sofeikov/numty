"""multivariate_normal, dirichlet and multinomial give (*size, N) (issue 412)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def f(rs: np.random.RandomState, rg: np.random.Generator, mean: F64[N], cov: F64[N, N], m: M) -> F64[M, N]:
    reveal_type(rs.multivariate_normal(mean, cov, size=m))
    reveal_type(rg.multivariate_normal(mean, cov, size=(m, 2)))
    reveal_type(rg.multivariate_normal(mean, cov))
    reveal_type(rs.multinomial(5, mean, size=m))
    reveal_type(rs.dirichlet(mean, size=m))
    reveal_type(rg.dirichlet(mean))
    rg.multivariate_normal(np.zeros(3), np.eye(4))  # E: cov must be (3, 3)
    return rs.multivariate_normal(cov, mean, m)  # E: mean and cov swapped


def g(rg: np.random.Generator, mean: F64[N], cov: F64[M, M]) -> None:
    rg.multivariate_normal(mean, cov)  # E: N and M


print(np.random.default_rng(0).multivariate_normal(np.zeros(3), np.eye(3), size=(4, 2)).shape)
