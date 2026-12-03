"""Samplers with a size= give that shape in float64 (issue 412)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def f(rs: np.random.RandomState, rg: np.random.Generator, df: F64[N], n: N, m: M) -> F64[M, N]:
    reveal_type(rs.chisquare(3.0, size=(m, n)))
    reveal_type(rs.chisquare(df=3.0, size=m))
    reveal_type(rg.chisquare(3.0, size=(m, n)))
    reveal_type(rg.gamma(2.0, 1.5, size=(2, 3)))
    reveal_type(rg.exponential(size=n))
    reveal_type(rg.chisquare(df, size=(m, n)))
    reveal_type(rg.standard_exponential(size=n, dtype=np.float32))
    reveal_type(rg.chisquare(df))
    out = np.zeros((m, n))
    out[...] = rs.chisquare(3.0, size=(n, m))  # E: (N, M) into (M, N)
    return rs.chisquare(3.0, size=(m, n))


print(np.random.default_rng(0).chisquare(np.ones(3), size=(2, 3)).shape)
