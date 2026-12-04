"""np.random.rand/randn with named sizes (hmmlearn's init_emissionprob)."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def draws(a: N, b: M, x: F64[N, M], t: int, rs: np.random.RandomState) -> F64[N, M]:
    reveal_type(np.random.rand(a, b))
    reveal_type(rs.rand(a, b))
    reveal_type(np.random.randn(a, 3))
    reveal_type(rs.randn(x.shape[1], x.shape[0]))
    reveal_type(rs.rand(a, t))
    return rs.rand(b, a)


if __name__ == "__main__":
    print(np.random.RandomState(0).rand(2, 3).shape, np.random.randn(4, 3).shape)
