"""np.random.normal & co solve as the RandomState methods they are bound to."""

from typing import Literal, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def draws(v: F64[N], x: F64[N, K], n: N, t: int) -> F64[N, Literal[3]]:
    reveal_type(np.random.normal(size=(n, 3)))
    reveal_type(np.random.standard_normal((n, 3)))
    reveal_type(np.random.normal(v, 1.0))
    reveal_type(np.random.uniform(0, 1, n))
    reveal_type(np.random.choice(5, n))
    reveal_type(np.random.permutation(x.shape[1]))
    reveal_type(np.random.permutation(x))
    reveal_type(np.random.poisson(3.0, size=n))
    reveal_type(np.random.normal(size=(t, 3)))
    reveal_type(np.random.normal())
    np.random.normal(np.ones(3), np.ones(4))
    return np.random.normal(size=(n, 3))


if __name__ == "__main__":
    np.random.seed(0)
    x = np.ones((4, 3))
    print(np.random.normal(size=(x.shape[0], 3)).shape, np.random.permutation(x.shape[1]).shape)
