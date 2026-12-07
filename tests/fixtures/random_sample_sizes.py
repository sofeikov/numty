"""RandomState.random_sample and np.random.sample / ranf solve their size (issue 412)."""

from typing import TypeVar

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
M = TypeVar("M", bound=int)


def draws(rs: np.random.RandomState, k: K, m: M) -> F64[K, M]:
    reveal_type(rs.random_sample((k, m)))
    reveal_type(rs.random_sample(size=(k, 3)))
    reveal_type(np.random.random_sample((k, m)))
    reveal_type(np.random.sample(k))
    reveal_type(np.random.ranf((m, k)))
    reveal_type(rs.random_sample())
    return rs.random_sample((m, k))


if __name__ == "__main__":
    rs = np.random.RandomState(0)
    print(rs.random_sample((2, 3)).shape, np.random.sample(4).shape, np.random.ranf((3, 2)).shape)
