"""randint (RandomState and module) solves its size as the integer samplers do."""

from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def ints(lo: I64[N], x: F64[N, K], n: N, t: int) -> None:
    rs = np.random.RandomState(0)
    reveal_type(rs.randint(0, 5, size=(n, 3)))
    reveal_type(np.random.randint(5, size=x.shape))
    reveal_type(rs.randint(0, 5, size=n, dtype=np.int8))
    reveal_type(rs.randint(lo, 10))
    reveal_type(rs.randint(0, 5))
    reveal_type(rs.randint(0, 5, size=(t, 3)))
    rs.randint(np.ones(3, dtype=np.int64), np.full(4, 9))


if __name__ == "__main__":
    rs = np.random.RandomState(0)
    x = np.ones((4, 3))
    print(rs.randint(0, 5, size=x.shape).shape, rs.randint(np.arange(3), 10).shape)
