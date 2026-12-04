"""A permutation count or histogram bin count that is a size gives that size."""

from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def perm(v: F64[N], x: F64[N, K], n: N, k: K, t: int, rg: np.random.Generator) -> I64[N]:
    rs = np.random.RandomState(0)
    reveal_type(rg.permutation(n))
    reveal_type(rs.permutation(x.shape[1]))
    reveal_type(rg.permutation(n + 1))
    reveal_type(rg.permutation(t))
    reveal_type(rg.permutation([5]))
    counts, edges = np.histogram(v, k)
    reveal_type(counts)
    reveal_type(edges)
    reveal_type(np.histogram(v, bins=x.shape[1])[1])
    reveal_type(np.histogram(v, t)[1])
    return rg.permutation(v.shape[0])


if __name__ == "__main__":
    rg = np.random.default_rng(0)
    x = np.ones((4, 3))
    print(rg.permutation(x.shape[0]).shape, np.histogram(x[:, 0], x.shape[1])[1].shape, rg.permutation([5]).shape)
