"""np.tril_indices and np.triu_indices are (rows, cols) of one length, counted for literal sizes."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def triangles(x: F64[N, N], r: F64[N, K], n: N) -> F64[N, N]:
    reveal_type(np.tril_indices(4))
    reveal_type(np.triu_indices(4, 1))
    reveal_type(np.tril_indices(4, -1, 6))
    reveal_type(np.triu_indices(3, m=5))
    reveal_type(np.tril_indices_from(np.ones((3, 5))))
    reveal_type(np.triu_indices(n, 1))
    reveal_type(np.triu_indices_from(r))
    reveal_type(np.tril_indices_from(x[0]))
    rows, cols = np.triu_indices(n, 1)
    reveal_type(x[rows, cols])
    return x


if __name__ == "__main__":
    print([a.shape for a in np.tril_indices(4)], [a.shape for a in np.triu_indices(4, 1)], np.tril_indices(4, -1, 6)[0].shape)
    print(np.triu_indices(3, m=5)[0].shape, np.tril_indices_from(np.ones((3, 5)))[0].shape)
