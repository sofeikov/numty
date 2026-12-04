"""np.diag_indices gives ndim arrays of (n,); diag_indices_from reads n and ndim from a square array."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def diagonal_positions(x: F64[N, N], c: F64[N, N, N], r: F64[N, K], n: N) -> None:
    reveal_type(np.diag_indices(4))
    reveal_type(np.diag_indices(n, 3))
    reveal_type(np.diag_indices(x.shape[0]))
    reveal_type(np.diag_indices_from(x))
    reveal_type(np.diag_indices_from(c))
    reveal_type(np.diag_indices_from(r))
    rows, cols = np.diag_indices_from(x)
    x[rows, cols] = 0.0


if __name__ == "__main__":
    print([a.shape for a in np.diag_indices(4, 3)], [a.shape for a in np.diag_indices_from(np.ones((3, 3)))])
