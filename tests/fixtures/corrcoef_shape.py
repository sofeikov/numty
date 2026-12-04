"""np.corrcoef has np.cov's shape; one variable gives a scalar."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def correlated(x: F64[N, K], w: F32[N, K], v: F64[K]) -> F64[N, N]:
    reveal_type(np.corrcoef(x))
    reveal_type(np.corrcoef(x, rowvar=False))
    reveal_type(np.corrcoef(w))
    reveal_type(np.corrcoef(v))
    reveal_type(np.corrcoef(np.ones((2, 5))))
    reveal_type(np.corrcoef(x, dtype=np.float32))
    reveal_type(np.corrcoef(x, x))
    return np.corrcoef(x)


if __name__ == "__main__":
    print(np.corrcoef(np.ones((2, 5))).shape, type(np.corrcoef(np.arange(5.0))).__name__)
