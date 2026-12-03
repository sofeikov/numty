"""np.real_if_close keeps the shape (issue 421)."""
from typing import TypeVar

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)


def stationary(t: F64[K, K]) -> F64[K, K]:
    vals, vecs = np.linalg.eig(t.T)
    reveal_type(np.real_if_close(vecs[:, np.argmax(vals)]))
    reveal_type(np.real_if_close(t))
    reveal_type(np.real_if_close(vecs, tol=1000))
    return np.real_if_close(vecs[:, np.argmax(vals)])  # E: (K,) returned as (K, K)
