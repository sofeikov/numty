"""np.tril / np.triu keep the shape and the dtype (issue 412)."""
from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
B = TypeVar("B", bound=int)


def f(a: F64[N, N], x: F64[B, N, N], v: I64[N]) -> F64[N, N]:
    reveal_type(np.tril(a))
    reveal_type(np.triu(a, 1))
    reveal_type(np.tril(x, k=-1))
    reveal_type(np.triu(v))
    reveal_type(np.tril(np.ones((3, 4))))
    reveal_type(np.tril(a) @ np.triu(a).T)
    return np.tril(a)


print(np.tril(np.arange(3)).shape, np.triu(np.ones((2, 3, 3)), 1).shape)
