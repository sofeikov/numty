"""A reshape to a written-out target takes that target (issue 413)."""
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(x.shape)
        return x

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
B = TypeVar("B", bound=int)


def f(a: F64[N, N], X: F64[B, N, M], mean: F64[N, M], n: N, m: M) -> None:
    reveal_type(a.reshape(1, 1))
    reveal_type(a[0].reshape(1))
    reveal_type(X.reshape(n, m))
    reveal_type(X.reshape((n, m)))
    reveal_type(np.reshape(X, (n, m)))
    reveal_type(X.reshape(mean.shape))
    reveal_type(X.reshape(X.shape[1:]))
    reveal_type(X.reshape(X.shape[:-1]))


def one_draw(X: F64[B, N, M], mean: F64[N, M]) -> F64[N, M]:
    return X.reshape(mean.shape[::-1])  # E: (M, N)


if __name__ == "__main__":
    f(np.ones((1, 1)), np.ones((1, 1, 1)), np.ones((1, 1)), 1, 1)
    print(one_draw(np.ones((1, 2, 3)), np.ones((2, 3))).shape)
