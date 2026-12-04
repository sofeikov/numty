"""rng.permuted(x, axis=...) keeps x's shape and dtype."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
rng = np.random.default_rng(0)


def shuffled(a: F64[N, K], i: I64[N]) -> None:
    reveal_type(rng.permuted(a, axis=0))
    reveal_type(rng.permuted(a))
    reveal_type(rng.permuted(i, axis=-1))
    reveal_type(rng.permuted(np.ones((2, 3)), axis=1))
    bad = rng.permuted(a, axis=2)  # E: axis 2 is out of range
    worse = rng.permuted(np.ones(()))  # E: at least 1 dimension


if __name__ == "__main__":
    a = np.ones((4, 5))
    print(
        rng.permuted(a, axis=0).shape,
        rng.permuted(np.arange(4), axis=-1).dtype,
        rng.permuted(np.ones((2, 3)), axis=1).shape,
    )
