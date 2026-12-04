"""A quantile of every axis at a scalar q is a numpy scalar, as np.median's is."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def scalar(x: F64[N, K], w: F32[N, K]) -> float:
    reveal_type(np.quantile(x, 0.5))
    reveal_type(np.percentile(w, 50))
    reveal_type(np.nanquantile(x, 0.5, axis=(0, 1)))
    reveal_type(np.quantile(x, np.array(0.5)))
    reveal_type(np.quantile(x, 0.5, keepdims=True))
    reveal_type(np.quantile(x, [0.5]))
    reveal_type(np.quantile(x, 0.5, axis=0))
    total: float = np.quantile(x, 0.5)
    return total


if __name__ == "__main__":
    x = np.ones((3, 4))
    print(type(np.quantile(x, 0.5)).__name__, type(np.percentile(x.astype(np.float32), 50)).__name__)
    print(type(np.quantile(x, np.array(0.5))).__name__, np.quantile(x, 0.5, keepdims=True).shape)
