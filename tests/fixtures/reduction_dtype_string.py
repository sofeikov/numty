"""A reduction over every axis with a dtype= string is a scalar of that dtype."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
V = np.ndarray[tuple[N], np.dtype[np.float64]]
A = np.ndarray[tuple[N, K], np.dtype[np.int64]]


def reduce(v: V[N], a: A[N, K]) -> None:
    reveal_type(v.sum(dtype="float32"))
    reveal_type(np.mean(a, dtype="float32"))
    reveal_type(np.std(a, dtype="f8"))
    reveal_type(a.prod(dtype="int32"))
    reveal_type(np.nansum(v, dtype="float16"))
    wrong: np.float64 = v.sum(dtype="float32")  # E: float32


if __name__ == "__main__":
    v = np.ones(3)
    a = np.ones((2, 3), dtype=np.int64)
    print(
        type(v.sum(dtype="float32")).__name__,
        type(np.mean(a, dtype="float32")).__name__,
        type(np.std(a, dtype="f8")).__name__,
        type(a.prod(dtype="int32")).__name__,
        type(np.nansum(v, dtype="float16")).__name__,
    )
