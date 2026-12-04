"""A reduction with dtype= has the reduced shape in that dtype."""
from typing import TypeVar

import numpy as np

from numty import F64, I64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def f(i: I64[3, 4], x: F64[N, K]) -> None:
    reveal_type(i.sum(axis=0, dtype=np.float32))
    reveal_type(np.sum(i, axis=1, dtype="float32"))
    reveal_type(i.sum(axis=0, keepdims=True, dtype=np.float32))
    reveal_type(i.sum(keepdims=True, dtype=np.float32))
    reveal_type(i.mean(axis=0, dtype=np.int32))
    reveal_type(np.mean(x, axis=0, dtype=np.float32))
    reveal_type(x.std(axis=1, dtype=np.float32))
    reveal_type(np.nansum(x, axis=1, dtype=float))
    reveal_type(i.prod(axis=-1, dtype=np.uint8))
    reveal_type(i.sum(dtype=np.float32))
    wrong: F64[4] = i.sum(axis=0, dtype=np.float32)  # E: float32


i = np.ones((3, 4), dtype=np.int64)
print(
    i.sum(axis=0, dtype=np.float32).shape,
    i.sum(axis=0, keepdims=True, dtype=np.float32).shape,
    i.sum(keepdims=True, dtype=np.float32).shape,
    i.mean(axis=0, dtype=np.int32).dtype,
    i.prod(axis=-1, dtype=np.uint8).dtype,
)
