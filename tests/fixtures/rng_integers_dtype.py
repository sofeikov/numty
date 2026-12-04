"""Generator.integers with dtype= keeps the size."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F64 = np.ndarray[tuple[N, K], np.dtype[np.float64]]


def draws(a: F64[N, K]) -> None:
    rng = np.random.default_rng(0)
    reveal_type(rng.integers(0, 5, size=(3,), dtype=np.int32))
    reveal_type(rng.integers(0, 5, size=3, dtype=np.uint8))
    reveal_type(rng.integers(5, size=a.shape, dtype=np.int16))
    reveal_type(rng.integers(0, 2, size=(2, 3), dtype=bool))
    reveal_type(rng.integers(0, 5, size=(2, 3), dtype=int))
    reveal_type(rng.integers(0, 5, size=4, dtype="int8"))
    wrong: np.ndarray[tuple[K, N], np.dtype[np.int16]] = rng.integers(5, size=a.shape, dtype=np.int16)  # E: (N, K)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    r1 = rng.integers(0, 5, size=(3,), dtype=np.int32)
    r2 = rng.integers(0, 2, size=(2, 3), dtype=bool)
    r3 = rng.integers(0, 5, size=(2, 3), dtype=int)
    r4 = rng.integers(0, 5, size=4, dtype="int8")
    print(r1.shape, r1.dtype, r2.dtype, r3.dtype, r4.shape, r4.dtype)
