"""ufunc.outer reads its dtype from the ufunc's row of numpy's table."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
V = np.ndarray[tuple[N], np.dtype[np.float64]]
I64 = np.ndarray[tuple[N], np.dtype[np.int64]]
F32 = np.ndarray[tuple[N], np.dtype[np.float32]]
I8 = np.ndarray[tuple[N], np.dtype[np.int8]]
U8 = np.ndarray[tuple[N], np.dtype[np.uint8]]


def outer(v: V[N], i: I64[K], w: F32[N], i8: I8[N], u8: U8[N]) -> None:
    reveal_type(np.add.outer(v, i))
    reveal_type(np.add.outer(w, 1.0))
    reveal_type(np.add.outer(i8, 1))
    reveal_type(np.less.outer(w, i))
    reveal_type(np.multiply.outer(u8, i8))
    reveal_type(np.add.outer(2.0, 3))
    reveal_type(np.subtract.outer(w, w))
    reveal_type(np.maximum.outer(w, i8))
    wrong: np.ndarray[tuple[N, K], np.dtype[np.int64]] = np.add.outer(v, i)  # E: float64


if __name__ == "__main__":
    v = np.ones(3)
    i = np.arange(3)
    w = np.ones(3, np.float32)
    i8 = np.arange(3, dtype=np.int8)
    u8 = np.arange(3, dtype=np.uint8)
    print(
        np.add.outer(v, i).dtype,
        np.add.outer(w, 1.0).dtype,
        np.add.outer(i8, 1).dtype,
        np.less.outer(w, i).dtype,
        np.multiply.outer(u8, i8).dtype,
        type(np.add.outer(2.0, 3)).__name__,
        np.subtract.outer(w, w).dtype,
        np.maximum.outer(w, i8).dtype,
    )
