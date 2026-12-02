"""ufunc.reduce and .accumulate: dtypes from numpy's table for the methods."""
import numpy as np
from numty import F32, I8, I64, U8, Bool


def show(a: I8[2, 3], u: U8[2, 3], f: F32[2, 3], m: Bool[2, 3], q: I64[2, 3]) -> None:
    reveal_type(np.add.reduce(a, axis=0))  # line 7: int64, as sum
    reveal_type(np.maximum.reduce(a, axis=0))  # int8
    reveal_type(np.multiply.accumulate(u, axis=1))  # line 9: uint64
    reveal_type(np.logical_or.reduce(f, axis=0))  # bool
    reveal_type(np.bitwise_and.reduce(a, axis=0))  # line 11: int8
    reveal_type(np.true_divide.reduce(a, axis=0))  # float64
    reveal_type(np.hypot.reduce(a, axis=0))  # line 13: float16
    reveal_type(np.power.accumulate(m, axis=0))  # int8
    reveal_type(np.subtract.reduce(q, axis=0))  # line 15: int64


if __name__ == "__main__":
    a, u, f = np.ones((2, 3), np.int8), np.ones((2, 3), np.uint8), np.ones((2, 3), np.float32)
    m, q = np.ones((2, 3), np.bool), np.ones((2, 3), np.int64)
    for value in (
        np.add.reduce(a, axis=0), np.maximum.reduce(a, axis=0), np.multiply.accumulate(u, axis=1),
        np.logical_or.reduce(f, axis=0), np.bitwise_and.reduce(a, axis=0), np.true_divide.reduce(a, axis=0),
        np.hypot.reduce(a, axis=0), np.power.accumulate(m, axis=0), np.subtract.reduce(q, axis=0),
    ):
        print(value.dtype)
