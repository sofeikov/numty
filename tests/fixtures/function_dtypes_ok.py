"""Functions that are not ufuncs: their dtypes are numpy's."""
from typing import Literal

import numpy as np
from numty import F32, F64, I8, I64, Bool

C64 = np.ndarray[tuple[Literal[3]], np.dtype[np.complex64]]


def show(a: I8[3], q: I64[3], f: F32[3], d: F64[3], m: Bool[3], c: C64) -> None:
    reveal_type(np.sinc(a))  # line 11: float64, not float16: sinc multiplies by pi first
    reveal_type(np.sinc(m))  # float64
    reveal_type(np.sinc(f))  # line 13: float32
    reveal_type(np.sinc(c))  # complex64
    reveal_type(np.average(q))  # line 15: float64, as the mean
    reveal_type(np.average(a, axis=0))  # float64
    reveal_type(np.average(f, axis=0))  # line 17: float32
    reveal_type(np.average(q, axis=0, weights=d))  # float64
    reveal_type(np.isposinf(d))  # line 19: bool
    reveal_type(np.isneginf(a))  # bool


if __name__ == "__main__":
    a, q, f, d = np.ones(3, np.int8), np.ones(3, np.int64), np.ones(3, np.float32), np.ones(3)
    m, c = np.ones(3, np.bool), np.ones(3, np.complex64)
    for value in (
        np.sinc(a), np.sinc(m), np.sinc(f), np.sinc(c), np.average(q), np.average(a, axis=0),
        np.average(f, axis=0), np.average(q, axis=0, weights=d), np.isposinf(d), np.isneginf(a),
    ):
        print(value.dtype)
