"""Operators read numpy's ufunc tables, as a call of the ufunc does."""
import numpy as np
from numty import I8, U8, Bool


def show(m: Bool[3], a: I8[3], b: U8[3]) -> None:
    reveal_type(m << m)  # line 7: int8, not bool: numpy has no bool loop for a shift
    reveal_type(m >> m)  # int8
    reveal_type(m // m)  # line 9: int8
    reveal_type(m ** m)  # int8
    reveal_type(m ^ m)  # line 11: bool
    reveal_type(m * m)  # bool
    reveal_type(a << b)  # line 13: int16
    reveal_type(m << 1)  # int64


if __name__ == "__main__":
    m, a, b = np.ones(3, np.bool), np.ones(3, np.int8), np.ones(3, np.uint8)
    for value in (m << m, m >> m, m // m, m ** m, m ^ m, m * m, a << b, m << 1):
        print(value.dtype)
