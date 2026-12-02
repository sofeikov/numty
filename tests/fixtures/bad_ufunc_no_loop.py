"""A ufunc with no loop for its operand types: numpy raises TypeError."""
from typing import Literal

import numpy as np
from numty import F64, I64, U64, Bool

C128 = np.ndarray[tuple[Literal[3]], np.dtype[np.complex128]]


def show(c: C128, d: F64[3], m: Bool[3], q: I64[3], u: U64[3]) -> None:
    np.positive(m)  # line 11
    np.negative(m)
    np.floor(c)
    np.invert(d)  # line 14
    np.bitwise_count(d)
    np.subtract(m, m)
    np.hypot(d, 1j)  # line 17
    np.bitwise_and(q, u)
    np.gcd(d, q)
    np.copysign(c, d)  # line 20
    np.ldexp(d, d)
    np.sign(True)


# The same calls by name, so that mypy reads them once, above.
CALLS = (
    ("positive", "m"), ("negative", "m"), ("floor", "c"), ("invert", "d"), ("bitwise_count", "d"),
    ("subtract", "mm"), ("hypot", "dj"), ("bitwise_and", "qu"), ("gcd", "dq"), ("copysign", "cd"),
    ("ldexp", "dd"), ("sign", "t"),
)

if __name__ == "__main__":
    operands = {
        "c": np.ones(3, np.complex128), "d": np.ones(3), "m": np.ones(3, np.bool), "q": np.ones(3, np.int64),
        "u": np.ones(3, np.uint64), "j": 1j, "t": True,
    }
    for name, keys in CALLS:
        try:
            getattr(np, name)(*(operands[key] for key in keys))
        except TypeError:
            print("TypeError")
        else:
            print("no error")
