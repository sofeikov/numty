"""`numty-value`: a Python number NumPy refuses for its value beside an array.

`a + 1000` with `a` of int8 raises OverflowError: the int does not fit
int8, the type NumPy casts it to. `i ** -1` raises ValueError. The value
is read from a literal, a negative literal, a literal power or shift, and
a `Final` name. Each function below holds one call; run as a script, the
file prints the exception each one raises, or `ok`.
"""
from typing import Final

import numpy as np
from numty import F32, I8, I64, U8, Bool

BIG: Final = 2**40

a: I8[3] = np.zeros(3, dtype=np.int8)
u: U8[3] = np.zeros(3, dtype=np.uint8)
i: I64[3] = np.zeros(3, dtype=np.int64)
x: F32[3] = np.zeros(3, dtype=np.float32)
b: Bool[3] = np.zeros(3, dtype=bool)


def add() -> object:
    return a + 1000  # E: OverflowError


def radd() -> object:
    return 1000 + a  # E: OverflowError, the reflected method


def negative() -> object:
    return a - -200  # E: OverflowError


def mask() -> object:
    return u & -1  # E: OverflowError


def shift() -> object:
    return a << 200  # E: OverflowError


def final() -> object:
    return a + BIG  # E: OverflowError


def power_of_two() -> object:
    return a * 2**64  # E: OverflowError


def negative_power() -> object:
    return i ** -1  # E: ValueError


def function() -> object:
    return np.add(a, 1000)  # E: OverflowError


def function_power() -> object:
    return np.power(i, -1)  # E: ValueError


def inplace() -> object:
    global a
    a += 1000  # E: OverflowError
    return a


def fits() -> object:
    return a + 100


def compared() -> object:
    return a < 1000  # NumPy 2 compares any Python int


def float_operand() -> object:
    return x + 1e300  # a float is cast to the array's type; inf, no error


def unknown(n: int) -> object:
    return a + n  # no value to read


def squared() -> object:
    reveal_type(b ** 2)  # int8: NumPy sends `** 2` to square
    reveal_type(b ** 3)  # int64
    reveal_type(np.power(b, 2))  # int64
    return None


if __name__ == "__main__":
    calls = [
        add, radd, negative, mask, shift, final, power_of_two, negative_power, function, function_power,
        inplace, fits, compared, float_operand, lambda: unknown(1),
    ]
    outcomes = []
    for call in calls:
        try:
            with np.errstate(all="ignore"):
                call()
        except Exception as exc:
            outcomes.append(type(exc).__name__)
        else:
            outcomes.append("ok")
    print(" ".join(outcomes))
    print((b ** 2).dtype, (b ** 3).dtype, np.power(b, 2).dtype)
