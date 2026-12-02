"""ufunc.reduce and .accumulate numpy has no loop for: TypeError."""
import numpy as np
from numty import F64, I8, Bool


def show(a: I8[2, 3], d: F64[2, 3], m: Bool[2, 3]) -> None:
    np.less.reduce(a, axis=0)  # line 7: a bool result cannot be compared with an int8 again
    np.equal.accumulate(d, axis=1)
    np.bitwise_and.reduce(d, axis=0)  # line 9: no float loop
    np.subtract.reduce(m, axis=0)
    reveal_type(np.less.reduce(m, axis=0))  # line 11: bool, fine for a bool array
    reveal_type(np.add.reduce(a, axis=0))  # int64


# The same calls by name, so that mypy reads them once, above.
CALLS: tuple[tuple[str, str, str, int], ...] = (
    ("less", "reduce", "a", 0), ("equal", "accumulate", "d", 1), ("bitwise_and", "reduce", "d", 0),
    ("subtract", "reduce", "m", 0), ("less", "reduce", "m", 0), ("add", "reduce", "a", 0),
)

if __name__ == "__main__":
    operands = {"a": np.ones((2, 3), np.int8), "d": np.ones((2, 3)), "m": np.ones((2, 3), np.bool)}
    for ufunc, method, key, axis in CALLS:
        try:
            print(getattr(getattr(np, ufunc), method)(operands[key], axis=axis).dtype)
        except TypeError:
            print("TypeError")
