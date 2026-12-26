"""A formula in the result of `func1d` is in the sizes of the array."""
import numpy as np

from numty import F64


def steps[M: int](x: F64[M]) -> F64["M-1"]:
    return np.diff(x)


def columns[A: int, B: int](x: F64[A, B]) -> F64[A, "B-1"]:
    return np.apply_along_axis(steps, 0, x)  # E: return-value


out: F64[3, 5] = np.apply_along_axis(steps, 1, np.ones((3, 5)))  # E: assignment
