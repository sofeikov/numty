"""A row block of a shape with an `int | M` axis is checked (issue 408)."""
from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
P = TypeVar("P", bound=int)
T = TypeVar("T", bound=int)


def write(x: F64[N, T], y: F64[P, T], B: F64[N, M], one_input: bool) -> None:
    ninputs = 1 if one_input else B.shape[1]
    xout = np.empty((x.shape[0], ninputs, x.shape[1]))
    xout[:, 0, :] = y  # E: (P, T) into (N, T)


def add(x: F64[N, T], y: F64[P, T], B: F64[N, M], one_input: bool) -> None:
    ninputs = 1 if one_input else B.shape[1]
    xout = np.zeros((x.shape[0], ninputs, x.shape[1]))
    xout[:, 0, :] + y  # E: (N, T) + (P, T)


if __name__ == "__main__":
    for f in (write, add):
        try:
            f(np.ones((2, 3)), np.ones((4, 3)), np.ones((2, 1)), True)
        except ValueError:
            print("ValueError")
