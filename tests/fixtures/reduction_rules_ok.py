"""Reductions numpy accepts where a neighbour of theirs refuses."""
from typing import Literal

import numpy as np
from numty import F64

Scalar = np.ndarray[tuple[()], np.dtype[np.float64]]
Empty = np.ndarray[tuple[Literal[0], Literal[3]], np.dtype[np.float64]]


def show(z: Scalar, e: Empty, a: F64[2, 3]) -> None:
    reveal_type(np.sum(z, axis=0))  # line 12: sum takes axis 0 of a 0-d array
    reveal_type(np.max(z, axis=-1))
    reveal_type(np.sum(z, axis=()))  # line 14: no axes reduced
    reveal_type(np.sum(e, axis=0))  # the sum of nothing is 0
    reveal_type(np.max(e, axis=1))  # line 16: the axis of size 3 has elements
    reveal_type(np.max(e, axis=0, initial=0.0))  # initial= is the value of an empty maximum
    reveal_type(np.mean(e, axis=0))  # line 18: nan, with a warning
    reveal_type(np.average(e, axis=0))
    reveal_type(np.median(a, axis=(0, 1)))  # line 20
    reveal_type(np.argmax(a, axis=1))
    reveal_type(np.max(a, axis=0, keepdims=True))  # line 22


if __name__ == "__main__":
    import warnings

    warnings.simplefilter("ignore")
    z, e, a = np.zeros(()), np.zeros((0, 3)), np.zeros((2, 3))
    for value in (
        np.sum(z, axis=0), np.max(z, axis=-1), np.sum(z, axis=()), np.sum(e, axis=0), np.max(e, axis=1),
        np.max(e, axis=0, initial=0.0), np.mean(e, axis=0), np.average(e, axis=0), np.median(a, axis=(0, 1)),
        np.argmax(a, axis=1), np.max(a, axis=0, keepdims=True),
    ):
        print(np.shape(value))
