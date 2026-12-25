"""`a @= b` writes the product into `a`, so it must have the shape of `a`."""
from typing import Any

import numpy as np

from numty import F64


def narrower(a: F64[3, 4], b: F64[4, 2]) -> None:
    a @= b


def one_more_axis(a: F64["n m"], b: F64["k m m"]) -> None:
    a @= b


def larger_batch(a: F64[1, 3, 4], b: F64[5, 4, 4]) -> None:
    a @= b


def wrong_inner(a: F64[3, 4], b: F64[5, 4]) -> None:
    a @= b


def fits(a: F64["n m"], b: F64["m m"], c: F64["b n m"], d: F64[4], e: F64[4, 4], n: int) -> None:
    a @= b
    a @= np.eye(n)
    c @= b
    d @= e


if __name__ == "__main__":
    calls: list[tuple[Any, Any]] = [
        (narrower, ((3, 4), (4, 2))),
        (one_more_axis, ((3, 4), (2, 4, 4))),
        (larger_batch, ((1, 3, 4), (5, 4, 4))),
        (wrong_inner, ((3, 4), (5, 4))),
    ]
    for call, shapes in calls:
        try:
            call(*map(np.zeros, shapes))
        except ValueError:
            print("raises")
    fits(np.zeros((3, 4)), np.eye(4), np.zeros((2, 3, 4)), np.zeros(4), np.eye(4), 4)
    print("ok")
