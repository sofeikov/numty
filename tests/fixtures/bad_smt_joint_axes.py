"""Shapes that fit on each axis alone and on no sizes together (issue 594)."""
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
A = TypeVar("A", bound=int)
B = TypeVar("B", bound=int)


def add(x: F64[N, "N+2"]) -> None:
    x + np.ones((2, 2))


def where(x: F64[N, "N+2"]) -> None:
    np.where(x > 0, x, np.ones((2, 2)))


def broadcast_to(x: F64[N, "N+2"]) -> None:
    np.broadcast_to(x, (2, 2))


def tensordot(x: F64["A+B", "A-B"]) -> None:
    np.tensordot(x, np.ones((10, 3)), axes=2)


def concatenate(x: F64["A+B", "A-B", 1]) -> None:
    np.concatenate([x, np.ones((10, 3, 1))], axis=-1)


def matmul_batch(x: F64[N, "N+2", 2, 3]) -> None:
    x @ np.ones((2, 2, 3, 4))


def open_pairs(x: F64[N, "N+2"], y: F64["A+B", "A-B"]) -> None:
    # Some sizes fit each of these: N = 1, and A = 6 with B = 4.
    x + np.ones((4, 3))
    np.tensordot(y, np.ones((10, 2)), axes=2)


def shapes() -> Iterator[tuple[Callable[[Any], None], tuple[int, ...]]]:
    for n in range(5):
        yield add, (n, n + 2)
        yield where, (n, n + 2)
        yield broadcast_to, (n, n + 2)
        yield matmul_batch, (n, n + 2, 2, 3)
    for a in range(12):
        for b in range(a + 1):
            yield tensordot, (a + b, a - b)
            yield concatenate, (a + b, a - b, 1)


if __name__ == "__main__":
    for call, shape in shapes():
        try:
            call(np.ones(shape))
        except ValueError:
            continue
        print(call.__name__, "ran with", shape)
    open_pairs(np.ones((1, 3)), np.ones((10, 2)))
    print("open pairs run")
