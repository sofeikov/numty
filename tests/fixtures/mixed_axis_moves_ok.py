"""Axis-moving ops on a mixed shape move the literal with its axis (#187).

A mixed shape has a literal next to a plain `int` (#34). swapaxes,
moveaxis, rollaxis, matrix_transpose and rot90 move each dim with its
axis, as `.T` does; pad and diff change the literal in place and leave
the `int` axis an `int`; a keepdims reduction leaves 1 on its axis.
These used to widen the literal to unknown (Any).
"""
from typing import Literal, reveal_type

import numpy as np

F = np.dtype[np.float64]
A = np.ndarray[tuple[int, Literal[3]], F]
B = np.ndarray[tuple[int, Literal[3], Literal[4]], F]


def moves(a: A, b: B) -> list[tuple[int, ...]]:
    out = [
        reveal_type(np.swapaxes(a, 0, 1)),
        reveal_type(a.swapaxes(0, 1)),
        reveal_type(np.moveaxis(b, 0, -1)),
        reveal_type(np.rollaxis(b, 2)),
        reveal_type(np.matrix_transpose(a)),
        reveal_type(np.rot90(a)),
        reveal_type(np.pad(a, ((0, 0), (1, 2)))),
        reveal_type(np.diff(a, axis=1)),
        reveal_type(a.sum(axis=1, keepdims=True)),
        reveal_type(a.any(axis=1, keepdims=True)),
    ]
    return [o.shape for o in out]


if __name__ == "__main__":
    for shape in moves(np.zeros((5, 3)), np.zeros((5, 3, 4))):
        print(shape)
