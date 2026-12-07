"""Axis-moving ops on a mixed shape move the literal with its axis (#187).

A mixed shape has a literal next to a plain `int` (#34). swapaxes,
moveaxis, rollaxis, matrix_transpose and rot90 move each dim with its
axis, as `.T` does; pad and diff change the literal in place and leave
the `int` axis an `int`; a keepdims reduction leaves 1 on its axis.
These used to widen the literal to unknown (Any).

moveaxis and rollaxis take the array's own type for their result
before the hook moves the axes, so a nested call or an annotated target
of the moved shape is accepted, for literal shapes too.
"""
from typing import Literal, reveal_type

import numpy as np

F = np.dtype[np.float64]
A = np.ndarray[tuple[int, Literal[3]], F]
B = np.ndarray[tuple[int, Literal[3], Literal[4]], F]
T35 = np.ndarray[tuple[Literal[3], Literal[5]], F]
T53 = np.ndarray[tuple[Literal[5], Literal[3]], F]
M = np.ndarray[tuple[Literal[3], int], F]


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


def round_trips(t: T35, a: A) -> list[tuple[int, ...]]:
    u = np.moveaxis(np.moveaxis(t, 0, -1), -1, 0)
    v = np.rollaxis(np.rollaxis(a, 1), 1)
    y: T53 = np.moveaxis(t, 0, -1)
    r: T53 = np.rollaxis(t, 1)
    m: M = np.moveaxis(a, 0, -1)
    a = np.moveaxis(np.moveaxis(a, 0, -1), -1, 0)
    reveal_type(u)
    reveal_type(v)
    return [u.shape, v.shape, y.shape, r.shape, m.shape, a.shape]


if __name__ == "__main__":
    for shape in moves(np.zeros((5, 3)), np.zeros((5, 3, 4))):
        print(shape)
    print(round_trips(np.zeros((3, 5)), np.zeros((5, 3))))
