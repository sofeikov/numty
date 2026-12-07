"""Shape errors after an axis-moving op on a mixed shape (#187).

The literal used to widen to unknown (Any) after these ops, so each
mismatch below went unreported.
"""
from typing import Any, Literal

import numpy as np

F = np.dtype[np.float64]
A = np.ndarray[tuple[int, Literal[3]], F]
B = np.ndarray[tuple[int, Literal[3], Literal[4]], F]


def after_moves(a: A, b: B) -> None:
    np.swapaxes(a, 0, 1) + np.zeros((4, 1))
    np.moveaxis(b, 0, -1) + np.zeros((4, 1, 1))
    np.pad(a, 1) + np.zeros(3)
    np.diff(a, axis=1) @ np.zeros((3, 2))
    a.any(axis=1, keepdims=True) @ np.zeros((2, 2), dtype=bool)


def unmoved_target(a: A) -> A:
    moved: A = np.moveaxis(a, 0, -1)
    return moved


if __name__ == "__main__":
    # numpy raises for each, at runtime sizes (5, 3).
    a: Any = np.zeros((5, 3))
    b: Any = np.zeros((5, 3, 4))
    calls = (
        lambda: np.swapaxes(a, 0, 1) + np.zeros((4, 1)),
        lambda: np.moveaxis(b, 0, -1) + np.zeros((4, 1, 1)),
        lambda: np.pad(a, 1) + np.zeros(3),
        lambda: np.diff(a, axis=1) @ np.zeros((3, 2)),
        lambda: a.any(axis=1, keepdims=True) @ np.zeros((2, 2), dtype=bool),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
