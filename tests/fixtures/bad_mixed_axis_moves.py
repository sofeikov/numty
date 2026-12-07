"""Shape errors after an axis-moving op on a mixed shape (#187).

The literal used to widen to unknown (Any) after these ops, so each
mismatch below went unreported. The last function is a false error:
the stubs type moveaxis as returning its argument's type, mypy infers
the inner call's type from what the outer call expects, and then
rejects an argument of the other shape. It does the same for literal
shapes and for an unannotated new name.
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


def nested_round_trip(n: int) -> tuple[int, ...]:
    x = np.zeros((n, 3))
    x = np.moveaxis(np.moveaxis(x, 0, -1), -1, 0)
    return x.shape


if __name__ == "__main__":
    # numpy raises for each of the first five, at runtime sizes (5, 3).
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
    print(nested_round_trip(5))
