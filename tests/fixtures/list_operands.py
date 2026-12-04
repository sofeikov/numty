"""A list or tuple display as an operator or ufunc operand is the array numpy makes of it."""
from typing import Literal, TypeVar

import numpy as np
from typing_extensions import reveal_type

K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def scale(
    pts: np.ndarray[tuple[K, Literal[2]], F],
    m: np.ndarray[tuple[Literal[2], Literal[3]], F],
    s: np.ndarray[tuple[K, Literal[2]], np.dtype[np.float32]],
    w: float,
    h: float,
) -> None:
    reveal_type(pts * [w, h])
    reveal_type(pts - (0.5, 0.5))
    reveal_type(pts == [1.0, 2.0])
    reveal_type(np.maximum(pts, [0, 0]))
    reveal_type(m * [[1.0], [2.0]])
    reveal_type(m @ [1.0, 2.0, 3.0])
    reveal_type(s * [1.0, 2.0])
    reveal_type(pts * [1.0, 2.0, 3.0])
    bad = np.multiply(pts, [1.0, 2.0, 3.0])  # E: 2 vs 3


if __name__ == "__main__":
    pts = np.ones((4, 2))
    m = np.ones((2, 3))
    s = np.ones((4, 2), dtype=np.float32)
    print(
        (pts * [2.0, 3.0]).shape,
        (pts - (0.5, 0.5)).shape,
        (pts == [1.0, 2.0]).dtype,
        np.maximum(pts, [0, 0]).shape,
        (m * [[1.0], [2.0]]).shape,
        (m @ [1.0, 2.0, 3.0]).shape,
        (s * [1.0, 2.0]).dtype,
    )
