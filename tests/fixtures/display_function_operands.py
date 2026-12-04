"""np.cross, np.dot, np.where & co with a list display operand: the array numpy makes of it."""
from typing import Literal, TypeVar

import numpy as np
from typing_extensions import reveal_type

K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def geometry(p: np.ndarray[tuple[K, Literal[3]], F], m: np.ndarray[tuple[Literal[3], Literal[3]], F]) -> None:
    reveal_type(np.cross(p, [0.0, 0.0, 1.0]))
    reveal_type(np.dot(m, [1.0, 2.0, 3.0]))
    reveal_type(np.where(p > 0, p, [0.0, 0.0, 0.0]))
    reveal_type(np.outer([1.0, 2.0], m[0]))
    reveal_type(np.kron(m, [[1.0, 0.0], [0.0, 1.0]]))
    reveal_type(np.inner(p, [1.0, 2.0, 3.0]))
    reveal_type(np.linalg.solve(m, [1.0, 2.0, 3.0]))
    reveal_type(np.isclose(p, [1.0, 2.0, 3.0]))
    reveal_type(np.dot(m, [1.0, 2.0]))
    bad = np.linalg.solve(m, [1.0, 2.0])  # E: 3 vs 2


if __name__ == "__main__":
    p = np.ones((4, 3))
    m = np.eye(3)
    print(
        np.cross(p, [0.0, 0.0, 1.0]).shape,
        np.dot(m, [1.0, 2.0, 3.0]).shape,
        np.where(p > 0, p, [0.0, 0.0, 0.0]).shape,
        np.outer([1.0, 2.0], m[0]).shape,
        np.kron(m, [[1.0, 0.0], [0.0, 1.0]]).shape,
        np.inner(p, [1.0, 2.0, 3.0]).shape,
        np.linalg.solve(m, [1.0, 2.0, 3.0]).shape,
        np.isclose(p, [1.0, 2.0, 3.0]).dtype,
    )
