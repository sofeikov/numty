"""np.convolve, np.append, np.einsum & co with a list display operand: the array numpy makes of it."""
from typing import Literal, TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def signals(v: np.ndarray[tuple[N], F], a: np.ndarray[tuple[K, Literal[3]], F]) -> None:
    reveal_type(np.convolve(v, [0.25, 0.5, 0.25]))
    reveal_type(np.correlate([1, 2, 3], [0, 1]))
    reveal_type(np.append(v, [1.0, 2.0]))
    reveal_type(np.append(a, [[1.0, 2.0, 3.0]], axis=0))
    reveal_type(np.einsum("ij,j->i", a, [1.0, 2.0, 3.0]))
    reveal_type(np.tensordot(a, [1.0, 2.0, 3.0], axes=1))
    reveal_type(np.einsum("ij,j->i", a, [1.0, 2.0]))
    bad = np.append(a, [[1.0, 2.0]], axis=0)  # E: 3 vs 2
    worse = np.tensordot(a, [1.0, 2.0], axes=1)  # E: 3 vs 2


if __name__ == "__main__":
    v = np.ones(5)
    a = np.ones((4, 3))
    print(
        np.convolve(v, [0.25, 0.5, 0.25]).shape,
        np.correlate([1, 2, 3], [0, 1]).shape,
        np.append(v, [1.0, 2.0]).shape,
        np.append(a, [[1.0, 2.0, 3.0]], axis=0).shape,
        np.einsum("ij,j->i", a, [1.0, 2.0, 3.0]).shape,
        np.tensordot(a, [1.0, 2.0, 3.0], axes=1).shape,
    )
