"""np.copyto(dst, src): src has to broadcast to dst, as for dst[...] = src."""
from typing import Literal, TypeVar

import numpy as np

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def fill(
    a: np.ndarray[tuple[K, N], F],
    v: np.ndarray[tuple[N], F],
    c: np.ndarray[tuple[K, Literal[1]], F],
    s: np.ndarray[tuple[N, Literal[1]], F],
) -> None:
    np.copyto(a, v)
    np.copyto(a, c)
    np.copyto(a, 0.0)
    np.copyto(a, a[:, ::-1])
    np.copyto(np.ones((3, 4)), np.ones(3))  # E: (3,) into (3, 4)
    np.copyto(v, a)  # E: (K, N) into (N,)
    np.copyto(a, v[1:])  # E: (N-1,) into (K, N)
    np.copyto(v, s)  # E: (N, 1) into (N,)


if __name__ == "__main__":
    a = np.ones((3, 4))
    np.copyto(a, np.ones(4))
    np.copyto(a, np.ones((3, 1)))
    np.copyto(a, 0.0)
    np.copyto(a, a[:, ::-1])
    for dst, src in ((np.ones((3, 4)), np.ones(3)), (np.ones(4), a), (a, np.ones(3)), (np.ones(4), np.ones((4, 1)))):
        try:
            np.copyto(dst, src)
        except ValueError:
            print("ValueError", end=" ")
    print()
