"""np.cov and np.corrcoef with y=: y's variables come after m's."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def paired(
    v: np.ndarray[tuple[N], F],
    w: np.ndarray[tuple[N], F],
    a: np.ndarray[tuple[K, N], F],
    c: np.ndarray[tuple[N], np.dtype[np.complex128]],
) -> None:
    reveal_type(np.cov(v, w))
    reveal_type(np.corrcoef(v, w))
    reveal_type(np.cov(a, v))
    reveal_type(np.cov(a.T, a.T, rowvar=False))
    reveal_type(np.cov(v, c))
    reveal_type(np.cov(v, y=w))
    reveal_type(np.cov(np.ones((4, 3)), np.ones((1, 4)), rowvar=False))
    bad = np.cov(v, w) @ np.ones((3, 3))  # E: 2 vs 3


if __name__ == "__main__":
    v = np.arange(4.0)
    a = np.ones((3, 4))
    print(
        np.cov(v, 2 * v).shape,
        np.corrcoef(v, 2 * v).shape,
        np.cov(a, v).shape,
        np.cov(a.T, a.T, rowvar=False).shape,
        np.cov(v, v + 1j).dtype,
        np.cov(v, y=2 * v).shape,
        np.cov(np.ones((4, 3)), np.ones((1, 4)), rowvar=False).shape,
    )
