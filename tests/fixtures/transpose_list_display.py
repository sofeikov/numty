"""np.transpose of a list or tuple display of arrays: numpy stacks them first."""
from typing import Literal, TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def pairs(xs: np.ndarray[tuple[N], F], ys: np.ndarray[tuple[N], np.dtype[np.int64]], a: np.ndarray[tuple[N, K], F]) -> None:
    reveal_type(np.transpose([xs, xs]))
    reveal_type(np.transpose((xs, ys)))
    reveal_type(np.transpose([a, a], (1, 0, 2)))
    reveal_type(np.transpose([[1.0, 2.0], [3.0, 4.0]]))
    wrong: np.ndarray[tuple[Literal[2], N], F] = np.transpose([xs, xs])  # E: (N, 2)


if __name__ == "__main__":
    xs = np.arange(4.0)
    ys = np.arange(4)
    a = np.ones((4, 3))
    print(
        np.transpose([xs, xs]).shape,
        np.transpose((xs, ys)).dtype,
        np.transpose([a, a], (1, 0, 2)).shape,
        np.transpose([[1.0, 2.0], [3.0, 4.0]]).shape,
    )
