"""np.random.rand/randn read a starred shape: rand(*x.shape) is x's shape."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F64 = np.ndarray[tuple[N, K], np.dtype[np.float64]]


def noise(a: F64[N, K], shape: tuple[int, ...]) -> None:
    reveal_type(np.random.randn(*a.shape))
    reveal_type(np.random.rand(2, *a.shape))
    reveal_type(np.random.rand(*a.shape[1:]))
    reveal_type(np.random.rand(*(2, 3)))
    reveal_type(np.random.RandomState(0).randn(*a.shape))
    reveal_type(np.random.rand(*shape))
    ok: F64[N, K] = a + 0.1 * np.random.randn(*a.shape)
    wrong: np.ndarray[tuple[N], np.dtype[np.float64]] = np.random.rand(2, *a.shape)  # E: (2, N, K)


if __name__ == "__main__":
    a = np.ones((2, 3))
    print(np.random.randn(*a.shape).shape, np.random.rand(2, *a.shape).shape, np.random.rand(*a.shape[1:]).shape)
