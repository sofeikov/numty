"""as_strided(x, shape=...): the given shape in x's dtype; x's shape without one."""
from typing import TypeVar

import numpy as np
from numpy.lib.stride_tricks import as_strided
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def windows(v: np.ndarray[tuple[N], np.dtype[np.float64]], a: np.ndarray[tuple[N, K], np.dtype[np.float32]]) -> None:
    step = v.strides[0]
    reveal_type(as_strided(v, shape=(v.shape[0] - 2, 3), strides=(step, step)))
    reveal_type(np.lib.stride_tricks.as_strided(v, (3, 2), (step, step)))
    reveal_type(as_strided(v, shape=[4, 2], strides=[step, step]))
    reveal_type(as_strided(a, strides=a.strides))
    bad = as_strided(v, shape=(v.shape[0] - 2, 3), strides=(step, step)) @ np.ones((2, 2))  # E: 3 vs 2


if __name__ == "__main__":
    v = np.arange(6.0)
    a = np.ones((2, 3), dtype=np.float32)
    step = v.strides[0]
    print(
        as_strided(v, shape=(v.shape[0] - 2, 3), strides=(step, step)).shape,
        np.lib.stride_tricks.as_strided(v, (3, 2), (step, step)).shape,
        as_strided(v, shape=[4, 2], strides=[step, step]).shape,
        as_strided(a, strides=a.strides).shape,
        as_strided(a, strides=a.strides).dtype,
    )
