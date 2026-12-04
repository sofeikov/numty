"""np.trim_zeros gives each trimmed axis a fresh unknown and keeps the dtype."""

from typing import TypeVar

import numpy as np

from numty import F32, F64, I32

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def trimmed(v: F64[K], x: I32[N, K], w: F32[N]) -> None:
    reveal_type(np.trim_zeros(v))
    reveal_type(np.trim_zeros(w, "f"))
    reveal_type(np.trim_zeros(x))
    reveal_type(np.trim_zeros(x, axis=0))
    reveal_type(np.trim_zeros(x, axis=-1))
    reveal_type(np.trim_zeros(np.zeros((2, 3)), axis=(0, 1)))
    reveal_type(np.trim_zeros(x, axis=2))


if __name__ == "__main__":
    a = np.array([[0, 0, 0, 0], [0, 1, 2, 0], [0, 0, 0, 0]], np.int16)
    print(np.trim_zeros(a).shape, np.trim_zeros(a, axis=1).shape, np.trim_zeros(a).dtype)
