"""np.hamming & co are (M,) float64, M read like eye's N."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def windows(x: F64[N, K], n: N, t: int) -> F64[N, K]:
    reveal_type(np.hamming(n))
    reveal_type(np.blackman(x.shape[1]))
    reveal_type(np.bartlett(n + 1))
    reveal_type(np.kaiser(M=4, beta=2))
    reveal_type(np.hanning(-3))
    reveal_type(np.hamming(t))
    reveal_type(np.hamming(2.5))
    return x * np.hanning(x.shape[1])


if __name__ == "__main__":
    x = np.ones((4, 3))
    print((x * np.hanning(x.shape[1])).shape, np.hanning(-3).shape, np.kaiser(M=4, beta=2).shape)
