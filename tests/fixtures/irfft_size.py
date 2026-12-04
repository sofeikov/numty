"""The inverse real ffts have 2*(m-1) points on the last axis they transform."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
Z = np.ndarray[tuple[N, K], np.dtype[np.complex128]]
Z64 = np.ndarray[tuple[N, K], np.dtype[np.complex64]]


def inverse(z: Z[N, K], c: Z64[N, K], x: F64[N, K], k: int) -> None:
    reveal_type(np.fft.irfft(z))
    reveal_type(np.fft.irfft(c, axis=0))
    reveal_type(np.fft.hfft(z))
    reveal_type(np.fft.irfft(z, n=k))
    reveal_type(np.fft.irfft(np.fft.rfft(x)))
    reveal_type(np.fft.irfftn(z))
    reveal_type(np.fft.irfftn(c, axes=(0,)))
    reveal_type(np.fft.irfftn(z, s=(5, 6), axes=(0, 1)))
    reveal_type(np.fft.irfft2(z))
    reveal_type(np.fft.irfft2(np.ones((3, 5), np.complex128)))
    reveal_type(np.fft.irfftn(np.ones((2, 1), np.complex128)))


if __name__ == "__main__":
    z = np.ones((3, 5), np.complex128)
    c = z.astype(np.complex64)
    print(np.fft.irfftn(z).shape, np.fft.irfftn(c, axes=(0,)).shape, np.fft.irfft2(z).shape, np.fft.irfft(c, axis=0).dtype)
