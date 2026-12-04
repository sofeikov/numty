"""fft2, ifft2, rfft2 and irfft2 resize the axes `s` lines up with: (-2, -1) by default."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
Z = np.ndarray[tuple[N, K], np.dtype[np.complex128]]


def resized(x: F64[N, K], w: F32[N, K], z: Z[N, K], t: F64[N, K, K]) -> None:
    reveal_type(np.fft.ifft2(z, s=(4, 6)))
    reveal_type(np.fft.fft2(x, s=(4, 6)))
    reveal_type(np.fft.fft2(t, (4, 6)))
    reveal_type(np.fft.fft2(x, s=(4, 6), axes=(1, 0)))
    reveal_type(np.fft.rfft2(w, s=(4, 6)))
    reveal_type(np.fft.irfft2(z, s=(4, 6)))
    reveal_type(np.fft.fft2(x))


if __name__ == "__main__":
    x = np.ones((3, 5))
    z = x.astype(np.complex128)
    print(np.fft.ifft2(z, s=(4, 6)).shape, np.fft.fft2(np.ones((2, 3, 5)), (4, 6)).shape, np.fft.fft2(x, s=(4, 6), axes=(1, 0)).shape)
    print(np.fft.rfft2(x.astype(np.float32), s=(4, 6)).shape, np.fft.irfft2(z, s=(4, 6)).shape)
