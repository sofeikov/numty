"""np.fft.hfft has irfft's shape and dtype; np.fft.ihfft has rfft's."""

from typing import TypeVar

import numpy as np

from numty import F32, F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def spectra(x: F64[N, K], w: F32[K], c: np.ndarray[tuple[N], np.dtype[np.complex64]]) -> None:
    reveal_type(np.fft.hfft(np.ones(5)))
    reveal_type(np.fft.hfft(c, n=8))
    reveal_type(np.fft.hfft(x, n=6, axis=0))
    reveal_type(np.fft.ihfft(w))
    reveal_type(np.fft.ihfft(x, axis=0))
    reveal_type(np.fft.ihfft(np.ones((3, 6)), axis=0))
    np.fft.hfft(np.ones(1))


if __name__ == "__main__":
    print(np.fft.hfft(np.ones(5)).shape, np.fft.ihfft(np.ones((3, 6)), axis=0).shape, np.fft.hfft(np.ones(5, np.complex64), n=8).dtype)
