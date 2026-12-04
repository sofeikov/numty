"""np.fft.fftfreq(n) is (n,) and rfftfreq(n) (n//2+1,), as rfft's output."""

from typing import TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def spectrum(v: F64[N], n: N, t: int) -> None:
    reveal_type(np.fft.fftfreq(n))
    reveal_type(np.fft.fftfreq(v.shape[0], 0.5))
    reveal_type(np.fft.rfftfreq(n, d=0.1))
    reveal_type(np.fft.rfftfreq(9))
    reveal_type(np.fft.fftfreq(t))
    reveal_type(np.fft.fftfreq(4, np.ones(4)))
    reveal_type(np.fft.rfft(v) * np.fft.rfftfreq(v.shape[0]))


if __name__ == "__main__":
    v = np.ones(9)
    print((np.fft.rfft(v) * np.fft.rfftfreq(v.shape[0])).shape, np.fft.fftfreq(v.shape[0], 0.5).shape)
