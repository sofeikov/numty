"""np.fft.fftfreq and rfftfreq report n=0, and fftfreq a negative n."""
from typing import Any

import numpy as np


def frequencies() -> None:
    np.fft.fftfreq(0)  # E: n=0
    np.fft.fftfreq(-2)  # E: negative n
    np.fft.rfftfreq(0)  # E: n=0
    np.fft.fftfreq(0, d=np.ones(3))  # E: n=0 with an array d
    np.fft.rfftfreq(-3)  # empty in numpy


if __name__ == "__main__":
    zero: Any = 0
    calls = (
        lambda: np.fft.fftfreq(zero),
        lambda: np.fft.fftfreq(zero - 2),
        lambda: np.fft.rfftfreq(zero),
        lambda: np.fft.fftfreq(zero, d=np.ones(3)),
    )
    for call in calls:
        try:
            call()
        except (ZeroDivisionError, ValueError) as e:
            print(type(e).__name__)
    print(np.fft.rfftfreq(zero - 3).shape)
