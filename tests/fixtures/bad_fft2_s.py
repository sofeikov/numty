"""The 2-D transforms report an s that is not two long; irfftn and irfft2 a last axis of one point."""
from typing import Any

import numpy as np


def spectra() -> None:
    np.fft.fft2(np.ones((3, 4)), s=(5,))  # E: one size for two axes
    np.fft.rfft2(np.ones((3, 4, 2)), s=(5, 2, 2))  # E: three sizes for two axes
    np.fft.irfft2(np.ones((3, 4)), s=(5,))  # E: one size for two axes
    np.fft.irfft2(np.ones((3, 1)))  # E: 2*(1-1) output points
    np.fft.irfftn(np.ones((4, 1)), axes=(0, 1))  # E: 2*(1-1) output points
    reveal_type(np.fft.fft2(np.ones((3, 4)), s=(5, 2)))
    reveal_type(np.fft.irfftn(np.ones((3, 1)), s=(3, 4)))


if __name__ == "__main__":
    one: Any = (5,)
    three: Any = (5, 2, 2)
    narrow: Any = np.ones((3, 1))
    calls = (
        lambda: np.fft.fft2(np.ones((3, 4)), s=one),
        lambda: np.fft.rfft2(np.ones((3, 4, 2)), s=three),
        lambda: np.fft.irfft2(np.ones((3, 4)), s=one),
        lambda: np.fft.irfft2(narrow),
        lambda: np.fft.irfftn(narrow, axes=(0, 1)),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
    print(np.fft.fft2(np.ones((3, 4)), s=(5, 2)).shape, np.fft.irfftn(narrow, s=(3, 4)).shape)
