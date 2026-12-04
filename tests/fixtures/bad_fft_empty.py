"""The fft transforms report an axis with no data points that n or s does not pad."""
from typing import Any

import numpy as np


def spectra() -> None:
    np.fft.fft(np.ones((3, 0)))  # E: axis 1 has no points
    np.fft.rfft(np.ones(0))  # E: no points
    np.fft.ihfft(np.ones(0))  # E: no points
    np.fft.fftn(np.ones((0, 3)))  # E: axis 0 has no points
    np.fft.fft2(np.ones((3, 0)))  # E: axis 1 has no points
    np.fft.rfftn(np.ones((0, 3)), axes=(0, 1))  # E: axis 0 has no points
    np.fft.fft(np.ones(3), n=0)  # E: n=0, without a [type-var] on top
    reveal_type(np.fft.fft(np.ones((0, 3))))
    reveal_type(np.fft.fft(np.ones(0), n=4))
    reveal_type(np.fft.fftn(np.ones((0, 3)), axes=(1,)))
    reveal_type(np.fft.fftn(np.ones((0, 3)), s=(2, 3)))


if __name__ == "__main__":
    e: Any = np.ones(0)
    z30: Any = np.ones((3, 0))
    z03: Any = np.ones((0, 3))
    zero: Any = 0
    calls = (
        lambda: np.fft.fft(z30),
        lambda: np.fft.rfft(e),
        lambda: np.fft.ihfft(e),
        lambda: np.fft.fftn(z03),
        lambda: np.fft.fft2(z30),
        lambda: np.fft.rfftn(z03, axes=(0, 1)),
        lambda: np.fft.fft(np.ones(3), n=zero),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
    shapes = (np.fft.fft(np.ones((0, 3))), np.fft.fft(e, n=4), np.fft.fftn(np.ones((0, 3)), axes=(1,)))
    print([r.shape for r in shapes], np.fft.fftn(np.ones((0, 3)), s=(2, 3)).shape)
