"""np.fft.fftshift and ifftshift report an axis out of range, and a 0-d array with every axis."""
from typing import Any

import numpy as np


def shifts() -> None:
    np.fft.fftshift(np.ones((2, 3)), axes=2)  # E: axis 2 of 2 dimensions
    np.fft.ifftshift(np.ones((2, 3)), axes=(0, -3))  # E: axis -3
    np.fft.fftshift(np.ones(()), axes=0)  # E: axis 0 of a 0-d array
    np.fft.ifftshift(np.ones(()))  # E: every axis of a 0-d array
    np.fft.fftshift(np.ones((2, 3)), axes=-2)
    np.fft.fftshift(np.ones((2, 3)))


if __name__ == "__main__":
    grid: Any = np.ones((2, 3))
    point: Any = np.ones(())
    calls = (
        lambda: np.fft.fftshift(grid, axes=2),
        lambda: np.fft.ifftshift(grid, axes=(0, -3)),
        lambda: np.fft.fftshift(point, axes=0),
        lambda: np.fft.ifftshift(point),
    )
    for call in calls:
        try:
            call()
        except (IndexError, ValueError) as e:
            print(type(e).__name__)
