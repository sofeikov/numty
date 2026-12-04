"""np.polysub reports two bool arrays, as `-` of two bools is reported.

The stubs answer NoReturn there, so each call has a function of its own:
mypy skips what follows a NoReturn call.
"""
from typing import Any

import numpy as np
import numpy.typing as npt


def sized(b: np.ndarray[tuple[int], np.dtype[np.bool_]]) -> None:
    np.polysub(b, b)  # E: bool subtract


def unsized(b: npt.NDArray[np.bool_]) -> None:
    np.polysub(b, b)  # E: bool subtract


def built() -> None:
    np.polysub(np.ones((2, 2), bool), np.ones(2, bool))  # E: bool subtract


def sums(b: np.ndarray[tuple[int], np.dtype[np.bool_]]) -> None:
    np.polyadd(b, b)


if __name__ == "__main__":
    flags: Any = np.ones(2, bool)
    grid: Any = np.ones((2, 2), bool)
    for left in (flags, grid):
        try:
            np.polysub(left, flags)
        except TypeError:
            print("TypeError")
    print(np.polyadd(flags, flags))
