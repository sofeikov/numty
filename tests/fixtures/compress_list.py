"""np.compress and ndarray.compress with a Python list of bools as the condition."""
from typing import Literal, TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def pick(a: np.ndarray[tuple[K, N], F], m: np.ndarray[tuple[Literal[3], Literal[4]], F], keep: list[bool]) -> None:
    reveal_type(np.compress([True, False, True], m, axis=0))
    reveal_type(m.compress([False, True, True, True], axis=1))
    reveal_type(np.compress((True, True), m))
    reveal_type(a.compress([True, False], axis=0))
    reveal_type(np.compress(keep, a, axis=1))
    reveal_type(np.compress([True, False, True, False], m, axis=0))
    reveal_type(np.compress([True, False, True, True], m, axis=0))
    bad = np.compress([True, False, True], m, axis=0) + np.ones(3)  # E: 4 vs 3


if __name__ == "__main__":
    m = np.ones((3, 4))
    print(
        np.compress([True, False, True], m, axis=0).shape,
        m.compress([False, True, True, True], axis=1).shape,
        np.compress((True, True), m).shape,
        np.ones((2, 5)).compress([True, False], axis=0).shape,
        np.compress([True, False, True, False], m, axis=0).shape,
    )
