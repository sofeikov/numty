"""A list of bools as an index is a 1-D mask, as numpy reads it."""
from typing import Literal, TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
F = np.dtype[np.float64]


def masked(a: np.ndarray[tuple[K, N], F], m: np.ndarray[tuple[Literal[3], Literal[4]], F], keep: list[bool]) -> None:
    reveal_type(m[[True, False, True]])
    reveal_type(m[:, [True, False, True, True]])
    reveal_type(m[[False, False, False]])
    reveal_type(m[[True, False, True], [0, 3]])
    reveal_type(a[[True, False]])
    reveal_type(a[keep])
    reveal_type(a[keep] - a[keep])
    bad = m[[True, False]]  # E: boolean index did not match
    m[[True, False, True]] = np.zeros((3, 4))  # E: (3, 4) into target of shape (2, 4)


if __name__ == "__main__":
    m = np.ones((3, 4))
    print(
        m[[True, False, True]].shape,
        m[:, [True, False, True, True]].shape,
        m[[False, False, False]].shape,
        m[[True, False, True], [0, 3]].shape,
        np.ones((2, 5))[[True, False]].shape,
    )
    for index, value in (([True, False], None), ([True, False, True], np.zeros((3, 4)))):
        try:
            if value is None:
                m[index]
            else:
                m[index] = value
        except (IndexError, ValueError) as e:
            print(type(e).__name__, end=" ")
    print()
