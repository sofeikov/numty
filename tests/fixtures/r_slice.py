"""np.r_ and np.c_ with slices: numpy's arange of each, or linspace for a complex step."""
from typing import TypeVar

import numpy as np
from typing_extensions import reveal_type

N = TypeVar("N", bound=int)
F = np.dtype[np.float64]


def ranges(v: np.ndarray[tuple[N], F], n: N, k: int) -> None:
    reveal_type(np.r_[0:3, v])
    reveal_type(np.r_[0:3])
    reveal_type(np.r_[:3, 7:9])
    reveal_type(np.r_[0:10:2])
    reveal_type(np.r_[0:1:0.25])
    reveal_type(np.r_[-1:1:5j, v])
    reveal_type(np.r_[3:0, 1.5])
    reveal_type(np.r_[0:n])
    reveal_type(np.r_[k:9])
    reveal_type(np.c_[0:3, np.ones(3)])
    reveal_type(np.r_[0j:1:3j])
    bad = np.r_[0:3, v] - v  # E: N+3 vs N


if __name__ == "__main__":
    v = np.ones(4)
    print(
        np.r_[0:3, v].shape,
        np.r_[0:3].dtype,
        np.r_[:3, 7:9].shape,
        np.r_[0:10:2].shape,
        np.r_[0:1:0.25].dtype,
        np.r_[-1:1:5j, v].shape,
        np.r_[3:0, 1.5].shape,
        np.r_[0:4].shape,
        np.c_[0:3, np.ones(3)].shape,
        np.r_[0j:1:3j].dtype,
    )
