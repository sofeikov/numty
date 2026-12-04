"""np.diag_indices_from reports sizes that differ; tril/triu_indices_from a rank other than 2."""
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def picks(a: F64[N, M], b: F64[N, N]) -> None:
    np.diag_indices_from(np.ones((2, 3)))  # E: 2 vs 3
    np.diag_indices_from(np.ones((2, 2, 3)))  # E: 2 vs 3
    np.diag_indices_from(a)  # N and M may agree
    np.diag_indices_from(b)
    np.tril_indices_from(np.ones(3))  # E: 1-d
    np.triu_indices_from(np.ones((2, 2, 2)))  # E: 3-d
    np.triu_indices_from(np.ones((2, 3)))


if __name__ == "__main__":
    wide: Any = np.ones((2, 3))
    deep: Any = np.ones((2, 2, 3))
    flat: Any = np.ones(3)
    cube: Any = np.ones((2, 2, 2))
    calls = (
        lambda: np.diag_indices_from(wide),
        lambda: np.diag_indices_from(deep),
        lambda: np.tril_indices_from(flat),
        lambda: np.triu_indices_from(cube),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
