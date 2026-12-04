"""np.linalg functions of the last two axes report a 1-D input; vector_norm an axis out of range."""
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def measure(v: F64[N]) -> None:
    np.linalg.svdvals(v)  # E: 1-D
    np.linalg.matrix_norm(v)  # E: 1-D
    np.linalg.diagonal(v)  # E: 1-D
    np.linalg.trace(v)  # E: 1-D
    np.linalg.vector_norm(v, axis=1)  # E: axis 1 of 1


if __name__ == "__main__":
    a: Any = np.ones(3)
    calls = (
        lambda: np.linalg.svdvals(a),
        lambda: np.linalg.matrix_norm(a),
        lambda: np.linalg.diagonal(a),
        lambda: np.linalg.trace(a),
        lambda: np.linalg.vector_norm(a, axis=1),
    )
    for call in calls:
        try:
            call()
        except (ValueError, np.linalg.LinAlgError) as e:
            print(type(e).__name__)
