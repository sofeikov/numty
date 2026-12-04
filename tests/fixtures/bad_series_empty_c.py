"""numpy.polynomial's evaluators report a c with no coefficients."""
from typing import Any

import numpy as np
from numpy.polynomial import chebyshev as C
from numpy.polynomial import polynomial as P
from numpy.polynomial.hermite import hermval


def values(x: np.ndarray[tuple[int], np.dtype[np.float64]]) -> None:
    P.polyval(x, np.ones(0))  # E: no coefficients
    C.chebval(x, np.ones((0, 2)))  # E: no coefficients
    hermval(x, np.zeros(0))  # E: no coefficients
    evaluate = P.polyval
    evaluate(x, np.ones(0))  # E: named generically
    P.polyval(x, np.ones(2))


if __name__ == "__main__":
    points = np.ones(3)
    empty: Any = np.ones(0)
    empty_columns: Any = np.ones((0, 2))
    calls = (
        lambda: P.polyval(points, empty),
        lambda: C.chebval(points, empty_columns),
        lambda: hermval(points, empty),
        lambda: P.polyval(points, empty),
    )
    for call in calls:
        try:
            call()
        except IndexError:
            print("IndexError")
