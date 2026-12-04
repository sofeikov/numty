"""np.piecewise reports a count of functions other than the conditions' or one more."""
from typing import Any

import numpy as np


def pieces() -> None:
    x = np.ones(3)
    np.piecewise(x, [x > 0], [1.0, 2.0, 3.0])  # E: 1 condition, 3 functions
    np.piecewise(x, [x > 0, x < 0], [1.0])  # E: 2 conditions, 1 function
    np.piecewise(x, x > 0, [1.0, 2.0, 3.0])  # E: one array condition
    np.piecewise(x, np.ones((2, 3), dtype=bool), [1.0, 2.0, 3.0, 4.0])  # E: 2 conditions, by the first axis
    np.piecewise(x, [x > 0], [1.0, 2.0])
    np.piecewise(x, [x > 0, x < 0], [1.0, 2.0])
    np.piecewise(x, np.ones((2, 3), dtype=bool), [1.0, 2.0, 3.0])


if __name__ == "__main__":
    line: Any = np.ones(3)
    calls = (
        lambda: np.piecewise(line, [line > 0], [1.0, 2.0, 3.0]),
        lambda: np.piecewise(line, [line > 0, line < 0], [1.0]),
        lambda: np.piecewise(line, line > 0, [1.0, 2.0, 3.0]),
        lambda: np.piecewise(line, np.ones((2, 3), dtype=bool), [1.0, 2.0, 3.0, 4.0]),
    )
    for call in calls:
        try:
            call()
        except ValueError as e:
            print(type(e).__name__)
