"""np.polyfit refuses an x that is not 1-D or is empty, a y above 2-D, and x and y of different lengths."""
from typing import Any, TypeVar

import numpy as np
from typing_extensions import reveal_type

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


def fits(x: F64[N], y: F64[N], z: F64[M], w: F64[N, 3], t: F64[N, 2, 2]) -> None:
    reveal_type(np.polyfit(x, w, 1))
    np.polyfit([1.0, 2.0, 3.0], [1.0, 2.0], 1)  # E: same length
    np.polyfit(w, y, 1)  # E: 1-D x
    np.polyfit(x, t, 1)  # E: 1-D or 2-D y
    np.polyfit(np.ones(0), np.ones(0), 1)  # E: non-empty x
    np.polyfit(x, z, 1)  # E: [numty-names]


if __name__ == "__main__":
    raised = 0
    cases: list[tuple[Any, Any]] = [
        ([1.0, 2.0, 3.0], [1.0, 2.0]),
        (np.ones((4, 3)), np.ones(4)),
        (np.ones(4), np.ones((4, 2, 2))),
        (np.ones(0), np.ones(0)),
    ]
    for xs, ys in cases:
        try:
            np.polyfit(xs, ys, 1)
        except TypeError:
            raised += 1
    print(raised, np.polyfit(np.arange(4.0), np.ones((4, 3)), 1).shape)
