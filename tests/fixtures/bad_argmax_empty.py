"""np.argmax and np.argmin of an array with no elements, with or without an axis."""
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def best(x: F64[N], none: F64[3, 0]) -> None:
    np.argmax(np.ones(0))  # E: no elements
    none.argmin()  # E: no elements
    np.nanargmax(none, keepdims=True)  # E: no elements
    np.argmax(none, axis=1, keepdims=True)  # E: the axis has no elements
    none.argmax(axis=1, keepdims=True)  # E: the axis has no elements
    reveal_type(np.argmax(x))
    reveal_type(np.argmax(x, keepdims=True))


if __name__ == "__main__":
    e: Any = np.ones(0)
    z: Any = np.ones((3, 0))
    calls = (
        lambda: np.argmax(e),
        lambda: z.argmin(),
        lambda: np.nanargmax(z, keepdims=True),
        lambda: np.argmax(z, axis=1, keepdims=True),
        lambda: z.argmax(axis=1, keepdims=True),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
