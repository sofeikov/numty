"""Reductions numpy refuses: which one refuses what is shaperules' `reduce_shape`."""
from typing import Literal

import numpy as np
from numty import F64

Scalar = np.ndarray[tuple[()], np.dtype[np.float64]]
Empty = np.ndarray[tuple[Literal[0], Literal[3]], np.dtype[np.float64]]


def show(z: Scalar, e: Empty, a: F64[2, 3]) -> None:
    np.median(z, axis=0)  # line 12: AxisError, as for mean
    np.average(z, axis=0)
    np.sum(z, axis=(0,))  # line 14: a tuple is not the single axis 0
    np.max(e, axis=0)  # an axis with no elements has no maximum
    np.min(e)  # line 16
    np.ptp(e, axis=0)
    np.nanmax(e, axis=0)  # line 18
    np.argmax(e, axis=0)
    e.max(axis=0)  # line 20
    np.average(e, axis=1)  # the result has no elements: ZeroDivisionError
    np.sum(a, axis=(0, -2))  # line 22: the same axis twice
    np.prod(a, axis=-3)


# The same calls by name, so that mypy reads them once, above.
CALLS: tuple[tuple[str, str, dict[str, object]], ...] = (
    ("median", "z", {"axis": 0}), ("average", "z", {"axis": 0}), ("sum", "z", {"axis": (0,)}),
    ("max", "e", {"axis": 0}), ("min", "e", {}), ("ptp", "e", {"axis": 0}), ("nanmax", "e", {"axis": 0}),
    ("argmax", "e", {"axis": 0}), ("max", "e", {"axis": 0}), ("average", "e", {"axis": 1}),
    ("sum", "a", {"axis": (0, -2)}), ("prod", "a", {"axis": -3}),
)

if __name__ == "__main__":
    operands = {"z": np.zeros(()), "e": np.zeros((0, 3)), "a": np.zeros((2, 3))}
    for name, key, keywords in CALLS:
        try:
            getattr(np, name)(operands[key], **keywords)
        except (ValueError, IndexError, ZeroDivisionError) as error:
            print(type(error).__name__)
        else:
            print("no error")
