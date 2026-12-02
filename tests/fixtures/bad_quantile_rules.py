"""Quantiles numpy refuses, and their neighbours it accepts: shaperules' `reduce_shape`."""
from typing import Literal

import numpy as np
from numty import F64

Scalar = np.ndarray[tuple[()], np.dtype[np.float64]]
Empty = np.ndarray[tuple[Literal[0], Literal[3]], np.dtype[np.float64]]


def show(z: Scalar, e: Empty, a: F64[2, 3]) -> None:
    np.quantile(e, 0.5, axis=0)  # line 12: IndexError, no element to take a quantile of
    np.percentile(e, 50, axis=0)
    np.quantile(z, 0.5, axis=0)  # line 14: AxisError, as for median
    np.quantile(a, 0.5, axis=(0, 0))  # the same axis twice
    reveal_type(np.nanquantile(e, 0.5, axis=0))  # line 16: (3,), NaN with a warning
    reveal_type(np.quantile(e, 0.5, axis=1))  # (0,): the axis of size 3 has elements
    reveal_type(np.quantile(a, [0.1, 0.9], axis=0))  # line 18: (2, 3)


# The same calls by name, so that mypy reads them once, above.
CALLS: tuple[tuple[str, str, object, dict[str, object]], ...] = (
    ("quantile", "e", 0.5, {"axis": 0}), ("percentile", "e", 50, {"axis": 0}),
    ("quantile", "z", 0.5, {"axis": 0}), ("quantile", "a", 0.5, {"axis": (0, 0)}),
    ("nanquantile", "e", 0.5, {"axis": 0}), ("quantile", "e", 0.5, {"axis": 1}),
    ("quantile", "a", [0.1, 0.9], {"axis": 0}),
)

if __name__ == "__main__":
    import warnings

    warnings.simplefilter("ignore")
    operands = {"z": np.zeros(()), "e": np.zeros((0, 3)), "a": np.zeros((2, 3))}
    for name, key, q, keywords in CALLS:
        try:
            print(np.shape(getattr(np, name)(operands[key], q, **keywords)))
        except (ValueError, IndexError) as error:
            print(type(error).__name__)
