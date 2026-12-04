"""np.gradient with edge_order=2 reports an axis of fewer than 3 elements."""
from typing import Any

import numpy as np


def gradients() -> None:
    np.gradient(np.ones(2), edge_order=2)  # E: 2 elements
    np.gradient(np.ones((3, 2)), axis=1, edge_order=2)  # E: along axis 1
    np.gradient(np.ones((2, 3)), edge_order=2)  # E: axis 0 of every axis
    np.gradient(np.ones(2), edge_order=1)
    np.gradient(np.ones(3), edge_order=2)


if __name__ == "__main__":
    order: Any = 2
    cases: Any = [((2,), None), ((3, 2), 1), ((2, 3), None)]
    for shape, axis in cases:
        try:
            np.gradient(np.ones(shape), axis=axis, edge_order=order)
        except ValueError as e:
            print(type(e).__name__)
    print(np.gradient(np.ones(2), edge_order=1).shape, np.gradient(np.ones(3), edge_order=order).shape)
