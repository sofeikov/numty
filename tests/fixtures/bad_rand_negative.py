"""np.random.rand and randn report a negative size, as np.zeros does."""
from typing import Any

import numpy as np


def draws(rs: np.random.RandomState) -> None:
    np.random.rand(-1, 3)  # E: negative size
    np.random.randn(2, -3)  # E: negative size
    rs.rand(-2)  # E: negative size
    rs.randn(0, 2)  # an empty draw is fine
    reveal_type(rs.randn(0, 2))


if __name__ == "__main__":
    neg: Any = -1
    calls = (
        lambda: np.random.rand(neg, 3),
        lambda: np.random.randn(2, 3 * neg),
        lambda: np.random.RandomState(0).rand(2 * neg),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")
    print(np.random.RandomState(0).randn(0, 2).shape)
